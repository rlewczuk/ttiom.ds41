// SPDX-License-Identifier: Apache-2.0

#include "moe/adapters.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/hostcache/host_cache.hpp"

namespace ttiom::moe {
namespace {

class RealHot final : public HotSeam {
public:
    RealHot(ttnn::MeshDevice& device, const MoeShape& shape, int max_rows) :
        shape_(shape), ffn_(device, shape, max_rows) {}
    std::uint64_t scan_bytes(int slots) const override { return HotExpertFfn::scan_bytes(shape_, slots); }
    std::uint64_t table_bytes(int slots) const override { return ffn_.prefill_table_bytes(slots); }
    void allocate_scan(std::span<const std::uint16_t> slots, int sets) override { ffn_.allocate_scan(slots, sets); }
    int write_picks(int layer, int R, std::span<const HotPick> picks, int set) override {
        return ffn_.write_picks(layer, R, picks, set);
    }
    int variants(int layer) const override { return ffn_.variants(layer); }
    int variant(int layer) const override { return ffn_.variant(layer); }
    void enqueue(
        int layer, const SlotTensors& slots, const ttnn::Tensor& x, ttnn::Tensor& out, int set, int variant) override {
        ffn_.enqueue(layer, slots, x, out, set, variant);
    }

private:
    MoeShape shape_;
    HotExpertFfn ffn_;
};

class KernelCold final : public ColdSeam {
public:
    explicit KernelCold(std::unique_ptr<host::HostKernel> kernel) : kernel_(std::move(kernel)) {}
    void start(
        int layer,
        std::span<const float> x,
        int n_rows,
        std::span<const host::ColdPick> picks,
        std::span<float> y,
        int spin_us,
        const host::WaveReads& waves) override {
        kernel_->start(layer, x, n_rows, picks, y, spin_us, waves);
    }
    host::JobTimes wait() override { return kernel_->wait(); }

private:
    std::unique_ptr<host::HostKernel> kernel_;
};

class RealCache final : public CacheSeam {
public:
    // ExpertCache has no move, so it is built in place, after the ExpertReader it reads through.
    RealCache(
        ttnn::MeshDevice& device,
        const GgufSet& gguf,
        const placement::CardPlacement& placement,
        const ExpertCacheConfig& config,
        reader::Reader& reader) :
        reader_(cache::make_reader_expert_reader(reader)), cache_(device, gguf, placement, config, *reader_) {}
    int slot(int layer, int expert) const override { return cache_.slot(layer, expert); }
    const SlotTensors& slots(int layer) const override { return cache_.slots(layer); }
    std::vector<placement::Result> commit() override { return cache_.commit(); }
    void apply(const placement::Decisions& d, std::span<const cache::HostCopy> copies) override {
        cache_.apply(d, copies);
    }
    void pause_writes() override { cache_.pause_writes(); }
    void resume_writes() override { cache_.resume_writes(); }
    void start_initial_load(std::function<void(const InitialLoadReport&)> done) override {
        cache_.start_initial_load(std::move(done));
    }
    void wait_initial_load() override { cache_.wait_initial_load(); }
    void freeze() override { cache_.freeze(); }
    ExpertCache* real() override { return &cache_; }

private:
    std::unique_ptr<cache::ExpertReader> reader_;
    ExpertCache cache_;
};

// Every (layer, expert)'s 3 stacked slices (gate, up, down) in the form's pack, layer-major.
std::vector<std::array<FileRange, 3>> records_of(const host::HostForm& form, int layers, int experts) {
    std::vector<std::array<FileRange, 3>> r;
    r.reserve(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts));
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            r.push_back(form.locate_slices(l, e));
        }
    }
    return r;
}

// HostReads over reader::Reader.
class ReaderReads final : public HostReads {
public:
    explicit ReaderReads(reader::Reader& r) : r_(r) {}
    reader::Ticket submit(reader::ReadRequest q) override { return r_.submit(std::move(q)); }
    void raise(reader::Ticket t, reader::Priority p) override { r_.raise(t, p); }
    bool cancel(reader::Ticket t) override { return r_.cancel(t); }
    int lanes(reader::Pack p) const override { return r_.lanes(p); }

private:
    reader::Reader& r_;
};

// The job's wave reads go around DemandReads: MOE records their results itself (they share the leased read's dst).
class RealReader final : public ReaderSeam {
public:
    explicit RealReader(HostReads& reads) : reads_(reads) {}
    reader::Ticket submit(reader::ReadRequest q) override { return reads_.submit(std::move(q)); }

private:
    HostReads& reads_;
};

class RealHost final : public HostSeam {
public:
    RealHost(
        const placement::HostBudget& budget,
        std::vector<std::array<FileRange, 3>> records,
        int experts,
        DemandReads& reads,
        const HostCacheConfig& config) :
        records_(std::move(records)), experts_(experts), reads_(reads), cache_(budget, records_, reads, config) {}
    std::optional<HostSlot> find(int layer, int expert) const override { return cache_.find(layer, expert); }
    HostCache::State state(const HostSlot& s) const override { return cache_.state(s); }
    std::uint8_t flags(const HostSlot& s) const override { return cache_.flags(s); }
    bool failed(const HostSlot& s) const override { return cache_.failed(s); }
    const std::atomic<bool>& landed(const HostSlot& s) const override { return cache_.landed(s); }
    void demand(const HostSlot& s) override { cache_.demand(s); }
    void set_hot(int layer, int expert, bool hot) override { cache_.set_hot(layer, expert, hot); }
    std::vector<placement::Result> commit() override { return cache_.commit(); }
    void set_heat(std::span<const float> heat) override { cache_.set_heat(heat); }
    void wait_fill() override { cache_.wait_fill(); }
    void start_fill(
        std::span<const placement::Prefetch> loads, std::function<void(const HostCacheLoadReport&)> done) override {
        cache_.start_fill(loads, std::move(done));
    }
    std::uint64_t offset(int layer, int expert) const override { return record(layer, expert)[0].offset; }
    std::uint64_t size(int layer, int expert) const override {
        const auto& r = record(layer, expert);
        return r[0].size + r[1].size + r[2].size;
    }
    void pin(const HostSlot& s) override { cache_.pin(s); }
    void unpin(const HostSlot& s) override { cache_.unpin(s); }
    void touch(const HostSlot& s) override { cache_.touch(s); }
    std::optional<HostSlot> lease(int layer, int expert) override { return cache_.lease(layer, expert); }
    std::optional<HostSlot> stream_slot(std::uint8_t cls) override { return cache_.stream_slot(cls); }
    void stream_head(const HostSlot& s) override { cache_.stream_head(s); }
    HostCache::Digest resident_digest() const override { return cache_.resident_digest(); }
    void end_stream(std::span<const HostSlot> slots) override { cache_.end_stream(slots); }
    std::array<reader::ReadRequest, 3> wave_reads(const HostSlot& s, int layer, int expert) const override {
        return cache_.wave_reads(s, layer, expert);
    }
    void end_waves(std::span<const std::pair<HostSlot, placement::ExpertRef>> last) override { cache_.end_waves(last); }
    std::span<const placement::ExpertRef> transients() const override { return cache_.transients(); }
    void check(const placement::Decisions& d) const override { cache_.check(d); }
    void apply(const placement::Decisions& d) override { cache_.apply(d); }
    std::optional<reader::ReadResult> demand_result(const HostSlot& s) override { return reads_.take(s.data); }

private:
    const std::array<FileRange, 3>& record(int layer, int expert) const {
        return records_.at(
            (static_cast<std::size_t>(layer) * static_cast<std::size_t>(experts_)) + static_cast<std::size_t>(expert));
    }

    std::vector<std::array<FileRange, 3>> records_;
    int experts_;
    DemandReads& reads_;
    HostCache cache_;
};

ttnn::Tensor zeros(ttnn::MeshDevice& device, int R, int dim, ttnn::Layout layout) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(dim)}),
        ttnn::DataType::FLOAT32,
        layout,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

class RealDeviceWork final : public DeviceWork {
public:
    RealDeviceWork(ttnn::MeshDevice& device, int dim, int decode_rows, int chunk_tokens, int chunk_sets) :
        device_(device),
        row_bytes_(static_cast<std::size_t>(dim) * sizeof(float)),
        zero_host_(static_cast<std::size_t>(chunk_tokens) * row_bytes_, std::byte{0}) {
        for (const int R : {decode_rows, chunk_tokens}) {
            if (!shapes_.contains(R)) {
                Shape& s = shapes_[R];
                const int sums = R == chunk_tokens ? chunk_sets : 1;
                for (int c = 0; c < sums; ++c) {
                    s.hot.push_back(zeros(device, R, dim, ttnn::Layout::TILE));
                }
                s.cold = zeros(device, R, dim, ttnn::Layout::ROW_MAJOR);
            }
        }
    }
    ttnn::Tensor& hot_sum(int R, int chunk) override { return hot(R, chunk); }
    void zero_hot(int R, int chunk) override {
        ttnn::Tensor& h = hot(R, chunk);
        ttnn::zeros_like(h, std::nullopt, std::nullopt, std::nullopt, std::nullopt, h);
    }
    // A non-blocking write copies its payload into the issue ring at the call (docs/architecture.md § 2), so src may
    // be reused right after.
    void write_cold(int R, int first_row, int rows, std::span<const float> src) override {
        const std::size_t row_bytes = row_bytes_;
        const auto* bytes = src.empty() ? zero_host_.data() : reinterpret_cast<const std::byte*>(src.data());
        ttnn::copy_to_device(
            device_.mesh_command_queue(0),
            bytes,
            shape(R).cold,
            tt::tt_metal::BufferRegion(first_row * row_bytes, rows * row_bytes));
    }
    void combine(int R, int chunk, ttnn::Tensor& out) override {
        // One add at every shape, so budget 0 and an all-Cold placement go through the same op (0 + c, not a copy).
        ttnn::add(hot(R, chunk), ttnn::tilize_with_zero_padding(shape(R).cold), std::nullopt, std::nullopt, out);
    }
    void wait_device() override { tt::tt_metal::distributed::Finish(device_.mesh_command_queue(0)); }

private:
    struct Shape {
        std::vector<ttnn::Tensor> hot;  // per chunk
        ttnn::Tensor cold;
    };
    Shape& shape(int R) {
        const auto it = shapes_.find(R);
        if (it == shapes_.end()) {
            throw std::out_of_range("MoeStep: no shape of " + std::to_string(R) + " rows");
        }
        return it->second;
    }
    ttnn::Tensor& hot(int R, int chunk) {
        Shape& s = shape(R);
        if (chunk < 0 || static_cast<std::size_t>(chunk) >= s.hot.size()) {
            throw std::out_of_range(
                "MoeStep: no Hot sum of chunk " + std::to_string(chunk) + " at " + std::to_string(R) + " rows");
        }
        return s.hot[static_cast<std::size_t>(chunk)];
    }

    ttnn::MeshDevice& device_;
    std::size_t row_bytes_;  // a row of dim fp32
    std::map<int, Shape> shapes_;
    std::vector<std::byte> zero_host_;
};

// HotExpertFfn over the Coded Pack's pages on ops::mxfp4_matmul (docs/architecture.md § 5.4), the Host Form's kernel
// over the Host Cache's slots and MOE's own device work.
class RealBackend final : public Backend {
public:
    RealBackend(
        const MoeShape& shape,
        const host::HostForm& form,
        const GgufSet& gguf,
        host::ThreadPool& pool,
        const ExpertCacheConfig& config,
        reader::Reader& reader,
        const HostCacheConfig& host_config) :
        shape_(shape),
        form_(form),
        pool_(pool),
        config_(config),
        reader_(reader),
        host_config_(host_config),
        gguf_(gguf),
        reads_(reader),
        demand_reads_(reads_, 3) {}
    void bind(ttnn::MeshDevice& device) override { device_ = &device; }
    placement::TraceDims dims() const override { return pack_dims(gguf_, shape_); }
    std::unique_ptr<HotSeam> make_hot(int max_rows) override {
        return std::make_unique<RealHot>(device(), shape_, max_rows);
    }
    std::unique_ptr<ColdSeam> make_cold(int max_rows) override {
        return make_cold_seam(form_.make_kernel(pool_, max_rows));
    }
    placement::CardBudget budgets() override { return ExpertCache::budgets(device(), gguf_, config_); }
    std::vector<placement::Drive> drives() const override {
        const std::span<const placement::Drive> d = reader_.drives();
        return {d.begin(), d.end()};
    }
    placement::IoSnapshot io() override { return reader_.snapshot(); }
    std::unique_ptr<CacheSeam> make_cache(const placement::CardPlacement& placement) override {
        return std::make_unique<RealCache>(device(), gguf_, placement, config_, reader_);
    }
    std::unique_ptr<DeviceWork> make_device_work(int decode_rows, int chunk_tokens, int chunk_sets) override {
        return std::make_unique<RealDeviceWork>(device(), shape_.dim, decode_rows, chunk_tokens, chunk_sets);
    }
    std::unique_ptr<HostSeam> make_host(const placement::HostBudget& budget) override {
        return make_host_seam(budget, form_, gguf_.layers(), gguf_.experts(), demand_reads_, host_config_);
    }
    std::unique_ptr<ReaderSeam> make_reader() override { return std::make_unique<RealReader>(reads_); }

private:
    ttnn::MeshDevice& device() const {
        if (device_ == nullptr) {
            throw std::logic_error("MoeStep: no device bound");
        }
        return *device_;
    }

    MoeShape shape_;
    const host::HostForm& form_;
    host::ThreadPool& pool_;
    const ExpertCacheConfig& config_;
    reader::Reader& reader_;
    const HostCacheConfig& host_config_;
    const GgufSet& gguf_;
    ReaderReads reads_;
    DemandReads demand_reads_;  // the Host Cache's reads; outlives it (MoeStep drops it first)
    ttnn::MeshDevice* device_ = nullptr;
};

}  // namespace

struct DemandReads::Group {
    Group(const std::byte* b, int n) : base(b), remaining(n) {}

    const std::byte* base;
    std::mutex m;
    int remaining;
    bool aborted = false;
    reader::ReadResult::Status status = reader::ReadResult::Status::done;
    std::uint64_t bytes = 0;
    double queue_ms = 0.0;
    double read_ms = 0.0;
    bool during_upload = false;
};

DemandReads::DemandReads(HostReads& inner, int slices) : inner_(inner), slices_(slices) {
    if (slices_ < 1) {
        throw std::invalid_argument("DemandReads: slices must be >= 1");
    }
}

reader::Ticket DemandReads::submit(reader::ReadRequest q) {
    if (q.cls != reader::ByteClass::demand) {
        return inner_.submit(std::move(q));
    }
    if (slices_ == 1) {
        q.done = [this, dst = static_cast<const std::byte*>(q.dst.data()), done = std::move(q.done)](
                     const reader::ReadResult& r) {
            {
                const std::lock_guard lock(m_);
                done_.insert_or_assign(dst, r);
            }
            done(r);
        };
        return inner_.submit(std::move(q));
    }
    if (batch_count_ == 0) {
        batch_ = std::make_shared<Group>(static_cast<const std::byte*>(q.dst.data()), slices_);
    }
    std::shared_ptr<Group> group = batch_;
    q.done = [this, group, done = std::move(q.done)](const reader::ReadResult& r) {
        bool record = false;
        reader::ReadResult agg{};
        {
            const std::lock_guard lock(group->m);
            group->bytes += r.bytes;
            group->queue_ms = std::max(group->queue_ms, r.queue_ms);
            group->read_ms = std::max(group->read_ms, r.read_ms);
            group->during_upload = group->during_upload || r.during_upload;
            if (r.status == reader::ReadResult::Status::failed) {
                group->status = reader::ReadResult::Status::failed;
            } else if (
                r.status == reader::ReadResult::Status::cancelled &&
                group->status == reader::ReadResult::Status::done) {
                group->status = reader::ReadResult::Status::cancelled;
            }
            if (--group->remaining == 0 && !group->aborted) {
                record = true;
                agg = {0, group->status, group->bytes, group->queue_ms, group->read_ms, group->during_upload};
            }
        }
        if (record) {
            const std::lock_guard lock(m_);
            done_.insert_or_assign(group->base, agg);
        }
        done(r);
    };
    try {
        const reader::Ticket t = inner_.submit(std::move(q));
        if (++batch_count_ == slices_) {
            batch_.reset();
            batch_count_ = 0;
        }
        return t;
    } catch (...) {
        {
            const std::lock_guard lock(group->m);
            group->aborted = true;
        }
        batch_.reset();
        batch_count_ = 0;
        throw;
    }
}

std::optional<reader::ReadResult> DemandReads::take(const std::byte* dst) {
    const std::lock_guard lock(m_);
    const auto it = done_.find(dst);
    if (it == done_.end()) {
        return std::nullopt;
    }
    const reader::ReadResult r = it->second;
    done_.erase(it);
    return r;
}

std::unique_ptr<HostSeam> make_host_seam(
    const placement::HostBudget& budget,
    const host::HostForm& form,
    int layers,
    int experts,
    DemandReads& reads,
    const HostCacheConfig& config) {
    return std::make_unique<RealHost>(budget, records_of(form, layers, experts), experts, reads, config);
}

std::unique_ptr<ColdSeam> make_cold_seam(std::unique_ptr<host::HostKernel> kernel) {
    return std::make_unique<KernelCold>(std::move(kernel));
}

placement::TraceDims pack_dims(const GgufSet& gguf, const MoeShape& shape) {
    return {
        .layers = static_cast<std::uint16_t>(gguf.layers()),
        .experts = static_cast<std::uint16_t>(gguf.experts()),
        .picks = static_cast<std::uint16_t>(shape.k)};
}

std::unique_ptr<Backend> make_backend(
    const MoeShape& shape,
    const host::HostForm& form,
    const GgufSet& gguf,
    host::ThreadPool& pool,
    const ExpertCacheConfig& config,
    reader::Reader& reader,
    const HostCacheConfig& host_config) {
    return std::make_unique<RealBackend>(shape, form, gguf, pool, config, reader, host_config);
}

}  // namespace ttiom::moe
