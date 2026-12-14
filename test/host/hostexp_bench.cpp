// SPDX-License-Identifier: Apache-2.0

// hostexp_bench: the IQ2_XS Host Form's HostKernel (the engine's Cold Experts' FFN) on the
// Host Pack records of layers 0, 17, 23 and 25, for decode (1 row, 6 experts), batches of R
// rows per expert over 64 experts, n sessions in decode (G=n: n rows, row i in group i, 6 picks
// each, shared experts or spread over 384) and a prefill chunk (2,048 rows, layer 0).
// Prints a Markdown table: ms per run, rows/s and GB/s of expert weights read (the record
// of each distinct picked expert), per core set and kernel set, and optionally the DRAM read
// ceiling of the same core set. Built, not registered in
// ctest; run it under `scripts/device-run --device --ram` (timing-sensitive). How to
// run and read it: docs/PERF.md § Host kernels.
//
//   hostexp_bench [--host-model SHARD.gguf] [--cpus LIST | --unpinned N]... [--seconds S]
//                 [--kernels ggml|own|both] [--path auto|vec_dot|tiled|both] [--stream]
//   hostexp_bench --idle-us N [--spin-us N] [--cpus LIST | --unpinned N]... [--seconds S]
//   hostexp_bench --form mxfp4 [--cases decode,G,chunk,R] [--cpus LIST | --unpinned N]... [--seconds S] [--stream]
//   hostexp_bench --form mxfp4 --synthetic --dim D --inter I --k K --experts E [--cases ...] [--cpus ...]...
//                 [--seconds S] [--stream]
//
// Without --cpus or --unpinned: the core sets 0-15 (16 threads) and 2-15 (one worker per core from the third). --cpus:
// one pinned worker per CPU; --unpinned N: N workers that the OS places over the process's affinity at start. Each
// pool's placement column names the L3 groups (CCDs, from sysfs, printed first) its CPUs are on.
// --kernels: the vec_dot path's kernels (experts with < tiled_min_rows rows): ggml's AVX2
// vec_dots, ttiom's AVX-512 rows, or both in turn per case (default). --path: every expert's
// path: by its rows (auto, as the engine), forced to the vec_dots or the tiled kernel, or
// both in turn for the cases from R=7 on (default; auto below). --stream: each worker reads
// its share of a 2 GiB buffer with 512-bit loads, best of 5, printed as GB/s.
// The records are read by O_DIRECT from $TTIOM_MODEL_DIR/host-pack.gguf (only the cases' experts, at most 16 GB),
// or directly from --host-model <shard.gguf> via GgufSet + GgufHostForm without host-pack.gguf.
// --form mxfp4: the MXFP4 HostKernel on $TTIOM_MODEL_DIR/coded-pack.gguf's records instead (mxfp4_mode).
// --synthetic: the MXFP4 kernel on synthetic records in RAM at the given dims, no model (synthetic_mode).

#include <immintrin.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "coded.hpp"
#include "host/gguf_host_form.hpp"
#include "host/kernels.hpp"
#include "host/mxfp4_form.hpp"
#include "models/deepseek/model.hpp"
#include "synthetic.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/moe/moe_shape.hpp"

using ttiom::host::ColdPick;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;
using ttiom::host::detail::Path;

namespace {

constexpr int hidden = 5120;
constexpr int layers[] = {0, 17, 23, 25};

struct Case {
    std::string name;
    int n_rows;
    std::vector<ColdPick> picks;
    int experts;
    int expert_rows;                            // rows per expert
    std::vector<int> layers = {0, 17, 23, 25};  // run in turn
};

Case decode_case() {
    Case c{"decode", 1, {}, 6, 1};
    for (int i = 0; i < 6; ++i) {
        c.picks.push_back({0, 17 + 61 * i, 0.25F});
    }
    return c;
}

// 64 experts (every 6th), each with exactly rows_per_expert rows; picks laid out
// expert-minor so each row's (at most) 6 picks are distinct experts.
Case batch_case(int rows_per_expert) {
    const int n_picks = 64 * rows_per_expert;
    Case c{"R=" + std::to_string(rows_per_expert), (n_picks + 5) / 6, {}, 64, rows_per_expert};
    for (int p = 0; p < n_picks; ++p) {
        c.picks.push_back({p / 6, 6 * (p % 64), 0.25F});
    }
    return c;
}

// n sessions in decode: n rows, row i in group i with 6 picks. shared: every row picks the decode case's 6 experts;
// spread: 6 distinct experts per row, drawn uniform over the layer's 384 (seeded). One path (no expert reaches the
// tiled threshold), so expert_rows = 1: the vec_dot path only.
Case group_case(int n, bool shared, std::uint64_t seed) {
    Case c{"G=" + std::to_string(n) + (shared ? " shared" : " spread"), n, {}, 0, 1};
    const Case decode = decode_case();
    ttiom::test::host::Rng rng(seed);
    std::vector<bool> used(384, false);
    for (int r = 0; r < n; ++r) {
        std::vector<int> experts;
        if (shared) {
            for (const ColdPick& p : decode.picks) {
                experts.push_back(p.expert);
            }
        } else {
            while (experts.size() < 6) {
                const int e = static_cast<int>(rng.below(384));
                if (std::find(experts.begin(), experts.end(), e) == experts.end()) {
                    experts.push_back(e);
                }
            }
        }
        for (const int e : experts) {
            c.picks.push_back({r, e, 0.25F, r});
            used[static_cast<std::size_t>(e)] = true;
        }
    }
    c.experts = static_cast<int>(std::count(used.begin(), used.end(), true));
    return c;
}

// A prefill chunk: 2,048 rows, 6 distinct experts per row drawn uniform over 384 (seed 2048), layer 0, as
// MXFP4-KERNEL-BENCH's branch. expert_rows: its mean, 32.
Case chunk_case() {
    Case c{"chunk", 2048, {}, 0, 32, {0}};
    ttiom::test::host::Rng rng(2048);
    std::vector<bool> used(384, false);
    for (int r = 0; r < c.n_rows; ++r) {
        std::vector<int> experts;
        while (experts.size() < 6) {
            const int e = static_cast<int>(rng.below(384));
            if (std::find(experts.begin(), experts.end(), e) == experts.end()) {
                experts.push_back(e);
            }
        }
        for (const int e : experts) {
            c.picks.push_back({r, e, 0.25F});
            used[static_cast<std::size_t>(e)] = true;
        }
    }
    c.experts = static_cast<int>(std::count(used.begin(), used.end(), true));
    return c;
}

// An expert's record: its gate, up and down slices.
std::uint64_t layer_bytes(const ttiom::host::HostForm& form, int layer) {
    const auto slices = form.locate_slices(layer, 0);
    return slices[0].size + slices[1].size + slices[2].size;
}

ttiom::moe::MoeShape moe_shape_from_gguf(const ttiom::GgufSet& gs) {
    const auto& meta = gs.metadata();
    int k = 6;
    if (const auto info = meta.value_info("deepseek41.expert_used_count"); info && !info->array) {
        if (info->type == ttiom::gguf::ValueType::UINT32) {
            k = static_cast<int>(meta.get<std::uint32_t>("deepseek41.expert_used_count"));
        } else if (info->type == ttiom::gguf::ValueType::INT32) {
            k = static_cast<int>(meta.get<std::int32_t>("deepseek41.expert_used_count"));
        }
    }
    float swiglu_limit = 10.0F;
    if (const auto info = meta.value_info("deepseek41.swiglu_clamp_exp");
        info && !info->array && info->type == ttiom::gguf::ValueType::FLOAT32) {
        swiglu_limit = meta.get<float>("deepseek41.swiglu_clamp_exp");
    }
    return ttiom::moe::MoeShape{
        .layers = gs.layers(),
        .experts = gs.experts(),
        .k = k,
        .dim = static_cast<int>(gs.hidden_size()),
        .inter = static_cast<int>(gs.intermediate_size()),
        .swiglu_limit = swiglu_limit,
    };
}

// The 1-minute load and /proc/pressure/io's full avg60.
std::string machine_load() {
    std::ifstream loadavg("/proc/loadavg");
    std::string load = "?";
    loadavg >> load;
    std::ifstream pressure("/proc/pressure/io");
    std::string line;
    std::string io = "?";
    while (std::getline(pressure, line)) {
        if (line.rfind("full ", 0) == 0) {
            const auto at = line.find("avg60=");
            if (at != std::string::npos) {
                io = line.substr(at + 6, line.find(' ', at) - at - 6);
            }
        }
    }
    return "load " + load + ", io full avg60 " + io;
}

std::string format_cpus(const std::vector<int>& cpus) {
    std::string out;
    for (std::size_t i = 0; i < cpus.size();) {
        std::size_t j = i;
        while (j + 1 < cpus.size() && cpus[j + 1] == cpus[j] + 1) {
            ++j;
        }
        out += (out.empty() ? "" : ",") + std::to_string(cpus[i]) + (j > i ? "-" + std::to_string(cpus[j]) : "");
        i = j + 1;
    }
    return out;
}

// Each CPU's L3 group (a CCD on Zen 5), numbered by the groups' first CPU; empty without sysfs.
std::map<int, int> l3_groups(std::vector<std::string>& lists) {
    std::map<std::string, int> first_cpu;  // shared_cpu_list → its first CPU
    std::map<int, std::string> list_of;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index3/shared_cpu_list");
        std::string list;
        if (!(f >> list)) {
            continue;
        }
        first_cpu.emplace(list, cpu);
        list_of[cpu] = list;
    }
    std::map<int, std::string> by_first;
    for (const auto& [list, cpu] : first_cpu) {
        by_first[cpu] = list;
    }
    std::map<std::string, int> index;
    for (const auto& [cpu, list] : by_first) {
        index[list] = static_cast<int>(lists.size());
        lists.push_back(list);
    }
    std::map<int, int> group;
    for (const auto& [cpu, list] : list_of) {
        group[cpu] = index[list];
    }
    return group;
}

struct Pool {
    std::string set;  // the table's core set column
    ThreadPoolOptions options;
    std::string placement;  // e.g. "L3 1", "L3 0+1 (2+2)", "unpinned over 0-31"
};

std::string placement_of(const std::vector<int>& cpus, const std::map<int, int>& group) {
    std::map<int, int> count;  // L3 group → CPUs of the set on it
    for (const int cpu : cpus) {
        const auto g = group.find(cpu);
        ++count[g == group.end() ? -1 : g->second];
    }
    std::string ids, counts;
    for (const auto& [g, n] : count) {
        ids += (ids.empty() ? "" : "+") + (g < 0 ? std::string("?") : std::to_string(g));
        counts += (counts.empty() ? "" : "+") + std::to_string(n);
    }
    return "L3 " + ids + (count.size() > 1 ? " (" + counts + ")" : "");
}

__attribute__((target("avx512f"))) std::uint64_t read_512(const std::byte* p, std::size_t bytes) {
    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512();
    __m512i a3 = _mm512_setzero_si512();
    for (std::size_t i = 0; i + 256 <= bytes; i += 256) {
        a0 = _mm512_xor_si512(a0, _mm512_load_si512(p + i));
        a1 = _mm512_xor_si512(a1, _mm512_load_si512(p + i + 64));
        a2 = _mm512_xor_si512(a2, _mm512_load_si512(p + i + 128));
        a3 = _mm512_xor_si512(a3, _mm512_load_si512(p + i + 192));
    }
    const __m512i a = _mm512_xor_si512(_mm512_xor_si512(a0, a1), _mm512_xor_si512(a2, a3));
    return static_cast<std::uint64_t>(_mm512_reduce_add_epi64(a));
}

// The DRAM read ceiling of the pool's cores: a 2 GiB buffer (8x this CPU's 64 MiB L3),
// each worker's task reading one contiguous share, best of 5. (2 MiB chunks over the
// pool gave the same 44.5 GB/s on CPUs 2-15.)
double stream_gbps(ThreadPool& pool) {
    constexpr std::size_t bytes = std::size_t{2} << 30;
    const auto n = static_cast<std::size_t>(pool.size());
    const std::size_t share = bytes / n / 256 * 256;
    auto* buf = static_cast<std::byte*>(std::aligned_alloc(64, bytes));
    if (buf == nullptr) {
        std::fprintf(stderr, "hostexp_bench: no memory for the stream buffer\n");
        std::exit(1);
    }
    pool.run(n, [&](std::size_t task, int) { std::memset(buf + task * share, 1, share); });
    std::vector<std::uint64_t> sink(n);
    double best = 0;
    for (int pass = 0; pass < 5; ++pass) {
        const auto start = std::chrono::steady_clock::now();
        pool.run(n, [&](std::size_t task, int worker) {
            sink[static_cast<std::size_t>(worker)] += read_512(buf + task * share, share);
        });
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        best = std::max(best, static_cast<double>(share * n) / s / 1e9);
    }
    std::uint64_t total = 0;
    for (const auto v : sink) {
        total += v;
    }
    std::free(buf);
    return total == 42 ? best + 1e-12 : best;  // total is used, so the loads are kept
}

}  // namespace

namespace {

// The decode case as the engine runs it: start, idle_us of sleep on the caller (A_L), then the wait.
// Per run: wake = the first task's claim − the start call, cpu = the last task's end − the start call (the trace's
// cpu_ms), seen = the wait's return − the last task's end. Medians over the runs.
// The 64-bit FNV-1a of the y bits, chained over calls.
std::uint64_t fnv1a(std::uint64_t h, const float* y, std::size_t n) {
    const auto* b = reinterpret_cast<const unsigned char*>(y);
    for (std::size_t i = 0; i < n * sizeof(float); ++i) {
        h = (h ^ b[i]) * 0x100000001b3ULL;
    }
    return h;
}

// The form's records of the cases' experts, read by O_DIRECT from the form's pack file (reader) into one anonymous
// region at their slot sizes, if they fit max_bytes.
class Records {
public:
    Records(
        const ttiom::io::DirectReader& reader,
        const ttiom::host::HostForm& form,
        const std::vector<Case>& cases,
        std::uint64_t max_bytes) :
        max_bytes_(max_bytes) {
        init_and_load(form, cases, [&](int l, int e, std::byte* dst) {
            const ttiom::FileRange r = form.locate(l, e);
            reader.read(r.offset, {dst, r.size});
        });
    }
    Records(
        const ttiom::GgufSet& gs,
        const ttiom::host::HostForm& form,
        const std::vector<Case>& cases,
        std::uint64_t max_bytes) :
        max_bytes_(max_bytes) {
        init_and_load(form, cases, [&](int l, int e, std::byte* dst) {
            thread_local ttiom::io::AlignedBuffer tmp(4096);
            std::byte* cur = dst;
            for (const ttiom::Matrix m : {ttiom::Matrix::gate, ttiom::Matrix::up, ttiom::Matrix::down}) {
                const auto bytes = gs.read(gs.expert_slice(l, m, e), tmp);
                std::memcpy(cur, bytes.data(), bytes.size());
                cur += bytes.size();
            }
        });
    }
    ~Records() {
        if (base_ != nullptr) {
            munmap(base_, size_);
        }
    }
    Records(const Records&) = delete;
    Records& operator=(const Records&) = delete;

    std::uint64_t max_bytes() const { return max_bytes_; }
    bool loaded() const { return base_ != nullptr; }
    std::uint64_t bytes() const { return size_; }
    std::size_t count() const { return count_; }
    double load_s() const { return load_s_; }
    bool locked() const { return locked_; }
    const std::byte* get(int layer, int expert) const { return where_.at({layer, expert}); }

private:
    template <class ReadRecord>
    void init_and_load(const ttiom::host::HostForm& form, const std::vector<Case>& cases, ReadRecord&& read_record) {
        std::vector<std::pair<int, int>> list;  // (layer, expert), file order
        for (const Case& c : cases) {
            for (const int l : c.layers) {
                for (const ColdPick& p : c.picks) {
                    list.emplace_back(l, p.expert);
                }
            }
        }
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
        std::vector<std::uint64_t> at;
        for (const auto& [l, e] : list) {
            at.push_back(size_);
            size_ += form.slot_bytes(l, e);
        }
        count_ = list.size();
        if (size_ > max_bytes_) {
            return;
        }
        void* p = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            throw std::runtime_error("hostexp_bench: no memory for the records");
        }
        base_ = static_cast<std::byte*>(p);
        locked_ = mlock(base_, size_) == 0;
        const auto t0 = std::chrono::steady_clock::now();
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> threads;
        threads.reserve(8);
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&] {
                for (std::size_t i; (i = next++) < list.size();) {
                    const auto [l, e] = list[i];
                    read_record(l, e, base_ + at[i]);
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (std::size_t i = 0; i < list.size(); ++i) {
            where_[list[i]] = base_ + at[i];
        }
    }
    std::uint64_t max_bytes_;
    std::byte* base_ = nullptr;
    std::uint64_t size_ = 0;
    std::size_t count_ = 0;
    double load_s_ = 0;
    bool locked_ = false;
    std::map<std::pair<int, int>, const std::byte*> where_;
};

// The case's picks at layer l with their records.
std::vector<ColdPick> with_records(const Records& rec, const Case& c, int l) {
    std::vector<ColdPick> p = c.picks;
    for (ColdPick& q : p) {
        q.record = rec.get(l, q.expert);
    }
    return p;
}

// The kernel's run on the case's picks at layer l, their records filled in (Records::picks).
void run_kernel(
    ttiom::host::HostKernel& k,
    int l,
    const std::vector<float>& x,
    int rows,
    const std::vector<ColdPick>& p,
    std::vector<float>& y) {
    k.start(l, x, rows, p, y, -1, {});
    k.wait();
}

int wake_mode(
    const ttiom::host::HostForm& form,
    const Records& rec,
    const std::vector<Pool>& pools,
    int idle_us,
    int spin_us,
    double seconds,
    std::vector<float>& x,
    std::vector<float>& y) {
    const Case c = decode_case();
    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2];
    };
    std::printf("idle %d us, spin_us %d\n\n", idle_us, spin_us);
    std::printf(
        "| core set | threads | placement | runs | wake ms | cpu ms | seen ms |\n|---|---|---|---|---|---|---|\n");
    for (const Pool& p : pools) {
        ThreadPoolOptions options = p.options;
        if (spin_us >= 0) {
            options.spin_us = spin_us;
        }
        ThreadPool pool(options);
        const auto kernel = form.make_kernel(pool, c.n_rows);
        std::map<int, std::vector<ColdPick>> picks;
        for (const int l : layers) {
            picks[l] = with_records(rec, c, l);
            run_kernel(*kernel, l, x, c.n_rows, picks[l], y);
        }
        std::vector<double> wake, cpu, seen;
        const auto start = std::chrono::steady_clock::now();
        while (ms(std::chrono::steady_clock::now() - start) < seconds * 1e3) {
            for (const int l : layers) {
                std::this_thread::sleep_for(std::chrono::microseconds(idle_us));
                kernel->start(l, x, c.n_rows, picks[l], y, -1, {});
                const ttiom::host::JobTimes t = kernel->wait();
                const auto back = std::chrono::steady_clock::now();
                wake.push_back(ms(t.first_task - t.start));
                cpu.push_back(ms(t.done - t.start));
                seen.push_back(ms(back - t.done));
            }
        }
        std::printf(
            "| %s | %d | %s | %zu | %.4f | %.4f | %.4f |\n",
            p.set.c_str(),
            pool.size(),
            p.placement.c_str(),
            cpu.size(),
            median(wake),
            median(cpu),
            median(seen));
        std::fflush(stdout);
    }
    std::printf("\nend: %s\n", machine_load().c_str());
    return 0;
}

// --form mxfp4 (from MXFP4-KERNEL-BENCH's branch, research/mxfp4-kernel-bench 1e109c0): the MXFP4 HostKernel on
// Coded Pack records. decode: 1 row, experts 17 + 61i; G=8 / G=32 spread: 32 rows of 6 distinct experts uniform over
// 384 (seed 132), G=8 their first 8 rows; these rotate over layers 0, 17, 23, 25. chunk: 2,048 rows, 6 distinct
// uniform experts each (seed 2048), layer 0; R=r: 64 experts (every 6th) × r rows, layer 0. The records of decode and
// G (11.4 GB), then of chunk and R (layer 0's 384, 7.2 GB), are read in turn, at most 12 GB at once.
std::vector<ColdPick> spread(int rows, std::uint64_t seed) {
    ttiom::test::host::Rng rng(seed);
    std::vector<ColdPick> p;
    for (int r = 0; r < rows; ++r) {
        std::vector<int> ex;
        while (ex.size() < 6) {
            const int e = static_cast<int>(rng.below(384));
            if (std::find(ex.begin(), ex.end(), e) == ex.end()) {
                ex.push_back(e);
            }
        }
        for (const int e : ex) {
            p.push_back({r, e, 0.25F});
        }
    }
    return p;
}

int distinct(const std::vector<ColdPick>& p) {
    std::vector<bool> u(384);
    for (const auto& q : p) {
        u[static_cast<std::size_t>(q.expert)] = true;
    }
    return static_cast<int>(std::count(u.begin(), u.end(), true));
}

// The branch's FNV-1a offset basis (a digit short of the standard one): with it, the y hashes compare with
// MXFP4-KERNEL-BENCH's K-BF16 tables.
constexpr std::uint64_t branch_basis = 1469598103934665603ULL;

int mxfp4_mode(const std::vector<Pool>& pools, const std::string& cases_arg, double seconds, bool stream) {
    const char* model = std::getenv("TTIOM_MODEL_DIR");
    if (model == nullptr || *model == '\0') {
        std::fprintf(stderr, "hostexp_bench: --form mxfp4 needs TTIOM_MODEL_DIR\n");
        return 64;
    }
    const auto want = [&](const char* c) {
        return ("," + cases_arg + ",").find(std::string(",") + c + ",") != std::string::npos;
    };
    const std::vector<int> rot = {0, 17, 23, 25};
    std::vector<std::vector<Case>> groups(2);  // records read per group
    if (want("decode")) {
        Case c{"decode", 1, {}, 6, 1, rot};
        for (int i = 0; i < 6; ++i) {
            c.picks.push_back({0, 17 + 61 * i, 0.25F});
        }
        groups[0].push_back(c);
    }
    if (want("G")) {
        const auto g32 = spread(32, 132);
        const std::vector<ColdPick> g8(g32.begin(), g32.begin() + 48);
        groups[0].push_back({"G=8 spread", 8, g8, distinct(g8), 1, rot});
        groups[0].push_back({"G=32 spread", 32, g32, distinct(g32), 1, rot});
    }
    if (want("chunk")) {
        const auto p = spread(2048, 2048);
        groups[1].push_back({"chunk", 2048, p, distinct(p), 32, {0}});
    }
    if (want("R")) {
        for (const int r : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
            Case c{"R=" + std::to_string(r), (64 * r + 5) / 6, {}, 64, r, {0}};
            for (int q = 0; q < 64 * r; ++q) {
                c.picks.push_back({q / 6, 6 * (q % 64), 0.25F});
            }
            groups[1].push_back(c);
        }
    }
    if (groups[0].empty() && groups[1].empty()) {
        std::fprintf(stderr, "hostexp_bench: --form mxfp4 needs --cases of decode,G,chunk,R\n");
        return 64;
    }
    const ttiom::ModelDir dir = ttiom::ModelDir::open(model, ttiom::model_files());
    const auto form =
        ttiom::host::make_host_form(ttiom::host::FormKind::mxfp4, dir, ttiom::models::deepseek::moe_shape(dir));
    int max_rows = 1;
    for (const auto& g : groups) {
        for (const auto& c : g) {
            max_rows = std::max(max_rows, c.n_rows);
        }
    }
    ttiom::test::host::Rng rng(7);
    std::vector<float> x(static_cast<std::size_t>(max_rows) * hidden);
    for (auto& v : x) {
        v = static_cast<float>(0.4 * rng.normal());  // the kernel rounds it to bf16, as the branch's bench did
    }
    std::vector<float> y(x.size());
    std::printf(
        "| core set | workers | placement | case | rows | experts | ms per run | rows/s | GB/s | %% stream | y hash "
        "|\n|---|---|---|---|---|---|---|---|---|---|---|\n");
    std::map<std::string, double> ceiling;
    for (const auto& cases : groups) {
        if (cases.empty()) {
            continue;
        }
        const Records rec(dir.coded_pack().reader(0), *form, cases, 12'000'000'000ULL);
        if (!rec.loaded()) {
            std::printf(
                "records: %.2f GB over the budget of 12 GB, not read\n", static_cast<double>(rec.bytes()) / 1e9);
            return 2;
        }
        std::printf(
            "\nrecords: %zu, %.2f GB read by O_DIRECT from coded-pack.gguf in %.1f s (%.2f GB/s), %s\n\n",
            rec.count(),
            static_cast<double>(rec.bytes()) / 1e9,
            rec.load_s(),
            static_cast<double>(rec.bytes()) / 1e9 / rec.load_s(),
            rec.locked() ? "mlocked" : "not mlocked");
        for (const Pool& p : pools) {
            ThreadPool pool(p.options);
            if (stream && ceiling.count(p.set) == 0) {
                ceiling[p.set] = stream_gbps(pool);
            }
            const auto kernel = form->make_kernel(pool, max_rows);
            for (const auto& c : cases) {
                std::map<int, std::vector<ColdPick>> picks;  // per layer, with the records
                for (const int l : c.layers) {
                    auto& pl = picks[l];
                    pl = c.picks;
                    for (auto& q : pl) {
                        q.record = rec.get(l, q.expert);
                    }
                }
                const auto run = [&](int l) {
                    kernel->start(l, x, c.n_rows, picks[l], y, -1, {});
                    kernel->wait();
                };
                for (const int l : c.layers) {
                    run(l);
                }
                int runs = 0;
                const auto start = std::chrono::steady_clock::now();
                double elapsed = 0;
                do {
                    for (const int l : c.layers) {
                        run(l);
                        ++runs;
                    }
                    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                } while (elapsed < seconds);
                run(c.layers[0]);
                const double gbs = static_cast<double>(c.experts) * static_cast<double>(form->locate(0, 0).size) *
                                   runs / elapsed / 1e9;
                char pct[16] = "-";
                if (stream) {
                    std::snprintf(pct, sizeof pct, "%ld %%", std::lround(100 * gbs / ceiling[p.set]));
                }
                std::printf(
                    "| %s | %d | %s | %s | %d | %d | %.3f | %.0f | %.1f | %s | %016llx |\n",
                    p.set.c_str(),
                    pool.size(),
                    p.placement.c_str(),
                    c.name.c_str(),
                    c.n_rows,
                    c.experts,
                    1e3 * elapsed / runs,
                    c.n_rows * runs / elapsed,
                    gbs,
                    pct,
                    static_cast<unsigned long long>(
                        fnv1a(branch_basis, y.data(), static_cast<std::size_t>(c.n_rows) * hidden)));
                std::fflush(stdout);
            }
        }
    }
    std::printf("\n");
    for (const auto& [set, gbs] : ceiling) {
        std::printf("stream ceiling %s: %.1f GB/s\n", set.c_str(), gbs);
    }
    std::printf("end: %s\n", machine_load().c_str());
    return 0;
}
// --synthetic: the MXFP4 (--form mxfp4) kernel on one layer of E synthetic records in RAM at the given dims: gate, up
// and down pages from make_coded_pages, expert e's rotated by e tile rows, each record at a 4 KiB-aligned stride. The
// MXFP4 mode's cases at k picks a row: decode, 1 row of k experts spread over E (E / k pick sets rotated per run, so
// the runs read every record and not one L3's worth); G=8 / G=32 spread, rows of k distinct uniform experts (4 seeds
// rotated); chunk, 2,048 such rows; R=r, 64 experts (every E/64-th) × r rows.
struct SynthCase {
    std::string name;
    int n_rows;
    std::vector<std::vector<ColdPick>> sets;  // rotated per run
};

std::vector<ColdPick> spread_of(int rows, int k, int experts, std::uint64_t seed) {
    ttiom::test::host::Rng rng(seed);
    std::vector<ColdPick> p;
    for (int r = 0; r < rows; ++r) {
        std::vector<int> ex;
        while (static_cast<int>(ex.size()) < k) {
            const int e = static_cast<int>(rng.below(static_cast<std::size_t>(experts)));
            if (std::find(ex.begin(), ex.end(), e) == ex.end()) {
                ex.push_back(e);
            }
        }
        for (const int e : ex) {
            p.push_back({r, e, 0.25F});
        }
    }
    return p;
}

int distinct_of(const std::vector<ColdPick>& p, int experts) {
    std::vector<bool> u(static_cast<std::size_t>(experts));
    for (const auto& q : p) {
        u[static_cast<std::size_t>(q.expert)] = true;
    }
    return static_cast<int>(std::count(u.begin(), u.end(), true));
}

struct SynthShape {
    // mxfp4, q4_0, q4_1, q5_0, q5_1, q8_0, iq1_s, iq1_m, iq3_s, iq4_xs, iq4_nl, q2_k, q3_k, q4_k, q5_k, q6_k
    std::string form;
    int dim = 0, inter = 0, k = 0, experts = 0;
};

std::optional<ttiom::gguf::Type> parse_synthetic_gguf_type(const std::string& form) {
    std::string low = form;
    for (char& ch : low) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (low == "q4_0") {
        return ttiom::gguf::Type::Q4_0;
    }
    if (low == "q4_1") {
        return ttiom::gguf::Type::Q4_1;
    }
    if (low == "q5_0") {
        return ttiom::gguf::Type::Q5_0;
    }
    if (low == "q5_1") {
        return ttiom::gguf::Type::Q5_1;
    }
    if (low == "q8_0") {
        return ttiom::gguf::Type::Q8_0;
    }
    if (low == "iq1_s") {
        return ttiom::gguf::Type::IQ1_S;
    }
    if (low == "iq1_m") {
        return ttiom::gguf::Type::IQ1_M;
    }
    if (low == "iq3_s") {
        return ttiom::gguf::Type::IQ3_S;
    }
    if (low == "iq4_xs") {
        return ttiom::gguf::Type::IQ4_XS;
    }
    if (low == "iq4_nl") {
        return ttiom::gguf::Type::IQ4_NL;
    }
    if (low == "q2_k") {
        return ttiom::gguf::Type::Q2_K;
    }
    if (low == "q3_k") {
        return ttiom::gguf::Type::Q3_K;
    }
    if (low == "q4_k") {
        return ttiom::gguf::Type::Q4_K;
    }
    if (low == "q5_k") {
        return ttiom::gguf::Type::Q5_K;
    }
    if (low == "q6_k") {
        return ttiom::gguf::Type::Q6_K;
    }
    return std::nullopt;
}

void fill_synthetic_gguf_blocks(ttiom::gguf::Type type, std::byte* dst, std::size_t n_blocks, std::uint64_t seed) {
    const auto tr = ttiom::gguf::traits(type);
    ttiom::test::host::Rng rng(seed);
    // Finite small FP16 scale values (~0.0156 to ~0.125, positive/negative)
    constexpr std::uint16_t kFiniteScales[8] = {0x2400U, 0x2800U, 0x2C00U, 0x3000U, 0xA400U, 0xA800U, 0xAC00U, 0xB000U};
    for (std::size_t b = 0; b < n_blocks; ++b) {
        std::byte* blk = dst + b * tr.block_bytes;
        for (std::size_t j = 0; j < tr.block_bytes; ++j) {
            blk[j] = static_cast<std::byte>(rng.below(256));
        }
        const std::uint16_t d16 = kFiniteScales[rng.below(8)];
        switch (type) {
            case ttiom::gguf::Type::IQ1_M: {
                std::uint16_t sc[4];
                std::memcpy(sc, blk + 48, sizeof(sc));
                sc[0] = static_cast<std::uint16_t>((sc[0] & 0x0FFFU) | ((d16 & 0x000FU) << 12U));
                sc[1] = static_cast<std::uint16_t>((sc[1] & 0x0FFFU) | ((d16 & 0x00F0U) << 8U));
                sc[2] = static_cast<std::uint16_t>((sc[2] & 0x0FFFU) | ((d16 & 0x0F00U) << 4U));
                sc[3] = static_cast<std::uint16_t>((sc[3] & 0x0FFFU) | (d16 & 0xF000U));
                std::memcpy(blk + 48, sc, sizeof(sc));
                break;
            }
            case ttiom::gguf::Type::Q2_K: {
                const std::uint16_t dmin16 = kFiniteScales[rng.below(8)];
                std::memcpy(blk + 80, &d16, sizeof(d16));
                std::memcpy(blk + 82, &dmin16, sizeof(dmin16));
                break;
            }
            case ttiom::gguf::Type::Q3_K: std::memcpy(blk + 108, &d16, sizeof(d16)); break;
            case ttiom::gguf::Type::Q4_1:
            case ttiom::gguf::Type::Q5_1:
            case ttiom::gguf::Type::Q4_K:
            case ttiom::gguf::Type::Q5_K: {
                const std::uint16_t dmin16 = kFiniteScales[rng.below(8)];
                std::memcpy(blk + 0, &d16, sizeof(d16));
                std::memcpy(blk + 2, &dmin16, sizeof(dmin16));
                break;
            }
            case ttiom::gguf::Type::Q6_K: std::memcpy(blk + 208, &d16, sizeof(d16)); break;
            default: std::memcpy(blk, &d16, sizeof(d16)); break;
        }
    }
}

int synthetic_mode(
    const std::vector<Pool>& pools, const SynthShape& s, const std::string& cases_arg, double seconds, bool stream) {
    namespace devexp = ttiom::test::devexp;
    namespace hd = ttiom::host::detail;
    const auto want = [&](const char* c) {
        return ("," + cases_arg + ",").find(std::string(",") + c + ",") != std::string::npos;
    };
    const auto gguf_type = parse_synthetic_gguf_type(s.form);
    const int min_experts = want("R") ? 64 : s.k;
    if (s.dim <= 0 || s.inter <= 0 || s.k <= 0 || s.experts < min_experts || s.k > s.experts) {
        std::fprintf(
            stderr,
            "hostexp_bench: --synthetic needs positive --dim, --inter, --k and --experts (at least %d)\n",
            min_experts);
        return 64;
    }
    if (!gguf_type.has_value()) {
        if (s.dim % 32 != 0 || s.inter % 64 != 0) {
            std::fprintf(stderr, "hostexp_bench: --form mxfp4 --synthetic needs --dim (mult 32), --inter (mult 64)\n");
            return 64;
        }
    } else {
        const auto& kern = ttiom::host::QuantRegistry::instance().require(*gguf_type);
        const auto tr = ttiom::gguf::traits(*gguf_type);
        const int k_req = std::lcm(
            std::lcm(kern.min_k_multiple, ttiom::host::act_block_elems(kern.act_format)),
            static_cast<int>(tr.block_elems));
        const int gu_cols = std::lcm(kern.col_block, ttiom::host::act_block_elems(kern.act_format));
        if (s.dim % k_req != 0 || s.inter % k_req != 0 || s.inter % gu_cols != 0 || s.dim % kern.col_block != 0) {
            std::fprintf(
                stderr,
                "hostexp_bench: --form %s --synthetic needs --dim and --inter divisible by %d\n",
                s.form.c_str(),
                std::lcm(k_req, gu_cols));
            return 64;
        }
    }
    std::vector<SynthCase> cases;
    if (want("decode")) {
        SynthCase c{"decode", 1, {}};
        const int stride = s.experts / s.k;
        for (int set = 0; set < stride; ++set) {
            std::vector<ColdPick> p;
            for (int i = 0; i < s.k; ++i) {
                p.push_back({0, set + stride * i, 0.25F});
            }
            c.sets.push_back(p);
        }
        cases.push_back(c);
    }
    if (want("G")) {
        for (const int g : {8, 32}) {
            SynthCase c{"G=" + std::to_string(g) + " spread", g, {}};
            for (std::uint64_t seed = 0; seed < 4; ++seed) {
                c.sets.push_back(spread_of(g, s.k, s.experts, 132 + seed));
            }
            cases.push_back(c);
        }
    }
    if (want("chunk")) {
        cases.push_back({"chunk", 2048, {spread_of(2048, s.k, s.experts, 2048)}});
    }
    if (want("R")) {
        const int every = s.experts / 64;
        for (const int r : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
            SynthCase c{"R=" + std::to_string(r), (64 * r + s.k - 1) / s.k, {{}}};
            for (int q = 0; q < 64 * r; ++q) {
                c.sets[0].push_back({q / s.k, every * (q % 64), 0.25F});
            }
            cases.push_back(c);
        }
    }
    if (cases.empty()) {
        std::fprintf(stderr, "hostexp_bench: --synthetic needs --cases of decode,G,chunk,R\n");
        return 64;
    }

    // The records: one page/block set per matrix, rotated across experts.
    std::size_t record_bytes = 0;
    std::size_t stride = 0;
    std::byte* region = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    if (!gguf_type.has_value()) {
        const int dims[3][2] = {{s.inter, s.dim}, {s.inter, s.dim}, {s.dim, s.inter}};  // N, K
        const std::size_t matrix_bytes = hd::mxfp4_matrix_bytes(s.inter, s.dim);
        const std::size_t matrix_stride = hd::mxfp4_matrix_stride(s.inter, s.dim);
        record_bytes = 3 * matrix_stride;
        stride = (record_bytes + 4095) / 4096 * 4096;
        const std::size_t total = stride * static_cast<std::size_t>(s.experts);
        region = static_cast<std::byte*>(std::aligned_alloc(4096, total));
        if (region == nullptr) {
            std::fprintf(stderr, "hostexp_bench: no memory for %zu B of records\n", total);
            return 1;
        }
        for (int m = 0; m < 3; ++m) {
            const int N = dims[m][0], K = dims[m][1];
            const auto pages = devexp::make_coded_pages(N, K, 0x5EED00ULL + static_cast<std::uint64_t>(m));
            const int rt = N / 32;
            const std::size_t row_bytes = matrix_bytes / static_cast<std::size_t>(rt);
            for (int e = 0; e < s.experts; ++e) {
                const auto by = static_cast<std::size_t>(e % rt);
                std::byte* dst =
                    region + stride * static_cast<std::size_t>(e) + matrix_stride * static_cast<std::size_t>(m);
                const std::size_t head = (static_cast<std::size_t>(rt) - by) * row_bytes;
                std::memcpy(dst, pages.data() + by * row_bytes, head);
                std::memcpy(dst + head, pages.data(), by * row_bytes);
            }
        }
    } else {
        const auto tr = ttiom::gguf::traits(*gguf_type);
        const std::size_t gu_row_bytes =
            static_cast<std::size_t>(s.dim / static_cast<int>(tr.block_elems)) * tr.block_bytes;
        const std::size_t down_row_bytes =
            static_cast<std::size_t>(s.inter / static_cast<int>(tr.block_elems)) * tr.block_bytes;
        const std::size_t gu_bytes = static_cast<std::size_t>(s.inter) * gu_row_bytes;
        const std::size_t down_bytes = static_cast<std::size_t>(s.dim) * down_row_bytes;
        record_bytes = 2 * gu_bytes + down_bytes;
        stride = (record_bytes + 4095) / 4096 * 4096;
        const std::size_t total = stride * static_cast<std::size_t>(s.experts);
        region = static_cast<std::byte*>(std::aligned_alloc(4096, total));
        if (region == nullptr) {
            std::fprintf(stderr, "hostexp_bench: no memory for %zu B of records\n", total);
            return 1;
        }
        std::vector<std::byte> tmpl(record_bytes);
        fill_synthetic_gguf_blocks(*gguf_type, tmpl.data(), record_bytes / tr.block_bytes, 0x5EED10ULL);
        for (int e = 0; e < s.experts; ++e) {
            std::byte* dst = region + stride * static_cast<std::size_t>(e);
            const std::size_t shift_g = static_cast<std::size_t>(e % s.inter) * gu_row_bytes;
            std::memcpy(dst, tmpl.data() + shift_g, gu_bytes - shift_g);
            std::memcpy(dst + gu_bytes - shift_g, tmpl.data(), shift_g);

            const std::byte* up_src = tmpl.data() + gu_bytes;
            std::byte* up_dst = dst + gu_bytes;
            std::memcpy(up_dst, up_src + shift_g, gu_bytes - shift_g);
            std::memcpy(up_dst + gu_bytes - shift_g, up_src, shift_g);

            const std::size_t shift_d = static_cast<std::size_t>(e % s.dim) * down_row_bytes;
            const std::byte* down_src = tmpl.data() + 2 * gu_bytes;
            std::byte* down_dst = dst + 2 * gu_bytes;
            std::memcpy(down_dst, down_src + shift_d, down_bytes - shift_d);
            std::memcpy(down_dst + down_bytes - shift_d, down_src, shift_d);
        }
    }
    std::printf(
        "records: %d synthetic %s records of %zu B (dim %d, inter %d), %.2f GB in RAM, built in %.1f s; k %d\n\n",
        s.experts,
        s.form.c_str(),
        record_bytes,
        s.dim,
        s.inter,
        static_cast<double>(record_bytes) * s.experts / 1e9,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
        s.k);
    const auto record = [&](int e) { return region + stride * static_cast<std::size_t>(e); };

    int max_rows = 1;
    for (const auto& c : cases) {
        max_rows = std::max(max_rows, c.n_rows);
    }
    ttiom::test::host::Rng rng(7);
    std::vector<float> x(static_cast<std::size_t>(max_rows) * s.dim);
    for (auto& v : x) {
        v = static_cast<float>(0.4 * rng.normal());  // the kernel rounds it to bf16
    }
    std::vector<float> y(x.size());
    std::printf(
        "| core set | workers | placement | case | rows | experts | ms per run | rows/s | GB/s | %% stream | y hash "
        "|\n|---|---|---|---|---|---|---|---|---|---|---|\n");
    std::map<std::string, double> ceiling;
    for (const Pool& p : pools) {
        ThreadPool pool(p.options);
        if (stream && ceiling.count(p.set) == 0) {
            ceiling[p.set] = stream_gbps(pool);
        }
        const auto kernel =
            gguf_type.has_value()
                ? hd::make_uniform_gguf_kernel(
                      *gguf_type,
                      ttiom::moe::MoeShape{
                          .layers = 1,
                          .experts = s.experts,
                          .k = s.k,
                          .dim = s.dim,
                          .inter = s.inter,
                          .swiglu_limit = 10.0F},
                      pool,
                      max_rows)
                : hd::make_mxfp4_kernel(hd::Mxfp4Layout{1, s.experts, s.k, 10.0F, s.dim, s.inter}, pool, max_rows);
        for (auto c : cases) {
            std::vector<int> experts_of;  // distinct experts per set
            for (auto& set : c.sets) {
                for (auto& q : set) {
                    q.record = record(q.expert);
                }
                experts_of.push_back(distinct_of(set, s.experts));
            }
            const auto run = [&](std::size_t i) {
                kernel->start(0, x, c.n_rows, c.sets[i], y, -1, {});
                kernel->wait();
            };
            for (std::size_t i = 0; i < c.sets.size(); ++i) {
                run(i);
            }
            long runs = 0;
            double experts_read = 0;
            const auto start = std::chrono::steady_clock::now();
            double elapsed = 0;
            do {
                for (std::size_t i = 0; i < c.sets.size(); ++i) {
                    run(i);
                    experts_read += experts_of[i];
                    ++runs;
                }
                elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            } while (elapsed < seconds);
            run(0);
            const double gbs = experts_read * static_cast<double>(record_bytes) / elapsed / 1e9;
            char pct[16] = "-";
            if (stream) {
                std::snprintf(pct, sizeof pct, "%ld %%", std::lround(100 * gbs / ceiling[p.set]));
            }
            std::printf(
                "| %s | %d | %s | %s | %d | %d | %.3f | %.0f | %.1f | %s | %016llx |\n",
                p.set.c_str(),
                pool.size(),
                p.placement.c_str(),
                c.name.c_str(),
                c.n_rows,
                experts_of[0],
                1e3 * elapsed / static_cast<double>(runs),
                static_cast<double>(c.n_rows) * static_cast<double>(runs) / elapsed,
                gbs,
                pct,
                static_cast<unsigned long long>(
                    fnv1a(branch_basis, y.data(), static_cast<std::size_t>(c.n_rows) * s.dim)));
            std::fflush(stdout);
        }
    }
    std::free(region);
    std::printf("\n");
    for (const auto& [set, gbs] : ceiling) {
        std::printf("stream ceiling %s: %.1f GB/s\n", set.c_str(), gbs);
    }
    std::printf("end: %s\n", machine_load().c_str());
    return 0;
}

int run(int argc, char** argv) {
    std::vector<std::pair<bool, std::string>> pool_args;  // (unpinned, LIST or N) in command-line order
    double seconds = 2.0;
    std::string kernels = "both";
    std::string path = "both";
    bool stream = false;
    int idle_us = 0;   // the wake mode: the decode case only, the caller idle N µs between runs (A_L's ≈ 5,000)
    int spin_us = -1;  // the pool's spin_us (default: ThreadPoolOptions')
    std::string form = "records";
    std::string host_model;
    std::string mx_cases = "decode,G,chunk,R";
    bool synthetic = false;
    SynthShape synth;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpus") == 0 && i + 1 < argc) {
            pool_args.emplace_back(false, argv[++i]);
        } else if (std::strcmp(argv[i], "--unpinned") == 0 && i + 1 < argc) {
            pool_args.emplace_back(true, argv[++i]);
        } else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            seconds = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) {
            kernels = argv[++i];
        } else if (std::strcmp(argv[i], "--path") == 0 && i + 1 < argc) {
            path = argv[++i];
        } else if (std::strcmp(argv[i], "--stream") == 0) {
            stream = true;
        } else if (std::strcmp(argv[i], "--idle-us") == 0 && i + 1 < argc) {
            idle_us = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--spin-us") == 0 && i + 1 < argc) {
            spin_us = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--form") == 0 && i + 1 < argc) {
            form = argv[++i];
        } else if (std::strcmp(argv[i], "--host-model") == 0 && i + 1 < argc) {
            host_model = argv[++i];
        } else if (std::strcmp(argv[i], "--cases") == 0 && i + 1 < argc) {
            mx_cases = argv[++i];
        } else if (std::strcmp(argv[i], "--synthetic") == 0) {
            synthetic = true;
        } else if (std::strcmp(argv[i], "--dim") == 0 && i + 1 < argc) {
            synth.dim = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--inter") == 0 && i + 1 < argc) {
            synth.inter = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
            synth.k = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--experts") == 0 && i + 1 < argc) {
            synth.experts = std::atoi(argv[++i]);
        } else {
            kernels = "";
            break;
        }
    }
    const bool synth_gguf_form = parse_synthetic_gguf_type(form).has_value();
    if ((kernels != "ggml" && kernels != "own" && kernels != "both") ||
        (path != "auto" && path != "vec_dot" && path != "tiled" && path != "both") ||
        (form != "records" && form != "mxfp4" && !synth_gguf_form) || (synthetic && form == "records") ||
        (synth_gguf_form && !synthetic) || (!host_model.empty() && (form != "records" || synthetic))) {
        std::fprintf(
            stderr,
            "usage: hostexp_bench [--host-model SHARD.gguf] [--cpus LIST | --unpinned N]... [--seconds S]\n"
            "                     [--kernels ggml|own|both] [--path auto|vec_dot|tiled|both] [--stream]\n"
            "       hostexp_bench [--host-model SHARD.gguf] --idle-us N [--spin-us N]\n"
            "                     [--cpus LIST | --unpinned N]... [--seconds S]\n"
            "       hostexp_bench --form mxfp4 [--cases decode,G,chunk,R] [--cpus LIST | --unpinned N]... [--seconds "
            "S] [--stream]\n"
            "       hostexp_bench --form mxfp4|q4_0|q4_1|q5_0|q5_1|q8_0|iq1_s|iq1_m|iq3_s|iq4_xs|iq4_nl|"
            "q2_k|q3_k|q4_k|q5_k|q6_k --synthetic --dim D --inter I --k K --experts E\n"
            "                     [--cases decode,G,chunk,R] [--cpus LIST | --unpinned N]... [--seconds S] "
            "[--stream]\n");
        return 64;
    }
    std::vector<bool> forced_ggml;  // per kernel set
    if (kernels != "own") {
        forced_ggml.push_back(true);
    }
    if (kernels != "ggml") {
        forced_ggml.push_back(false);
    }
    // A case's runs: (tiled, forced ggml) per path and, on the vec_dot path, kernel set.
    const auto variants = [&](const Case& c) {
        std::vector<bool> tiled;
        if (path == "vec_dot" || path == "tiled") {
            tiled.push_back(path == "tiled");
        } else if (path == "both" && c.expert_rows >= 7) {
            tiled = {false, true};
        } else {
            tiled.push_back(ttiom::host::detail::tiled_for(c.expert_rows));
        }
        std::vector<std::pair<bool, bool>> out;
        for (const bool t : tiled) {
            if (t) {
                out.emplace_back(true, false);
            } else {
                for (const bool ggml : forced_ggml) {
                    out.emplace_back(false, ggml);
                }
            }
        }
        return out;
    };
    if (pool_args.empty()) {
        pool_args = {{false, "0-15"}, {false, "2-15"}};
    }
    std::vector<int> affinity;  // read before any pool exists
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        sched_getaffinity(0, sizeof set, &set);
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &set)) {
                affinity.push_back(cpu);
            }
        }
    }
    std::vector<std::string> l3_lists;
    const std::map<int, int> group = l3_groups(l3_lists);
    std::vector<Pool> pools;
    for (const auto& [unpinned, arg] : pool_args) {
        if (unpinned) {
            const int n = std::atoi(arg.c_str());
            if (n <= 0) {
                std::fprintf(stderr, "hostexp_bench: --unpinned needs a positive count\n");
                return 64;
            }
            pools.push_back(
                {"unpinned " + arg,
                 ThreadPoolOptions{.cpus = affinity, .unpinned = n},
                 "unpinned over " + format_cpus(affinity)});
        } else {
            const auto cpus = ttiom::host::parse_cpu_list(arg);
            pools.push_back({arg, ThreadPoolOptions{cpus}, placement_of(cpus, group)});
        }
    }
    if (form == "mxfp4" || synthetic) {
        std::printf("start: %s\n", machine_load().c_str());
        for (std::size_t g = 0; g < l3_lists.size(); ++g) {
            std::printf("L3 %zu: CPUs %s\n", g, l3_lists[g].c_str());
        }
        std::printf("\n");
        if (synthetic) {
            synth.form = form;
            return synthetic_mode(pools, synth, mx_cases, seconds, stream);
        }
        return mxfp4_mode(pools, mx_cases, seconds, stream);
    }
    std::optional<ttiom::ModelDir> dir;
    std::optional<ttiom::GgufSet> gs;
    std::unique_ptr<ttiom::host::HostForm> iq2;
    std::string source_label;
    if (!host_model.empty()) {
        gs.emplace(host_model);
        iq2 = ttiom::host::make_host_form(*gs, moe_shape_from_gguf(*gs), /*is_lossless_main=*/false);
        source_label = std::filesystem::path(host_model).filename().string();
    } else {
        const char* model = std::getenv("TTIOM_MODEL_DIR");
        if (model == nullptr || *model == '\0') {
            std::fprintf(stderr, "hostexp_bench: set TTIOM_MODEL_DIR or pass --host-model\n");
            return 64;
        }
        dir.emplace(ttiom::ModelDir::open(model, ttiom::model_files()));
        iq2 =
            ttiom::host::make_host_form(ttiom::host::FormKind::iq2_xs, *dir, ttiom::models::deepseek::moe_shape(*dir));
        source_label = "host-pack.gguf";
    }

    std::vector<Case> cases{decode_case()};
    for (const int r : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64, 128, 256}) {
        cases.push_back(batch_case(r));
    }
    for (const int n : {8, 32}) {
        cases.push_back(group_case(n, true, 0));
        cases.push_back(group_case(n, false, 100 + static_cast<std::uint64_t>(n)));
    }
    cases.push_back(chunk_case());
    int max_rows = 1;
    for (const auto& c : cases) {
        max_rows = std::max(max_rows, c.n_rows);
    }
    ttiom::test::host::Rng rng(7);
    std::vector<float> x(static_cast<std::size_t>(max_rows) * hidden);
    for (auto& v : x) {
        v = static_cast<float>(0.4 * rng.normal());
    }
    std::vector<float> y(x.size());

    std::printf("start: %s\n", machine_load().c_str());
    for (std::size_t g = 0; g < l3_lists.size(); ++g) {
        std::printf("L3 %zu: CPUs %s\n", g, l3_lists[g].c_str());
    }
    std::printf("\n");
    std::unique_ptr<Records> rec_ptr;
    if (gs.has_value()) {
        rec_ptr = std::make_unique<Records>(*gs, *iq2, cases, 16'000'000'000ULL);
    } else {
        rec_ptr = std::make_unique<Records>(dir->host_pack().reader(0), *iq2, cases, 16'000'000'000ULL);
    }
    const Records& rec = *rec_ptr;
    std::printf(
        "records: %zu, %.2f GB (budget %.0f GB)",
        rec.count(),
        static_cast<double>(rec.bytes()) / 1e9,
        static_cast<double>(rec.max_bytes()) / 1e9);
    if (!rec.loaded()) {
        std::printf(": over the budget, not read\n");
        return 2;
    }
    std::printf(
        ", read by O_DIRECT from %s in %.1f s (%.2f GB/s), %s\n\n",
        source_label.c_str(),
        rec.load_s(),
        static_cast<double>(rec.bytes()) / 1e9 / rec.load_s(),
        rec.locked() ? "mlocked" : "not mlocked");
    if (idle_us > 0) {
        return wake_mode(*iq2, rec, pools, idle_us, spin_us, seconds, x, y);
    }
    std::printf("| core set | threads | placement | path | kernels | case | rows | ms per run | rows/s | GB/s |\n");
    std::printf("|---|---|---|---|---|---|---|---|---|---|\n");
    std::vector<std::string> ceilings;
    for (const Pool& p : pools) {
        const std::string& set = p.set;
        ThreadPool pool(p.options);
        const auto kernel = iq2->make_kernel(pool, max_rows);
        for (const auto& c : cases) {
            std::map<int, std::vector<ColdPick>> picks;
            for (const int l : c.layers) {
                picks[l] = with_records(rec, c, l);
            }
            for (const auto& [p_tiled, ggml] : variants(c)) {
                // between runs: no matmul_rows runs
                ttiom::host::detail::force_path(p_tiled ? Path::tiled : Path::vec_dot);
                ttiom::host::detail::force_ggml_vec_dots(ggml);
                for (const int l : c.layers) {  // warm-up, one pass per layer
                    run_kernel(*kernel, l, x, c.n_rows, picks[l], y);
                }
                int runs = 0;
                std::uint64_t bytes = 0;
                const auto start = std::chrono::steady_clock::now();
                double elapsed = 0;
                do {
                    for (const int l : c.layers) {
                        run_kernel(*kernel, l, x, c.n_rows, picks[l], y);
                        bytes += layer_bytes(*iq2, l) * static_cast<std::uint64_t>(c.experts);
                        ++runs;
                    }
                    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                } while (elapsed < seconds);
                std::printf(
                    "| %s | %d | %s | %s | %s | %s | %d | %.3f | %.0f | %.1f |\n",
                    set.c_str(),
                    pool.size(),
                    p.placement.c_str(),
                    p_tiled ? "tiled" : "vec_dot",
                    p_tiled ? "-"
                    : ggml  ? "ggml"
                            : "own",
                    c.name.c_str(),
                    c.n_rows,
                    1e3 * elapsed / runs,
                    c.n_rows * runs / elapsed,
                    static_cast<double>(bytes) / elapsed / 1e9);
                std::fflush(stdout);
            }
        }
        ttiom::host::detail::force_ggml_vec_dots(false);
        ttiom::host::detail::force_path(Path::by_rows);
        if (stream) {
            char line[128];
            std::snprintf(
                line,
                sizeof line,
                "stream ceiling %s (%d threads): %.1f GB/s",
                set.c_str(),
                pool.size(),
                stream_gbps(pool));
            ceilings.emplace_back(line);
        }
    }
    std::printf("\n");
    for (const auto& line : ceilings) {
        std::printf("%s\n", line.c_str());
    }
    std::printf("end: %s\n", machine_load().c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hostexp_bench: %s\n", e.what());
        return 1;
    }
}
