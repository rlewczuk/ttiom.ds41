// SPDX-License-Identifier: Apache-2.0

#include "full_stack.hpp"

#include <algorithm>
#include <chrono>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>

#include "alloc_check.hpp"
#include "dense/runtime.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "models/qwen4/dense/kv_io.hpp"
#include "models/qwen4/dense/program.hpp"
#include "models/qwen4/kv_layout.hpp"
#include "models/qwen4/kv_policy.hpp"
#include "models/qwen4/model.hpp"
#include "qwen4/golden.hpp"
#include "test_paths.hpp"

namespace ttiom::test::qwen4 {

namespace q = ttiom::models::qwen4;
using ttiom::test::dense::device;

constexpr int kDecodeRows = 32;

void ZeroMoe::prepare(const ttiom::dense::Context& ctx) {
    for (const int R : {ctx.decode_rows, ctx.chunk_tokens}) {
        zeros_[static_cast<std::uint32_t>(R)] = ttnn::zeros(
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(kDim)}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(ctx.device),
            tt::tt_metal::MemoryConfig{});
    }
}

void ZeroMoe::combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) {
    ttnn::copy(zeros_.at(out.logical_shape()[-2]), out);
}

namespace {

int rows_of(const ttnn::Tensor& t) { return static_cast<int>(t.logical_shape()[-2]); }

void log(std::vector<HookCall>& calls, std::string phase, int layer, int R) {
    calls.push_back(
        {.phase = std::move(phase), .layer = layer, .R = R, .capturing = ttiom::test::dense::capturing(device())});
}

}  // namespace

// Forwards every MoeHook virtual to `inner`, logging the call first.
class LoggingMoe final : public ttiom::dense::MoeHook {
public:
    LoggingMoe(ttiom::dense::MoeHook& inner, std::vector<HookCall>& calls, int chunk) :
        inner_(inner), calls_(calls), chunk_(chunk) {}

    void prepare(const ttiom::dense::Context& ctx) override {
        log(calls_, "moe.prepare", -1, 0);
        inner_.prepare(ctx);
    }
    void begin(const ttiom::dense::Step& s) override {
        log(calls_, "moe.begin", -1, R(s));
        inner_.begin(s);
    }
    void end(const ttiom::dense::Step& s) override {
        log(calls_, "moe.end", -1, R(s));
        inner_.end(s);
    }
    int route(const ttiom::dense::MoeInput& in) override {
        log(calls_, "moe.route", in.layer, R(in.step));
        return inner_.route(in);
    }
    int variants(int layer) const override { return inner_.variants(layer); }
    void hot(const ttiom::dense::MoeDeviceInput& in) override {
        log(calls_, "moe.hot", in.layer, rows_of(in.x));
        inner_.hot(in);
    }
    void cold(const ttiom::dense::MoeInput& in) override {
        log(calls_, "moe.cold", in.layer, R(in.step));
        inner_.cold(in);
    }
    void cold_sum(const ttiom::dense::MoeInput& in) override {
        log(calls_, "moe.cold_sum", in.layer, R(in.step));
        inner_.cold_sum(in);
    }
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override {
        log(calls_, "moe.combine", in.layer, rows_of(out));
        inner_.combine(in, out);
    }

private:
    int R(const ttiom::dense::Step& s) const { return s.tokens.size() <= 32 ? 32 : chunk_; }

    ttiom::dense::MoeHook& inner_;
    std::vector<HookCall>& calls_;
    int chunk_;
};

// Forwards every EngramHook virtual to `inner`, logging the call first.
class LoggingEngram final : public ttiom::dense::EngramHook {
public:
    LoggingEngram(ttiom::dense::EngramHook& inner, std::vector<HookCall>& calls, int chunk) :
        inner_(inner), calls_(calls), chunk_(chunk) {}

    void prepare(const ttiom::dense::Context& ctx) override {
        log(calls_, "engram.prepare", -1, 0);
        inner_.prepare(ctx);
    }
    void begin(const ttiom::dense::Step& s) override {
        log(calls_, "engram.begin", -1, R(s));
        inner_.begin(s);
    }
    void end(const ttiom::dense::Step& s) override {
        log(calls_, "engram.end", -1, R(s));
        inner_.end(s);
    }
    void upload(const ttiom::dense::Step& s, int layer) override {
        log(calls_, "engram.upload", layer, R(s));
        inner_.upload(s, layer);
    }
    using EngramHook::upload;
    const ttnn::Tensor& rows(int layer, int R) override {
        log(calls_, "engram.rows", layer, R);
        return inner_.rows(layer, R);
    }

protected:
    void upload_rows(const ttiom::dense::Step& s, int layer, int first_row, int rows) override {
        log(calls_, "engram.upload_rows", layer, R(s));
        inner_.upload(s, layer, first_row, rows);
    }

private:
    int R(const ttiom::dense::Step& s) const { return s.tokens.size() <= 32 ? 32 : chunk_; }

    ttiom::dense::EngramHook& inner_;
    std::vector<HookCall>& calls_;
    int chunk_;
};

FullStack::FullStack(const FullStackOptions& o) {
    const auto t0 = std::chrono::steady_clock::now();
    dir_ = std::make_unique<ModelDir>(
        ModelDir::open(ttiom::test::require_path("TTIOM_QWEN4_MODEL_DIR"), q::model().files()));
    policy_ = q::model().engram_policy(*dir_);
    engram_ = std::make_unique<ttiom::engram::EngramStage>(dir_->engram(), *policy_, ttiom::engram::Config{});
    config_ = ttiom::dense::Config{
        .context_length = o.context_length,
        .chunk_tokens = o.chunk_tokens,
        .sessions = o.sessions,
        .sweep_tokens = o.sweep_tokens};
    if (o.fp32) {
        config_.model_keys.emplace("qwen4.fp32", *o.fp32);
    }
    if (o.kv_format) {
        config_.model_keys.emplace("qwen4.kv_format", *o.kv_format);
    }
    ttiom::dense::MoeHook& moe = o.moe ? o.moe(*dir_) : zero_;
    moe_log_ = std::make_unique<LoggingMoe>(moe, calls_, o.chunk_tokens);
    engram_log_ = std::make_unique<LoggingEngram>(*engram_, calls_, o.chunk_tokens);
    std::unique_ptr<ttiom::dense::LayerRecipe> recipe = q::model().open_recipe(*dir_, config_);
    recipe_ = dynamic_cast<q::Recipe*>(recipe.get());
    if (recipe_ == nullptr) {
        throw std::logic_error("FullStack: Qwen's open_recipe made no models::qwen4::Recipe");
    }
    stack_ = ttiom::dense::LayerStack::open(device(), *dir_, config_, std::move(recipe), *moe_log_, engram_log_.get());
    ttiom::dense::testing::set_replay(*stack_, o.replay);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream line;
    line << "qwen4 full stack: sessions " << o.sessions << ", context " << o.context_length << ", chunk "
         << o.chunk_tokens << ", sweep " << o.sweep_tokens << ", open " << s << " s; ";
    traces().print_summary(line);
    std::cout << line.str() << (line.str().ends_with('\n') ? "" : "\n") << std::flush;
}

FullStack::~FullStack() {
    stack_.reset();
    engram_log_.reset();
    moe_log_.reset();
    engram_.reset();
}

const ttiom::dense::TraceStats& FullStack::traces() const { return ttiom::dense::testing::trace_stats(*stack_); }

void FullStack::reset(int session) {
    stack_->reset(session);
    engram_->reset(session);
}

SessionBytes session_bytes(ttiom::dense::LayerStack& stack, int session) {
    auto& recipe = dynamic_cast<q::Recipe&>(ttiom::dense::detail::recipe(stack));
    const q::Qwen4KvPolicy policy(recipe.session_state().kv_io().format());
    SessionBytes b{.R = stack.position(session)};
    b.rows.resize(policy.rows_bytes(0, b.R));
    stack.read_rows(session, 0, b.R, b.rows);
    b.point.resize(policy.point_bytes(b.R));
    stack.read_point(session, b.R, b.point, 0);
    return b;
}

namespace {

std::string range(std::int64_t a, std::int64_t b) { return "[" + std::to_string(a) + ", " + std::to_string(b) + ")"; }

}  // namespace

std::string kv_part(std::uint32_t format, std::int64_t R, bool point, std::size_t offset) {
    namespace L = q::kv_layout;
    if (point) {
        std::vector<int> gdn;
        for (int l = 0; l < L::kLayers; ++l) {
            if (!L::is_qsa(l)) {
                gdn.push_back(l);
            }
        }
        const std::size_t recurrent = L::kGdnLayers * L::kRecurrentBytes;
        const std::size_t conv = L::kGdnLayers * L::kConvBytes;
        if (offset < recurrent) {
            return "GDN layer " + std::to_string(gdn.at(offset / L::kRecurrentBytes)) + " recurrent state";
        }
        offset -= recurrent;
        if (offset < conv) {
            return "GDN layer " + std::to_string(gdn.at(offset / L::kConvBytes)) + " conv rows";
        }
        offset -= conv;
        if (offset < L::kEngramBytes) {
            return "Engram conv history";
        }
        offset -= L::kEngramBytes;
        if (offset < L::kQsaLayers * L::kTailBytes) {
            return "QSA layer " + std::to_string((4 * (offset / L::kTailBytes)) + 3) + " index-key tail";
        }
        throw std::out_of_range("qwen4 kv_part: point byte past " + std::to_string(L::kPointBytes));
    }
    // kv_io.cpp's rows payload: per QSA layer, K head 0, K head 1, V head 0, V head 1 (each every group in order),
    // then the pooled keys in order.
    const auto n = static_cast<std::size_t>((R + L::kGroup - 1) / L::kGroup);
    const std::size_t kv = L::kv_group_bytes(format), row = L::pooled_row_bytes(format);
    const std::size_t kv_bytes = n * 2 * L::kKvHeads * kv;
    const std::size_t layer_bytes = kv_bytes + (n * L::kPooledPerGroup * row);
    if (offset >= L::kQsaLayers * layer_bytes) {
        throw std::out_of_range(
            "qwen4 kv_part: rows byte " + std::to_string(offset) + " past " +
            std::to_string(L::kQsaLayers * layer_bytes));
    }
    const std::string layer = "QSA layer " + std::to_string((4 * (offset / layer_bytes)) + 3) + " ";
    const std::size_t rem = offset % layer_bytes;
    if (rem < kv_bytes) {
        const std::size_t part = rem / (n * kv);
        const auto g = static_cast<std::int64_t>((rem % (n * kv)) / kv);
        return layer + (part < L::kKvHeads ? "K" : "V") + " head " + std::to_string(part % L::kKvHeads) +
               ", positions " + range(g * L::kGroup, (g + 1) * L::kGroup);
    }
    const auto k = static_cast<std::int64_t>((rem - kv_bytes) / row);
    return layer + "pooled key " + std::to_string(k) + ", positions " + range(k * L::kPool, (k + 1) * L::kPool);
}

std::optional<std::string> first_difference(const SessionBytes& a, const SessionBytes& b, std::uint32_t format) {
    if (a.R != b.R) {
        return "R " + std::to_string(a.R) + " and " + std::to_string(b.R);
    }
    for (const bool point : {false, true}) {
        const std::vector<std::byte>& x = point ? a.point : a.rows;
        const std::vector<std::byte>& y = point ? b.point : b.rows;
        const char* what = point ? "point" : "rows";
        if (x.size() != y.size()) {
            return std::string(what) + " sizes " + std::to_string(x.size()) + " and " + std::to_string(y.size());
        }
        const auto [i, j] = std::ranges::mismatch(x, y);
        if (i != x.end()) {
            const auto at = static_cast<std::size_t>(i - x.begin());
            return std::string(what) + " byte " + std::to_string(at) + " of " + std::to_string(x.size()) + ": " +
                   kv_part(format, a.R, point, at);
        }
    }
    return std::nullopt;
}

void zero_session(FullStack& full, int session) {
    const q::Qwen4KvPolicy policy(full.recipe().session_state().kv_io().format());
    const std::int64_t end = full.config().context_length;
    full.reset(session);
    full.stack().write_rows(session, 0, end, std::vector<std::byte>(policy.rows_bytes(0, end)));
    // At R 32: a restore at 0 is a reset, which writes no part.
    full.stack().restore(session, 32, std::vector<std::byte>(policy.point_bytes(32)));
    full.reset(session);
}

void clear_sessions(FullStack& full) {
    const int sessions = full.config().sessions;
    for (int s = 0; s < sessions; ++s) {
        zero_session(full, s);
    }
    std::vector<std::int32_t> tokens;
    for (int r = 0; r < kDecodeRows; ++r) {
        tokens.push_back(token(1, r));
    }
    full.stack().run(ttiom::dense::Step{
        .mode = ttiom::dense::Mode::Prefill, .tokens = tokens, .start_pos = 0, .logits = ttiom::dense::Logits::Last});
    for (int s = 0; s < sessions; ++s) {
        zero_session(full, s);
    }
    full.calls().clear();
}

ttiom::test::dense::ReplayProbe replay_probe(FullStack& full) {
    return {.after_rows32 = [&full, sessions = full.config().sessions] {
        q::Buffers& b = dynamic_cast<q::Program&>(ttiom::dense::detail::program(full.stack(), kDecodeRows)).buffers();
        ttiom::test::dense::ReplayEntries out;
        for (const auto& [name, tensor] : {
                 std::pair<const char*, const ttnn::Tensor*>{"e0", &b.e0},
                 {"streams", &b.streams},
                 {"attn_x", &b.attn_x},
                 {"attn_x32", &b.attn_x32},
                 {"attn_post", &b.attn_post},
                 {"ffn_post", &b.ffn_post},
                 {"attn_y", &b.attn_y},
                 {"mid", &b.mid},
                 {"ffn_x", &b.ffn_x},
                 {"ffn_x32", &b.ffn_x32},
                 {"routed", &b.routed},
                 {"ffn_y", &b.ffn_y},
                 {"shared_y", &b.shared_y},
                 {"staging", &b.staging},
             }) {
            out.push_back(ttiom::test::dense::read_entry(name, *tensor));
        }
        for (int s = 0; s < sessions; ++s) {
            SessionBytes bytes = session_bytes(full.stack(), s);
            out.push_back(
                {.name = std::format("session {} rows", s), .bytes = std::move(bytes.rows), .element_bytes = 0});
            out.push_back(
                {.name = std::format("session {} point", s), .bytes = std::move(bytes.point), .element_bytes = 0});
        }
        return out;
    }};
}

std::int32_t token(int stream, std::int64_t position) {
    std::uint64_t x = (static_cast<std::uint64_t>(stream) << 32) ^ static_cast<std::uint64_t>(position);
    x = (x ^ (x >> 31)) * 0x9E3779B97F4A7C15ULL;
    return 1'000 + static_cast<std::int32_t>((x >> 17) % 100'000);
}

std::string machine_state() {
    std::string load, io;
    std::ifstream("/proc/loadavg") >> load;
    std::ifstream pressure("/proc/pressure/io");
    for (std::string line; std::getline(pressure, line);) {
        if (line.starts_with("full")) {
            const auto at = line.find("avg60=");
            io = line.substr(at + 6, line.find(' ', at) - at - 6);
        }
    }
    return std::format("1-min load {}, io full avg60 {}", load, io);
}

}  // namespace ttiom::test::qwen4
