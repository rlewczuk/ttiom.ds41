// SPDX-License-Identifier: Apache-2.0

#include "direct_call.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <tt-metalium/distributed.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "act_quant.hpp"
#include "coded.hpp"
#include "device_fixture.hpp"
#include "emulation.hpp"

namespace ttiom::test::moe {

using ttiom::test::dense::before_device_close;
using ttiom::test::dense::device;

namespace {

constexpr float kColdSentinel = 7.25F;  // the Cold sum's y before the kernel: rows without a Cold pick must read 0

std::size_t row_size(int rows, int dim) { return static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim); }

void upload(ttnn::Tensor& t, std::vector<bfloat16> v) {
    ttnn::copy_to_device(ttnn::Tensor::from_vector(std::move(v), t.tensor_spec()), t);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));  // the host tensor dies here
}

void upload(ttnn::Tensor& t, std::vector<float> v) {
    ttnn::copy_to_device(ttnn::Tensor::from_vector(std::move(v), t.tensor_spec()), t);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
}

// Rows c.rows..R-1 of a call's out: exactly 0 (not the sentinel run_layer wrote first).
void check_padding(const std::vector<float>& all, const DirectCall& c, int dim) {
    std::size_t nonzero = 0;
    for (std::size_t i = row_size(c.rows, dim); i < all.size(); ++i) {
        nonzero += all[i] != 0.0F ? 1 : 0;
    }
    CHECK_MESSAGE(nonzero == 0, c.what, ": ", nonzero, " non-zero values in the padding rows ", c.rows, "..", c.R - 1);
}

}  // namespace

ttiom::dense::Step DirectCall::step() const {
    return {.mode = mode, .tokens = tokens, .start_pos = first, .logits = ttiom::dense::Logits::None};
}

ttnn::Tensor zero_tensor(ttnn::DataType dtype, int R, int dim) {
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(dim)}),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    const std::size_t n = row_size(R, dim);
    if (dtype == ttnn::DataType::BFLOAT16) {
        return ttnn::Tensor::from_vector(std::vector<bfloat16>(n, bfloat16(0.0F)), spec, &device());
    }
    return ttnn::Tensor::from_vector(std::vector<float>(n, 0.0F), spec, &device());
}

std::vector<float> valid_rows(std::vector<float> all, int rows, int dim) {
    all.resize(row_size(rows, dim));
    return all;
}

DirectCalls::DirectCalls(int dim, int k, std::span<const int> Rs) : dim_(dim), k_(k) {
    for (const int R : Rs) {
        tensors_.emplace(
            R,
            Tensors{
                .x = zero_tensor(ttnn::DataType::BFLOAT16, R, dim),
                .out = zero_tensor(ttnn::DataType::FLOAT32, R, dim),
                .host_hot = zero_tensor(ttnn::DataType::FLOAT32, R, dim)});
    }
}

DirectCalls::Tensors& DirectCalls::at(int R) {
    const auto it = tensors_.find(R);
    if (it == tensors_.end()) {
        throw std::logic_error("DirectCalls: no tensors of R " + std::to_string(R));
    }
    return it->second;
}

void DirectCalls::write_x(const DirectCall& c) {
    const std::vector<float>& from = c.x_device.empty() ? c.x : c.x_device;
    std::vector<bfloat16> v(row_size(c.R, dim_), bfloat16(0.0F));
    for (std::size_t i = 0; i < from.size(); ++i) {
        v[i] = std::bit_cast<bfloat16>(test::devexp::float_to_bf16(from[i]));
    }
    upload(at(c.R).x, std::move(v));
}

std::vector<float> DirectCalls::run_layer(
    MoeStep& m, int layer, const DirectCall& c, const ttiom::dense::Step& step, std::optional<float> sentinel) {
    write_x(c);
    Tensors& t = at(c.R);
    if (sentinel) {
        upload(t.out, std::vector<float>(row_size(c.R, dim_), *sentinel));
    }
    const ttiom::dense::MoeInput in{
        .step = step, .layer = layer, .rows = c.rows, .k = k_, .picks = c.picks, .weights = c.weights, .x_host = [&c] {
            return std::span<const bfloat16>(c.x_bf16);
        }};
    const int variant = m.route(in);
    const ttiom::dense::MoeDeviceInput dev{.layer = layer, .x = t.x, .variant = variant};
    m.hot(dev);
    m.cold(in);
    m.combine(dev, t.out);
    std::vector<float> all = t.out.to_vector<float>();
    if (sentinel) {
        check_padding(all, c, dim_);
    }
    return all;
}

SplitSum DirectCalls::split_sum(
    MoeStep& m, MoeStepKit& kit, host::HostKernel* cold, HotExpertFfn* hot_ffn, int layer, const DirectCall& c) {
    SplitSum s;
    s.row_hot.assign(static_cast<std::size_t>(c.rows), 0);
    s.row_cold.assign(static_cast<std::size_t>(c.rows), 0);
    std::vector<HotPick> hot;
    std::vector<host::ColdPick> cold_picks;
    for (int r = 0; r < c.rows; ++r) {
        for (int j = 0; j < k_; ++j) {
            const std::size_t i = (static_cast<std::size_t>(r) * k_) + j;
            const int e = c.picks[i];
            const int slot = m.cache().slot(layer, e);
            if (slot >= 0) {
                hot.push_back(
                    {.row = r,
                     .expert = static_cast<std::int16_t>(e),
                     .slot = static_cast<std::int16_t>(slot),
                     .weight = c.weights[i]});
                ++s.row_hot[static_cast<std::size_t>(r)];
            } else {
                cold_picks.push_back({.row = r, .expert = e, .weight = c.weights[i], .record = kit.record(layer, e)});
                ++s.row_cold[static_cast<std::size_t>(r)];
            }
        }
    }
    s.hot = hot.size();
    s.cold = cold_picks.size();
    const std::size_t n = row_size(c.rows, dim_);
    s.sum.assign(n, 0.0F);
    const auto strays = [&](const std::vector<float>& y, const std::vector<int>& row_picks) {
        std::size_t stray = 0;
        for (int r = 0; r < c.rows; ++r) {
            if (row_picks[static_cast<std::size_t>(r)] == 0) {
                for (std::size_t i = row_size(r, dim_); i < row_size(r + 1, dim_); ++i) {
                    stray += y[i] != 0.0F ? 1 : 0;
                }
            }
        }
        return stray;
    };
    if (!hot.empty()) {
        REQUIRE(hot_ffn != nullptr);
        write_x(c);
        Tensors& t = at(c.R);
        hot_ffn->run(layer, m.cache().slots(layer), t.x, hot, t.host_hot);
        s.sum = valid_rows(t.host_hot.to_vector<float>(), c.rows, dim_);
        const std::size_t stray = strays(s.sum, s.row_hot);
        CHECK_MESSAGE(stray == 0, c.what, ": ", stray, " non-zero values of the Hot sum in rows without a Hot pick");
    }
    if (!cold_picks.empty()) {
        REQUIRE(cold != nullptr);
        std::vector<float> y(n, kColdSentinel);
        cold->start(layer, c.x, c.rows, cold_picks, y, -1, host::WaveReads{});
        cold->wait();
        const std::size_t stray = strays(y, s.row_cold);
        CHECK_MESSAGE(stray == 0, c.what, ": ", stray, " non-zero values of the Cold sum in rows without a Cold pick");
        for (std::size_t i = 0; i < n; ++i) {
            s.sum[i] += y[i];
        }
    }
    return s;
}

DirectCalls& direct_calls(int dim, int k, const std::vector<int>& Rs) {
    static std::unique_ptr<DirectCalls> d;
    static std::vector<int> made_rs;
    if (!d) {
        d = std::make_unique<DirectCalls>(dim, k, Rs);
        made_rs = Rs;
        before_device_close([] { d.reset(); });
    } else if (d->dim() != dim || d->k() != k || made_rs != Rs) {
        throw std::logic_error("direct_calls: made at other dims or R");
    }
    return *d;
}

ttiom::dense::Context direct_context(const ModelDir& dir, int decode_rows, int chunk_tokens, const std::string& who) {
    return {
        .device = device(),
        .model_dir = dir,
        .decode_rows = decode_rows,
        .chunk_tokens = chunk_tokens,
        .upload = [who](std::string_view name) -> ttnn::Tensor {
            throw std::logic_error(who + ": MoeStep asked for Device Pack tensor " + std::string(name));
        },
        .upload_sharded = {}};
}

std::unique_ptr<HotExpertFfn> scan_ffn(
    const ttiom::moe::MoeShape& shape, int max_rows, std::span<const std::uint16_t> slots, ttiom::moe::HotKernel hot) {
    auto f = std::make_unique<HotExpertFfn>(device(), shape, hot, max_rows);
    f->allocate_scan(slots);
    return f;
}

std::unique_ptr<HotExpertFfn> scan_ffn(
    const ttiom::moe::MoeShape& shape,
    int max_rows,
    const std::vector<std::vector<int>>& hot,
    ttiom::moe::HotKernel kernel) {
    std::vector<std::uint16_t> slots;
    slots.reserve(hot.size());
    for (const std::vector<int>& h : hot) {
        slots.push_back(static_cast<std::uint16_t>(h.size()));
    }
    return scan_ffn(shape, max_rows, slots, kernel);
}

std::vector<std::vector<float>> emulate(
    const CodedPack& pack, const ttiom::moe::MoeShape& shape, int layer, std::span<const DirectCall> calls, int group) {
    if (group <= 0) {
        throw std::invalid_argument("emulate: group " + std::to_string(group));
    }
    std::set<int> picked;
    for (const DirectCall& c : calls) {
        picked.insert(c.picks.begin(), c.picks.end());
    }
    const std::vector<int> u(picked.begin(), picked.end());
    const auto k = static_cast<std::size_t>(shape.k);
    std::vector<std::vector<test::devexp::Pick>> picks(calls.size());
    std::vector<std::vector<float>> outputs(calls.size());
    for (std::size_t g0 = 0; g0 < u.size(); g0 += static_cast<std::size_t>(group)) {
        const std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(group), u.size() - g0);
        const std::map<int, test::devexp::Expert> experts =
            test::devexp::decode_coded_experts(pack, layer, std::span(u).subspan(g0, n));
        for (std::size_t ci = 0; ci < calls.size(); ++ci) {
            const DirectCall& c = calls[ci];
            std::vector<test::devexp::Pick> here;
            for (int r = 0; r < c.rows; ++r) {
                for (std::size_t j = 0; j < k; ++j) {
                    const std::size_t i = (static_cast<std::size_t>(r) * k) + j;
                    const auto it = experts.find(c.picks[i]);
                    if (it != experts.end()) {
                        here.push_back({.row = r, .expert = it->first, .weight = c.weights[i], .ffn = &it->second});
                    }
                }
            }
            if (here.empty()) {
                continue;
            }
            const std::vector<float> y = test::devexp::pick_outputs(
                c.x_device.empty() ? c.x : c.x_device, here, shape.dim, shape.swiglu_limit, shape.round_fp8);
            for (test::devexp::Pick& p : here) {
                p.ffn = nullptr;  // row_sums reads row, expert and the outputs only
            }
            picks[ci].insert(picks[ci].end(), here.begin(), here.end());
            outputs[ci].insert(outputs[ci].end(), y.begin(), y.end());
        }
    }
    std::vector<std::vector<float>> sums;
    sums.reserve(calls.size());
    for (std::size_t ci = 0; ci < calls.size(); ++ci) {
        sums.push_back(test::devexp::row_sums(calls[ci].rows, picks[ci], outputs[ci], shape.dim));
    }
    return sums;
}

}  // namespace ttiom::test::moe
