// SPDX-License-Identifier: Apache-2.0

// MoeStep's hook phases called directly, without a LayerStack, at any MoeShape (002-ENGINE/MOE/DIRECT's form, shared
// by moe_direct and qwen4_moe_mini): the calls' device tensors, one layer of one step, and the separate sums of the
// MoeStep's Hot/Cold split (HotExpertFfn::run and the kit's Host Form kernel). Device tests only, on the thread that
// opened device().

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "moe_stack.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

namespace ttiom::test::moe {

// One layer's call: `rows` rows of x with their picks, in a step of R rows (padding rows..R-1).
struct DirectCall {
    std::string what;
    ttiom::dense::Mode mode;
    int R;      // the step's rows: decode_rows or chunk_tokens
    int first;  // its first row's position
    int rows;
    std::vector<std::int32_t> tokens{};
    std::vector<float> x{};             // [rows, dim], bf16-exact: the Host Form kernel's input
    std::vector<bfloat16> x_bf16{};     // x as bf16: MoeInput::x_host
    std::vector<float> x_device{};      // the device's x, written as bf16 (DeepSeek's act_quant_fp8(x)); empty: x
    std::vector<std::int32_t> picks{};  // [rows, k]
    std::vector<float> weights{};       // [rows, k]

    ttiom::dense::Step step() const;
};

// [1, 1, R, dim] TILE of zeros on device().
ttnn::Tensor zero_tensor(ttnn::DataType dtype, int R, int dim);

// The first rows × dim values of all.
std::vector<float> valid_rows(std::vector<float> all, int rows, int dim);

// The MoeStep's split of one call and the separate sums of it.
struct SplitSum {
    std::uint64_t hot = 0, cold = 0;     // picks of each kind
    std::vector<int> row_hot, row_cold;  // per row: its Hot and its Cold picks
    std::vector<float> sum;              // [rows, dim]: HotExpertFfn::run's plus the Host Form kernel's
};

class DirectCalls {
public:
    // The tensors of each R: x (bf16), out and host_hot (fp32), [1, 1, R, dim], zero-filled, allocated now.
    DirectCalls(int dim, int k, std::span<const int> Rs);

    int dim() const { return dim_; }
    int k() const { return k_; }

    // x_device (or x) into the x tensor of c.R, the padding rows 0.
    void write_x(const DirectCall& c);
    // One layer of one step: write_x, route, hot, cold, combine (docs/architecture.md § 1.5); out's R rows. With a
    // sentinel, out is filled with it first, and the padding rows c.rows..R-1 must come back exactly 0 (CHECK).
    std::vector<float> run_layer(
        MoeStep& m,
        int layer,
        const DirectCall& c,
        const ttiom::dense::Step& step,
        std::optional<float> sentinel = std::nullopt);
    // The call's picks split by m's cache as it is now (a slot: Hot), and the sums of that split: hot_ffn->run on
    // the device x and `cold` (the kit's Host Form kernel) on x with the kit's records; a null one: the call must have
    // no pick of its kind (REQUIRE). CHECKs that each sum is 0 in the rows without a pick of its kind.
    SplitSum split_sum(
        MoeStep& m, MoeStepKit& kit, host::HostKernel* cold, HotExpertFfn* hot_ffn, int layer, const DirectCall& c);

private:
    struct Tensors {
        ttnn::Tensor x, out, host_hot;
    };
    Tensors& at(int R);

    int dim_, k_;
    std::map<int, Tensors> tensors_;
};

// The binary's DirectCalls, made on the first call (before any MoeStep, so every prepare() allocates its cache last,
// docs/architecture.md § 4.3) and freed before the device closes. A later call with other arguments throws
// std::logic_error.
DirectCalls& direct_calls(int dim, int k, const std::vector<int>& Rs);

// A Context for MoeStep::prepare without a LayerStack: no Device Pack tensor may be asked for (std::logic_error
// naming `who`).
ttiom::dense::Context direct_context(const ModelDir& dir, int decode_rows, int chunk_tokens, const std::string& who);

// A HotExpertFfn at the shape for max_rows rows on `hot` (the kit's DeviceForm's kernel) with its scan outputs
// allocated for `slots` per layer (allocate_scan needs each layer's exact count); made before the placement's first
// prepare().
std::unique_ptr<HotExpertFfn> scan_ffn(
    const ttiom::moe::MoeShape& shape,
    int max_rows,
    std::span<const std::uint16_t> slots,
    ttiom::moe::HotKernel hot = &ttiom::ops::mxfp4_matmul);
// The same for a placement's per-layer Hot experts (MoeOptions::forced's form): slots[l] = hot[l].size().
std::unique_ptr<HotExpertFfn> scan_ffn(
    const ttiom::moe::MoeShape& shape,
    int max_rows,
    const std::vector<std::vector<int>>& hot,
    ttiom::moe::HotKernel kernel = &ttiom::ops::mxfp4_matmul);

// Per call: DEVEXP's fp32 emulation of the routed output of all its picks at `layer` (on x_device, else x), on the
// Coded Pack's exact FP4 weights at the shape's dims, clamp and FP8 rounding; the experts the calls pick decoded
// `group` at a time (bounding the RAM), ascending. Each result is [rows, shape.dim].
std::vector<std::vector<float>> emulate(
    const CodedPack& pack, const ttiom::moe::MoeShape& shape, int layer, std::span<const DirectCall> calls, int group);

}  // namespace ttiom::test::moe
