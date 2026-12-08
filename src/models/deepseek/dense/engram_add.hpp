// SPDX-License-Identifier: Apache-2.0

// DeepSeek's Engram term (docs/MODELS.md § 6.12; docs/architecture.md § 3.5), a stage of its layer recipe: before
// blocks 1 and 14, the Engram hook's staged rows through `wkv`, a gate per (row, stream), streams += gate · value.

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/dram_sharded.hpp"
#include "models/deepseek/dense/model_args.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::models::deepseek {

namespace testing {
struct Access;  // models/deepseek/dense/engram_testing.hpp
}  // namespace testing

class EngramAdd {
public:
    // The `layers`' wkv and q·k weights through ctx's uploads. std::invalid_argument for a model other than dim 5120
    // with 4 streams, or weights of another shape.
    EngramAdd(const dense::Context&, const dense::ModelArgs&, std::span<const int> layers);
    EngramAdd(const EngramAdd&) = delete;
    EngramAdd& operator=(const EngramAdd&) = delete;

    // The buffers of the R-row shape, once per R; the first call also the scratch shared by every shape.
    void allocate(int R);
    // streams += gate · value in place, value and gate from `rows` (EngramHook::rows: [1,1,R,6144] bf16 ROW_MAJOR).
    // `streams` is [1,1,R,4*5120] fp32 TILE, stream s in columns s*5120 .. s*5120+5119. std::logic_error for rows of
    // another shape, dtype or layout (a test hook's rows under the `wkv` choice).
    void add(int layer, const ttnn::Tensor& rows, ttnn::Tensor& streams);

private:
    friend struct testing::Access;

    // One step shape's buffers (R = decode_rows or chunk_tokens).
    struct Shape {
        int R = 0;
        // wkv's output, key (4 × 5120) ‖ value (5120), bf16 TILE: at R = 32 one [1,1,32,25600], whose two halves are
        // page views (wkv_out); at R > 32 a page view cannot cut columns over several tile rows, so two [1,1,R,12800]
        // parts, wkv's chunks' outputs themselves.
        std::vector<ttnn::Tensor> kv;
        std::vector<ttnn::Tensor> wkv_out;  // by chunk of wkv: [1,1,R,12800]
        std::optional<dense::ds::Linear> wkv;
        // By tile row b (R/32 of them): [1,4,32,1] fp32 TILE, tile j stream j's gates of rows 32b .. 32b + 31. One
        // tensor per block, not one [1,4,R,1], since a page view's first page must be bank-aligned and 4b is not.
        std::vector<ttnn::Tensor> gate;
    };

    struct Weights {
        std::vector<ttnn::Tensor> wkv;  // ds's 2 chunks of [6144, 25600] bf16 TILE: [6144, 12800] width-sharded each
        ttnn::Tensor qk;                // [1,4,1,5120] fp32 TILE: q_weight · k_weight, row j stream j's
    };

    Shape& shape(int R);  // std::out_of_range for a shape allocate did not make
    const Shape& shape(int R) const;

    ttnn::MeshDevice& device_;
    float eps_;
    std::map<int, Weights> layers_;
    std::vector<std::unique_ptr<Shape>> shapes_;
    // add's fp32 TILE scratch for one 32-row block, shared by both shapes and layers: kv32 [1,1,32,25600] the
    // block's key ‖ value cast to fp32 (at R = 32 only its value columns are used); P [1,12,32,5120] the products h·h,
    // k·k and h·k·qk of the 4 streams, whose row sums are taken in one reduce.
    ttnn::Tensor kv32_, P_;
    std::function<void(int layer, int R)> on_add_;  // testing::on_add
};

}  // namespace ttiom::models::deepseek
