// SPDX-License-Identifier: Apache-2.0
//
// Hooks for runs that need no Routed Experts' or Engram values (dense_128k, dense_stack's sessions cases; ENGINE and
// MOE may reuse them): device phases only, host phases do nothing. ZeroMoeHook's combine copies a preallocated zero
// tensor into `out`; ZeroEngramHook's rows are a preallocated zero delta (EngramChoice::delta adds it, one op).

#pragma once

#include <cstdint>
#include <map>
#include <optional>

#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "golden.hpp"
#include "ref_hooks.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::test::dense {

class ZeroMoeHook : public ttiom::dense::MoeHook {
public:
    void prepare(const ttiom::dense::Context& ctx) override { zeros_ = per_shape(ctx, kDim); }
    int route(const ttiom::dense::MoeInput&) override { return 0; }
    void hot(const ttiom::dense::MoeDeviceInput&) override {}
    void cold(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override {
        ttnn::copy(zeros_.at(out.logical_shape()[-2]).tensor, out);
    }

private:
    std::map<std::uint32_t, HostRows> zeros_;  // fp32 TILE [1,1,R,5120] zeros, R = decode_rows and chunk_tokens
};

class ZeroEngramHook : public ttiom::dense::EngramHook {
public:
    void prepare(const ttiom::dense::Context& ctx) override { zeros_ = per_shape(ctx, kHc * kDim); }
    void upload(const ttiom::dense::Step&, int) override {}
    const ttnn::Tensor& rows(int, int R) override { return zeros_.at(static_cast<std::uint32_t>(R)).tensor; }

private:
    std::map<std::uint32_t, HostRows> zeros_;  // fp32 TILE [1,1,R,4*5120] zeros, R = decode_rows and chunk_tokens
};

}  // namespace ttiom::test::dense
