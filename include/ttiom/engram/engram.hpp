// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/loader/engram_file.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::engram {

class RowSource {  // dequantized Engram rows of one step
public:
    virtual ~RowSource() = default;
    virtual void begin(const ttiom::dense::Step&) = 0;  // a new step: start producing both layers' rows
    // [step.tokens.size(), the stage's width], token order, valid until the next begin
    virtual std::span<const bfloat16> wait(int layer) = 0;
};

namespace detail {
struct State;
}  // namespace detail

// The shared Engram hook (docs/architecture.md § 1.5): the host lookup of each step's rows and their device staging
// before the Engram layers; each Model's recipe computes its Engram term from rows() (DeepSeek's: § 3.5).
class EngramStage final : public ttiom::dense::EngramHook {
public:
    // `width`: the values per token and layer of the source's rows (the staging width). The source is not owned
    // and outlives the stage.
    EngramStage(RowSource&, int width);
    // Over its own Lookup of the file and policy (borrowed: both must outlive the stage), at the width
    // kTokenValues (6144); ENGINE's constructor.
    EngramStage(const EngramFile&, const HashPolicy&, const Config&);
    EngramStage(const GgufSet&, const HashPolicy&, const Config&);
    ~EngramStage() override;
    EngramStage(const EngramStage&) = delete;
    EngramStage& operator=(const EngramStage&) = delete;

    // The staging of every Context::engram_layers layer at both shapes, zero-filled.
    void prepare(const ttiom::dense::Context&) override;
    void begin(const ttiom::dense::Step&) override;              // source.begin(step)
    void upload(const ttiom::dense::Step&, int layer) override;  // source.wait(layer) → the layer's staging
    using EngramHook::upload;
    const ttnn::Tensor& rows(int layer, int R) override;  // std::out_of_range for a layer or R prepare did not stage

    // The last step's Lookup timings; all zeros for a stage over a plain RowSource.
    const Timings& timings() const;
    // Lookup::reset(session) over its own Lookup (between steps only); nothing over a plain RowSource, which keeps
    // no hashing state.
    void reset(int session);
    // Lookup::seed(session, R, tail) over its own Lookup (between steps only); nothing over a plain RowSource.
    void seed(int session, std::int64_t R, std::span<const std::int32_t> tail);

private:
    std::unique_ptr<RowSource> owned_;  // before source_, which may refer to it
    RowSource& source_;
    Lookup* lookup_ = nullptr;  // owned_'s, for timings() and reset()
    std::unique_ptr<detail::State> state_;

protected:
    // Rows first_row .. first_row + rows − 1 of source.wait(layer) into the staging's rows 0 .. rows − 1 of the
    // Step's shape (a Prefill Sweep's chunk, docs/architecture.md § 3.2); the rows the last upload wrote past them
    // zeroed. std::invalid_argument for a range outside the Step or over the shape's rows.
    void upload_rows(const ttiom::dense::Step&, int layer, int first_row, int rows) override;
};

}  // namespace ttiom::engram
