// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <span>

#include "ttiom/engram/engram.hpp"
#include "ttiom/engram/lookup.hpp"

namespace ttiom::engram::detail {

// The rows of an owned Lookup as a RowSource: EngramStage's file-built source (ENGRAM plan Decision 2: Lookup itself
// stays no RowSource).
class LookupSource final : public RowSource {
public:
    LookupSource(const EngramFile& file, const HashPolicy& policy, const Config& config) :
        lookup_(file, policy, config) {}
    LookupSource(const GgufSet& set, const HashPolicy& policy, const Config& config) : lookup_(set, policy, config) {}
    void begin(const dense::Step& step) override { lookup_.begin(step); }
    std::span<const bfloat16> wait(int layer) override { return lookup_.wait(layer); }
    Lookup& lookup() { return lookup_; }

private:
    Lookup lookup_;
};

}  // namespace ttiom::engram::detail
