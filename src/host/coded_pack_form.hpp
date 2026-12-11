// SPDX-License-Identifier: Apache-2.0

#pragma once

// What the Host Forms over a Coded Pack's expert regions (MXFP4 and BFP8_b) share: the slots hold the regions as they
// are (docs/formats.md § Coded Pack), so locate, slot_bytes and the check of the region layout live here once.

#include <cstddef>
#include <cstdint>

#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/coded_pack.hpp"

namespace ttiom::host::detail {

class CodedPackForm : public HostForm {
public:
    // The expert's Coded Pack region, as it is.
    FileRange locate(int layer, int expert) const final;
    // The region rounded up to 4 KiB.
    std::uint64_t slot_bytes(int layer, int expert) const final;

protected:
    // Refers into pack. Throws std::runtime_error naming the first missing feature of require_mxfp4_cpu_features(who).
    CodedPackForm(const CodedPack& pack, const char* who);

    // Throws std::invalid_argument, its message starting "<who>: ", naming the first expert whose region is not
    // record_bytes long with gate and up [inter, dim] and down [dim, inter], each `stride` apart from the region's
    // start.
    void check_regions(int dim, int inter, std::size_t stride, std::size_t record_bytes, const char* who) const;

    const CodedPack& pack_;
};

}  // namespace ttiom::host::detail
