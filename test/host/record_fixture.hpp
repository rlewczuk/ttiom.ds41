// SPDX-License-Identifier: Apache-2.0

#pragma once

// The hostform suite's synthetic model: 4 layers with the real dimensions and 16 experts, one per type pairing of
// ffn_fixture's, held twice over the same bytes: stacked per matrix (an ExpertSource for ColdExpertFfn) and as Host
// Pack records (gate | up | down back to back, each expert at a 4 KiB-aligned pad(rec) stride) for the HostKernel.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "ffn_fixture.hpp"
#include "host/expert_weights.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/gguf.hpp"

namespace ttiom::test::host {

inline constexpr int record_experts = 16;

// 4 KiB-aligned bytes, freed on destruction.
struct AlignedBytes {
    struct Free {
        void operator()(std::byte* p) const;
    };
    std::unique_ptr<std::byte, Free> p;
    std::size_t size = 0;
    explicit AlignedBytes(std::size_t bytes);
    std::byte* data() const { return p.get(); }
};

class RecordModel {
public:
    static const RecordModel& get();  // built once per process (≈ 1.4 GB)

    ttiom::host::detail::ExpertSource source() const;
    std::unique_ptr<ttiom::host::HostKernel> make_kernel(
        ttiom::host::ThreadPool& pool, int max_rows, int experts = record_experts) const;
    const std::byte* record(int layer, int expert) const;
    std::uint64_t rec(int layer) const;
    std::uint64_t pad_rec(int layer) const;  // the record stride: rec rounded up to 4 KiB

private:
    RecordModel();
    ttiom::gguf::Reader metadata_;
    std::vector<std::byte> buffers_[4][3];
    std::vector<ttiom::host::detail::StackedExperts> experts_;
    std::vector<const std::byte*> data_;  // experts_[i]'s first byte
    std::array<std::uint64_t, 4> rec_{};
    std::vector<std::uint64_t> layer_start_;
    std::unique_ptr<AlignedBytes> records_;
};

// The picks with each expert's record of layer in RecordModel (and landed left as it is).
std::vector<ttiom::host::ColdPick> with_records(std::vector<ttiom::host::ColdPick> picks, int layer);

}  // namespace ttiom::test::host
