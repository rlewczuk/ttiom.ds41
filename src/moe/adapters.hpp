// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <optional>

#include "moe/seams.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom::moe {

// A HostReads that records each demand-class read's result under its destination before it forwards the done, for
// HostSeam::demand_result; everything else passes through. The record is guarded: dones run on reader threads. It
// keeps one result per destination, the last, so a later read into the same slot would overwrite a leased read's:
// the job's wave reads bypass it (ReaderSeam), and MOE records their results itself.
class DemandReads final : public HostReads {
public:
    explicit DemandReads(HostReads& inner, int slices = 1);
    reader::Ticket submit(reader::ReadRequest) override;
    void raise(reader::Ticket t, reader::Priority p) override { inner_.raise(t, p); }
    bool cancel(reader::Ticket t) override { return inner_.cancel(t); }
    int lanes(reader::Pack p) const override { return inner_.lanes(p); }
    // The last demand-class result into dst whose done has run, removed; nullopt: none.
    std::optional<reader::ReadResult> take(const std::byte* dst);

private:
    struct Group;

    HostReads& inner_;
    int slices_ = 1;
    std::shared_ptr<Group> batch_;
    int batch_count_ = 0;
    std::mutex m_;
    std::map<const std::byte*, reader::ReadResult> done_;
};

// A HostSeam over HostCache in 3-slice stacked mode (records: form.locate_slices), for RealBackend and host tests.
std::unique_ptr<HostSeam> make_host_seam(
    const placement::HostBudget&, const host::HostForm&, int layers, int experts, DemandReads&, const HostCacheConfig&);

// The GgufSet's layers and experts, and the Model's k (MoeShape::k): the real Backend's dims(), and the engine's
// routing trace's.
placement::TraceDims pack_dims(const GgufSet&, const MoeShape&);

// The real Backend: HotExpertFfn at the MoeShape on ops::mxfp4_matmul and the ExpertCache on its GgufSet
// (docs/architecture.md § 5), the Host Form's kernel over the HostCache's slots (records: HostForm::locate) and MOE's
// TTNN buffers ([R, dim]) on the device that bind() gives; both caches read through the Reader. References outlive it.
std::unique_ptr<Backend> make_backend(
    const MoeShape&,
    const host::HostForm&,
    const GgufSet&,
    host::ThreadPool&,
    const ExpertCacheConfig&,
    reader::Reader&,
    const HostCacheConfig&);

}  // namespace ttiom::moe
