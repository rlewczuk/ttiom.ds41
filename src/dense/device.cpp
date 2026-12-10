// SPDX-License-Identifier: Apache-2.0

#include "ttiom/dense/device.hpp"

#include "dense/cpu_mask.hpp"
#include "device_open.hpp"

namespace ttiom::dense {

std::shared_ptr<ttnn::MeshDevice> open_device(const DeviceConfig& config) {
    // Every thread the open creates inherits the caller's mask (docs/architecture.md § 2).
    const detail::ScopedCallerCpus metal_threads(config.metal_thread_cpus);
    // Under the test guard, an open that hangs ends the process (src/device_open.hpp). Its watchdog starts under the
    // mask above: a joined thread can still be listed in /proc/self/task for a moment (the kernel clears its tid before
    // it leaves the thread group), and dense_device_threads checks every listed thread's mask right after the open.
    const ttiom::detail::OpenDeadline deadline;
    // Default dispatch: worker cores on this card (ETH dispatch aborts, § 1.3). The program
    // cache is on by default, and ~MeshDevice closes the device.
    return ttnn::open_mesh_device(
        config.device_id,
        config.l1_small_bytes,
        config.trace_region_bytes,
        static_cast<std::size_t>(config.command_queues));
}

}  // namespace ttiom::dense
