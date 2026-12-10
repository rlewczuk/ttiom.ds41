// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <functional>

#include <ttnn/device.hpp>

namespace ttiom::test::dense {

// The device of a DENSE device test binary: opened on the first call with DeviceConfig{}, the
// same device for the whole binary, closed once after doctest's run. Tests free their tensors
// and traces before they return, or register their release with before_device_close.
ttnn::MeshDevice& device();

// The trace region device() opens with, in place of DeviceConfig{}'s (160 MiB): for a binary whose captures need more.
// Call before the first device(); the current region again is a no-op, another std::logic_error once the device is
// open.
void set_trace_region_bytes(std::size_t bytes);

// Runs `release` once after doctest's run, before the device closes; later registrations run first. A binary
// that keeps device buffers or traces past a case (a shared LayerStack) frees them here: freed after the device
// closed, ~Traces crashes.
void before_device_close(std::function<void()> release);

}  // namespace ttiom::test::dense
