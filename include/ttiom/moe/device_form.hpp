// SPDX-License-Identifier: Apache-2.0

// The run's device form (docs/MODELS.md § 6.11 item 5): the Coded Pack whose pages are the Device Variants and the
// Hot kernel over them, made once at startup from host.form beside the Host Form (docs/architecture.md § 5).

#pragma once

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/ops/slot_mode.hpp"

namespace ttiom {
class ModelDir;
}

namespace ttiom::moe {

// A Hot kernel: ops::mxfp4_matmul or ops::bfp8_slot_matmul.
using HotKernel = void (*)(
    ops::SlotMode, const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& select, const ttnn::Tensor& out);

struct DeviceForm {
    const CodedPack* pack;  // the run's Coded Pack: its pages are the Device Variants (slot bytes from its matrices)
    HotKernel hot;          // the kernel over the pack's pages
};

// host.form's device side, no Model knowledge: iq2_xs and mxfp4 → coded-pack.gguf on mxfp4_matmul; bfp8_b →
// coded-pack-bfp8.gguf on bfp8_slot_matmul (ModelDir opens each with its own form). The form refers into dir, which
// must outlive it. Throws ModelDir's LoadError when the pack is missing.
DeviceForm make_device_form(host::FormKind kind, const ModelDir& dir);

}  // namespace ttiom::moe
