// SPDX-License-Identifier: Apache-2.0

#include "ttiom/moe/device_form.hpp"

#include "ttiom/loader/model_dir.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

namespace ttiom::moe {

DeviceForm make_device_form(host::FormKind kind, const ModelDir& dir) {
    if (kind == host::FormKind::bfp8_b) {
        return {.pack = &dir.coded_pack_bfp8(), .hot = &ops::bfp8_slot_matmul};
    }
    return {.pack = &dir.coded_pack(), .hot = &ops::mxfp4_matmul};
}

}  // namespace ttiom::moe
