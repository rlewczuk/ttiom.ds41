// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::host::detail {

std::unique_ptr<HostForm> make_gguf_host_form(const GgufSet& source, const moe::MoeShape& shape, bool is_lossless_main);

}  // namespace ttiom::host::detail
