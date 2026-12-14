// SPDX-License-Identifier: Apache-2.0

// make_host_form: the one choice point of the Host Forms (docs/architecture.md § 10.5).

#include "ttiom/host/host_form.hpp"

#include <memory>

#include "host/gguf_host_form.hpp"

namespace ttiom::host {

std::unique_ptr<HostForm> make_host_form(const GgufSet& source, const moe::MoeShape& shape, bool is_lossless_main) {
    return detail::make_gguf_host_form(source, shape, is_lossless_main);
}

}  // namespace ttiom::host
