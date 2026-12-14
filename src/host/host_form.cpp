// SPDX-License-Identifier: Apache-2.0

// make_host_form: the one choice point of the Host Forms (docs/architecture.md § 10.5).

#include "ttiom/host/host_form.hpp"

#include <memory>
#include <stdexcept>

#include "host/gguf_host_form.hpp"
#include "host/iq2xs_form.hpp"
#include "host/mxfp4_form.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::host {

std::unique_ptr<HostForm> make_host_form(FormKind kind, const ModelDir& dir, const moe::MoeShape& shape) {
    switch (kind) {
        case FormKind::iq2_xs:
            if (!dir.has_host_pack()) {
                throw std::runtime_error(
                    "HostForm (iq2_xs): needs host-pack.gguf in the Model Directory; run ttiom-convert host-pack");
            }
            return detail::make_iq2xs_form(dir.host_pack(), shape);
        case FormKind::mxfp4: return detail::make_mxfp4_form(dir.coded_pack(), shape);
    }
    throw std::invalid_argument("make_host_form: unknown form");
}

std::unique_ptr<HostForm> make_host_form(const GgufSet& source, const moe::MoeShape& shape, bool is_lossless_main) {
    return detail::make_gguf_host_form(source, shape, is_lossless_main);
}

}  // namespace ttiom::host
