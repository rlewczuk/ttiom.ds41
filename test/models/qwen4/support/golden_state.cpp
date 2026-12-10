// SPDX-License-Identifier: Apache-2.0

#include "golden_state.hpp"

#include <cstddef>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "conv_history.hpp"
#include "device_fixture.hpp"
#include "models/qwen4/dense/engram_history.hpp"
#include "models/qwen4/dense/gdn_state.hpp"
#include "models/qwen4/dense/qsa_state.hpp"
#include "models/qwen4/dense/qsa_tables.hpp"
#include "qsa_state_io.hpp"

namespace ttiom::test::qwen4 {

namespace q = ttiom::models::qwen4;

void load_golden_state(
    q::SessionState& st,
    const q::Qwen4Args& args,
    const Golden& g,
    std::int64_t R,
    int session,
    const std::vector<int>& gdn,
    const std::vector<int>& qsa,
    bool engram) {
    st.reset(session);
    for (const int L : gdn) {
        dynamic_cast<q::GdnState&>(*st.gdn).write(
            session, L, g.state(R, L, "gdn.state").data, gdn_hf_history(g.state(R, L, "gdn.conv").data));
    }
    if (engram) {
        auto& h = dynamic_cast<q::EngramHistory&>(*st.engram);
        const std::vector<float> slots =
            hf_to_slots(g.state(R, kEngramLayer, "engram.conv").data, R, q::EngramHistory::kWidth);
        auto& queue = dense::device().mesh_command_queue(0);
        ttnn::copy_to_device(
            queue,
            reinterpret_cast<const std::byte*>(slots.data()),
            h.tensor(),
            tt::tt_metal::BufferRegion{
                static_cast<std::size_t>(q::EngramHistory::first_row(session)) * q::EngramHistory::kWidth *
                    sizeof(float),
                slots.size() * sizeof(float)});
        tt::tt_metal::distributed::Finish(queue);
    }
    for (const int L : qsa) {
        load_qsa_rows(dynamic_cast<q::QsaState&>(*st.qsa), q::qsa_index(args, L), session, golden_qsa_rows(g, L, R));
    }
}

}  // namespace ttiom::test::qwen4
