// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "models/deepseek/model.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/fake_backend.hpp"

namespace ttiom::test::engine {

// DeepSeek's fake description: the fake Model of the engine's tests (ByteCodec's ten specials,
// vocabulary 266).
inline const ttiom::engine::FakeCodec& deepseek_fake() { return ttiom::models::deepseek::fake_codec(); }

// Its fake logit layout: vocabulary 266, end id 1, held {0, 2}, markup '<', '/', '"' and ｜DSML｜.
inline const ttiom::engine::FakeLogitLayout& deepseek_layout() {
    static const ttiom::engine::FakeLogitLayout layout = ttiom::engine::fake_logit_layout();
    return layout;
}

}  // namespace ttiom::test::engine
