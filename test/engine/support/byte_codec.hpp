// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "ttiom/engine/model.hpp"

namespace ttiom::test::engine {

// DeepSeek's fake description, through the registry: the fake Model of the engine's tests (ByteCodec's ten specials,
// vocabulary 266).
inline const ttiom::engine::FakeCodec& deepseek_fake() { return ttiom::engine::model_by_id("deepseek").fake_codec(); }

// Its fake logit layout: vocabulary 266, end id 1, held {0, 2}, markup '<', '/', '"' and ｜DSML｜.
inline const ttiom::engine::FakeLogitLayout& deepseek_layout() {
    static const ttiom::engine::FakeLogitLayout layout =
        ttiom::engine::fake_logit_layout(ttiom::engine::model_by_id("deepseek"));
    return layout;
}

}  // namespace ttiom::test::engine
