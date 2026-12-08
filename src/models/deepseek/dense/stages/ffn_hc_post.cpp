// SPDX-License-Identifier: Apache-2.0

// The FFN's hc_post, in A_{L+1} after ffn_add (H for layer 39; model.py 991-996; HC spec § Stages): streams =
// post · ffn_out + comb-mixed streams_mid, with the FFN mixes hc_ffn left in ffn_mix_*. The first HC factory in
// real_stages' order, so it adds HC's tensors to Buffers.

#include "models/deepseek/dense/hc.hpp"
#include "models/deepseek/dense/stages/hc_shared.hpp"
#include "models/deepseek/dense/stages/stage.hpp"

namespace ttiom::models::deepseek {

namespace {

class FfnHcPost : public dense::Stage {
public:
    explicit FfnHcPost(StageEnv& env) : env_(env), hc_(hc_buffers(env)) {}

    void run(int layer) override {
        dense::Buffers& b = env_.buffers;
        env_.point("ffn.out", layer, b.ffn_out);
        hc::post(b.ffn_out, b.streams_mid, hc_.ffn_mix_post, hc_.ffn_mix_comb, b.streams);
    }

private:
    StageEnv& env_;
    HcBuffers hc_;
};

}  // namespace

std::unique_ptr<dense::Stage> make_ffn_hc_post(StageEnv& env) { return std::make_unique<FfnHcPost>(env); }

}  // namespace ttiom::models::deepseek
