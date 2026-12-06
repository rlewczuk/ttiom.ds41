// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <vector>

#include "chat/parser_stream.hpp"

// DeepSeek's output parser streams: its special texts, and the neutral run over DeepSeek's parser.
namespace ttiom::test::chat {

inline const std::string EOS = "<｜end▁of▁sentence｜>";
inline const std::string DSML = "｜DSML｜";
inline const std::string THINK_END = "</think>";

// DeepSeek's parser of the options, pushed per token, then finish(length).
Run run(
    const ttiom::chat::ParserOptions& options,
    const std::vector<ttiom::protocol::TokenEvent>& tokens,
    bool length = false);

}  // namespace ttiom::test::chat
