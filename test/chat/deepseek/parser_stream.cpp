// SPDX-License-Identifier: Apache-2.0

#include "parser_stream.hpp"

#include "ttiom/chat/output_parser.hpp"

namespace ttiom::test::chat {

Run run(
    const ttiom::chat::ParserOptions& options, const std::vector<ttiom::protocol::TokenEvent>& tokens, bool length) {
    ttiom::chat::OutputParser parser(options);
    return run(parser, tokens, length);
}

}  // namespace ttiom::test::chat
