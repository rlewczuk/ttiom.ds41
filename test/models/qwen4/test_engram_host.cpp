// SPDX-License-Identifier: Apache-2.0

// Qwen's Engram HashPolicy on the host: its checks and rows on plain constants (the mini Engram File's, from
// qwen4-model/engram.gguf of loader_fixtures, with the real config), the real-file refusals (engram/, engram-v2/),
// and engram_policy on the mini Qwen directory; ENGRAM/STAGE's conv history rotation between slot order and HF's order
// (support/conv_history.hpp).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "conv_history.hpp"
#include "models/qwen4/dense/args.hpp"
#include "models/qwen4/engram/hash_policy.hpp"
#include "models/qwen4/model.hpp"
#include "real_config.hpp"
#include "ttiom/engine/model.hpp"
#include "ttiom/loader/engram_file.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace {

using json = nlohmann::json;
using ttiom::EngramFile;
using ttiom::models::qwen4::Qwen4Args;
using ttiom::models::qwen4::engram::HashConstants;
using ttiom::models::qwen4::engram::HashPolicy;
using ttiom::models::qwen4::engram::kColumns;
using ttiom::models::qwen4::engram::kEos;
using ttiom::models::qwen4::engram::kMaxMultiplier;

const std::filesystem::path& fixtures() {
    static const std::filesystem::path dir = TTIOM_LOADER_FIXTURES;
    return dir;
}

const json& record() {
    static const json r = [] {
        std::ifstream f(fixtures() / "record.json");
        REQUIRE(f);
        return json::parse(f);
    }();
    return r;
}

std::filesystem::path mini_dir() { return fixtures() / record()["qwen4"]["dir"].get<std::string>(); }

// The mini Engram File's constants: every file check passes.
const HashConstants& mini() {
    static const HashConstants c = HashConstants::from(EngramFile::open(mini_dir() / "engram.gguf"));
    return c;
}

const Qwen4Args& real_args() {
    static const Qwen4Args a = Qwen4Args::parse(ttiom::test::qwen4::kConfigJson);
    return a;
}

// The message of the std::runtime_error f throws ("" when it throws none).
std::string refusal(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

std::string refusal(const HashConstants& c, const Qwen4Args& a = real_args()) {
    return refusal([&] { HashPolicy(c, a); });
}

// A refusal names qwen4 and each of `parts` (the file or config.hf key, the value found, the value expected).
void check_names(const std::string& message, const std::vector<std::string>& parts) {
    CAPTURE(message);
    REQUIRE(!message.empty());
    CHECK(message.find("qwen4") != std::string::npos);
    for (const auto& part : parts) {
        CAPTURE(part);
        CHECK(message.find(part) != std::string::npos);
    }
}

void check_file_refusal(const std::function<void(HashConstants&)>& tamper, const std::vector<std::string>& parts) {
    HashConstants c = mini();
    tamper(c);
    std::vector<std::string> all{c.file.string()};
    all.insert(all.end(), parts.begin(), parts.end());
    check_names(refusal(c), all);
}

void check_config_refusal(const std::function<void(Qwen4Args&)>& tamper, const std::vector<std::string>& parts) {
    Qwen4Args a = real_args();
    tamper(a);
    std::vector<std::string> all{"config.hf"};
    all.insert(all.end(), parts.begin(), parts.end());
    check_names(refusal(mini(), a), all);
}

using Ids = std::array<std::uint32_t, kColumns>;

Ids rows_of(const HashPolicy& p, const std::vector<std::int32_t>& previous, std::int32_t id) {
    Ids out{};
    p.rows(0, previous, id, out);
    return out;
}

// HF's formula on the constants, written out: heads 0-7 (t0·m0 ^ t1·m1) % prime + offset, 8-15 the same ^ t2·m2.
Ids expected(const HashConstants& c, std::uint64_t t0, std::uint64_t t1, std::uint64_t t2) {
    const auto m = [&](int i) { return static_cast<std::uint64_t>(c.multipliers[i]); };
    const std::uint64_t bigram = (t0 * m(0)) ^ (t1 * m(1));
    const std::uint64_t trigram = bigram ^ (t2 * m(2));
    Ids out{};
    for (int h = 0; h < kColumns; ++h) {
        out[h] = static_cast<std::uint32_t>(
            (h < 8 ? bigram : trigram) % static_cast<std::uint64_t>(c.primes[h]) +
            static_cast<std::uint64_t>(c.offsets[h]));
    }
    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("HashPolicy: the mini file's constants with the real config") {
        REQUIRE(mini().multipliers == std::vector<std::int64_t>{3, 5, 7});
        const HashPolicy p(mini(), real_args());
        CHECK(p.history() == 2);
        CHECK(p.layers() == 1);
        CHECK(p.columns() == 16);
        CHECK(p.vocab() == 248'320);
        CHECK(p.row_format().name() == "q8_0");
        CHECK_NOTHROW(ttiom::engine::check_engram_policy(ttiom::models::qwen4::model(), &p));
    }

    TEST_CASE("HashPolicy refuses the Engram File's identity") {
        check_file_refusal([](HashConstants& c) { c.version = 1; }, {"version", "1", "2"});
        check_file_refusal([](HashConstants& c) { c.hash_family = "deepseek"; }, {"hash_family", "deepseek"});
        check_file_refusal([](HashConstants& c) { c.row_format = "e4m3"; }, {"row_format", "e4m3", "q8_0"});
        check_file_refusal([](HashConstants& c) { c.layer_ids = {1, 14}; }, {"table", "2", "1"});
        check_file_refusal([](HashConstants& c) { c.layer_ids = {2}; }, {"layer_ids", "[2]", "[1]"});
    }

    TEST_CASE("HashPolicy refuses the counts of the hash constants") {
        check_file_refusal([](HashConstants& c) { c.multipliers.pop_back(); }, {"multipliers", "2", "3"});
        check_file_refusal([](HashConstants& c) { c.multipliers.push_back(9); }, {"multipliers", "4", "3"});
        check_file_refusal([](HashConstants& c) { c.primes.pop_back(); }, {"primes", "15", "16"});
        check_file_refusal([](HashConstants& c) { c.offsets.push_back(0); }, {"offsets", "17", "16"});
    }

    TEST_CASE("HashPolicy refuses an even, zero or too large multiplier") {
        static_assert(kMaxMultiplier == 37'143'089'710'272);  // (2^63 − 1) / 248,320, even
        check_file_refusal([](HashConstants& c) { c.multipliers[1] = 6; }, {"multiplier", "6", "odd"});
        check_file_refusal([](HashConstants& c) { c.multipliers[0] = 0; }, {"multiplier", "0"});
        check_file_refusal([](HashConstants& c) { c.multipliers[2] = -3; }, {"multiplier", "-3"});
        check_file_refusal(
            [](HashConstants& c) { c.multipliers[2] = kMaxMultiplier + 1; },
            {"multiplier", "37143089710273", "37143089710272"});
        HashConstants largest = mini();
        largest.multipliers[2] = kMaxMultiplier - 1;
        CHECK(refusal(largest) == "");
    }

    TEST_CASE("HashPolicy refuses primes and offsets whose row ids do not fit uint32") {
        check_file_refusal([](HashConstants& c) { c.primes[3] = 0; }, {"prime", "0"});
        check_file_refusal([](HashConstants& c) { c.primes[3] = std::int64_t{1} << 32; }, {"prime", "4294967296"});
        check_file_refusal([](HashConstants& c) { c.offsets[5] = -1; }, {"offset", "-1"});
        check_file_refusal(
            [](HashConstants& c) { c.offsets[5] = (std::int64_t{1} << 32) - c.primes[5] + 1; }, {"offset"});
    }

    TEST_CASE("HashPolicy refuses config.hf values the Engram is not written for") {
        check_config_refusal([](Qwen4Args& a) { a.eos_token_id = 2; }, {"eos_token_id", "2", "248044"});
        check_config_refusal([](Qwen4Args& a) { a.vocab_size = 151936; }, {"vocab_size", "151936", "248320"});
        check_config_refusal([](Qwen4Args& a) { a.ngram_size = 4; }, {"ngram_size", "4", "3"});
        check_config_refusal([](Qwen4Args& a) { a.heads_per_ngram = 4; }, {"heads_per_ngram", "4", "8"});
        check_config_refusal([](Qwen4Args& a) { a.ple_layer_ids = {2, 14}; }, {"ple_layer_ids", "[2, 14]", "[2]"});
        check_config_refusal([](Qwen4Args& a) { a.ple_embed_dim = 4096; }, {"ple_embed_dim", "4096", "2048"});
        check_config_refusal([](Qwen4Args& a) { a.ple_conv_kernel_size = 3; }, {"ple_conv_kernel_size", "3", "4"});
    }

    TEST_CASE("HashPolicy::rows: HF's formula on chosen ids") {
        const HashConstants& c = mini();
        const HashPolicy p(c, real_args());
        // The sequence start: t1 = t2 = EOS. Bigram 1·3 ^ 248044·5 = 3 ^ 1240220 = 1240223; trigram that
        // ^ 248044·7 = 1240223 ^ 1736308 = 561899.
        const std::uint64_t start_bigram = 3U ^ 1'240'220U, start_trigram = start_bigram ^ 1'736'308U;
        REQUIRE(start_bigram == 1'240'223U);
        REQUIRE(start_trigram == 561'899U);
        const Ids start = rows_of(p, {}, 1);
        for (int h = 0; h < kColumns; ++h) {
            CAPTURE(h);
            CHECK(
                start[h] == (h < 8 ? start_bigram : start_trigram) % static_cast<std::uint64_t>(c.primes[h]) +
                                static_cast<std::uint64_t>(c.offsets[h]));
        }
        // [10, 20] then 30: bigram 30·3 ^ 20·5 = 90 ^ 100 = 62; trigram 62 ^ 10·7 = 62 ^ 70 = 120.
        const Ids two = rows_of(p, {10, 20}, 30);
        for (int h = 0; h < kColumns; ++h) {
            CAPTURE(h);
            CHECK(
                two[h] == (h < 8 ? 62U : 120U) % static_cast<std::uint64_t>(c.primes[h]) +
                              static_cast<std::uint64_t>(c.offsets[h]));
        }
        CHECK(two == expected(c, 30, 20, 10));
        // The largest id and multiplier: no wrap, as HF's int64.
        HashConstants big = c;
        big.multipliers = {kMaxMultiplier - 1, kMaxMultiplier - 3, kMaxMultiplier - 5};
        const HashPolicy q(big, real_args());
        CHECK(rows_of(q, {248'319, 248'318}, 248'317) == expected(big, 248'317, 248'318, 248'319));
    }

    TEST_CASE("HashPolicy::rows: the EOS cut") {
        const HashPolicy p(mini(), real_args());
        const std::int32_t x = 10, y = 20, id = 30;
        // An EOS among the predecessors (or the start) replaces it and every older one.
        CHECK(rows_of(p, {}, id) == rows_of(p, {kEos}, id));
        CHECK(rows_of(p, {x, kEos}, id) == rows_of(p, {kEos}, id));
        CHECK(rows_of(p, {}, id) == expected(mini(), id, kEos, kEos));
        // One predecessor: t2 is the EOS, as padding or as the EOS itself.
        CHECK(rows_of(p, {y}, id) == rows_of(p, {kEos, y}, id));
        CHECK(rows_of(p, {y}, id) == expected(mini(), id, y, kEos));
        // [x, y] and [EOS, y] differ in the trigram heads only.
        const Ids full = rows_of(p, {x, y}, id), cut = rows_of(p, {kEos, y}, id);
        int trigram_differs = 0;
        for (int h = 0; h < kColumns; ++h) {
            CAPTURE(h);
            if (h < 8) {
                CHECK(full[h] == cut[h]);
            } else {
                trigram_differs += full[h] != cut[h] ? 1 : 0;
            }
        }
        CHECK(trigram_differs > 0);
        // A token's own EOS does not cut its context.
        CHECK(rows_of(p, {x, y}, kEos) == expected(mini(), kEos, y, x));
    }

    TEST_CASE("HashPolicy on real fixture files: version 1 and a too large multiplier") {
        const auto v1 = fixtures() / record()["engram"]["file"].get<std::string>();
        check_names(
            refusal([&] { HashPolicy(HashConstants::from(EngramFile::open(v1)), real_args()); }),
            {v1.string(), "version", "1", "2"});
        const auto v2 = fixtures() / record()["engram_v2"]["file"].get<std::string>();
        const auto m0 = std::to_string(record()["engram_v2"]["multipliers"][0].get<std::int64_t>());
        check_names(
            refusal([&] { HashPolicy(HashConstants::from(EngramFile::open(v2)), real_args()); }),
            {v2.string(), "multiplier", m0, std::to_string(kMaxMultiplier)});
    }

    TEST_CASE("engram_policy on the mini Qwen directory refuses its mini config") {
        const json& shape = record()["qwen4"]["shape"];
        ttiom::ModelFiles files = ttiom::models::qwen4::model().files();
        files.shape.layers = shape["layers"].get<int>();
        files.shape.experts = shape["experts"].get<int>();
        files.shape.hidden = shape["hidden"].get<std::uint32_t>();
        files.shape.intermediate = shape["intermediate"].get<std::uint32_t>();
        const ttiom::ModelDir dir = ttiom::ModelDir::open(mini_dir(), files);
        check_names(refusal([&] { (void)ttiom::models::qwen4::model().engram_policy(dir); }), {"config.hf"});
    }

    TEST_CASE("conv history: slot order to HF's order and back at R < 9 and R >= 9") {
        namespace t = ttiom::test::qwen4;
        constexpr int kWidth = 3;
        for (const std::int64_t R : {5, 64, 96, 104}) {
            CAPTURE(R);
            // Slot k's channel c holds the position the slot stores (k for R < 9 when k < R, else 0: never written).
            std::vector<float> slots(static_cast<std::size_t>(t::kConvSlots) * kWidth, 0.0f);
            for (std::int64_t p = std::max<std::int64_t>(0, R - 9); p < R; ++p) {
                for (int c = 0; c < kWidth; ++c) {
                    slots[(static_cast<std::size_t>(p % 9) * kWidth) + c] = static_cast<float>((p * 10) + c + 1);
                }
            }
            const std::vector<float> hf = t::slots_to_hf(slots, R, kWidth);
            for (int i = 0; i < t::kConvSlots; ++i) {
                const std::int64_t p = R - 9 + i;  // HF's column i
                for (int c = 0; c < kWidth; ++c) {
                    CHECK(
                        hf[(static_cast<std::size_t>(c) * 9) + i] ==
                        (p < 0 ? 0.0f : static_cast<float>((p * 10) + c + 1)));
                }
            }
            CHECK(t::hf_to_slots(hf, R, kWidth) == slots);
            // HF to slots first: column i lands at slot (R + i) mod 9.
            std::vector<float> h(hf.size());
            for (std::size_t k = 0; k < h.size(); ++k) {
                h[k] = static_cast<float>(k);
            }
            const std::vector<float> s = t::hf_to_slots(h, R, kWidth);
            for (int i = 0; i < t::kConvSlots; ++i) {
                for (int c = 0; c < kWidth; ++c) {
                    CHECK(
                        s[(static_cast<std::size_t>((R + i) % 9) * kWidth) + c] ==
                        h[(static_cast<std::size_t>(c) * 9) + i]);
                }
            }
            CHECK(t::slots_to_hf(s, R, kWidth) == h);
        }
        CHECK_THROWS_AS(t::slots_to_hf(std::vector<float>(8), 5, 1), std::invalid_argument);
    }
}
