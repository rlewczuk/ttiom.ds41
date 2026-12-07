// SPDX-License-Identifier: Apache-2.0

// Qwen's RowFormat and RowReader on the converter-built mini Engram File (qwen4-model/engram.gguf, version 2) of
// test/loader/make_fixtures.py, against the generator's rows: ttiom.convert.rtn's q8_0 of the checkpoint rows and its
// decode then .bfloat16().

#include <doctest/doctest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <tt-metalium/bfloat16.hpp>

#include "models/deepseek/engram/row_format.hpp"
#include "test_paths.hpp"
#include "models/qwen4/engram/row_format.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/engram_file.hpp"

namespace {

using json = nlohmann::json;
using ttiom::EngramFile;
using ttiom::engram::Config;
using ttiom::engram::Path;
using ttiom::engram::RowReader;
using QwenFormat = ttiom::models::qwen4::engram::RowFormat;
using DeepSeekFormat = ttiom::models::deepseek::engram::RowFormat;

const std::filesystem::path& fixtures() {
    static const std::filesystem::path dir = TTIOM_LOADER_FIXTURES;
    return dir;
}

std::vector<char> read_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

const json& record() {
    static const json r = [] {
        std::ifstream f(fixtures() / "record.json");
        REQUIRE(f);
        return json::parse(f);
    }();
    return r;
}

const json& q() { return record()["qwen4"]["engram"]; }

const EngramFile& file() {
    static const EngramFile f =
        EngramFile::open(fixtures() / record()["qwen4"]["dir"].get<std::string>() / "engram.gguf");
    return f;
}

// The generator's rows: stored (136 B each) and decoded (128 bf16 bits each).
const std::vector<char>& stored() {
    static const std::vector<char> s = read_file(fixtures() / q()["stored"].get<std::string>());
    return s;
}

const std::vector<std::uint16_t>& decoded() {
    static const std::vector<std::uint16_t> d = [] {
        const auto bytes = read_file(fixtures() / q()["bf16"].get<std::string>());
        std::vector<std::uint16_t> v(bytes.size() / 2);
        std::memcpy(v.data(), bytes.data(), bytes.size());
        return v;
    }();
    return d;
}

constexpr std::size_t kBytes = 136, kValues = 128;

std::vector<std::uint16_t> bits(std::span<const bfloat16> v) {
    std::vector<std::uint16_t> out;
    for (const bfloat16 x : v) {
        out.push_back(std::bit_cast<std::uint16_t>(x));
    }
    return out;
}

// The ids of the RowReader cases: duplicates, the first and the last row, a block's last slot and the next block's
// first, padding rows past the hash buckets.
std::vector<std::uint32_t> ids() {
    const auto rows = q()["rows"].get<std::uint32_t>();
    const auto padding = q()["padding_from"].get<std::uint32_t>();
    return {0, 0, 29, 30, rows - 1, padding, padding + 1, 29, 1, 2, rows - 1};
}

void check_refused(const std::function<void()>& make, const std::string& a, const std::string& b) {
    try {
        make();
        FAIL("not refused");
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        INFO(what);
        CHECK(what.find(a) != std::string::npos);
        CHECK(what.find(b) != std::string::npos);
    }
}

// One Engram layer of 16 columns, rows c of column c for every token; Qwen's or DeepSeek's format.
struct Stub final : ttiom::engram::HashPolicy {
    explicit Stub(const ttiom::engram::RowFormat& f) : format(f) {}
    int history() const override { return 2; }
    int layers() const override { return 1; }
    int columns() const override { return 16; }
    std::int32_t vocab() const override { return 8; }
    void rows(int, std::span<const std::int32_t>, std::int32_t, std::span<std::uint32_t> out) const override {
        for (std::size_t c = 0; c < out.size(); ++c) {
            out[c] = static_cast<std::uint32_t>(c);
        }
    }
    const ttiom::engram::RowFormat& row_format() const override { return format; }
    const ttiom::engram::RowFormat& format;
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("qwen4 engram: the file is version 2 of Qwen's RowFormat") {
        const QwenFormat format;
        CHECK(format.name() == "q8_0");
        CHECK(format.values() == 128);
        CHECK(format.bytes() == 136);
        CHECK(file().version() == 2);
        CHECK(file().row_format() == format.name());
        CHECK(file().row_bytes() == format.bytes());
        CHECK(file().hash_family() == "qwen4");
        CHECK(file().rows(q()["layer"].get<int>()) == q()["rows"].get<std::uint64_t>());
    }

    TEST_CASE("qwen4 engram: RowFormat decodes every generator row to its bf16 bit for bit") {
        const QwenFormat format;
        const auto n = q()["rows"].get<std::size_t>();
        REQUIRE(stored().size() == n * kBytes);
        REQUIRE(decoded().size() == n * kValues);
        std::vector<bfloat16> out(kValues);
        int wrong = 0;
        for (std::size_t r = 0; r < n; ++r) {
            format.dequantize(std::as_bytes(std::span(stored().data() + r * kBytes, kBytes)), out);
            const auto want = std::span(decoded()).subspan(r * kValues, kValues);
            wrong += bits(out) != std::vector<std::uint16_t>(want.begin(), want.end());
        }
        CHECK(wrong == 0);
        CHECK_THROWS_AS(format.dequantize(std::vector<std::byte>(132), out), std::invalid_argument);
    }

    TEST_CASE("qwen4 engram: RowReader reads the generator's rows, raw and decoded, on both paths") {
        const QwenFormat format;
        RowReader reader(file(), format, Config{.decode_readers = 2, .batch_readers = 2});
        const int layer = q()["layer"].get<int>();
        const auto list = ids();
        for (const Path path : {Path::Decode, Path::Batch}) {
            std::vector<std::byte> raw(list.size() * kBytes);
            CHECK(reader.read(layer, list, path, raw) == 8);
            std::vector<bfloat16> values(list.size() * kValues);
            reader.issue(0, layer, list, path, std::span<bfloat16>(values));
            CHECK(reader.wait(0) == 8);
            for (std::size_t i = 0; i < list.size(); ++i) {
                CAPTURE(i);
                CHECK(std::memcmp(raw.data() + i * kBytes, stored().data() + list[i] * kBytes, kBytes) == 0);
                const auto want = std::span(decoded()).subspan(list[i] * kValues, kValues);
                CHECK(
                    bits(std::span(values).subspan(i * kValues, kValues)) ==
                    std::vector<std::uint16_t>(want.begin(), want.end()));
            }
        }
    }

    TEST_CASE("qwen4 engram: a RowFormat other than the file's is refused naming both") {
        const DeepSeekFormat deepseek;
        check_refused([&] { RowReader(file(), deepseek, Config{}); }, "q8_0", "e4m3");
        const QwenFormat qwen;
        const EngramFile v1 = EngramFile::open(fixtures() / record()["engram"]["file"].get<std::string>());
        check_refused([&] { RowReader(v1, qwen, Config{}); }, "e4m3", "q8_0");
    }

    TEST_CASE("qwen4 engram: a Lookup of Qwen's format reads the policy's rows; DeepSeek's format is refused") {
        const QwenFormat qwen;
        const Stub policy(qwen);
        ttiom::engram::Lookup lookup(file(), policy, Config{.decode_readers = 1, .batch_readers = 1});
        const std::vector<std::int32_t> tokens{1};
        lookup.begin(ttiom::dense::Step{ttiom::dense::Mode::Prefill, tokens, 0, ttiom::dense::Logits::None});
        const auto got = lookup.wait(q()["layer"].get<int>());
        REQUIRE(got.size() == 16 * kValues);
        CHECK(bits(got) == std::vector<std::uint16_t>(decoded().begin(), decoded().begin() + 16 * kValues));

        const DeepSeekFormat deepseek;
        const Stub other(deepseek);
        check_refused([&] { ttiom::engram::Lookup(file(), other, Config{}); }, "q8_0", "e4m3");
    }
}

// On Qwen's real Model Directory: model_qwen4_engram's sample of engram_sample.py.
TEST_SUITE("model") {
    TEST_CASE("qwen4 engram: 4,096 sampled rows of the real file decode to rtn's rows bit for bit") {
        const auto dir = ttiom::test::require_path("TTIOM_QWEN4_MODEL_DIR");
        if (!std::filesystem::exists(dir / "engram.gguf")) {
            std::cerr << "skipped: no " << (dir / "engram.gguf").string()
                      << "; ttiom-convert build writes it (python/tests/qwen4/convert/test_model.py)\n";
            std::exit(77);
        }
        const std::filesystem::path sample = TTIOM_QWEN4_ENGRAM_SAMPLE;
        const auto id_bytes = read_file(sample / "ids.u32");
        std::vector<std::uint32_t> list(id_bytes.size() / 4);
        std::memcpy(list.data(), id_bytes.data(), id_bytes.size());
        REQUIRE(list.size() == 4096);
        const auto want_bytes = read_file(sample / "rows.bf16");
        REQUIRE(want_bytes.size() == list.size() * kValues * 2);

        const EngramFile real = EngramFile::open(dir / "engram.gguf");
        CHECK(real.version() == 2);
        CHECK(real.layers().size() == 1);
        const int layer = real.layers()[0];
        CHECK(real.rows(layer) == 160'003'584);
        const QwenFormat format;
        RowReader reader(real, format, Config{});
        std::vector<bfloat16> values(list.size() * kValues);
        reader.issue(0, layer, list, Path::Batch, std::span<bfloat16>(values));
        reader.wait(0);
        CHECK(std::memcmp(values.data(), want_bytes.data(), want_bytes.size()) == 0);
    }
}
