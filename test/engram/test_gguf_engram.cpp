// SPDX-License-Identifier: Apache-2.0

// engram_gguf_host: direct Engram reader over portable GGUF shards (single-file and multi-shard).

#include <doctest/doctest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "../host/alloc_hook.hpp"
#include "gguf_writer.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/gguf_set.hpp"

using namespace ttiom::engram;
using ttiom::GgufSet;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::test::GgufWriter;

namespace {

struct TempDir {
    std::filesystem::path path;

    explicit TempDir(std::string_view tag) {
        const char* fast = std::getenv("TTIOM_TEST_TMP_DIR");
        const std::filesystem::path base =
            (fast != nullptr && fast[0] != '\0') ? std::filesystem::path(fast) : std::filesystem::temp_directory_path();
        static std::uint64_t seq = 0;
        const std::string name =
            "engram-gguf-" + std::to_string(::getpid()) + "-" + std::to_string(++seq) + "-" + std::string(tag);
        path = base / name;
        std::filesystem::create_directories(path);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

template <class T>
std::vector<std::byte> to_bytes(std::span<const T> values) {
    std::vector<std::byte> out(values.size() * sizeof(T));
    if (!out.empty()) {
        std::memcpy(out.data(), values.data(), out.size());
    }
    return out;
}

template <typename E, typename F>
bool throws_naming(F&& f, std::string_view what) {
    try {
        f();
    } catch (const E& e) {
        INFO(e.what());
        return std::string_view(e.what()).find(what) != std::string_view::npos;
    }
    return false;
}

struct SyntheticSpec {
    bool present = true;
    bool emit_present = true;
    std::vector<std::int32_t> layer_ids = {1, 14};
    std::vector<std::int32_t> num_embeddings = {64, 80};
    std::uint32_t head_dim = 256;
    std::uint32_t n_heads = 8;
    std::uint32_t max_ngram_size = 4;
    std::uint32_t pad_token_id = 2;
    std::uint32_t vocab = 32;
    bool emit_token_map = true;
    bool emit_primes = true;
    bool emit_offsets = true;
    bool emit_multipliers = true;
    bool emit_embed_tables = true;
    ttiom::gguf::Type embed_type = ttiom::gguf::Type::I8;
    std::uint64_t embed_width = kRowBytes;
    ttiom::gguf::Type primes_type = ttiom::gguf::Type::I64;
    bool bad_prime = false;
    bool multi_shard = false;
};

struct SyntheticData {
    std::vector<std::int32_t> token_map;
    std::vector<std::int64_t> primes;
    std::vector<std::int64_t> offsets;
    std::vector<std::int64_t> multipliers;
    std::vector<std::vector<std::byte>> tables;
    std::filesystem::path entry_path;
};

// Deterministic row bytes: 256 E4M3 values + 8 valid E8M0 scales (127 = 2^0, 128 = 2^1, etc.).
std::vector<std::byte> make_table_bytes(int layer, std::uint64_t rows, std::uint64_t width) {
    std::vector<std::byte> bytes(rows * width);
    for (std::uint64_t r = 0; r < rows; ++r) {
        std::byte* row = bytes.data() + r * width;
        for (std::uint64_t c = 0; c < width; ++c) {
            if (c < 256) {
                // Avoid E4M3 NaN (0x7F, 0xFF) so values are finite and distinct per (layer, r, c).
                const std::uint64_t mix = r * 37U + c * 13U + static_cast<std::uint64_t>(layer) * 7U;
                auto v = static_cast<std::uint8_t>(mix & 0x7EU);
                if (((r + c) & 1U) != 0U) {
                    v |= 0x80U;
                }
                row[c] = static_cast<std::byte>(v);
            } else {
                // Valid E8M0 scale in [120, 134].
                row[c] = static_cast<std::byte>(120U + ((r + c + static_cast<std::uint64_t>(layer)) % 15U));
            }
        }
    }
    return bytes;
}

void add_minimal_model_base(GgufWriter& w) {
    w.set_alignment(4096);
    w.add_string("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", 1);
    w.add_u32("deepseek41.expert_count", 1);
    w.add_u32("deepseek41.embedding_length", 32);
    w.add_u32("deepseek41.expert_feed_forward_length", 32);
    w.add_tensor("blk.0.ffn_gate_exps.weight", ttiom::gguf::Type::MXFP4, {32, 32, 1});
    w.add_tensor("blk.0.ffn_up_exps.weight", ttiom::gguf::Type::MXFP4, {32, 32, 1});
    w.add_tensor("blk.0.ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {32, 32, 1});
}

SyntheticData write_synthetic(const std::filesystem::path& dir, const SyntheticSpec& spec) {
    SyntheticData data;
    data.token_map.resize(spec.vocab);
    for (std::uint32_t i = 0; i < spec.vocab; ++i) {
        data.token_map[i] = static_cast<std::int32_t>(i * 3 + 1);
    }

    const std::size_t n_tables = spec.layer_ids.size();
    data.primes.resize(n_tables * kColumns);
    data.offsets.resize(n_tables * kColumns);
    data.multipliers.resize(n_tables * kMultipliers);
    for (std::size_t t = 0; t < n_tables; ++t) {
        const std::int64_t rows = t < spec.num_embeddings.size() ? spec.num_embeddings[t] : 64;
        for (int c = 0; c < kColumns; ++c) {
            const std::int64_t p =
                (spec.bad_prime && t == 0 && c == 0) ? 1 : std::max<std::int64_t>(2, rows / 2 - (c % 5));
            const std::int64_t off = std::min<std::int64_t>(c % 7, std::max<std::int64_t>(0, rows - p));
            data.primes[t * kColumns + static_cast<std::size_t>(c)] = p;
            data.offsets[t * kColumns + static_cast<std::size_t>(c)] = off;
        }
        for (int m = 0; m < kMultipliers; ++m) {
            data.multipliers[t * kMultipliers + static_cast<std::size_t>(m)] =
                static_cast<std::int64_t>(1000003LL * (m + 1) + static_cast<std::int64_t>(t) * 97LL);
        }
        if (rows > 0) {
            data.tables.push_back(
                make_table_bytes(spec.layer_ids[t], static_cast<std::uint64_t>(rows), spec.embed_width));
        }
    }

    auto add_engram_meta = [&](GgufWriter& w) {
        if (spec.emit_present) {
            w.add_bool("deepseek41.engram.present", spec.present);
        }
        w.add_i32_array("deepseek41.engram.layer_ids", spec.layer_ids);
        w.add_i32_array("deepseek41.engram.num_embeddings", spec.num_embeddings);
        w.add_u32("deepseek41.engram_head_dim", spec.head_dim);
        w.add_u32("deepseek41.engram_n_heads", spec.n_heads);
        w.add_u32("deepseek41.engram_max_ngram_size", spec.max_ngram_size);
        w.add_u32("deepseek41.engram_pad_token_id", spec.pad_token_id);
    };

    auto add_hash_tensors = [&](GgufWriter& w) {
        if (spec.emit_token_map) {
            w.add_tensor(
                "engram_token_map.weight",
                ttiom::gguf::Type::I32,
                {spec.vocab},
                to_bytes<std::int32_t>(data.token_map));
        }
        if (spec.emit_primes) {
            if (spec.primes_type == ttiom::gguf::Type::I64) {
                w.add_tensor(
                    "engram_primes.weight",
                    ttiom::gguf::Type::I64,
                    {kColumns, n_tables},
                    to_bytes<std::int64_t>(data.primes));
            } else {
                w.add_tensor("engram_primes.weight", spec.primes_type, {kColumns, n_tables});
            }
        }
        if (spec.emit_offsets) {
            w.add_tensor(
                "engram_offsets.weight",
                ttiom::gguf::Type::I64,
                {kColumns, n_tables},
                to_bytes<std::int64_t>(data.offsets));
        }
        if (spec.emit_multipliers) {
            w.add_tensor(
                "engram_multipliers.weight",
                ttiom::gguf::Type::I64,
                {kMultipliers, n_tables},
                to_bytes<std::int64_t>(data.multipliers));
        }
    };

    if (!spec.multi_shard) {
        GgufWriter w;
        add_minimal_model_base(w);
        add_engram_meta(w);
        add_hash_tensors(w);
        if (spec.emit_embed_tables) {
            for (std::size_t t = 0; t < n_tables; ++t) {
                const auto rows = static_cast<std::uint64_t>(std::max(1, spec.num_embeddings[t]));
                const std::string name = "blk." + std::to_string(spec.layer_ids[t]) + ".engram_embed.weight";
                if (spec.embed_type == ttiom::gguf::Type::I8) {
                    w.add_tensor(name, spec.embed_type, {spec.embed_width, rows}, data.tables[t]);
                } else {
                    w.add_tensor(name, spec.embed_type, {spec.embed_width, rows});
                }
            }
        }
        data.entry_path = dir / "model.gguf";
        w.write(data.entry_path);
        return data;
    }

    // 3-shard layout: shard 0 has model base + metadata + hash tensors; shard 1 has table 0; shard 2 has table 1.
    const std::uint16_t shard_count = 3;
    std::int32_t total_tensors = 3;  // 3 expert tensors
    total_tensors += spec.emit_token_map + spec.emit_primes + spec.emit_offsets + spec.emit_multipliers;
    if (spec.emit_embed_tables) {
        total_tensors += static_cast<std::int32_t>(n_tables);
    }

    auto shard_path = [&](std::uint16_t s) {
        return dir / std::format("model-{:05d}-of-{:05d}.gguf", s + 1, shard_count);
    };

    GgufWriter s0;
    add_minimal_model_base(s0);
    s0.add_u16("split.no", 0);
    s0.add_u16("split.count", shard_count);
    s0.add_i32("split.tensors.count", total_tensors);
    add_engram_meta(s0);
    add_hash_tensors(s0);
    s0.write(shard_path(0));

    for (std::uint16_t s = 1; s < shard_count; ++s) {
        GgufWriter sw;
        sw.set_alignment(4096);
        sw.add_u16("split.no", s);
        sw.add_u16("split.count", shard_count);
        sw.add_i32("split.tensors.count", total_tensors);
        const std::size_t t = s - 1;
        if (spec.emit_embed_tables && t < n_tables) {
            const auto rows = static_cast<std::uint64_t>(std::max(1, spec.num_embeddings[t]));
            const std::string name = "blk." + std::to_string(spec.layer_ids[t]) + ".engram_embed.weight";
            if (spec.embed_type == ttiom::gguf::Type::I8) {
                sw.add_tensor(name, spec.embed_type, {spec.embed_width, rows}, data.tables[t]);
            } else {
                sw.add_tensor(name, spec.embed_type, {spec.embed_width, rows});
            }
        }
        sw.write(shard_path(s));
    }

    data.entry_path = shard_path(0);
    return data;
}

}  // namespace

TEST_CASE("HashTables::from and HashPolicy::open load single-file and multi-shard GgufSet") {
    for (bool multi : {false, true}) {
        CAPTURE(multi);
        TempDir tmp(multi ? "policy-multi" : "policy-single");
        SyntheticSpec spec;
        spec.multi_shard = multi;
        const auto data = write_synthetic(tmp.path, spec);

        const GgufSet set(data.entry_path);
        const HashTables ht = HashTables::from(set);
        CHECK(ht.token_map == data.token_map);
        CHECK(ht.pad_id == data.token_map[spec.pad_token_id]);
        for (int t = 0; t < kEngramLayers; ++t) {
            CHECK(ht.tables[t].layer == spec.layer_ids[t]);
            CHECK(ht.tables[t].rows == static_cast<std::uint64_t>(spec.num_embeddings[t]));
            for (int c = 0; c < kColumns; ++c) {
                CHECK(ht.tables[t].primes[c] == data.primes[static_cast<std::size_t>(t) * kColumns + c]);
                CHECK(ht.tables[t].offsets[c] == data.offsets[static_cast<std::size_t>(t) * kColumns + c]);
            }
            for (int m = 0; m < kMultipliers; ++m) {
                CHECK(ht.tables[t].multipliers[m] == data.multipliers[static_cast<std::size_t>(t) * kMultipliers + m]);
            }
        }

        const auto policy = HashPolicy::open(set);
        REQUIRE(policy != nullptr);
        CHECK(policy->vocab() == static_cast<std::int32_t>(spec.vocab));
        CHECK(policy->layers() == kEngramLayers);
        std::array<std::uint32_t, kColumns> ids{};
        policy->rows(0, {}, 5, ids);
        for (std::uint32_t id : ids) {
            CHECK(id < static_cast<std::uint32_t>(spec.num_embeddings[0]));
        }
    }
}

TEST_CASE("HashTables::from rejects invalid GgufSet metadata, tensors, and hash params") {
    SUBCASE("missing engram.present") {
        TempDir tmp("no-present");
        SyntheticSpec spec;
        spec.emit_present = false;
        const auto data = write_synthetic(tmp.path, spec);
        const GgufSet set(data.entry_path);
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashTables::from(set); }, "deepseek41.engram.present"));
    }

    SUBCASE("engram.present is false") {
        TempDir tmp("present-false");
        SyntheticSpec spec;
        spec.present = false;
        const auto data = write_synthetic(tmp.path, spec);
        const GgufSet set(data.entry_path);
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashTables::from(set); }, "deepseek41.engram.present"));
    }

    SUBCASE("duplicate layer_ids") {
        TempDir tmp("dup-layers");
        SyntheticSpec spec;
        spec.layer_ids = {1, 1};
        spec.emit_embed_tables = false;
        const auto data = write_synthetic(tmp.path, spec);
        const GgufSet set(data.entry_path);
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashTables::from(set); }, "deepseek41.engram.layer_ids"));
    }

    SUBCASE("wrong engram_head_dim") {
        TempDir tmp("bad-head-dim");
        SyntheticSpec spec;
        spec.head_dim = 128;
        const auto data = write_synthetic(tmp.path, spec);
        const GgufSet set(data.entry_path);
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashTables::from(set); }, "deepseek41.engram_head_dim"));
    }

    SUBCASE("pad_token_id out of range") {
        TempDir tmp("bad-pad");
        SyntheticSpec spec;
        spec.pad_token_id = spec.vocab;
        const auto data = write_synthetic(tmp.path, spec);
        const GgufSet set(data.entry_path);
        CHECK(
            throws_naming<std::runtime_error>([&] { (void)HashTables::from(set); }, "deepseek41.engram_pad_token_id"));
    }

    SUBCASE("missing hash tensor") {
        TempDir tmp("no-primes");
        SyntheticSpec spec;
        spec.emit_primes = false;
        const auto data = write_synthetic(tmp.path, spec);
        const GgufSet set(data.entry_path);
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashTables::from(set); }, "engram_primes.weight"));
    }

    SUBCASE("wrong hash tensor dtype") {
        TempDir tmp("bad-primes-type");
        SyntheticSpec spec;
        spec.primes_type = ttiom::gguf::Type::I32;
        const auto data = write_synthetic(tmp.path, spec);
        const GgufSet set(data.entry_path);
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashTables::from(set); }, "engram_primes.weight"));
    }

    SUBCASE("wrong embed table dtype") {
        TempDir tmp("bad-embed-type");
        SyntheticSpec spec;
        spec.embed_type = ttiom::gguf::Type::F32;
        const auto data = write_synthetic(tmp.path, spec);
        const GgufSet set(data.entry_path);
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashTables::from(set); }, "blk.1.engram_embed.weight"));
        CHECK(throws_naming<std::runtime_error>([&] { (void)RowReader(set, Config{}); }, "blk.1.engram_embed.weight"));
    }

    SUBCASE("wrong embed table row width") {
        TempDir tmp("bad-embed-width");
        SyntheticSpec spec;
        spec.embed_width = 256;
        const auto data = write_synthetic(tmp.path, spec);
        const GgufSet set(data.entry_path);
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashTables::from(set); }, "blk.1.engram_embed.weight"));
        CHECK(throws_naming<std::runtime_error>([&] { (void)RowReader(set, Config{}); }, "blk.1.engram_embed.weight"));
    }

    SUBCASE("invalid hash params caught by HashTables::validate") {
        TempDir tmp("bad-prime");
        SyntheticSpec spec;
        spec.bad_prime = true;
        const auto data = write_synthetic(tmp.path, spec);
        const GgufSet set(data.entry_path);
        CHECK(throws_naming<std::runtime_error>([&] { (void)HashTables::from(set); }, "prime 1"));
    }
}

TEST_CASE("RowReader over GgufSet reads unpadded rows across 4 KiB boundaries and multiple shards") {
    for (bool multi : {false, true}) {
        CAPTURE(multi);
        TempDir tmp(multi ? "reader-multi" : "reader-single");
        SyntheticSpec spec;
        spec.multi_shard = multi;
        const auto data = write_synthetic(tmp.path, spec);

        const GgufSet set(data.entry_path);
        Config cfg;
        cfg.decode_readers = 2;
        cfg.batch_readers = 4;
        RowReader reader(set, cfg);
        reader.reserve(64);

        // Include rows straddling 4 KiB page boundaries (15*264=3960..4224, 31*264=8184..8448) and duplicates.
        const std::vector<std::uint32_t> ids = {0, 15, 16, 31, 15, 63, 0, 47};
        for (std::size_t t = 0; t < spec.layer_ids.size(); ++t) {
            const int layer = spec.layer_ids[t];
            std::vector<std::byte> raw(ids.size() * kRowBytes);
            const std::size_t distinct = reader.read(layer, ids, Path::Decode, raw);
            CHECK(distinct == 6);
            for (std::size_t i = 0; i < ids.size(); ++i) {
                const auto expected = std::span(data.tables[t]).subspan(ids[i] * kRowBytes, kRowBytes);
                const auto got = std::span(raw).subspan(i * kRowBytes, kRowBytes);
                CHECK(std::ranges::equal(got, expected));
            }

            // Also verify dequantized Path::Batch output against dequantize_e4m3 oracle.
            std::vector<bfloat16> decoded(ids.size() * kRowValues);
            const std::size_t issued_distinct = reader.issue(0, layer, ids, Path::Batch, decoded);
            CHECK(issued_distinct == 6);
            CHECK(reader.wait(0) == 6);
            std::vector<bfloat16> expected_bf16(kRowValues);
            for (std::size_t i = 0; i < ids.size(); ++i) {
                dequantize_e4m3(std::span(data.tables[t]).subspan(ids[i] * kRowBytes, kRowBytes), expected_bf16);
                const auto got = std::span(decoded).subspan(i * kRowValues, kRowValues);
                for (std::size_t v = 0; v < kRowValues; ++v) {
                    CHECK(std::bit_cast<std::uint16_t>(got[v]) == std::bit_cast<std::uint16_t>(expected_bf16[v]));
                }
            }
        }
    }
}

TEST_CASE("RowReader over GgufSet reports out-of-range layer/row and truncated shard short reads") {
    TempDir tmp("reader-errors");
    SyntheticSpec spec;
    spec.multi_shard = true;
    const auto data = write_synthetic(tmp.path, spec);

    const GgufSet set(data.entry_path);
    Config cfg;
    cfg.decode_readers = 1;
    cfg.batch_readers = 1;
    RowReader reader(set, cfg);

    std::vector<std::byte> buf(kRowBytes);
    const std::array<std::uint32_t, 1> row0 = {0};
    const std::array<std::uint32_t, 1> row_oob = {static_cast<std::uint32_t>(spec.num_embeddings[0])};
    CHECK(throws_naming<std::out_of_range>([&] { reader.read(99, row0, Path::Decode, buf); }, "99"));
    CHECK(throws_naming<std::out_of_range>([&] { reader.read(1, row_oob, Path::Decode, buf); }, "64"));

    // Truncate shard 2 (layer 14) mid-row 10 and verify short-read error names shard, layer, and row.
    const auto found = set.find("blk.14.engram_embed.weight");
    REQUIRE(found.has_value());
    const auto& shard_path = set.shard_paths()[found->shard];
    std::filesystem::resize_file(shard_path, found->info->offset + 10 * kRowBytes + 100);

    const std::array<std::uint32_t, 1> row10 = {10};
    CHECK(throws_naming<std::runtime_error>(
        [&] { reader.read(14, row10, Path::Decode, buf); }, shard_path.filename().string()));
    CHECK(throws_naming<std::runtime_error>([&] { reader.read(14, row10, Path::Decode, buf); }, "layer 14 row 10"));
}

namespace {

// Oracle: compute expected [tokens, kTokenValues] bf16 rows for one Engram table index t using SessionHashers and
// dequantize_e4m3 over the raw synthetic table bytes.
std::vector<bfloat16> oracle_rows(
    const HashPolicy& policy,
    std::span<const std::uint32_t> step_ids,
    int table_index,
    std::span<const std::byte> table_bytes,
    std::size_t n_tokens) {
    std::vector<bfloat16> out(n_tokens * kTokenValues);
    const std::size_t layers = static_cast<std::size_t>(policy.layers());
    for (std::size_t r = 0; r < n_tokens; ++r) {
        for (int c = 0; c < kColumns; ++c) {
            const std::uint32_t id = step_ids[(r * layers + static_cast<std::size_t>(table_index)) * kColumns + c];
            const auto raw = table_bytes.subspan(id * kRowBytes, kRowBytes);
            const auto dst =
                std::span(out).subspan(r * kTokenValues + static_cast<std::size_t>(c) * kRowValues, kRowValues);
            dequantize_e4m3(raw, dst);
        }
    }
    return out;
}

void check_bf16_bitwise_equal(std::span<const bfloat16> got, std::span<const bfloat16> expected) {
    REQUIRE(got.size() == expected.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        CHECK(std::bit_cast<std::uint16_t>(got[i]) == std::bit_cast<std::uint16_t>(expected[i]));
    }
}

std::size_t count_distinct_ids(std::span<const std::uint32_t> step_ids, std::size_t n_tokens, int n_layers) {
    std::size_t total = 0;
    for (int t = 0; t < n_layers; ++t) {
        std::set<std::uint32_t> uniq;
        for (std::size_t r = 0; r < n_tokens; ++r) {
            for (int c = 0; c < kColumns; ++c) {
                const std::size_t idx =
                    (r * static_cast<std::size_t>(n_layers) + static_cast<std::size_t>(t)) * kColumns + c;
                uniq.insert(step_ids[idx]);
            }
        }
        total += uniq.size();
    }
    return total;
}

}  // namespace

TEST_CASE("Lookup and EngramStage over GgufSet match oracle across Decode, Prefill, Score, and multi-session") {
    for (bool multi : {false, true}) {
        CAPTURE(multi);
        TempDir tmp(multi ? "lookup-multi" : "lookup-single");
        SyntheticSpec spec;
        spec.multi_shard = multi;
        const auto data = write_synthetic(tmp.path, spec);

        const GgufSet set(data.entry_path);
        const auto policy = HashPolicy::open(set);
        Config cfg;
        cfg.decode_readers = 2;
        cfg.batch_readers = 4;
        Lookup lookup(set, *policy, cfg);
        SessionHashers ref_hashers(*policy);

        auto verify_step = [&](const Step& step) {
            const auto expected_ids = ref_hashers.hash(step);
            lookup.begin(step);
            for (int t = 0; t < kEngramLayers; ++t) {
                const int layer = spec.layer_ids[t];
                const auto got = lookup.wait(layer);
                const auto exp = oracle_rows(*policy, expected_ids, t, data.tables[t], step.tokens.size());
                check_bf16_bitwise_equal(got, exp);
            }
            CHECK(lookup.timings().rows == step.tokens.size() * kEngramLayers * kColumns);
            CHECK(lookup.timings().unique_rows == count_distinct_ids(expected_ids, step.tokens.size(), kEngramLayers));
        };

        // Prefill then Decode steps.
        const std::vector<std::int32_t> prompt = {1, 5, 9, 13, 17, 21};
        verify_step(Step{Mode::Prefill, prompt, 0, Logits::None});
        const std::array<std::int32_t, 1> dec1 = {25};
        verify_step(Step{Mode::Decode, dec1, 6, Logits::None});
        const std::array<std::int32_t, 1> dec2 = {3};
        verify_step(Step{Mode::Decode, dec2, 7, Logits::None});

        // Score step after reset.
        lookup.reset(0);
        ref_hashers.reset(0);
        const std::vector<std::int32_t> score_toks = {4, 8, 12, 16};
        verify_step(Step{Mode::Score, score_toks, 0, Logits::None});

        // Seeded resume + multi-session step (Session 0 resumed at pos 5, Session 1 starting at pos 0).
        const std::array<std::int32_t, 3> tail = {2, 6, 10};
        lookup.seed(0, 5, tail);
        ref_hashers.seed(0, 5, tail);
        lookup.reset(1);
        ref_hashers.reset(1);

        const std::vector<std::int32_t> ms_tokens = {14, 18, 7, 11};
        const std::vector<std::int32_t> ms_sessions = {0, 0, 1, 1};
        const std::vector<std::int64_t> ms_positions = {5, 6, 0, 1};
        const std::vector<Mode> ms_modes = {Mode::Prefill, Mode::Prefill, Mode::Prefill, Mode::Prefill};
        verify_step(Step{
            .mode = Mode::Prefill,
            .tokens = ms_tokens,
            .start_pos = 5,
            .logits = Logits::None,
            .sessions = ms_sessions,
            .positions = ms_positions,
            .modes = ms_modes});

        // EngramStage over GgufSet wires owned Lookup cleanly.
        EngramStage stage(set, *policy, cfg);
        stage.reset(0);
        stage.begin(Step{Mode::Prefill, prompt, 0, Logits::None});
        CHECK(stage.timings().rows == prompt.size() * kEngramLayers * kColumns);
        stage.seed(0, 5, tail);
        stage.begin(Step{Mode::Decode, dec1, 5, Logits::None});
        CHECK(stage.timings().rows == kEngramLayers * kColumns);
    }
}

TEST_CASE("Lookup over GgufSet rejects mismatched policy layers") {
    TempDir tmp("lookup-mismatch");
    SyntheticSpec spec;
    const auto data = write_synthetic(tmp.path, spec);
    const GgufSet set(data.entry_path);

    HashTables wrong = HashTables::from(set);
    wrong.tables[1].layer = 99;
    const HashPolicy bad_policy(std::move(wrong));

    Config cfg;
    cfg.decode_readers = 1;
    cfg.batch_readers = 1;
    CHECK(throws_naming<std::invalid_argument>([&] { (void)Lookup(set, bad_policy, cfg); }, "99"));
}

TEST_CASE("Lookup over GgufSet performs zero heap allocations in steady-state begin and wait") {
    TempDir tmp("lookup-noalloc");
    SyntheticSpec spec;
    spec.multi_shard = true;
    const auto data = write_synthetic(tmp.path, spec);

    const GgufSet set(data.entry_path);
    const auto policy = HashPolicy::open(set);
    Config cfg;
    cfg.decode_readers = 2;
    cfg.batch_readers = 4;
    Lookup lookup(set, *policy, cfg);
    lookup.reserve(16);

    const std::vector<std::int32_t> prefill = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::array<std::int32_t, 1> decode = {9};

    // Warm up once before counting.
    lookup.begin(Step{Mode::Prefill, prefill, 0, Logits::None});
    (void)lookup.wait(1);
    (void)lookup.wait(14);

    ttiom::test::host::start_counting_allocations();
    lookup.begin(Step{Mode::Decode, decode, 8, Logits::None});
    (void)lookup.wait(1);
    (void)lookup.wait(14);
    lookup.begin(Step{Mode::Prefill, prefill, 0, Logits::None});
    (void)lookup.wait(1);
    (void)lookup.wait(14);
    const std::size_t allocs = ttiom::test::host::stop_counting_allocations();
    CHECK(allocs == 0);
}
