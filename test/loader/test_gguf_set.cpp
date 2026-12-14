// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf_writer.hpp"
#include "loader_test.hpp"
#include "ttiom/loader/error.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace fs = std::filesystem;
using ttiom::GgufSet;
using ttiom::LoadError;
using ttiom::Matrix;
using ttiom::gguf::Type;
using ttiom::test::GgufWriter;

namespace {

struct MiniModelSpec {
    std::uint32_t layers = 2;
    std::uint32_t experts = 3;
    std::uint32_t hidden = 256;
    std::uint32_t intermediate = 256;
    Type gate_type = Type::MXFP4;
    Type up_type = Type::MXFP4;
    Type down_type = Type::MXFP4;
    std::uint32_t alignment = 4096;
    bool emit_alignment = true;
};

void add_arch_metadata(GgufWriter& w, const MiniModelSpec& spec, const std::string& arch = "deepseek41") {
    if (spec.emit_alignment) {
        w.set_alignment(spec.alignment);
    }
    w.add_string("general.architecture", arch);
    w.add_u32("deepseek41.block_count", spec.layers);
    w.add_u32("deepseek41.expert_count", spec.experts);
    w.add_u32("deepseek41.embedding_length", spec.hidden);
    w.add_u32("deepseek41.expert_feed_forward_length", spec.intermediate);
}

// Writes a single-file GGUF with dense, embedding, expert, and Engram tensors.
fs::path write_single(const fs::path& path, const MiniModelSpec& spec, bool with_split_one = false) {
    GgufWriter w;
    add_arch_metadata(w, spec);
    if (with_split_one) {
        w.add_u16("split.no", 0);
        w.add_u16("split.count", 1);
    }
    w.add_tensor("token_embd.weight", Type::BF16, {spec.hidden, 8});
    w.add_tensor("blk.0.attn_norm.weight", Type::F32, {spec.hidden});
    w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
    for (std::uint32_t l = 0; l < spec.layers; ++l) {
        const auto pfx = "blk." + std::to_string(l) + ".";
        w.add_tensor(pfx + "ffn_gate_exps.weight", spec.gate_type, {spec.hidden, spec.intermediate, spec.experts});
        w.add_tensor(pfx + "ffn_up_exps.weight", spec.up_type, {spec.hidden, spec.intermediate, spec.experts});
        w.add_tensor(pfx + "ffn_down_exps.weight", spec.down_type, {spec.intermediate, spec.hidden, spec.experts});
    }
    w.write(path);
    return path;
}

// Writes a 3-shard split.* GGUF set under dir with prefix `name`.
std::vector<fs::path> write_sharded(const fs::path& dir, const std::string& prefix, const MiniModelSpec& spec) {
    const std::uint16_t count = 3;
    const std::int32_t total_tensors = static_cast<std::int32_t>(3 + 3 * spec.layers);
    std::vector<fs::path> paths;
    for (std::uint16_t s = 0; s < count; ++s) {
        paths.push_back(dir / std::format("{}-{:05d}-of-{:05d}.gguf", prefix, s + 1, count));
    }

    // Shard 0: metadata + dense/embedding + layer 0 gate/up
    {
        GgufWriter w;
        add_arch_metadata(w, spec);
        w.add_u16("split.no", 0);
        w.add_u16("split.count", count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor("token_embd.weight", Type::BF16, {spec.hidden, 8});
        w.add_tensor("blk.0.attn_norm.weight", Type::F32, {spec.hidden});
        w.add_tensor("blk.0.ffn_gate_exps.weight", spec.gate_type, {spec.hidden, spec.intermediate, spec.experts});
        w.add_tensor("blk.0.ffn_up_exps.weight", spec.up_type, {spec.hidden, spec.intermediate, spec.experts});
        w.write(paths[0]);
    }
    // Shard 1: remaining expert tensors
    {
        GgufWriter w;
        if (spec.emit_alignment) {
            w.set_alignment(spec.alignment);
        }
        w.add_u16("split.no", 1);
        w.add_u16("split.count", count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor("blk.0.ffn_down_exps.weight", spec.down_type, {spec.intermediate, spec.hidden, spec.experts});
        for (std::uint32_t l = 1; l < spec.layers; ++l) {
            const auto pfx = "blk." + std::to_string(l) + ".";
            w.add_tensor(pfx + "ffn_gate_exps.weight", spec.gate_type, {spec.hidden, spec.intermediate, spec.experts});
            w.add_tensor(pfx + "ffn_up_exps.weight", spec.up_type, {spec.hidden, spec.intermediate, spec.experts});
            w.add_tensor(pfx + "ffn_down_exps.weight", spec.down_type, {spec.intermediate, spec.hidden, spec.experts});
        }
        w.write(paths[1]);
    }
    // Shard 2: Engram table
    {
        GgufWriter w;
        if (spec.emit_alignment) {
            w.set_alignment(spec.alignment);
        }
        w.add_u16("split.no", 2);
        w.add_u16("split.count", count);
        w.add_i32("split.tensors.count", total_tensors);
        w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
        w.write(paths[2]);
    }
    return paths;
}

template <class Fn>
void check_load_error(Fn&& fn, std::string_view needle) {
    try {
        fn();
        FAIL("expected LoadError containing '" << needle << "'");
    } catch (const LoadError& e) {
        const std::string what = e.what();
        CHECK_MESSAGE(what.find(needle) != std::string::npos, "'" << needle << "' not in: " << what);
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("gguf_set: opens single-file GGUF without split keys and with split.count == 1") {
        const fs::path dir = ttiom::test::loader::scratch_dir() / "gguf_set_single";
        const MiniModelSpec spec{};
        for (bool with_split_one : {false, true}) {
            CAPTURE(with_split_one);
            const fs::path p =
                write_single(dir / (with_split_one ? "split1.gguf" : "single.gguf"), spec, with_split_one);
            const GgufSet set(p);
            CHECK(set.shard_count() == 1);
            REQUIRE(set.shard_paths().size() == 1);
            CHECK(set.shard_paths()[0] == p);
            CHECK(set.metadata().get<std::string>("general.architecture") == "deepseek41");
            CHECK(set.layers() == 2);
            CHECK(set.experts() == 3);
            CHECK(set.hidden_size() == 256);
            CHECK(set.intermediate_size() == 256);
            CHECK(set.find("token_embd.weight").has_value());
            CHECK(set.find("blk.0.attn_norm.weight").has_value());
            CHECK(set.find("blk.1.engram_embed.weight").has_value());
            CHECK_FALSE(set.find("no.such.tensor").has_value());
        }
    }

    TEST_CASE("gguf_set: opens multi-shard split.* set from any shard path and locates tensors across shards") {
        const fs::path dir = ttiom::test::loader::scratch_dir() / "gguf_set_sharded";
        const MiniModelSpec spec{
            .layers = 2,
            .experts = 3,
            .hidden = 256,
            .intermediate = 256,
            .gate_type = Type::MXFP4,
            .up_type = Type::Q4_K,
            .down_type = Type::IQ2_XS,
        };
        const auto paths = write_sharded(dir, "ds41-test", spec);

        for (std::uint32_t start = 0; start < 3; ++start) {
            CAPTURE(start);
            const GgufSet set(paths[start]);
            CHECK(set.shard_count() == 3);
            REQUIRE(set.shard_paths().size() == 3);
            for (std::uint32_t s = 0; s < 3; ++s) {
                CHECK(set.shard_paths()[s] == paths[s]);
                CHECK(set.shard_header(s).path() == paths[s]);
                CHECK(set.reader(s).path() == paths[s]);
            }
            CHECK_THROWS_AS(set.shard_header(3), std::out_of_range);
            CHECK_THROWS_AS(set.reader(3), std::out_of_range);

            const auto embd = set.find("token_embd.weight");
            REQUIRE(embd.has_value());
            CHECK(embd->shard == 0);
            const auto down0 = set.find("blk.0.ffn_down_exps.weight");
            REQUIRE(down0.has_value());
            CHECK(down0->shard == 1);
            const auto engram = set.find("blk.1.engram_embed.weight");
            REQUIRE(engram.has_value());
            CHECK(engram->shard == 2);

            // Verify expert_slice formula: ne[1] * (ne[0] / block_elems * block_bytes)
            // MXFP4: {32, 17} => 256 * (256 / 32 * 17) = 34,816 B
            // Q4_K:  {256, 144} => 256 * (256 / 256 * 144) = 36,864 B
            // IQ2_XS:{256, 74} => 256 * (256 / 256 * 74) = 18,944 B
            CHECK(set.expert_type(0, Matrix::gate) == Type::MXFP4);
            CHECK(set.expert_type(0, Matrix::up) == Type::Q4_K);
            CHECK(set.expert_type(0, Matrix::down) == Type::IQ2_XS);

            const auto gate_info = set.find("blk.0.ffn_gate_exps.weight");
            REQUIRE(gate_info.has_value());
            const auto s0 = set.expert_slice(0, Matrix::gate, 0);
            const auto s2 = set.expert_slice(0, Matrix::gate, 2);
            CHECK(s0.file == 0);
            CHECK(s0.offset == gate_info->info->offset);
            CHECK(s0.size == 34816);
            CHECK(s2.file == 0);
            CHECK(s2.offset == gate_info->info->offset + 2 * 34816);
            CHECK(s2.size == 34816);

            const auto up_s1 = set.expert_slice(0, Matrix::up, 1);
            CHECK(up_s1.size == 36864);
            const auto down_s1 = set.expert_slice(0, Matrix::down, 1);
            CHECK(down_s1.file == 1);
            CHECK(down_s1.size == 18944);

            // Read back slice via GgufSet::read
            ttiom::io::AlignedBuffer buf;
            const auto bytes = set.read(down_s1, buf);
            CHECK(bytes.size() == 18944);

            // Out-of-range indices throw std::out_of_range
            CHECK_THROWS_AS(set.expert_slice(-1, Matrix::gate, 0), std::out_of_range);
            CHECK_THROWS_AS(set.expert_slice(2, Matrix::gate, 0), std::out_of_range);
            CHECK_THROWS_AS(set.expert_slice(0, Matrix::gate, -1), std::out_of_range);
            CHECK_THROWS_AS(set.expert_slice(0, Matrix::gate, 3), std::out_of_range);
        }

        // Move-safety check
        GgufSet orig(paths[0]);
        const GgufSet moved(std::move(orig));
        const auto moved_found = moved.find("blk.0.ffn_down_exps.weight");
        REQUIRE(moved_found.has_value());
        CHECK(moved_found->shard == 1);
        CHECK(moved_found->info == moved.shard_header(1).find("blk.0.ffn_down_exps.weight"));
    }

    TEST_CASE("gguf_set: rejects invalid headers, shards, duplicates, and shapes with LoadError") {
        const fs::path base = ttiom::test::loader::scratch_dir() / "gguf_set_reject";
        const MiniModelSpec spec{};

        SUBCASE("wrong general.architecture") {
            const fs::path p = base / "bad_arch.gguf";
            GgufWriter w;
            add_arch_metadata(w, spec, "llama");
            w.write(p);
            check_load_error([&] { GgufSet{p}; }, "general.architecture");
        }

        SUBCASE("missing sibling shard") {
            const auto paths = write_sharded(base / "missing", "m", spec);
            fs::remove(paths[2]);
            check_load_error([&] { GgufSet{paths[0]}; }, paths[2].filename().string());
        }

        SUBCASE("mismatched split.count") {
            const auto paths = write_sharded(base / "bad_count", "m", spec);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 2);
            w.add_u16("split.count", 4);
            w.add_i32("split.tensors.count", 9);
            w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
            w.write(paths[2]);
            check_load_error([&] { GgufSet{paths[0]}; }, "split.count");
        }

        SUBCASE("mismatched split.no") {
            const auto paths = write_sharded(base / "bad_no", "m", spec);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 5);
            w.add_u16("split.count", 3);
            w.add_i32("split.tensors.count", 9);
            w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
            w.write(paths[2]);
            check_load_error([&] { GgufSet{paths[0]}; }, "split.no");
        }

        SUBCASE("mismatched split.tensors.count") {
            const auto paths = write_sharded(base / "bad_tc", "m", spec);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 2);
            w.add_u16("split.count", 3);
            w.add_i32("split.tensors.count", 99);
            w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
            w.write(paths[2]);
            check_load_error([&] { GgufSet{paths[0]}; }, "split.tensors.count");
        }

        SUBCASE("wrong total tensor count") {
            const fs::path dir = base / "wrong_total";
            const fs::path p0 = dir / "m-00001-of-00002.gguf";
            const fs::path p1 = dir / "m-00002-of-00002.gguf";
            GgufWriter w0;
            add_arch_metadata(w0, {.layers = 1, .experts = 2, .hidden = 64, .intermediate = 64});
            w0.add_u16("split.no", 0);
            w0.add_u16("split.count", 2);
            w0.add_i32("split.tensors.count", 10);
            w0.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {64, 64, 2});
            w0.write(p0);
            GgufWriter w1;
            w1.add_u16("split.no", 1);
            w1.add_u16("split.count", 2);
            w1.add_i32("split.tensors.count", 10);
            w1.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {64, 64, 2});
            w1.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {64, 64, 2});
            w1.write(p1);
            check_load_error([&] { GgufSet{p0}; }, "split.tensors.count");
        }

        SUBCASE("duplicate tensor across shards") {
            const fs::path dir = base / "dup";
            const fs::path p0 = dir / "m-00001-of-00002.gguf";
            const fs::path p1 = dir / "m-00002-of-00002.gguf";
            GgufWriter w0;
            add_arch_metadata(w0, {.layers = 1, .experts = 2, .hidden = 64, .intermediate = 64});
            w0.add_u16("split.no", 0);
            w0.add_u16("split.count", 2);
            w0.add_i32("split.tensors.count", 4);
            w0.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {64, 64, 2});
            w0.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {64, 64, 2});
            w0.write(p0);
            GgufWriter w1;
            w1.add_u16("split.no", 1);
            w1.add_u16("split.count", 2);
            w1.add_i32("split.tensors.count", 4);
            w1.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {64, 64, 2});
            w1.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {64, 64, 2});
            w1.write(p1);
            check_load_error([&] { GgufSet{p0}; }, "duplicate tensor");
        }

        SUBCASE("general.architecture or deepseek41.* key on shard > 0") {
            const auto paths = write_sharded(base / "arch_s1", "m", spec);
            GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 2);
            w.add_u16("split.count", 3);
            w.add_i32("split.tensors.count", 9);
            w.add_string("general.architecture", "deepseek41");
            w.add_tensor("blk.1.engram_embed.weight", Type::I8, {264, 4});
            w.write(paths[2]);
            check_load_error([&] { GgufSet{paths[0]}; }, "shard 0");
        }

        SUBCASE("missing stacked expert tensor") {
            const fs::path p = base / "missing_exp.gguf";
            GgufWriter w;
            add_arch_metadata(w, {.layers = 1, .experts = 2, .hidden = 64, .intermediate = 64});
            w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {64, 64, 2});
            w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {64, 64, 2});
            w.add_tensor("extra.weight", Type::F32, {4});
            w.write(p);
            check_load_error([&] { GgufSet{p}; }, "blk.0.ffn_down_exps.weight");
        }

        SUBCASE("wrong stacked expert tensor ne shape") {
            const fs::path p = base / "bad_ne.gguf";
            GgufWriter w;
            add_arch_metadata(w, {.layers = 1, .experts = 2, .hidden = 64, .intermediate = 32});
            w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {64, 32, 2});
            w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {64, 32, 2});
            w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {64, 32, 2});  // should be [32, 64, 2]
            w.write(p);
            check_load_error([&] { GgufSet{p}; }, "blk.0.ffn_down_exps.weight");
        }
    }

    TEST_CASE("gguf_set: validate_overlay passes with mixed quant types and rejects dimension mismatches") {
        const fs::path dir = ttiom::test::loader::scratch_dir() / "gguf_set_overlay";
        const MiniModelSpec main_spec{
            .layers = 2,
            .experts = 3,
            .hidden = 256,
            .intermediate = 256,
            .gate_type = Type::MXFP4,
            .up_type = Type::MXFP4,
            .down_type = Type::MXFP4,
        };
        const GgufSet main_set(write_single(dir / "main.gguf", main_spec));

        // Matching overlay with different quant types and 32-byte alignment
        const MiniModelSpec ok_spec{
            .layers = 2,
            .experts = 3,
            .hidden = 256,
            .intermediate = 256,
            .gate_type = Type::IQ2_XS,
            .up_type = Type::Q4_K,
            .down_type = Type::Q8_0,
            .alignment = 32,
            .emit_alignment = false,
        };
        const GgufSet ok_overlay(write_single(dir / "ok_overlay.gguf", ok_spec));
        CHECK_NOTHROW(ok_overlay.validate_overlay(main_set));

        // Wrong block_count
        MiniModelSpec bad_layers = ok_spec;
        bad_layers.layers = 1;
        const GgufSet bad_layers_set(write_single(dir / "bad_layers.gguf", bad_layers));
        check_load_error([&] { bad_layers_set.validate_overlay(main_set); }, "block_count");

        // Wrong expert_count
        MiniModelSpec bad_experts = ok_spec;
        bad_experts.experts = 4;
        const GgufSet bad_experts_set(write_single(dir / "bad_experts.gguf", bad_experts));
        check_load_error([&] { bad_experts_set.validate_overlay(main_set); }, "expert_count");

        // Wrong embedding_length
        MiniModelSpec bad_hidden = ok_spec;
        bad_hidden.hidden = 512;
        const GgufSet bad_hidden_set(write_single(dir / "bad_hidden.gguf", bad_hidden));
        check_load_error([&] { bad_hidden_set.validate_overlay(main_set); }, "embedding_length");

        // Wrong expert_feed_forward_length
        MiniModelSpec bad_inter = ok_spec;
        bad_inter.intermediate = 512;
        const GgufSet bad_inter_set(write_single(dir / "bad_inter.gguf", bad_inter));
        check_load_error([&] { bad_inter_set.validate_overlay(main_set); }, "expert_feed_forward_length");
    }
}
