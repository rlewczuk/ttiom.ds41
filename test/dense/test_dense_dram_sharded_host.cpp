// SPDX-License-Identifier: Apache-2.0

// The DRAM-sharded weights' host planning (src/dense/dram_sharded.hpp): every table row against the configs opbench
// measured (docs/PERF.md § Op microbenchmarks, DEVICE-PROFILE's jobs 3-5), the circular-buffer limit against the
// configs opbench saw refused, other bank counts, and the column page remap on a hand-written grid.

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "dense/dram_sharded.hpp"
#include "models/deepseek/dense/dram_sharded_table.hpp"

namespace ds = ttiom::dense::ds;
using ttnn::DataType;

namespace {

constexpr ds::Device kBlackhole{.banks = 8, .cores = 110};
constexpr const auto& kTable =
    ttiom::models::deepseek::kDramShardedTable;  // DeepSeek's, the table the configs were measured on

struct Row {
    const char* name;
    std::uint32_t K, N;
    DataType out;
    // expected
    std::uint32_t chunk_tiles, shard_tiles, in0_cores, per_core_n, in0_block_w, chunks;
};

}  // namespace

TEST_CASE("plan: every table row as opbench ran it") {
    const DataType bf16 = DataType::BFLOAT16, fp32 = DataType::FLOAT32;
    const std::vector<Row> rows{
        {"attn.wq_a.weight", 5120, 1280, bf16, 40, 5, 8, 5, 5, 1},
        {"attn.wkv.weight", 5120, 512, bf16, 16, 2, 8, 2, 5, 1},
        {"ffn.gate.weight", 5120, 384, fp32, 16, 2, 8, 2, 5, 1},  // N 12 → 16 tiles
        {"attn.wq_b.weight", 1280, 32768, bf16, 1024, 128, 8, 128, 1, 1},
        {"attn.wo_b.weight", 8192, 5120, bf16, 160, 20, 8, 20, 8, 1},
        {"ffn.shared_experts.w1.weight", 5120, 2304, bf16, 72, 9, 8, 9, 5, 1},
        {"ffn.shared_experts.w3.weight", 5120, 2304, bf16, 72, 9, 8, 9, 5, 1},
        {"ffn.shared_experts.w2.weight", 2304, 5120, bf16, 160, 20, 8, 20, 1, 1},
        {"head.weight", 5120, 129280, fp32, 512, 64, 8, 64, 5, 8},  // 4040 → 4096 tiles, 8 chunks of 512
        {"attn.compressor.wkv.weight", 5120, 512, fp32, 16, 2, 8, 2, 5, 1},
        {"attn.compressor.wgate.weight", 5120, 512, fp32, 16, 2, 8, 2, 5, 1},
        {"attn.indexer.weights_proj.weight", 5120, 32, bf16, 16, 2, 8, 2, 5, 1},  // N 1 → 16 tiles
        {"engram.wkv.weight", 6144, 25600, bf16, 400, 50, 8, 50, 6, 2},           // 800 tiles, 2 chunks, no padding
    };
    for (const Row& r : rows) {
        CAPTURE(r.name);
        const ds::Entry* e = ds::entry(kTable, r.name);
        REQUIRE(e != nullptr);
        REQUIRE(e->readers > 0);
        CHECK(e->out == r.out);
        const ds::Plan p = ds::plan(r.K, r.N, e->readers, e->chunks, kBlackhole, r.out);
        CHECK(p.chunks == r.chunks);
        CHECK(p.chunk_tiles == r.chunk_tiles);
        CHECK(p.shard_tiles == r.shard_tiles);
        CHECK(p.in0_cores == r.in0_cores);
        CHECK(p.per_core_n == r.per_core_n);
        CHECK(p.in0_block_w == r.in0_block_w);
        CHECK(p.cb_bytes <= ds::kCbBudget);
    }
    const ds::Entry* wo_a = ds::entry(kTable, "attn.wo_a.weight");
    REQUIRE(wo_a != nullptr);
    CHECK(wo_a->readers == 0);
    const ds::BatchedPlan b = ds::plan_batched(8, 4096, 1024, kBlackhole);
    CHECK(b.groups_per_bank == 1);
    CHECK(b.in0_block_w == 4);
    CHECK(b.n_tiles == 32);
    CHECK(ds::entry(kTable, "attn.q_norm.weight") == nullptr);
    CHECK(ds::entry(kTable, "attn.indexer.wk.weight") == nullptr);
    // entry reads the table it is given: a local one-row table, not DeepSeek's.
    static constexpr std::array<ds::Entry, 1> local{
        {{.name = "x.weight", .readers = 1, .chunks = 1, .out = DataType::BFLOAT16, .pads = false}}};
    CHECK(ds::entry(local, "x.weight") == &local[0]);
    CHECK(ds::entry(local, "attn.wq_a.weight") == nullptr);  // only DeepSeek's table has it
    CHECK(ds::entry({}, "attn.wq_a.weight") == nullptr);
}

TEST_CASE("plan: the circular-buffer limit refuses what tt-metal refused") {
    const DataType bf16 = DataType::BFLOAT16, fp32 = DataType::FLOAT32;
    CHECK_THROWS_AS(ds::plan(1280, 32768, 1, 1, kBlackhole, bf16), std::invalid_argument);   // wq_b, 1 reader
    CHECK_THROWS_AS(ds::plan(5120, 129280, 1, 8, kBlackhole, fp32), std::invalid_argument);  // head chunks, 1
    CHECK_THROWS_AS(ds::plan(5120, 129280, 2, 1, kBlackhole, fp32), std::invalid_argument);  // head unchunked
    // The configs that ran stay inside it: wo_b and w1 at 1 reader, the others at 2.
    CHECK_NOTHROW(ds::plan(8192, 5120, 1, 1, kBlackhole, bf16));
    CHECK_NOTHROW(ds::plan(8192, 5120, 2, 1, kBlackhole, bf16));
    CHECK_NOTHROW(ds::plan(2304, 5120, 1, 1, kBlackhole, bf16));
    CHECK_NOTHROW(ds::plan(5120, 129280, 2, 10, kBlackhole, fp32));
}

TEST_CASE("plan: a bfp8_b weight's circular buffer counts its own 1,088-B tiles") {
    // Qwen's lm_head [2,048, 248,320] (docs/formats.md), 2 readers, fp32 out: 7,760 tiles.
    const DataType fp32 = DataType::FLOAT32, bf16 = DataType::BFLOAT16, bfp8 = DataType::BFLOAT8_B;
    CHECK_THROWS_AS(ds::plan(2048, 248320, 2, 5, kBlackhole, fp32, bf16), std::invalid_argument);
    const ds::Plan p = ds::plan(2048, 248320, 2, 5, kBlackhole, fp32, bfp8);
    CHECK(p.chunk_tiles == 1552);
    CHECK(p.in0_block_w == 2);
    CHECK(p.cb_bytes == 1038720);
    const ds::Plan w = ds::plan(2048, 248320, 2, 7, kBlackhole, fp32, bf16);
    CHECK(w.chunk_tiles == 1120);
    CHECK(w.cb_bytes == 1155072);
    CHECK(ds::plan(2048, 248320, 2, 7, kBlackhole, fp32).cb_bytes == w.cb_bytes);  // bf16 by default
    CHECK_THROWS_AS(ds::plan(2048, 248320, 2, 7, kBlackhole, fp32, fp32), std::invalid_argument);
}

TEST_CASE("plan: other bank counts, and shapes no plan fits") {
    for (const std::uint32_t banks : {4U, 12U}) {
        CAPTURE(banks);
        const ds::Device d{.banks = banks, .cores = 110};
        const ds::Plan p = ds::plan(5120, 1280, 1, 1, d, DataType::BFLOAT16);
        CHECK(p.chunk_tiles % banks == 0);
        CHECK(p.chunk_tiles >= 40);
        CHECK(p.shard_tiles * banks == p.chunk_tiles);
        CHECK(p.per_core_n * p.in0_cores == p.chunk_tiles);
        CHECK(160 % p.in0_cores == 0);
    }
    // The head's 8 chunks are a table constant: 12 banks fit, 4 banks give each worker 64 tiles, which do not.
    const ds::Plan h = ds::plan(5120, 129280, 2, 8, {.banks = 12, .cores = 110}, DataType::FLOAT32);
    CHECK(h.chunk_tiles == 528);
    CHECK_THROWS_AS(ds::plan(5120, 129280, 2, 8, {.banks = 4, .cores = 110}, DataType::FLOAT32), std::invalid_argument);
    CHECK(ds::plan(5120, 1280, 1, 1, {.banks = 12, .cores = 110}, DataType::BFLOAT16).chunk_tiles == 48);
    CHECK(ds::plan_batched(8, 4096, 1024, {.banks = 4, .cores = 110}).groups_per_bank == 2);
    CHECK_THROWS_AS(ds::plan_batched(8, 4096, 1024, {.banks = 12, .cores = 110}), std::invalid_argument);
    CHECK_THROWS_AS(ds::plan_batched(2, 64, 64, kBlackhole), std::invalid_argument);  // the fixture's wo_a
    CHECK_THROWS_AS(ds::plan(100, 64, 1, 1, kBlackhole, DataType::BFLOAT16), std::invalid_argument);
    CHECK_THROWS_AS(ds::plan(32 * 7, 256, 1, 1, kBlackhole, DataType::BFLOAT16), std::invalid_argument);  // 7 tiles
}

TEST_CASE(
    "plan(entry): only the router, the head and weights_proj may pad; any other entry that would pad fails at open") {
    CHECK(ds::entry(kTable, "ffn.gate.weight")->pads);
    CHECK(ds::entry(kTable, "head.weight")->pads);
    CHECK(ds::entry(kTable, "attn.indexer.weights_proj.weight")->pads);
    CHECK_FALSE(ds::entry(kTable, "attn.wq_a.weight")->pads);
    CHECK_FALSE(ds::entry(kTable, "attn.compressor.wkv.weight")->pads);
    // 8 banks: nothing but the router, the head and weights_proj pads.
    CHECK(ds::plan(*ds::entry(kTable, "attn.wq_a.weight"), 5120, 1280, kBlackhole).chunk_tiles == 40);
    CHECK(ds::plan(*ds::entry(kTable, "ffn.gate.weight"), 5120, 384, kBlackhole).chunk_tiles == 16);
    // 12 banks: wq_a would pad 40 → 48 tiles.
    const ds::Device d12{.banks = 12, .cores = 110};
    CHECK(ds::plan(*ds::entry(kTable, "ffn.gate.weight"), 5120, 384, d12).chunk_tiles == 24);
    CHECK(ds::plan(*ds::entry(kTable, "head.weight"), 5120, 129280, d12).chunk_tiles == 528);
    CHECK(ds::plan(*ds::entry(kTable, "attn.indexer.weights_proj.weight"), 5120, 32, d12).chunk_tiles == 24);
    try {
        (void)ds::plan(*ds::entry(kTable, "attn.wq_a.weight"), 5120, 1280, d12);
        FAIL("wq_a padded at 12 banks without a throw");
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        CHECK(what.find("attn.wq_a.weight") != std::string::npos);
        CHECK(what.find("12 banks") != std::string::npos);
    }
    CHECK_THROWS_AS(ds::plan(*ds::entry(kTable, "attn.wkv.weight"), 5120, 512, d12), std::invalid_argument);
    CHECK_THROWS_AS(ds::plan(*ds::entry(kTable, "attn.compressor.wkv.weight"), 5120, 512, d12), std::invalid_argument);
    REQUIRE(ds::entry(kTable, "engram.wkv.weight") != nullptr);
    CHECK_THROWS_AS(ds::plan(*ds::entry(kTable, "engram.wkv.weight"), 6144, 25600, d12), std::invalid_argument);
    CHECK_THROWS_AS(ds::plan(*ds::entry(kTable, "attn.wo_b.weight"), 8192, 5120, d12), std::invalid_argument);
}

TEST_CASE("plan: DeepSeek's table plans as before the in0 dtype, at bf16 and bfp8_b weights") {
    // Literals printed by main's code at f47d01b4, before in0 had a dtype (QWEN-PERF/FIXES/DENSE-DS-CONFIGS): a change
    // here changes DeepSeek's programs and needs its A-B.
    struct Expected {
        const char* name;
        std::uint32_t K, N;
        DataType in1;
        ds::Plan plan;
    };
    const DataType bf16 = DataType::BFLOAT16, bfp8 = DataType::BFLOAT8_B;
    const std::vector<Expected> rows{
        {"attn.wq_a.weight", 5120, 1280, bf16, {160, 40, 1, 40, 5, 8, 5, 5, 1, 204800}},
        {"attn.wkv.weight", 5120, 512, bf16, {160, 16, 1, 16, 2, 8, 2, 5, 2, 57344}},
        {"attn.wq_b.weight", 1280, 32768, bf16, {40, 1024, 1, 1024, 128, 8, 128, 1, 2, 790528}},
        {"attn.wo_b.weight", 8192, 5120, bf16, {256, 160, 1, 160, 20, 8, 20, 8, 1, 1138688}},
        {"ffn.gate.weight", 5120, 384, bf16, {160, 12, 1, 16, 2, 8, 2, 5, 2, 55296}},
        {"ffn.shared_experts.w1.weight", 5120, 2304, bf16, {160, 72, 1, 72, 9, 8, 9, 5, 1, 352256}},
        {"ffn.shared_experts.w3.weight", 5120, 2304, bf16, {160, 72, 1, 72, 9, 8, 9, 5, 1, 352256}},
        {"ffn.shared_experts.w2.weight", 2304, 5120, bf16, {72, 160, 1, 160, 20, 8, 20, 1, 2, 126976}},
        {"head.weight", 5120, 129280, bf16, {160, 4040, 8, 512, 64, 8, 64, 5, 2, 1134592}},
        {"attn.compressor.wkv.weight", 5120, 512, bf16, {160, 16, 1, 16, 2, 8, 2, 5, 2, 55296}},
        {"attn.compressor.wgate.weight", 5120, 512, bf16, {160, 16, 1, 16, 2, 8, 2, 5, 2, 55296}},
        {"attn.indexer.weights_proj.weight", 5120, 32, bf16, {160, 1, 1, 16, 2, 8, 2, 5, 2, 57344}},
        {"engram.wkv.weight", 6144, 25600, bf16, {192, 800, 2, 400, 50, 8, 50, 6, 2, 1099776}},
        {"attn.wq_a.weight", 5120, 1280, bfp8, {160, 40, 1, 40, 5, 8, 5, 5, 1, 132800}},
        {"attn.wkv.weight", 5120, 512, bfp8, {160, 16, 1, 16, 2, 8, 2, 5, 2, 42944}},
        {"attn.wq_b.weight", 1280, 32768, bfp8, {40, 1024, 1, 1024, 128, 8, 128, 1, 2, 606208}},
        {"attn.wo_b.weight", 8192, 5120, bfp8, {256, 160, 1, 160, 20, 8, 20, 8, 1, 677888}},
        {"ffn.gate.weight", 5120, 384, bfp8, {160, 12, 1, 16, 2, 8, 2, 5, 2, 40896}},
        {"ffn.shared_experts.w1.weight", 5120, 2304, bfp8, {160, 72, 1, 72, 9, 8, 9, 5, 1, 222656}},
        {"ffn.shared_experts.w3.weight", 5120, 2304, bfp8, {160, 72, 1, 72, 9, 8, 9, 5, 1, 222656}},
        {"ffn.shared_experts.w2.weight", 2304, 5120, bfp8, {72, 160, 1, 160, 20, 8, 20, 1, 2, 98176}},
        {"head.weight", 5120, 129280, bfp8, {160, 4040, 8, 512, 64, 8, 64, 5, 2, 673792}},
        {"attn.compressor.wkv.weight", 5120, 512, bfp8, {160, 16, 1, 16, 2, 8, 2, 5, 2, 40896}},
        {"attn.compressor.wgate.weight", 5120, 512, bfp8, {160, 16, 1, 16, 2, 8, 2, 5, 2, 40896}},
        {"attn.indexer.weights_proj.weight", 5120, 32, bfp8, {160, 1, 1, 16, 2, 8, 2, 5, 2, 42944}},
        {"engram.wkv.weight", 6144, 25600, bfp8, {192, 800, 2, 400, 50, 8, 50, 6, 2, 667776}},
    };
    std::size_t width_sharded = 0;
    for (const ds::Entry& e : kTable) {
        width_sharded += e.readers > 0 ? 1 : 0;
    }
    CHECK(rows.size() == 2 * width_sharded);  // every width-sharded entry, at both weight dtypes
    for (const Expected& r : rows) {
        CAPTURE(r.name);
        CAPTURE(r.in1);
        const ds::Plan p = ds::plan(*ds::entry(kTable, r.name), r.K, r.N, kBlackhole, r.in1);
        const ds::Plan& x = r.plan;
        CHECK(p.k_tiles == x.k_tiles);
        CHECK(p.n_tiles == x.n_tiles);
        CHECK(p.chunks == x.chunks);
        CHECK(p.chunk_tiles == x.chunk_tiles);
        CHECK(p.shard_tiles == x.shard_tiles);
        CHECK(p.in0_cores == x.in0_cores);
        CHECK(p.per_core_n == x.per_core_n);
        CHECK(p.in0_block_w == x.in0_block_w);
        CHECK(p.readers == x.readers);
        CHECK(p.cb_bytes == x.cb_bytes);
    }
    const ds::BatchedPlan b = ds::plan_batched(8, 4096, 1024, kBlackhole);  // wo_a
    CHECK(b.groups_per_bank == 1);
    CHECK(b.k_tiles == 128);
    CHECK(b.n_tiles == 32);
    CHECK(b.in0_block_w == 4);
    CHECK(b.cb_bytes == 999424);
}

TEST_CASE("plan: an fp32 x counts in0's double buffer at 4,096-B tiles") {
    const DataType bf16 = DataType::BFLOAT16, fp32 = DataType::FLOAT32, bfp8 = DataType::BFLOAT8_B;
    // Qwen's GR read down [8192, 384] bf16 (in0_block_w 8) and k_proj [2048, 512] bfp8_b.
    for (const auto& [K, N, in1, out] :
         {std::tuple{8192U, 384U, bf16, fp32},
          std::tuple{2048U, 512U, bfp8, fp32},
          std::tuple{2048U, 512U, bfp8, bf16}}) {
        CAPTURE(K);
        CAPTURE(N);
        const ds::Plan b = ds::plan(K, N, 1, 1, kBlackhole, out, in1);
        CHECK(ds::plan(K, N, 1, 1, kBlackhole, out, in1, bf16).cb_bytes == b.cb_bytes);  // bf16 by default
        const ds::Plan f = ds::plan(K, N, 1, 1, kBlackhole, out, in1, fp32);
        CHECK(f.cb_bytes == b.cb_bytes + (2ULL * b.in0_block_w * 2048));
        CHECK(f.chunk_tiles == b.chunk_tiles);  // the layout does not depend on in0
        CHECK(f.in0_block_w == b.in0_block_w);
    }
    CHECK(ds::plan(8192, 384, 1, 1, kBlackhole, fp32, bf16, fp32).in0_block_w == 8);
    CHECK_THROWS_AS(ds::plan(2048, 512, 1, 1, kBlackhole, fp32, bfp8, bfp8), std::invalid_argument);
    // The entry overload passes it on.
    const ds::Entry e{.name = "k.weight", .readers = 1, .chunks = 1, .out = fp32, .pads = false};
    CHECK(
        ds::plan(e, 2048, 512, kBlackhole, bfp8, fp32).cb_bytes ==
        ds::plan(2048, 512, 1, 1, kBlackhole, fp32, bfp8, fp32).cb_bytes);
}

TEST_CASE("column_pages: a column range of every tile row, zero past the end") {
    // 2 tile rows × 3 tile cols of 2-byte pages; page (r, c) holds {10r + c, 0xff}.
    std::vector<std::byte> src;
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 3; ++c) {
            src.push_back(std::byte(10 * r + c));
            src.push_back(std::byte{0xff});
        }
    }
    const auto b = [](int v) { return std::byte(v); };
    // Padded 3 → 4 columns.
    CHECK(
        ds::column_pages(src, 2, 2, 3, 0, 4) == std::vector<std::byte>{
                                                    b(0),
                                                    b(255),
                                                    b(1),
                                                    b(255),
                                                    b(2),
                                                    b(255),
                                                    b(0),
                                                    b(0),
                                                    b(10),
                                                    b(255),
                                                    b(11),
                                                    b(255),
                                                    b(12),
                                                    b(255),
                                                    b(0),
                                                    b(0)});
    // A chunk of 2 from column 2: the last real column, then a zero page.
    CHECK(
        ds::column_pages(src, 2, 2, 3, 2, 2) ==
        std::vector<std::byte>{b(2), b(255), b(0), b(0), b(12), b(255), b(0), b(0)});
    // A chunk wholly past the end.
    CHECK(ds::column_pages(src, 2, 2, 3, 4, 1) == std::vector<std::byte>(4, std::byte{0}));
    CHECK_THROWS_AS(ds::column_pages(src, 2, 3, 3, 0, 1), std::invalid_argument);
}
