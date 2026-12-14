// SPDX-License-Identifier: Apache-2.0

#pragma once

// The mxfp4 suites' synthetic Coded Form records and the ggml check (findings § Error bound, float path) shared with
// the model test.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "emulation.hpp"
#include "record_fixture.hpp"

namespace ttiom::test::host {

inline constexpr int mxfp4_layers = 2;
inline constexpr int mxfp4_experts = 16;
inline constexpr std::size_t mxfp4_matrix_bytes = 6266880;  // 5,760 pages
inline constexpr std::size_t mxfp4_record_bytes = 3 * mxfp4_matrix_bytes;

inline constexpr std::size_t block_mxfp4_matrix_bytes(int N, int K) {
    return static_cast<std::size_t>(N) * static_cast<std::size_t>(K / 32) * 17;
}
inline constexpr std::size_t block_mxfp4_record_bytes(int dim, int inter) {
    return 2 * block_mxfp4_matrix_bytes(inter, dim) + block_mxfp4_matrix_bytes(dim, inter);
}
inline constexpr std::size_t block_mxfp4_slot_bytes(int dim, int inter) {
    const std::size_t payload = block_mxfp4_record_bytes(dim, inter);
    return (payload + 4095) / 4096 * 4096;
}

// Decodes a raw row-major GGML_TYPE_MXFP4 matrix [N, K] (17 B / 32 weights) into fp32 weights.
ttiom::test::devexp::Matrix decode_block_mxfp4(std::span<const std::byte> mat, int N, int K);

// layers × experts raw block_mxfp4 records at (dim, inter): gate | up | down back to back, each expert at a
// 4 KiB-aligned slot_bytes stride, with rows rotated by 32 * (3e mod (N / 32)) per expert.
class BlockMxfp4RecordSet {
public:
    BlockMxfp4RecordSet(int layers, int experts, int dim, int inter);
    const std::byte* record(int layer, int expert) const;
    const ttiom::test::devexp::Expert& expert(int layer, int e) const;
    int dim() const { return dim_; }
    int inter() const { return inter_; }
    std::size_t record_bytes() const { return record_bytes_; }
    std::size_t slot_bytes() const { return slot_bytes_; }
    std::size_t up_offset() const { return up_offset_; }
    std::size_t down_offset() const { return down_offset_; }

private:
    int experts_per_layer_, dim_, inter_;
    std::size_t up_offset_, down_offset_, record_bytes_, slot_bytes_;
    std::unique_ptr<AlignedBytes> records_;
    std::vector<ttiom::test::devexp::Expert> experts_;
};

// 2 layers × 16 experts, real dimensions (5,120 × 2,304), built once per process (≈ 0.9 GB).
class BlockMxfp4Records : public BlockMxfp4RecordSet {
public:
    static const BlockMxfp4Records& get();

private:
    BlockMxfp4Records();
};

// Temporary compatibility Coded Form fixtures for test/moe/ until TEST-MOE and REMOVE-LEGACY-OVERLOADS finish.
// layers × experts records at (dim, inter): per layer one page set per matrix from devexp::make_coded_pages (scale
// bytes 117-127); expert e's matrices are those pages rotated by 3e mod Rt whole tile rows (devexp::Matrix::shifted by
// 32 times that), its record gate | up | down back to back in 4 KiB-aligned memory.
class Mxfp4RecordSet {
public:
    Mxfp4RecordSet(int layers, int experts, int dim, int inter);
    const std::byte* record(int layer, int expert) const;
    // Expert e's fp32 weights (devexp's decode of the same pages).
    const ttiom::test::devexp::Expert& expert(int layer, int e) const;
    int dim() const { return dim_; }
    int inter() const { return inter_; }

private:
    int experts_per_layer_, dim_, inter_;
    std::size_t record_bytes_;
    std::unique_ptr<AlignedBytes> records_;
    std::vector<ttiom::test::devexp::Expert> experts_;  // layer × experts
};

// 2 layers × 16 experts, real dimensions (5,120 × 2,304), built once per process (≈ 0.9 GB).
class Mxfp4Records : public Mxfp4RecordSet {
public:
    static const Mxfp4Records& get();

private:
    Mxfp4Records();
};

// Seeded bf16-exact rows of K values: normal times scale, times 2^(b mod 13 − 6) per block b of 32.
std::vector<float> mxfp4_rows(int n_rows, int K, double scale, std::uint64_t seed);

struct GgmlCheck {
    double worst = 0;  // max |y − y_ggml| ÷ bound
    long outputs = 0;  // checked
    long over = 0;     // outputs over their bound
};

// The ggml check of one raw row-major block_mxfp4 matrix (mat, weights w [N, K]) on n_rows rows x (bf16-exact):
// mxfp4::block_matmul_rows against quantize_row_q8_0_ref + ggml_vec_dot_mxfp4_q8_0_generic directly on raw rows.
GgmlCheck raw_ggml_check(
    const std::byte* mat, const ttiom::test::devexp::Matrix& w, std::span<const float> x, int n_rows, bool edge_only);

}  // namespace ttiom::test::host
