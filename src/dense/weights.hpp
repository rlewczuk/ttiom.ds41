// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::dense {

namespace ds {
struct Entry;
}  // namespace ds

// A DRAM-interleaved TILE tensor of the Pack's dtype and logical shape [R, C] ([B, R, C] when B > 1), its
// payload written as raw pages (the Pack's tile order is the device page order, docs/formats.md § Layout).
// Throws std::invalid_argument for a row-major tensor or one whose device buffer differs from its payload.
ttnn::Tensor upload_pack_tensor(ttnn::MeshDevice&, const DevicePack&, const PackTensor&);

// upload_pack_tensor of each, in input order, with every check made before the first upload. The next piece is
// read, across tensor boundaries, while one is copied to the device.
std::vector<ttnn::Tensor> upload_pack_tensors(ttnn::MeshDevice&, const DevicePack&, std::span<const PackTensor* const>);
// An fp32 tiled tensor as two bf16 TILE tensors of its logical shape, hi and lo of split_bf16, made from its
// pages (an fp32 tile and a bf16 tile hold their elements in the same order). std::invalid_argument for another
// format or shape.
std::pair<ttnn::Tensor, ttnn::Tensor> upload_pack_tensor_split(ttnn::MeshDevice&, const DevicePack&, const PackTensor&);

// A Pack tensor of the width-sharded table (by its name without "layers.L.") as Weights loads one: its chunk tensors,
// [K, chunk_tiles·32] each, width-sharded over the DRAM banks. std::invalid_argument for any other tensor.
std::vector<ttnn::Tensor> upload_sharded(
    ttnn::MeshDevice&, const DevicePack&, std::span<const ds::Entry> table, const PackTensor&);

// Which Pack tensors a Model's recipe uploads (its own, beside its DRAM-sharded table).
struct UploadRule {
    // The layer of an uploaded name, -1 for a top one (outside the layers), nullopt: not uploaded.
    std::function<std::optional<int>(std::string_view)> layer;
    std::vector<std::string> top;  // the top names has_top requires, whole or in chunks
    // Uploaded as its bf16 halves only (name.hi, name.lo: split_bf16 of the Pack's fp32 pages, element for element),
    // so the fp32 tensor never reaches the device; null: none.
    std::function<bool(std::string_view)> split;
};

// Orientation of a row-major GGUF dense tensor before tilization.
enum class Orientation : std::uint8_t { nk, kn };

// How one GGUF tensor maps to an internal Weights key and transforms on the fly for device upload.
struct GgufTensorRule {
    std::string internal_name;  // e.g. "layers.0.attn.wq_a.weight", "head.weight", "norm.weight"
    int layer = -1;             // >= 0 for per-layer tensors, -1 for top tensors
    Orientation orientation = Orientation::nk;
    ttnn::DataType dtype = ttnn::DataType::BFLOAT16;  // target device dtype (F32 norms narrow to BFLOAT16)
    int groups = 1;                                   // > 1 for wo_a ([o_groups, K, N / o_groups])
    bool split_bf16 = false;                          // true for hc_attn_fn / hc_ffn_fn (uploaded as .hi / .lo BF16)
    bool in_weights = true;                           // false for hook-uploaded tensors (engram.*)
};

// Which GGUF tensors dense::Weights uploads and how each is mapped and transformed.
struct GgufUploadRule {
    // Returns the tensor's upload rule, or nullopt if dense::Weights does not upload it.
    std::function<std::optional<GgufTensorRule>(std::string_view gguf_name)> resolve;
    std::vector<std::string> top;  // internal top names has_top() requires, whole or in chunks
};

// Uploads one GGUF dense tensor as a DRAM-interleaved TILE tensor, transforming on the fly per `rule`.
// Throws std::out_of_range if `gguf_name` is absent; std::invalid_argument on dtype/rank/shape mismatch or split_bf16.
ttnn::Tensor upload_gguf_tensor(
    ttnn::MeshDevice&, const GgufSet&, std::string_view gguf_name, const GgufTensorRule& rule);

// Uploads a width-sharded GGUF tensor (by its internal table key) as its chunk tensors, [K, chunk_tiles·32] each,
// reading and tilizing one chunk at a time with double-buffered async prep overlapped with CQ0 upload.
// Throws std::out_of_range if `gguf_name` is absent; std::invalid_argument for non-table or non-BF16/non-kn tensors.
std::vector<ttnn::Tensor> upload_sharded(
    ttnn::MeshDevice&,
    const GgufSet&,
    std::span<const ds::Entry> table,
    std::string_view gguf_name,
    const GgufTensorRule& rule);

// "layers.L.<rest>": L and rest; nullopt for any other name.
std::optional<std::pair<int, std::string_view>> pack_layer(std::string_view name);

// Dense device tensors by Pack name: the tensors the rule uploads, of the chosen layers, and the top ones when asked.
// The weights of the given table are loaded DRAM-sharded (src/dense/dram_sharded.hpp), the Pack's pages in logical
// order and dtype; a padded one ([K, N] with N padded) has its padded logical shape and zero pages in the padding,
// and a chunked one is ds's chunks, top_chunks(name).
class Weights {
public:
    // table: the DRAM-sharded weights, used here only; layers: only these layers' tensors (default all); top: the
    // rule's top tensors.
    Weights(
        ttnn::MeshDevice&,
        const DevicePack&,
        std::span<const ds::Entry> table,
        const UploadRule& rule,
        const std::optional<std::vector<int>>& layers,
        bool top);

    // On-the-fly GGUF dense weight loader: maps GGUF tensors via `rule`, transforms row-major tensors to TILED_NFACES
    // on host with double-buffered async prep overlapped with CQ0 upload, and indexes them under internal keys.
    Weights(
        ttnn::MeshDevice&,
        const GgufSet&,
        std::span<const ds::Entry> table,
        const GgufUploadRule& rule,
        const std::optional<std::vector<int>>& layers,
        bool top);

    const ttnn::Tensor& at(int layer, std::string_view name) const;  // name without "layers.L."; std::out_of_range
    const ttnn::Tensor& top(std::string_view name) const;            // throws for a chunked name
    std::span<const ttnn::Tensor> top_chunks(std::string_view name) const;  // a chunked weight: [K, chunk] each
    std::size_t size() const { return tensors_.size() + chunks_.size(); }   // names
    bool has_layer(int layer) const;  // the Pack has tensors of the layer to upload, and every one was uploaded
    bool has_top() const;             // every one of the rule's top names was uploaded

private:
    const ttnn::Tensor& find(const std::string& name) const;
    std::map<std::string, ttnn::Tensor, std::less<>> tensors_;
    std::map<std::string, std::vector<ttnn::Tensor>, std::less<>> chunks_;
    std::map<int, std::pair<int, int>> layer_counts_;  // by layer: the Pack's uploadable tensors, those uploaded
    std::vector<std::string> top_names_;               // the rule's
};

}  // namespace ttiom::dense
