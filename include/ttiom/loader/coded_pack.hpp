// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom {

// The page layout of a Coded Pack's matrices, its ttiom-coded.form (docs/formats.md § Coded Pack): MXFP4 pages
// (§ Page layout) or BFP8_b pages, one tile each (§ BFP8_b page layout).
enum class CodedForm : std::uint8_t { mxfp4, bfp8_b };

// Element i of the Coded Pack's per-tensor arrays, with tensor info i's payload range.
struct CodedMatrix {
    std::string name;
    std::uint32_t n, k;   // ttiom-coded.tensor.shape: the logical matrix W [N, K]
    std::uint64_t pages;  // N·K / 2048 (mxfp4) or N·K / 1024 (bfp8_b) pages of CodedPack::page_bytes
    FileRange bytes;      // file 0; the payload only, without the alignment padding
    std::string source;
    std::uint16_t source_file;  // index into ttiom-coded.source.files
    Checksum checksum;
};

// One Routed Expert's three adjacent matrices.
struct CodedExpert {
    FileRange bytes;                      // gate's start to down's payload end
    std::array<CodedMatrix, 3> matrices;  // gate, up, down
};

// A Coded Pack (docs/formats.md § Coded Pack): the Routed Experts in Coded Form, coded-pack.gguf (MXFP4) or
// coded-pack-bfp8.gguf (BFP8_b). Versions 1 (always mxfp4) and 2 (its form in ttiom-coded.form). Move-only;
// immutable and thread-safe after open. References it hands out survive a move.
class CodedPack {
public:
    static constexpr std::uint32_t page_bytes = 1088;  // both forms: two MXFP4 tiles or one BFP8_b tile

    // Reads the header, never a payload, and checks quick check step 3 for the Coded Pack
    // against the Device Pack of the same model, except the manifest's parts. Throws
    // LoadError naming the path and the failing key or tensor.
    static CodedPack open(const std::filesystem::path& path, const DevicePack& device_pack);

    CodedPack(CodedPack&&) noexcept;
    CodedPack& operator=(CodedPack&&) noexcept;
    ~CodedPack();

    const gguf::Reader& metadata() const;
    CodedForm form() const;
    int layers() const;                                    // ttiom-coded.expert.layers
    int experts() const;                                   // ttiom-coded.expert.count
    std::span<const CodedMatrix> tensors() const;          // file order
    const CodedMatrix* find(std::string_view name) const;  // nullptr if absent
    // Throws std::out_of_range outside [0, layers()) x [0, experts()).
    const CodedExpert& expert(int layer, int expert) const;
    const io::DirectReader& reader(std::uint32_t file) const;  // file 0 only, else std::out_of_range
    // The range's bytes as stored, inside buf; they start 4096-aligned for a payload.
    std::span<const std::byte> read(const FileRange& range, io::AlignedBuffer& buf) const;
    // The payload's pieced checksum equals the header's, read from the file.
    bool verify(const CodedMatrix& matrix) const;
    // The same over bytes already read: false when their size differs.
    bool verify(const CodedMatrix& matrix, std::span<const std::byte> bytes) const;

private:
    struct State;
    explicit CodedPack(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace ttiom
