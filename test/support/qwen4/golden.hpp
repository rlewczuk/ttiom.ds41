// SPDX-License-Identifier: Apache-2.0
//
// Qwen's golden sets (docs/REFDATA.md § Qwen golden data) read by absolute position, their state files, the
// derived router.probs, and the model constants the tests need. Include as "qwen4/golden.hpp".

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "dense/host_tensor.hpp"
#include "ref_dump.hpp"

namespace ttiom::test::qwen4 {

template <class T>
using HostTensor = dense::HostTensor<T>;

// Qwen4-35B-A3B's config.json; a test copy. Golden never checks a set against them (the tiny set has 4 layers).
inline constexpr int kLayers = 40;
inline constexpr std::array<int, 10> kQsaLayers = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
inline constexpr int kEngramLayer = 1;
inline constexpr int kExperts = 256;
inline constexpr int kPicks = 8;
inline constexpr int kHc = 4;
inline constexpr int kDim = 2048;
inline constexpr int kVocab = 248320;
// indexer.topk's block entries (512 blocks of kBlock positions), before the 3 tail entries.
inline constexpr int kBudget = 2048;
inline constexpr int kBlock = 4;

// The layer of top.safetensors.
inline constexpr int kTop = -1;

// require_path("TTIOM_DATA_DIR") / "refdata-qwen4"; throws std::runtime_error naming it unless it is a directory.
std::filesystem::path refdata_qwen4_dir();

// Whether <root>/SHA256SUMS lists model/<set>/manifest.json: DATA writes that line last for a set, once the set,
// its ceiling report and its ceiling manifest entry are in place (python/src/ttiom/refdata.py SetWriter.finish).
// Never throws: a missing root or SHA256SUMS is false.
bool golden_listed(const std::filesystem::path& root, std::string_view set);

// A golden set, <root>/model/<set>, read by absolute position 0 .. end() - 1: position p < n_tokens from prefill/
// (row p - first_pos, first_pos.<point> where the point starts later), p >= n_tokens from decode/{p - n_tokens}/
// (row 0). The layers and points are the files', never the constants. Files open on first use and stay open (mmap).
// Move-only; not thread-safe. Errors throw std::runtime_error as
// "<set> <prefill|decode/kk|state/RRRRR> <L{ll}|top> <point> [position p]: <what> (<file path>)".
class Golden {
public:
    static Golden open(std::string_view set, const std::filesystem::path& root = refdata_qwen4_dir());

    Golden(Golden&&) = default;
    Golden& operator=(Golden&&) = default;
    Golden(const Golden&) = delete;
    Golden& operator=(const Golden&) = delete;

    const std::string& set() const { return set_; }
    std::int64_t n_tokens() const { return n_tokens_; }
    int n_decode() const { return n_decode_; }
    std::int64_t end() const { return n_tokens_ + n_decode_; }
    // The fed ids: the prompt, then the first n_decode decode ids.
    const std::vector<std::int32_t>& tokens() const { return tokens_; }
    // The prefill calls, [start, end).
    const std::vector<std::pair<std::int64_t, std::int64_t>>& calls() const { return calls_; }
    // The R of the state files, ascending.
    const std::vector<std::int64_t>& state_at() const { return state_at_; }
    // The manifest select's points of the prefill's or a decode step's file at a layer (kTop: top); empty where
    // the set has no such file.
    std::vector<std::string> points(int layer, bool decode) const;

    // Whether positions [first, first + count) of a point are held; never throws.
    bool holds(int layer, std::string_view point, std::int64_t first, std::int64_t count) const;
    // [count, ...] rows of an F32 point (rows) or an I32 or I64 point (index_rows).
    HostTensor<float> rows(int layer, std::string_view point, std::int64_t first, std::int64_t count) const;
    HostTensor<std::int64_t> index_rows(
        int layer, std::string_view point, std::int64_t first, std::int64_t count) const;
    // rows() of qsa.k or qsa.v: rows [0, R) are QSA's cache at R. Any other point throws.
    HostTensor<float> kv(int layer, std::string_view point, std::int64_t first, std::int64_t count) const;
    // The whole F32 (state) or I64 (state_index, engram.history) tensor of state/{R:05d}/L{ll}.safetensors.
    HostTensor<float> state(std::int64_t R, int layer, std::string_view point) const;
    HostTensor<std::int64_t> state_index(std::int64_t R, int layer, std::string_view point) const;
    // The derived router.probs: a softmax of router.logits per row in float64 (exp(x - max), summed in ascending
    // index), rounded to fp32.
    HostTensor<float> router_probs(int layer, std::int64_t first, std::int64_t count) const;

private:
    Golden() = default;

    struct Place {
        const RefDump* file;
        std::int64_t row;
    };
    std::filesystem::path path(int step, int layer) const;  // step -1: prefill
    const RefDump* file(int step, int layer) const;         // nullptr where there is no such file
    // The file and row of position p, or nullptr where not held; throws when `required`.
    Place place(int layer, std::string_view point, std::int64_t p, bool required) const;
    const RefDump& state_file(std::int64_t R, int layer, std::string_view point) const;
    template <class T, class Read>
    HostTensor<T> gather(int layer, std::string_view point, std::int64_t first, std::int64_t count, Read&& read) const;
    std::string where(const std::string& phase, int layer, std::string_view point) const;

    std::string set_;
    std::filesystem::path dir_;
    std::int64_t n_tokens_ = 0;
    int n_decode_ = 0;
    std::vector<std::int32_t> tokens_;
    std::vector<std::pair<std::int64_t, std::int64_t>> calls_;
    std::vector<std::int64_t> state_at_;
    // select: {"prefill" | "decode": {"L00" | "top": [points]}}
    std::map<std::string, std::map<std::string, std::vector<std::string>>> select_;
    mutable std::map<std::pair<int, int>, RefDump> files_;
    mutable std::map<std::pair<std::int64_t, int>, RefDump> state_files_;
};

}  // namespace ttiom::test::qwen4
