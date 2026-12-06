// SPDX-License-Identifier: Apache-2.0

// The Model a Model Directory holds (docs/MODELS.md § 6.1): its description, read before anything opens. The
// registry (src/models/registry.cpp) is the only shared engine code that names a Model.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/engine/hardware_defaults.hpp"

namespace ttiom {
class ModelDir;
struct ModelFiles;
}  // namespace ttiom

namespace ttiom::dense {
class LayerRecipe;
struct Config;
}  // namespace ttiom::dense

namespace ttiom::engram {
class HashPolicy;
}

namespace ttiom::engine {

class Codec;
class Config;
class FakeKvPolicy;
class KvPolicy;
class KvReachRule;
struct FakeCodec;

struct ModelLimits {                      // a shared key's range under this Model
    std::int64_t max_context;             // context_length's maximum
    std::int64_t chunk_granule;           // prefill.chunk_tokens, .shared_chunk_tokens: a multiple of it
    std::int64_t chunk_granule_above;     // above it, also a multiple of it (0: no such step)
    std::vector<std::string> host_forms;  // host.form's values; the first is the built-in default
};

struct ModelConstants {  // the fixed values: read where no pack is open; each recipe checks its pack against them
    int layers;          // Backbone layers
    int experts;         // Routed Experts per layer
    int k;               // Routed Experts per token
    int restore_ids;     // the Engram hash history, ModelInfo::restore_ids and restore()'s tail; 0: no Engram
};

struct LedgerModel {                 // the memory ledger's measured constants (docs/architecture.md § 10.8), in bytes
    std::uint64_t engram_allowance;  // the Engram File's page-cache allowance
    std::uint64_t fixed_buffers;     // the dense and scratch buffers
    std::uint64_t prefill_per_row;   // the prefill window's buffers per chunk row
    std::uint64_t sweep_per_row;     // a sweep's buffers per row past the chunk
    std::uint64_t session_token_bytes;  // per Session and context token
};

class Model {  // one per process; const, so thread-safe
public:
    virtual ~Model() = default;
    virtual std::string_view id() const = 0;             // key owners, hardware.model, fake.model
    virtual std::string_view served_name() const = 0;    // ready.model
    virtual std::string_view manifest_name() const = 0;  // manifest.json's "model"
    virtual const ModelLimits& limits() const = 0;
    virtual const ModelConstants& constants() const = 0;
    virtual const std::vector<HardwareRow>& hardware_rows() const = 0;
    // The Model Directory's file roles and shape, which ModelDir::open checks (docs/MODELS.md § 6.4).
    virtual ModelFiles files() const = 0;
    // The manifest roles whose entries the Prompt Cache namespace hashes under this host.form (kv_identity);
    // std::invalid_argument naming a form the Model lacks.
    virtual std::vector<std::string> kv_files(std::string_view host_form) const = 0;
    // The memory ledger's measured constants.
    virtual LedgerModel ledger() const = 0;
    // The device's codec, from the Model Directory's files.
    virtual std::unique_ptr<Codec> open_codec(const ModelDir&) const = 0;
    // The end tokens (ModelInfo::end_ids, the primary first): its end texts through Codec::special, so the device's
    // and the fake's codec give the set from the same texts. std::runtime_error naming a text the codec lacks.
    virtual std::vector<std::int32_t> end_ids(const Codec&) const = 0;
    // The fake Model's description: its ByteCodec and the fake's logit ids.
    virtual const FakeCodec& fake_codec() const = 0;
    // The layer recipe of the Model Directory's Device Pack (docs/MODELS.md § 6.3): its hyperparameters parsed and
    // checked against constants() and the Config, its RecipeShape (the MoeShape among it); no device work, which
    // LayerStack::open does. std::invalid_argument naming a mismatch.
    virtual std::unique_ptr<dense::LayerRecipe> open_recipe(const ModelDir&, const dense::Config&) const = 0;
    // The Engram hashing of the Model Directory's Engram File (docs/MODELS.md § 6.12); nullptr for a Model without
    // Engram. Errors name the file and the Model.
    virtual std::unique_ptr<engram::HashPolicy> engram_policy(const ModelDir&) const = 0;
    // The Prompt Cache's layout on the device for this configuration (docs/MODELS.md § 6.6).
    virtual std::unique_ptr<KvPolicy> kv_policy(const Config&) const = 0;
    // The reach rule of `sets` KV sets (kv_sets, the device's after its memory ledger), with prefill.layer_skip's tail
    // (ModelInfo::layer_skip_tail; 0: no skip); both backends drive it from their calls.
    virtual std::unique_ptr<KvReachRule> reach_rule(
        const Config&, std::int32_t sets, std::int64_t layer_skip_tail) const = 0;
    // FakeBackend's layout: the fake Model's policy at 16-B rows, every payload a run of FakeCells.
    virtual std::unique_ptr<FakeKvPolicy> fake_kv_policy() const = 0;
};

// The policy's history (0 for none) against the description's Engram history (ModelConstants::restore_ids):
// std::invalid_argument naming the Model and both values when they differ.
void check_engram_policy(const Model&, const engram::HashPolicy*);

// The Model of a manifest name, or of an id; std::invalid_argument naming it and the known ones.
const Model& model_for_manifest(std::string_view name);
const Model& model_by_id(std::string_view id);

}  // namespace ttiom::engine
