# Models

ttiom runs two Models, DeepSeek-V4.1-Flash ("DeepSeek") and Qwen4-35B-A3B ("Qwen"), with one `build/ttiom` binary: an engine process reads which Model its Model Directory holds and builds that Model's parts behind shared interfaces (`docs/adr/007-qwen4-35b.md`, "One engine binary runs every Model, chosen at runtime"). This document is the design of those seams: what a Model provides (§ 1), the rules every seam keeps (§ 2), which parts are shared and where each lives (§ 3), how to add a Model (§ 4), which engine feature works for which Model (§ 5), one section per seam (§ 6), and what the seams leave room for: two to four cards (§ 7), vision (§ 8) and MTP / a Drafter (§ 9). Qwen's per-layer data flow, device memory budget and precision are in `docs/architecture.md` § 11; DeepSeek's are the rest of that document. Decisions are in `docs/adr/007-qwen4-35b.md`.

The seams are designed here; DeepSeek moves onto them and Qwen is built on them in later Issues of `007-QWEN4-35B` (its re-plan). Where a seam's code does not exist yet, its section says which Issue builds it, and "Docs later" names the document each later change lands in.

## 1. What a Model provides

A Model is a set of adapters, each the implementation of one shared interface. The engine holds one Model per process; the server holds the chat format of the engine's Model.

| Part | Shared interface | DeepSeek's | Qwen's | Seam |
|---|---|---|---|---|
| Identity and description | `engine::Model` (id, served name, key ownership, limits, hardware column, factories) | `models::deepseek::model()` | `models::qwen4::model()` | § 6.1 |
| Layer recipe | `dense::LayerRecipe`, `LayerProgram` over the shared `dense::LayerStack` Runtime | mHC, MLA-like sparse attention with window ring, compressor, indexer, Engram add | GR read/write, Gated DeltaNet, QSA, Engram add with conv | §§ 6.2, 6.3 |
| Session state | `dense::SessionState` (reset, KV I/O) | KV Groups, window rings, compressor state, index keys | QSA KV, pooled index keys, index-key tails, Recurrent State, conv states | § 6.5 |
| Prompt Cache layout | `engine::KvPolicy` | format 1 (§ 8.2.10 of `docs/architecture.md`) | format 2 (BFP8_b KV) or 3 (bf16 KV) (§ 6.6) | § 6.6 |
| Hyperparameters | parsed by the recipe from the Device Pack | `ModelArgs` from `config.inference` | `Qwen4Args` from `config.hf` | § 6.4 |
| Codec and end tokens | `engine::Codec` (`TokenizerCodec`), `Model::end_ids` | tokenizer in ISTA shard 1; ends {1} | tokenizer keys in the Device Pack; ends {248046, 248044} | § 6.7 |
| Chat format | `chat::ChatFormat` | DSML, effort lines | ChatML, `<tool_call>` XML, effort system line | § 6.8 |
| Converter rules | `ttiom.convert` `ModelRules` | `ttiom.deepseek.convert` | `ttiom.qwen4.convert` | § 6.4 |
| MoE shape | `moe::MoeShape` | dim 5,120, inter 2,304, k 6, 384 experts, clamp ±10, FP8 activation rounding | dim 2,048, inter 512, k 8, 256 experts, no clamp, no rounding | §§ 6.3, 6.11 |
| Router score function | `dense::RouterStage` (per Model) over the shared `route_rows` | `sqrt(softplus(x·W))`, bias, ×1.5 | softmax, no bias, ×1 | § 6.3 |
| Engram hashing and rows | `engram::HashPolicy`, `engram::RowFormat` | token map, 2–4-grams, 2 tables, 3-id history | raw ids, 2–3-grams, 1 table, EOS cut, 2-id history | § 6.12 |
| Usage Profile | the existing file format | shipped from DeepSeek's Calibration Set | shipped from Qwen's Calibration Set | § 6.11 |
| Perf layout | `perf::Breakdown` sized by the Model description's layer count (equal to `RecipeShape::moe.layers` by the recipe's check) | 40 layers, 81 segments | 40 layers, 81 segments | § 6.13 |
| Eval and golden data | `ttiom-eval`'s Model data; `docs/REFDATA.md`'s layout | `data/teacher/set.ids.json`, `refdata/` | `data/teacher/qwen4.ids.json`, `refdata-qwen4/` | § 6.14 |
| Memory ledger constants | `engine::LedgerModel` | today's measured constants | measured by Qwen's tuning Issue | § 6.2 |

## 2. Rules

Each rule is stated once here; the seams of § 6 cite it.

- **R1 Per-Model directories, no per-Model branch.** Each Model's code lives in its own directories (§ 3), behind the interfaces of § 1. A shared function never tests which Model runs (`if (qwen)`, a switch on the Model id or served name, a flag that stands for "this is Model X"): what differs is a virtual call on the Model's adapter or a value the adapter returns. A value of the Model's description that names the math or a capability (a clamp limit, an activation rounding, a layer-skip tail, 0 for none) is such a value, and shared code may act on it. A Model-keyed data table (the hardware defaults, key ownership) is data, not a branch. Code is shared where sharing removes real complexity (the deletion test: the step loop and its traces, placement, the Prompt Cache store), and a shared mechanism is never copied into a Model. Below that line readability wins over reuse: a Model's own code is written for that Model, in the order its math reads, and may repeat a few lines of another Model's rather than bend a shared abstraction to fit both (§ 6.3, item 9). Checked in review (`docs/REVIEW.md` § Inference engine).
- **R2 Per-Model keys.** A config key that only one Model uses is that Model's (`docs/engine.md` names the owner) and is a config error when set under another Model. A shared key whose valid values differ by Model (`host.form`, `context_length`'s maximum) takes its range from the Model (§ 6.9).
- **R3 Hardware defaults by Model.** The hardware defaults table has a Model column: a row is chosen by (Model, cores, cap) (§ 6.9).
- **R4 Every DeepSeek feature classified.** Every engine feature built for DeepSeek is shared (generalized: it works for every Model through the seams) or per-Model (§ 5). A per-Model feature a Model lacks is a config error under it, never a silent no-op. Nothing is ported to Qwen beyond the Epic's Acceptance Criteria.
- **R5 Generalized placement.** Expert placement is the existing mechanism (Expert Cache, Host Cache, Offline Experts, Placement Policy, Usage Profile) for every Model, with no special case for "every Routed Expert fits": the Policy then keeps all Hot and the Cold Expert pool idles (§ 6.11).
- **R6 Reproducible Mode for every Model.** A run in Reproducible Mode repeats exactly for Qwen as for DeepSeek: placement is frozen (`static`), the calls a request's rows take depend only on the request and the configuration, and every reduction and tie has a fixed order (§ 6.6, § 6.10, `docs/architecture.md` § 11.4). Output independent of the placement (the Expert Cache's size) needs every pick on one path in one order, since the device's and the CPU's expert kernels accumulate differently: the shared key `moe.reproducible_tier` `host` runs every pick on the CPU in Reproducible Mode (§ 6.11, item 6).
- **R7 Shared penalties.** Presence and frequency penalties are shared sampler features (protocol, engine sampler, server) for every Model; `logit_bias` stays ignored (§ 6.10).
- **R8 End-token set.** A Model has a set of end tokens, not one EOS; everything that knew "the EOS" works on the set (§ 6.7).

## 3. Shared and per-Model parts

Model identifiers are `deepseek` and `qwen4` (the `ttiom.qwen4` package and the pre-tokenizer `qwen4` of `007-QWEN4-35B/TOKENIZER` use the same). Per-Model code goes into a `<model>/` directory of the library that uses it, so the library boundaries of `AGENTS.md` § Layout hold: `ttiom_chat` links no engine library, and `ttiom_placement`, `ttiom_prompt_cache`, `ttiom_grammar` and `ttiom_protocol` have no per-Model code at all.

| Part | Shared or per-Model | Directory |
|---|---|---|
| Engine loop, scheduler, config registry, Prompt Cache's engine side, `DeviceBackend`, `FakeBackend`, `engine::Model` and its registry | shared | `src/engine/`, `include/ttiom/engine/`; the registry `src/models/registry.cpp` |
| A Model's engine adapters: `Model`, `LayerRecipe`, stages, `SessionState`, `KvPolicy`, hyperparameters, Engram `HashPolicy` and `RowFormat`, ledger constants | per-Model | `src/models/<model>/` (namespace `ttiom::models::<model>`): `model.cpp`, `dense/` (recipe, stages, state, KV I/O), `engram/`; DeepSeek's dense code in `src/models/deepseek/dense/` is in `ttiom::models::deepseek` (`::attn`, `::hc`, `::kv_io`, `::testing`) |
| Shared Runtime of the layer stack: traces, shapes, buffers mechanism, run and sweep loops, hook-phase order, head and sampling mechanism, `dram_sharded` mechanism, `Weights` by name, points (namespace `ttiom::dense`) | shared | `src/dense/`, `include/ttiom/dense/` |
| MoE: `MoeStep`, `HotExpertFfn`, Expert Cache, Host Cache, Host Forms and kernels, reader, `route_rows` | shared, sized by `MoeShape` | `src/moe/`, `src/devexp/`, `src/cache/`, `src/hostcache/`, `src/host/`, `src/reader/`, `src/dense/routing.*` |
| Placement Policy, Usage Profile, routing trace | shared | `src/placement/` (`ttiom_placement`) |
| Engram host machinery: `Lookup`, `RowReader`, `SessionHashers`, the hook's host phases | shared, with a per-Model `HashPolicy` and `RowFormat` | `src/engram/` |
| Device ops | shared: every op has a Model-free contract | `src/ops/<name>/` |
| Tokenizer (BPE core, unicode tables, pre-tokenizers chosen by `tokenizer.ggml.pre`) | shared | `src/tokenizer/` |
| Loader: GGUF reader, pack readers, `ModelDir` checks | shared, with the Model's file set | `src/loader/` |
| Prompt Cache store, grammar, protocol | shared (no per-Model code) | `src/prompt_cache/`, `src/grammar/`, `src/protocol/` |
| Chat: `Chat`, `Effort`, `Rendered`, `OutputEvent`, `PartsBuilder`, `Recorder` and the segment marks, the output grammar's composition, JSON-Schema grammar, cause classification's generic rules, `chat::ChatFormat` and `format_for` | shared | `src/chat/`, `include/ttiom/chat/`; tests `test/chat/` |
| A Model's chat format: template, output parser, calls block, `CauseRules`, effort mapping and sampling defaults, tool texts | per-Model | `src/chat/<model>/` (namespace `ttiom::chat::<model>`, DeepSeek's `src/chat/deepseek/`); tests and oracles `test/chat/<model>/`, oracle data `test/data/chat/<model>/` |
| Server | shared (no per-Model code) | `src/server/` |
| Converter: GGUF writer, pack writers, journal, checksums, manifest, verify, tile layout, Coded page encoder, RTN codecs | shared | `python/src/ttiom/convert/` |
| A Model's converter rules, hyperparameter keys, tokenizer and Engram sources, expert quantization choice | per-Model | `python/src/ttiom/<model>/convert/`; Qwen's tokenizer builder stays `ttiom.convert.qwen4_tokenizer` (TOKENIZER's interface) |
| Python per-Model support: tokenizer and encoder (Qwen: `ttiom.qwen4.tokenizer()`, `encoder()`), chat oracles' references, `model_data.py` (the Model's `ModelData` and `ChatEncoder`) | per-Model | `python/src/ttiom/<model>/`; DeepSeek's existing `ttiom.ref` (REF, DeepSeek's model port) and `ttiom.client.encoding` stay where they are, documented as DeepSeek's |
| Quality metrics, rows, `ttiom-eval`, client, the Model registry `ttiom.models` | shared, given the Model's data | `python/src/ttiom/{quality,eval,client}/`, `python/src/ttiom/models.py` |
| Teacher and golden tools | per-Model | `tools/golden/` (DeepSeek), `tools/qwen4-teacher/` (Qwen, `007-QWEN4-35B/TEACHER`) |
| Tests | per-Model tests beside their code's Model; shared tests stay | `test/models/<model>/`, `test/chat/<model>/`, `test/data/<model>/`; per-Model test support `test/support/<model>/` |
| Data | per-Model | `$TTIOM_DATA_DIR/refdata/`, `teacher/` (DeepSeek); `refdata-qwen4/`, `teacher-qwen4/`, `calibration-qwen4/` (Qwen) |

DeepSeek's code moves into these directories as part of the refactor Issues that put it on each seam (the `SEAMS` group of the re-plan); its tests move with it.

## 4. Adding a Model

1. **Identity** (§ 6.1): add `src/models/<model>/model.cpp` implementing `engine::Model` (id, served name, manifest names, end tokens, owned keys, limits, ledger constants, factories) and its entry in `src/models/registry.cpp`; give the converter the manifest name. Docs: this file's § 1 and § 5, `docs/engine.md` (keys, hardware rows).
2. **Converter** (§ 6.4): `python/src/ttiom/<model>/convert/rules.py` with the Model's `ModelRules` object `RULES` (file set, tensor classes, config keys, tokenizer keys, Coded Pack pages, Engram sources, extra source directories, own subcommands), and its `config.json` `model_type` in `ttiom.convert.registry`'s table; its tests under `python/tests/<model>/convert/`. Docs: `docs/formats.md` (the Model Directory's files for the Model).
3. **Codec** (§ 6.7): the tokenizer keys the converter writes and, when the pre-tokenizer is new, its split and `join_start` in `src/tokenizer/`. Docs: `docs/formats.md` § Model Directory.
4. **Layer recipe and Session state** (§§ 6.3, 6.5): `src/models/<model>/dense/`; each new device op an `OP-<NAME>` Issue (`AGENTS.md` § Planning). Docs: `docs/architecture.md` (a section for the Model).
5. **Prompt Cache layout** (§ 6.6): the Model's `KvPolicy` and its Restore Point contents. Docs: `docs/PROMPT-CACHE.md` (sizes).
6. **MoE shape, placement** (§ 6.11): `MoeShape` values; a shipped Usage Profile from the Model's Calibration Set. Docs: `docs/EXPERT-PLACEMENT.md`.
7. **Engram** (§ 6.12), when the Model has one: `HashPolicy`, `RowFormat`, the device term as a recipe stage.
8. **Chat format** (§ 6.8): `src/chat/<model>/`, oracles in `test/chat/<model>/`; `python/src/ttiom/<model>/model_data.py` (the Model's `ModelData` and `ChatEncoder`) and its id in `ttiom.models`. Docs: `docs/SERVER.md` (effort, sampling defaults, client configs).
9. **Eval and golden data** (§ 6.14): Teacher rows, ids files, golden data in `docs/REFDATA.md`'s layout. Docs: `docs/REFDATA.md`, `docs/BENCHMARKS.md`.
10. **Feature table** (§ 5): classify every feature for the new Model; its per-Model keys under R2.

## 5. Feature table

Every key of `docs/engine.md` § Configuration keys (by key or key group), every engine feature of `GLOSSARY.md` §§ Running a step, Experts, Host Cache and reads, Prompt Cache, the `rounding` op and the prefill layer skip. **Class:** shared (generalized) or per-Model. **Qwen:** works; config error; or later, with the item of the re-plan (`proposed-order.md` of `007-QWEN4-35B/DESIGN`) that makes it work. "Doc" is where the change for Qwen lands.

| Key or feature | Class | DeepSeek | Qwen | Doc |
|---|---|---|---|---|
| `model_dir` | shared | works | works: the Model comes from its manifest (§ 6.1) | `docs/engine.md` |
| `context_length` | shared, range from the Model | 1–131,072 | 1–1,048,576; later: `QWEN-RUNS/LONG-CONTEXT` for > 128k | `docs/engine.md` |
| `sessions` | shared | 1–32 | 1–32 works: state per Session § 6.5 (`qwen4_sessions`, `qwen4_sessions32`) | `docs/engine.md` |
| `reproducible` | shared | works | works (`qwen4_engine_repro`; `moe.reproducible_tier` as that row says) | `docs/engine.md` |
| `moe.reproducible_tier` (`frozen`, `host`) | shared | works: `host`'s routed outputs at budgets "auto" and 0 bitwise equal (`moe_repro_fast`) | works: `host` gives output independent of the Expert Cache's size (§ 6.11 item 6; `qwen4_engine_repro_tier`) | `docs/engine.md` |
| `step_timeout_ms`, `input.max_line_bytes` | shared | works | works | — |
| `device.id`, `device.trace_region_mib` | shared | works | works (`qwen4_trace`): 160 MiB covers Qwen's 81 captures at 1 Session, 86.4 MiB with the all-Hot MoeStep (`QWEN-STACK/RUNTIME/MOE-TRACE-SIZE`), 24.8 MiB with Routed Experts zeroed | `docs/engine.md` |
| `prefill.chunk_tokens`, `prefill.shared_chunk_tokens` | shared, granule from `ModelLimits` | multiple of 32, of 256 above 256 | the same granule (`qsa_attention` takes any multiple of 32) | `docs/engine.md` |
| `prefill.sweep_tokens` (Prefill Sweep) | shared (generalized) | works | works: a sweep runs each layer's chunks in order, so the Recurrent State and KV of layer L flow from chunk c − 1 to c (§ 6.3); bitwise equal to chunk by chunk (`qwen4_sweep`); `"auto"` is the chunk at MXFP4 (every record resident) | `docs/architecture.md` § 11 |
| `prefill.layer_skip` (prefill layer skip) | per-Model: DeepSeek's (its ratio-1 KV source, `docs/architecture.md` § 8.2.10 rule 5) | works | config error: every Qwen layer's state is needed for later rows | `docs/engine.md` |
| `threads.step_cpu`, `threads.aux_cpus` | shared | works | works | — |
| `host.cpus`, `host.spin_us`, `host.decode_spin_us` | shared | works | works | — |
| `host.form` (Host Form) | shared, values from the Model | `iq2_xs`, `mxfp4` | works: `mxfp4`, `bfp8_b` (the run's expert form on both sides, § 6.4; `bfp8_b`: `qwen4_engine_bfp8`); `iq2_xs` a config error | `docs/engine.md`, `docs/EXPERT-PLACEMENT.md` |
| `engram.decode_readers`, `engram.batch_readers`, `engram.cpus` (Engram) | shared (generalized host machinery) | works | works | `docs/engine.md` |
| `memory.cap_mib`, `memory.lock_host_variants` (Host Memory Cap, Memory Ledger) | shared, ledger constants from the Model | works | works: first measured by `QWEN-STACK/ASSEMBLY` (`ledger_ratio` 1.000 at a 128 GiB cap), final by `QWEN-RUNS/PLACEMENT` | `docs/architecture.md` § 10.8 |
| `prefill.stream_slots` (Stream Slot, Chunk Step) | shared | works | works | — |
| `moe.host_fill` (Fill) | shared | works | works | — |
| `moe.skip.*` (eight keys) | shared, bounds from `MoeShape` (`min_keep` 1 … k, `substitute_top` k + 1 … experts, `layer_thresholds` 0 … layers − 1) | works | works: `Config::finish` checks the bounds from the Model's description (`check_skip_bounds`) | `docs/engine.md` |
| `cache.budget_mib`, `cache.reserve_mib`, `cache.verify_checksums`, `cache.write_kib` (Expert Cache) | shared | works | works: the reserve rule holds for Qwen, a chunk's transients peak at 128 MiB under the 600 MiB reserve (`qwen4_trace_long`), every expert Hot at 128k (`docs/architecture.md` § 11.2) | `docs/engine.md` |
| `reader.*` (six keys: `cpus`, `depth`, `part_kib`, `engram_drive_depth`, `replica_dirs`, `replica_choice`) | shared | works | works (Replicas of Qwen's Coded Packs) | — |
| `placement.policy`, `placement.strata.*`, `placement.tiered.*` (Placement Policy, Promotion, Eviction, Commit, Swap Tick) | shared | works | works; Qwen's defaults tuned in `QWEN-RUNS/PLACEMENT` | `docs/EXPERT-PLACEMENT.md` |
| `placement.profile.*`, `placement.trace` (Usage Profile, routing trace) | shared format, per-Model shipped data | works | works: Qwen's shipped profile from the Teacher's router over its Calibration Set (`data/usage-profile-qwen4/`) | `docs/formats.md` |
| `log.level` | shared | works | works | — |
| `perf.breakdown`, `perf.sync_segments`, `perf.layer_events` | shared, layout from the Model description's layer count (§ 6.13) | works | works | `docs/PERF.md` |
| `prompt_cache.*` (13 keys: `device.sessions`, `host.mib`, `ttl`, `orphan_ttl`, `min_tokens`, `log.break_tokens`, `log.dir`, `salt`, `reproducible`, `ssd.dirs`, `ssd.fsync`, `ssd.write_mib_s`, `ssd.persist`) (Prompt Cache, Cache Entry, Tier, Cache Group) | shared store and engine side, layout per Model (§ 6.6) | works | works (policy and device KV I/O; through the engine from `QWEN-STACK/RUNTIME`; the device, host and SSD Tiers bitwise through the engine: `qwen4_engine_cache_exact`, `qwen4_engine_cache_ssd`) | `docs/PROMPT-CACHE.md` |
| Cache Block | shared name, contents per Model | KV source rows, 1,638,400 B / 512 positions | QSA K/V and pooled index keys, 5,744,640 B / 512 positions (§ 6.6) | `docs/PROMPT-CACHE.md` |
| Restore Point | shared rules, contents per Model | ring + odd-R compressor state | Recurrent State, conv states, Engram conv history, index-key tails (§ 6.6) | `docs/PROMPT-CACHE.md` |
| `fake.*` (16 keys, with `fake.model`) | shared fake, Model from `fake.model` | `fake.model` `deepseek` (default) | works: `fake.model` `qwen4`, Qwen's specials, end ids, run rule and KV rules | `docs/engine.md` |
| Step Thread, Traced Segment, Hook Phase | shared mechanism, segment contents per recipe | works | works (`qwen4_trace`) | `docs/architecture.md` § 11 |
| KV Group | per-Model: DeepSeek's | works | none (Qwen's QSA layers each keep their own KV) | — |
| Recurrent State | per-Model: Qwen's | none | works: `GdnState` (§ 6.5), read and written in place by the GDN stage's 32-row shape (`OP-GDN-STEP`) and chunk shape (`chunk_gated_delta_rule`), within bound against HF at 30 layers (`qwen4_gdn_full`) | `docs/architecture.md` § 11 |
| Score Window | shared (generalized) | works | works: `OP-GDN-STEP` runs a window as one part of ≤ 16 rows (`QWEN-STACK/GDN`) | — |
| Routed, Hot, Cold, Offline Expert; Expert Cache; Host Cache; Promotion; Eviction | shared | works | works through `MoeShape` (`MoeStep` on the MXFP4 Coded Pack: `qwen4_moe_direct`, `qwen4_moe_all_hot`) | `docs/EXPERT-PLACEMENT.md` |
| Shared Expert | per-Model stage | clamped SwiGLU | works: SwiGLU × sigmoid gate | `docs/architecture.md` § 11 |
| Calibration Set | per-Model data | works | `007-QWEN4-35B/CALIB` | — |
| Size Class, Reserve, Demand Read, Transient, Lingering Transient, Wave, Duplicate, Tail Duplicate | shared | works | works (one Size Class per Host Form record size) | — |
| `rounding` op (FP8/FP4 activation rounding) | per-Model: DeepSeek's (its QAT) | works | not used (Qwen has no activation QAT) | — |
| Drafter (MTP / DSpark) | per-Model, not built | not built | not built (§ 9) | — |

## 6. Seams

Each seam names its shared part, DeepSeek's and Qwen's parts, the interface between them (C++ or Python names and the data they carry) and the directory of each part, then answers the points `007-QWEN4-35B/DESIGN`'s Spec set for it. The re-plan Issue that builds each change is named in `proposed-order.md`; "Docs later" names the document it updates.

### 6.1 Model identity

- **Shared:** `engine::Model` and its registry; `Config::finish` reading the Model; `ready.model`; the server's `model.id` default.
- **DeepSeek:** manifest name `DeepSeek-V4.1-Flash-1017`, id `deepseek`, served name `deepseek-v4.1-flash`.
- **Qwen:** manifest name `Qwen4-35B-A3B`, id `qwen4`, served name `qwen4-35b-a3b`.
- **Directories:** `include/ttiom/engine/model.hpp`, `src/models/registry.cpp` (shared); `src/models/<model>/model.cpp`.

```cpp
namespace ttiom::engine {  // include/ttiom/engine/model.hpp
struct ModelLimits {  // a shared key's range under this Model
    std::int64_t max_context;             // context_length's maximum
    std::int64_t chunk_granule;           // prefill.chunk_tokens, .shared_chunk_tokens: a multiple of it
    std::int64_t chunk_granule_above;     // above it, also a multiple of it (0: no such step)
    std::vector<std::string> host_forms;  // host.form's values; the first is the built-in default
};
struct FakeCodec {  // include/ttiom/engine/codec.hpp: the fake Model's ByteCodec and fake logits; byte b is id 3 + b
    std::vector<std::pair<std::string, std::int32_t>> specials;  // text, id: exactly ids 0–2 and 259 .. vocab − 1
    std::vector<std::int32_t> held_ids;    // always −30
    std::vector<std::int32_t> markup_ids;  // at fake.markup_logit when it is set (bytes or specials)
};
struct ModelConstants {  // the fixed values: read where no pack is open; each recipe checks its pack against them
    int layers;       // Backbone layers
    int experts;      // Routed Experts per layer
    int k;            // Routed Experts per token
    int restore_ids;  // the Engram hash history, ModelInfo::restore_ids and restore()'s tail; 0: no Engram
};
struct LedgerModel {  // the memory ledger's measured constants (docs/architecture.md § 10.8), in bytes
    std::uint64_t engram_allowance;     // the Engram File's page-cache allowance
    std::uint64_t fixed_buffers;        // the dense and scratch buffers
    std::uint64_t prefill_per_row;      // the prefill window's buffers per chunk row
    std::uint64_t sweep_per_row;        // a sweep's buffers per row past the chunk
    std::uint64_t session_token_bytes;  // per Session and context token
};
class Model {  // one per engine process; const after construction, so thread-safe
public:
    virtual ~Model() = default;
    // Description: what Config and the server need before anything opens.
    virtual std::string_view id() const = 0;             // "deepseek", "qwen4": key owners, hardware.model, fake.model
    virtual std::string_view served_name() const = 0;    // ready.model
    virtual std::string_view manifest_name() const = 0;  // manifest.json's "model"
    virtual const ModelLimits& limits() const = 0;
    virtual const ModelConstants& constants() const = 0;
    virtual const std::vector<HardwareRow>& hardware_rows() const = 0;
    // Factories, each added by the SEAMS leaf named, in DeviceBackend::open's order (§ 6.2).
    virtual ModelFiles files() const = 0;  // MODEL-FILES: the Model Directory's roles and shape, ModelDir::open's (§ 6.4)
    // MODEL-FILES: the manifest roles kv_identity hashes under this host.form (§ 6.2); std::invalid_argument naming a
    // form the Model lacks.
    virtual std::vector<std::string> kv_files(std::string_view host_form) const = 0;
    virtual LedgerModel ledger() const = 0;  // MODEL-FILES: the memory ledger's measured constants (§ 6.2)
    virtual std::unique_ptr<Codec> open_codec(const ModelDir&) const = 0;  // the device's codec
    // Primary first (§ 6.7): its end texts through Codec::special, so the device's TokenizerCodec and the fake's
    // ByteCodec give the set from the same texts; std::runtime_error naming a missing text.
    virtual std::vector<std::int32_t> end_ids(const Codec&) const = 0;
    virtual const FakeCodec& fake_codec() const = 0;  // the fake Model's description (Settled 6)
    // LAYER-RECIPE: parses the hyperparameters and checks them against constants() and the Config (no device;
    // RecipeShape, its MoeShape); DeviceBackend::open calls it in step recipe, LayerStack::open loads it later.
    virtual std::unique_ptr<dense::LayerRecipe> open_recipe(const ModelDir&, const dense::Config&) const = 0;
    virtual std::unique_ptr<engram::HashPolicy> engram_policy(const ModelDir&) const = 0;  // ENGRAM-POLICY
    // KV-POLICY (§ 6.6): the Prompt Cache's layout on the device for this configuration (qwen4.kv_format); the reach
    // rule of `sets` KV sets with prefill.layer_skip's tail (0: none), which both backends drive; FakeBackend's layout.
    virtual std::unique_ptr<KvPolicy> kv_policy(const Config&) const = 0;
    virtual std::unique_ptr<KvReachRule> reach_rule(
        const Config&, std::int32_t sets, std::int64_t layer_skip_tail) const = 0;
    virtual std::unique_ptr<FakeKvPolicy> fake_kv_policy() const = 0;
};
const Model& model_for_manifest(std::string_view name);  // std::invalid_argument naming it and the known ones
const Model& model_by_id(std::string_view id);           // fake.model; the same
}  // namespace ttiom::engine

namespace ttiom::models::deepseek {  // src/models/deepseek/model.hpp: for its kv_policy and its recipe's check
struct KvSources {
    std::vector<std::pair<int, int>> sources;  // (layer, ratio) in layer order: (2, 2), (8, 2), (14, 2), (20, 1)
    int ring_layers, ring_positions;           // the window ring: 40 × kv_io::kRingPositions (127)
};
class Model final : public engine::Model {
    /* … */
public:
    const KvSources& kv_sources() const;
    moe::MoeShape moe_shape(const ModelDir&) const;  // moe_shape_of the pack's ModelArgs: Host Form tools and tests
};
const Model& model();
}  // namespace ttiom::models::deepseek
```

Settled:

1. **Where the Model Directory names its Model:** `manifest.json`'s `model` field, which the converter already writes (`docs/formats.md` § Manifest). No new file or key; the converter of each Model writes its manifest name.
2. **How startup reads it:** `Config::finish` reads the one field from `<model_dir>/manifest.json` (no other file opens, also under `--print-config` and `--calibrate-reader`), looks it up in the registry and keeps the `Model` (`Config::model()`) for the key checks (§ 6.9) and the hardware row; `DeviceParams::model` hands it to `DeviceBackend`. Tests give one through `ConfigOptions::model` (no manifest read, `fake.model` ignored). A missing manifest, a missing field or an unknown name is a config error on `model_dir` (exit 2). `--fake-backend` takes the Model from `fake.model` (`deepseek` by default) and reads no manifest. `ModelDir::open(dir, model.files())` then makes the full checks of today against the Model's file set (§ 6.4).
3. **The factory:** the registry maps the manifest name to the `Model`; `DeviceBackend` and `FakeBackend` take the `Model` and call its factories. The registry is a table of the two Models, the only shared engine code that names them. The served name is the key across the library boundary: the chat library's `format_for` (§ 6.8) and Python's `ttiom.models.model_data` (§ 6.14) each keep their own registry keyed by it, as they link no engine library; a test per Model checks that its `served_name()` is found in both, so a rename fails a test, not a startup.
4. **`ready` gains `model`**: the served name (`"model": "qwen4-35b-a3b"`). A new event field: no protocol change (`docs/ENGINE-JSONL.md` § Version).
5. **The server serves under that name:** `model.id` defaults to `""`, meaning `ready.model`; a set `model.id` and `model.aliases` work as today. The chat format is chosen from `ready.model`, never from `model.id` (§ 6.8). Before the first `ready`, Requests park as today; `/v1/models` answers 503 while `model.id` is unset and no `ready` came.
6. **The FakeBackend's Model:** `fake.model` (`deepseek` or `qwen4`): its `ByteCodec(model.fake_codec())` gets that Model's special texts, `info().end_ids` is `model.end_ids` on it, and `fake_logit_layout(model)` (`fake_backend.hpp`: vocab, primary end, held and markup ids) places the fake's logits, so `FakeBackend` and `ByteCodec` name no Model; DeepSeek's description is the ten specials of ids 0–2 and 259–265, held {0, 2}, markup `<` `/` `"` and `｜DSML｜` {63, 50, 37, 265}; Qwen's the seven of ids 0–2 (`<|endoftext|>`, `<|im_end|>`, `<|im_start|>`) and 259–262 (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`), end ids {1, 0}, held {0}, markup {63, 50, 37, 261, 262}, `pre` qwen4 and strings encoded alone (§ 6.7 Settled 5); its KV I/O that Model's `fake_kv_policy()` and `reach_rule` (16-B rows, § 6.6), its perf arrays the Model's layers. So the server's Qwen chat path and the Prompt Cache's Qwen rules are tested on the host, without the device. A fake Qwen is worth its small cost: the server's chat format tests and the engine's cache tests are host tests today, and a DeepSeek-only fake would leave Qwen's format and cut rules testable only on the device.

Docs later: `docs/ENGINE-JSONL.md` (`ready.model`), `docs/engine.md` (`fake.model`, startup), `docs/SERVER.md` (`model.id`), `docs/formats.md` § Manifest (each Model's name).

### 6.2 Backend and engine

- **Shared:** `engine::Backend`, `Engine`, scheduler, `DeviceBackend` (startup order, MoE wiring, reader, Host Form, memory ledger, counters, KV I/O dispatch), `FakeBackend`.
- **Per-Model:** what `DeviceBackend::open` asks the `Model` for: codec, end ids, `MoeShape`, layer recipe, Engram hash policy, `KvPolicy`, kv files, ledger constants.
- **Directories:** `src/engine/` (shared); `src/models/<model>/`.

Settled:

1. **One `DeviceBackend` over per-Model parts, not a Backend per Model.** By the deletion test: of `device_backend.cpp`'s 1,078 lines, the startup order, the reader and Host Form, the Usage Profile, `MoeStep`, the ledger, the Prompt Cache's KV I/O plumbing, counters and perf are the same for both Models; deleting a per-Model Backend would make that complexity reappear in both. What differs is a handful of factory calls, which `engine::Model` answers. Startup: config (with the Model) → `ModelDir::open(dir, model.files())` → step `recipe`, `model.open_recipe` (parses the hyperparameters and checks them against the description: layers, experts, k, KV sources; `prefill.layer_skip`'s layout) → Host Form (the recipe's `MoeShape`) → reader → Usage Profile → memory ledger (`model.ledger()`) → `model.open_codec` → MoE → Engram → device → `LayerStack::open(device, dir, config, recipe, moe, engram)` (weights, KV, shapes, hooks, traces) → `kv_io` (`model.kv_policy`, `model.reach_rule`) → `ready`.
2. **`ModelInfo` without DeepSeek fields.** No `bos` (nothing read it; Qwen has none; a test that needs DeepSeek's BOS takes `codec().special("<｜begin▁of▁sentence｜>")`); `end_ids` (§ 6.7) in place of `eos`, from `Model::end_ids` on the backend's own codec; `model` (the served name, added by `SEAMS/MODEL-IDENTITY`) and `restore_ids` (`ModelConstants::restore_ids`, 0 without Engram) are added. `layer_skip_tail` stays: it is a capability ("the backend may skip later layers of a chunk ending T before its target", 0 = never), read by the shared scheduler's `full_from` rule and set by `FakeBackend` too; DeepSeek's recipe sets it from `prefill.layer_skip`, Qwen's is always 0. Rejected: moving the rule into DeepSeek's code, a per-Model scheduler hook for one integer.
3. **Constants from the Model.** `device_backend.cpp`'s former `kLayers` and `kLogitColumns` are the description's layers and the recipe's `RecipeShape::vocab` (§ 6.3); `perf::Breakdown` takes a runtime layer count (§ 6.13); `dense/trace.hpp`'s segment count is 2 · layers + 1 from the Runtime's parsed hyperparameters; `LayerStack::open`'s refusal of anything but 40 layers of 5,120 and its `kMaxContext` 131,072 become the recipe's checks of its parsed hyperparameters, and `context_length`'s check against `ModelLimits::max_context`, its one owner. The fixed values (layers, experts, k, the restore ids) are owned by the Model's description (`ModelConstants`, § 6.1), so the readers that open no pack (`Config::finish`, `FakeBackend`, `kv_policy(config)`) have them; each recipe checks its parsed `ModelArgs` and its Engram `HashPolicy::history()` against them at open, a mismatch being an open error naming the value. Limits are in `ModelLimits`; the MoE dims beyond the fixed values in `MoeShape` (which `RecipeShape` holds).
4. **Memory ledger constants per Model.** The ledger's five measured constants are `LedgerModel`'s fields (`engram_allowance`, `fixed_buffers`, `prefill_per_row`, `sweep_per_row`, `session_token_bytes`), from `Model::ledger()` into `LedgerInputs::model`; DeepSeek's keep their values (and derivations, in `src/models/deepseek/model.cpp`), Qwen's were first measured by `QWEN-STACK/ASSEMBLY` (`docs/architecture.md` § 10.8) and get their final values from `QWEN-RUNS/PLACEMENT`. The ledger's arithmetic stays shared.
5. **`kv_identity(manifest, roles, host_form)`** hashes the manifest entries whose role is among `Model::kv_files(host_form)`'s manifest roles, then `host.form=<host_form>`: DeepSeek's `device-pack`, `coded-pack`, `engram` and (IQ2_XS) `host-pack`, byte for byte as before; Qwen's device pack, the run's Coded Pack and engram.

Docs later: `docs/engine.md` (startup), `docs/architecture.md` § 10.8 (ledger constants per Model).

### 6.3 Layer stack and stages

- **Shared Runtime** (`dense::LayerStack`): device and shapes (32 rows, the chunk), Traced Segments and their capture and replay, the run loop and the Prefill Sweep's layer-major loop, the order of hook phases (§ 1.5 of `docs/architecture.md`), the staging readback (L1), head mechanism and sampling (`sampling.cpp`), the embedding gather, `Buffers`' binding, the `dram_sharded` mechanism, `Weights` by name, `Context`, points for golden tests.
- **Per-Model layer recipe:** the stages, what each segment enqueues, where the Engram add runs, the Model's step tables, buffers, weight name table and `SessionState`.
- **Directories:** `src/dense/`, `include/ttiom/dense/` (shared; among them `tensor_helpers.*`, the mix column pitch, bf16 split and page views; `step_checks.*`, `check_step` and the sweep and Session bookkeeping; `compute_config.hpp`; `dram_sharded.*`, the mechanism over a table each Model passes as a value); `src/models/deepseek/dense/` (DeepSeek's layer recipe: `stages/` with `stages/attention/`, `hc.*`, `layer_table.*`, `kv_state.*`, `kv_io.*`, `kv_write.*`, `ring_copy.*`, `step_tables.*`, its step tables, `model_args.*`, `recipe.*`, `program.*`, `session_state.*`, `engram_add.*`, DeepSeek's Engram term, `dram_sharded_table.hpp`, its `dram_sharded` table, `testing.*`, its test `open` and accessors, `engram_testing.hpp`, the Engram add's test access, and `eager_state.*`, the test access to its KV state); `src/models/qwen4/dense/` (Qwen's: `args.*`, `Qwen4Args`, `check_args`, `shape`; `precision.*`; `recipe.*`, `Recipe` and its `load`; `program.*`, the segments and the stage slots; `stage.*`, `Stage`, `EngramStage`, `StageEnv`, `RecipeOptions` and the stages' shared helpers (`scratch`, `spec`, `mul`, `add`, `bf16_values`); `buffers.*`, its buffers and chunk sets; `step_tables.*`; `session_state.*`; `upload_rule.*` and `dram_sharded_table.hpp`, what `Weights` uploads and how; `testing.*`, the slot test seam). `Weights` takes each Model's `dense::UploadRule` (which Pack names it uploads and of which layer, the top names, any bf16 split) beside its `dram_sharded` table; DeepSeek's is `src/models/deepseek/dense/upload_rule.*`.

```cpp
namespace ttiom::dense {  // include/ttiom/dense/layer_stack.hpp
struct Context { /* … */ std::vector<int> engram_layers; };  // the recipe's engram_layers() with an Engram hook, else none
class EngramHook : public Hook {  // host phases begin, upload (both overloads), upload_rows, end
public:
    // Device phase: the layer's staging for the R-row shape, the tensor upload last wrote ([1,1,R,width] bf16
    // ROW_MAJOR for EngramStage). The same tensor at every call for a (layer, R): traces bake its address.
    virtual const ttnn::Tensor& rows(int layer, int R) = 0;
};
}  // namespace ttiom::dense

namespace ttiom::dense {  // include/ttiom/dense/layer_recipe.hpp
struct RecipeShape {          // what the shared Runtime and DeviceBackend size by, parsed once from the Device Pack
    moe::MoeShape moe;        // layers (= Backbone layers, 40 / 40), experts (= the staging's router columns,
                              // 384 / 256), k, dim (the MoE x width, 5,120 / 2,048), inter; § 6.11
    int vocab;                // logits: 129,280 / 248,320
    std::int64_t skip_tail;   // ModelInfo::layer_skip_tail under prefill.layer_skip; 0: no layer skip
    int skip_source;          // the layer after whose segment A a skipping chunk stops; −1: none
};
struct ShapeEnv {             // one per shape, the Runtime's; no Model field
    ttnn::MeshDevice& device; int R; const Config& config;
    int rows = 0; std::uint64_t step = 0; PointSink* points = nullptr; perf::Breakdown* breakdown = nullptr;
    int chunk = 0, chunks = 1;                        // a Prefill Sweep's bound chunk
    void point(std::string_view name, int layer, ttnn::Tensor&, const PointMap* = nullptr) const;
};
class SegmentHooks {          // device phases a program calls inside its segments; the Runtime's, per shape
public:
    void moe_combine(int layer, ttnn::Tensor& out);   // MoeHook::combine of `layer` into out (fp32 [R, dim])
    void moe_hot(int layer);                          // MoeHook::hot of `layer` on the program's moe_x()
    // EngramHook::rows(layer, R) of the segment's shape; nullptr without an Engram hook (a pointer, since tests open
    // stacks without one); std::logic_error for a layer outside the recipe's engram_layers().
    const ttnn::Tensor* engram_rows(int layer);
};
class LayerProgram {          // one shape's stages; device phases only enqueue (no host I/O, no allocation)
public:
    virtual ~LayerProgram() = default;
    virtual void tables(std::span<const Step> chunks) = 0;  // host P: 1 chunk step, a sweep's chunk steps, or 1 of
                                                            // 0 rows (capture); kept for their non-blocking writes
    virtual std::size_t write_tables(int chunk) = 0;        // chunk c's changed tables; the writes (perf::Write::p)
    virtual int head_row() const = 0;                       // the last chunk's head row (R if none)
    virtual void segment_a(int layer, SegmentHooks&) = 0;   // layer−1's FFN tail, Engram term, layer up to staging
    virtual void segment_b(int layer, SegmentHooks&) = 0;   // Shared Expert, then hooks.moe_hot(layer)
    virtual void segment_h(SegmentHooks&) = 0;              // the last layer's FFN tail, final mix, head
    virtual RouterStage& router(int layer) = 0;             // host pick from the L1 readback
    virtual HeadStage& head() = 0;
    virtual const ttnn::Tensor& moe_x() const = 0;          // the MoE input [R, dim] bf16 (MoeDeviceInput::x)
    virtual ttnn::Tensor& e0() = 0;                         // [R, dim] bf16 ROW_MAJOR: the embedding gather's rows
    virtual ttnn::Tensor& staging() = 0;                    // [R, dim/2 + experts] fp32 ROW_MAJOR: x ‖ scores
    virtual void add_chunk_sets(int extra) = 0;             // a Prefill Sweep's tensor sets (architecture § 4.4)
    virtual int chunk_sets() const = 0;
    virtual void bind_chunk(int c) = 0;
};
class LayerRecipe {           // one per LayerStack, which owns it: a Model's layers
public:
    virtual ~LayerRecipe() = default;
    virtual const RecipeShape& shape() const = 0;
    virtual std::vector<int> engram_layers() const = 0;     // ascending; EngramHook::upload before their segment A
    virtual void load(const Context&, MemoryReport&) = 0;   // dense weights (the Engram term's with a non-empty
                                                            // Context::engram_layers), then the Model's
                                                            // SessionState; their report entries (DeepSeek:
                                                            // weights, kv, kv_tile)
    virtual std::unique_ptr<LayerProgram> program(ShapeEnv&) = 0;  // per shape, after load
    virtual SessionState& state() = 0;                     // after load: the Model's Session state (§ 6.5)
};
}  // namespace ttiom::dense
```

Settled:

1. **Recipe over a shared Runtime, not a stack per Model.** Both Models have the same segment skeleton per layer: segment A_L (the previous layer's MoE combine and FFN tail, the Engram add at its layers, the mixer, the router), the L1 readback and host routing, segment B_L (Shared Expert and Hot Experts), and H. So the Runtime keeps the run and sweep loops, the hook phases' order, the traces and the readbacks, and calls the recipe for what a segment enqueues. `LayerStack::run` and `sweep` contain no per-Model branch (R1); `segment_a` etc. are virtual calls on the Model's program. Weighed for readability (the user's condition in the review): what the skeleton shares is ≈ 310 lines of `layer_stack.cpp` (`run`, `run_segment`, `route_rows`, `sweep`, 595–905 today) that carry the trace rules of `docs/architecture.md` § 6, the hook-phase order of § 1.5, the sweep's layer-major order and the perf marks, which must stay the same for both Models and are the hardest code in the stack to reason about; what a Model writes is ≈ 70 lines of segment bodies plus its stages. Two copies of the first would drift on exactly the rules that make traces correct, while the interface it costs is four calls and three getters. Rejected: a `LayerStack` per Model, which copies that loop code; `if (linear_layer(L))` branches in the shared loops (`research/engine-coupling.md` § 8).
2. **`StageSet`'s slots** (`ffn_add`, `ffn_hc_post`, `hc_attn`, `attention`, `hc_ffn`, `router`, `shared_expert`, `head`) are DeepSeek's recipe, not the shared interface; they move into `src/models/deepseek/dense/`. Qwen's stages, the twelve slots of its `Program` as built (`src/models/qwen4/dense/program.cpp`), with their owners: `gdn` (30 layers; `QWEN-STACK/GDN`), `qsa` (10 layers; `QWEN-STACK/QSA`), `engram` (an `EngramStage` on the hook's rows; `QWEN-STACK/ENGRAM`), `router` (a `dense::RouterStage`), `ffn_combine`, `shared_expert` (`QWEN-STACK/MOE`), `gr_read_attn`, `gr_write_attn`, `gr_read_ffn`, `gr_write_ffn` (`QWEN-STACK/GR/STAGES`), `final_mix`, `head` (a `dense::HeadStage`; `QWEN-STACK/GR/HEAD`). Each slot is one line of `Program`'s constructor under a comment naming its owner, calling the owner's factory; a Qwen `Stage` is a `dense::Stage` with `tables(step, chunk, StepTables&)`, made from Qwen's `StageEnv` (whose `weight(layer, name)` refuses a layer `RecipeOptions` left out). The identity twins (`StageChoice`) and the per-layer `runs`/`carry` choices serve DeepSeek's tests and layer skip: they move with DeepSeek's recipe, and Qwen's recipe gets such a mechanism only when its own tests need one.
3. **Hooks with dims as parameters.** `MoeInput::picks`/`weights` are rows × k, `x_host` rows × `dim`; `MoeDeviceInput::x_fp8` becomes `x` (`[1, 1, R, dim]` bf16: DeepSeek's after FP8 rounding, Qwen's the GR read output). `EngramHook` keeps its host phases (`begin`, `upload`) and loses its device phase `add`: the hook stages rows, and the Engram's device term is the recipe's stage (`SegmentHooks::engram_rows`), because it is Model math with per-Session state that belongs in the Model's Restore Point (§ 6.12).
4. **Router score function per Model over shared `route_rows`.** `RouterStage` is per Model (DeepSeek: `sqrt(softplus(x·W))` into the staging `x ‖ 384` scores; Qwen: fp32 softmax into `x ‖ 256` probabilities, `src/models/qwen4/dense/router.cpp`). `route_rows(scores, bias, k, route_scale)` stays shared: Qwen's `pick_rows` passes zero bias, k 8 and scale 1 (weights p / (Σ p + 1e-20), HF's `norm_topk_prob` renormalization), and top-k by probability equals top-k by logit with ties to the lower id, as HF's router (`research/deepseek-qwen-overlap.md` § 4). The staging's score columns are `RecipeShape::moe.experts`.
5. **Shared Expert** is a recipe stage in segment B (DeepSeek's clamped SwiGLU; Qwen's SwiGLU × sigmoid(`shared_expert_gate` · x), a scalar per row, into its fp32 `shared_y`, carried in the chunk sets). Qwen's `ffn_combine` rounds `routed` + `shared_y` to bf16 once, as HF's bf16 add. The combine order of `docs/architecture.md` § 3.4 (Cold ascending id, Hot slot order, routed = Hot + Cold, then Shared + routed) is shared.
6. **Chunk Step, Score Window, Prefill Sweep generalized.** A Chunk Step is MoE's (any Model). A Score Window is ≤ 16 rows of one Session in the 32-row shape: Qwen's GDN runs it as one part of `OP-GDN-STEP` (§ 11.1 of `docs/architecture.md`). A Prefill Sweep runs each layer's chunks in order, so a chunk reads layer L's Recurrent State, conv state and KV as left by the chunk before, as DeepSeek's compressor state; DeepSeek's chunk-ring copy-in and copy-out at `sessions` > 1 become `SessionState::begin_call` / `end_call` (§ 6.5), which Qwen's state leaves empty.
7. **Step tables:** the shared `StepTables` write mechanism (P, only changed tables) stays; their contents are per Model through `LayerProgram::tables` (DeepSeek's window slots and visibilities; Qwen's part table for `OP-GDN-STEP`, QSA valid lengths and positions, index-key tail slots, Engram conv history slots). Qwen's `StepTables` is a registry of named u32 tables: the program adds GR's `positions` (each row's absolute position, padded rows 0) and `head_row` (0 at the chunk's last valid row, `ops::skip_row` elsewhere); each stage adds its own at construction and fills them in its `Stage::tables`, which `Program::tables` calls per chunk in segment order; `write` writes a table only when its bytes changed.
8. **Hyperparameters** are parsed by each recipe from the Device Pack (§ 6.4): DeepSeek's `ModelArgs` keeps its all-required fields; Qwen's `Qwen4Args` (`src/models/qwen4/dense/args.hpp`) has its own: parsed from `ttiom-pack.config.hf`'s `text_config`, every field every Qwen stage reads required (a missing or mistyped one is `std::invalid_argument` naming `text_config.<field>`) but `norm_topk_prob`, absent in the real config and then true (HF's default), with the derived QSA and Engram layers; `check_args` checks it against `model()`'s constants, GR's dims, MOE's `hidden_act` silu and `norm_topk_prob` true, and the Config's `context_length` before any device work, and `shape()` gives its `RecipeShape`. No shared struct with optional fields.
9. **Readability over reuse inside a recipe.** The shared line is the Runtime above and the device ops below (`src/ops/`, `ttnn`, small helpers such as `dram_sharded` and `Weights`); everything between is the Model's own:
   - Each Model's `segment_a`, `segment_b` and `segment_h` are straight-line code naming that Model's stages in the order of its math, so one file shows a layer of one Model; no stage list, layer-kind table or slot registry drives them.
   - Stages are not shared between Models, even where they look alike (router, Shared Expert, head, the hyper-connection read): Qwen's are written for Qwen on the shared ops, repeating a few lines of DeepSeek's setup where needed, rather than parametrizing DeepSeek's stages with flags or optional parts.
   - A helper moves into shared code only when both Models call it unchanged and it removes more than it hides; the reviewer's question is "is either Model's code harder to read because of the sharing?".
   - `SEAMS/LAYER-RECIPE` checks the split against this: if moving DeepSeek onto the recipe makes its layer harder to follow than today's `layer_stack.cpp`, the plan reports it and narrows the interface rather than adding abstractions.

10. **The interface as built (`SEAMS/LAYER-RECIPE`).** `RecipeShape` holds only what shared code reads (no stream width). The program's argument is the shared `ShapeEnv` (a Model's own env, DeepSeek's `StageEnv`, refers to it), and `router(layer)` is per layer (DeepSeek's real or identity router). `engram_layers()` lets the Runtime call `EngramHook::upload`. The Runtime needs from a program, beyond the segments, the E0 and staging tensors, the chunk sets, the tables in the three forms run, sweep and capture use, and the head row of the last call. `load` fills the `MemoryReport` entries it allocates (`weights`, `kv`, `kv_tile`); the Runtime builds `Context` before it and keeps the allocation order of open (weights, KV, shapes, sweep store, KV I/O warm-up, hooks, capture). `LayerStack::open(device, dir, config, recipe, moe, engram)` owns the recipe and destroys traces, then shapes, then the recipe; the five-argument `open` takes the recipe of the Model the manifest names (`model_for_manifest(manifest.model).open_recipe`). The checks split: the Runtime's (`chunk_tokens` a multiple of 32, `context_length` ≥ 1, `sessions`, the sweep rules, `alternates` up to experts − k) and the recipe's, at `open_recipe` before any device work (DeepSeek's: layers, experts, k and KV sources against the description, dim 5,120, the 256-row chunk rule, `context_length` up to `max_context`, `prefill.layer_skip`'s layout). The Runtime reaches a Session's device state only through `state()` (§ 6.5).

Docs later: `docs/architecture.md` §§ 1.5, 3 (DeepSeek's recipe), 11 (Qwen's), `docs/REFDATA.md` (points per Model).

### 6.4 Weights and converter

- **Shared:** the pack containers (`ttiom-pack` Device Pack, `ttiom-coded` Coded Pack, `ttiom-host` Host Pack, `ttiom-engram` Engram File) and their readers, `ModelDir`'s checks, the converter's machinery (GGUF writer, journal and resume, checksums, manifest, verify, tile layout, Coded page encoder, `ttiom.convert.rtn`'s codecs and M2 (`ttiom.convert.quant.m2`), kept shared in `ttiom.convert` because a quantization method is not Model math).
- **Per-Model:** the file set, the tensor rule table, stored transforms, the hyperparameter key, the tokenizer and Engram sources, the expert quantization choice.
- **Directories:** `src/loader/`, `python/src/ttiom/convert/` (shared: `rules.py` the protocol, `registry.py` the only module naming a Model, `plan`, `coded`, `engram` (the container), `build`, `coded_bfp8` (`coded-pack-bfp8`, the shared step adding a Model's optional BFP8_b Coded Pack: it acts on the rules' files, role and form, with no Model branch), `verify`, `cli` over the rules); `python/src/ttiom/deepseek/convert/` (`rules.py`: the tensor rule table, exclusions, Coded and Engram rows, `wo_a` groups, file set, default profile; `sources.py`: ISTA, `MODEL_NAME`, the shard names; `engram.py`: Engram keys and hash tables; `host.py`: `host-pack`; `testing.py`: the mini sources), `python/src/ttiom/qwen4/convert/`.

```python
class ModelRules(Protocol):            # ttiom.convert.rules; one per Model, found by ttiom.convert.registry
    model_type: str                     # config.json "model_type": build's lookup
    manifest_name: str                  # manifest.json "model" and general.name: verify's and host-pack's lookup
    files: tuple[FileRole, ...]         # the Model Directory's files in manifest order, required or optional
    config_keys: dict[str, str]         # Pack key -> checkpoint file stored verbatim (DeepSeek: config.hf, config.inference)
    source_dirs: dict[str, str]         # extra source dir -> env var; build's --<name>-dir (DeepSeek: ista;
                                        # Qwen: expert-stats, the M2 statistics, --expert-stats-dir)
    commands: tuple[ModuleType, ...]    # the Model's own subcommands (DeepSeek: host-pack)
    shape: ModelShape                   # the real dimensions, verify's default
    metadata: tuple[str, ...]           # checkpoint files besides the shards in the plan hash
    pack_tail: tuple[str, ...]          # the Device Pack's non-layer tensors, in file order
    restart_files: tuple[str, ...]      # what build --restart also deletes
    def open(self, checkpoint: Checkpoint, dirs: Mapping[str, Path]) -> Sources: ...  # src.shape, src.hashed()
    def classify(self, src: Sources, name: str) -> TensorClass: ...  # every checkpoint tensor to one class, or raise
    def check_classes(self, src: Sources, classes: Mapping[str, TensorClass]) -> None: ...
    def stored(self, src: Sources, entry: Entry) -> np.ndarray | None: ...  # a Pack tensor's transformed fp32 values in
                                        # HF layout (before orientation), or None: the payload streams from the checkpoint
    def tokenizer_keys(self, src: Sources) -> list[tuple]: ...
    def coded_tensors(self, src: Sources) -> list[dict]: ...        # name, shape (N, K), sources, source_file;
                                        # canonical names layers.L.ffn.experts.E.w1/w3/w2.weight (Qwen's sources:
                                        # gate_up_proj[E,0:I], [E,I:2I], down_proj[E])
    def expert_pages(self, src: Sources, entry: Entry, form: str, budget: int) -> Iterable[np.ndarray]: ...
                                        # one matrix's pages of form (mxfp4, bfp8_b), in bands of whole tile rows
    def coded_quant(self, src: Sources, form: str) -> str: ...      # a version-2 Coded Pack's ttiom-coded.quant
                                        # (Qwen: m2 damp=1.0 stats=<manifest sha256>, rtn bfp8)
    def engram_plan(self, src: Sources) -> EngramPlan: ...  # when files list engram.gguf: specs, files, keys
    def engram_check(self, plan: Plan, src: Sources) -> None: ...   # before the Engram File's first byte
    def engram_tensor(self, src: Sources, name: str) -> bytes: ...  # a non-row Engram tensor's payload
    def copies(self, src: Sources, profile: Path | None) -> tuple[Copy, ...]: ...
    def finish(self, model_dir: Path, jobs: int) -> Summary | None: ...  # after the manifest (DeepSeek: host-pack)
```

`FileRole(name, role, format, major, header_bytes, minor=0, optional=False, oldest=None)`: `major` the newest major the reader knows, `oldest` the oldest (default `major`; DeepSeek's and Qwen's `device-pack.gguf`: 2–3); `coded.make_plan` writes a Coded Pack at its role's `major` (DeepSeek 1, Qwen 2: `docs/formats.md` § Coded Pack § Version 2). `TensorClass(kind, orientation, row_major, groups, layer, dtype, format, name, shape, into)` with `kind` one of `pack`, `scale`, `part`, `coded`, `engram`, `excluded`:

- `format`: the stored `Format` (default: from the dtype, bf16 or fp32; Qwen: `bfp8_b` for its BFP8_b classes);
- `name`, `shape`: the stored name and HF-layout shape when they differ from the checkpoint tensor's (Qwen: `embed.weight`, `down_inject.weight`, `conv1d` [T, C]);
- `into`: for a `part`, the Pack weight it is stored in (Qwen's `block_inject_weight` into its `input_mix_weight_down`); the weight's `tensor.source` lists its parts after it.

`stored` is how whole-tensor transforms (Qwen's RoPE permutation, `down_inject`, conv taps; `docs/formats.md` § Device Pack § Qwen4-35B-A3B) reach the shared writer: the writer orients, tiles and encodes what it returns, after checking it finite and, for bf16, exact. `ttiom-convert build --dense-bf16` maps every `bfp8_b` class to bf16 (a version 2 Pack); the setting is in the plan hash, so a resume with the other setting is refused.

| Role (file) | DeepSeek | Qwen |
|---|---|---|
| `manifest.json` | yes, `model` `DeepSeek-V4.1-Flash-1017` | yes, `model` `Qwen4-35B-A3B` |
| `device-pack.gguf` | version 2: dense weights FP8 → bf16, embedding, `config.hf` + `config.inference` | version 3: dense weights per QUANT-FORMATS (BFP8_b, with `qsa_o`, `gdn_qkv`, `gdn_out`, `hc_mix_down`, the embedding, router, gates and norms bf16; version 2 all bf16 with `--dense-bf16`), embedding, `config.hf` only, the `tokenizer.ggml.*` keys |
| `coded-pack.gguf` | MXFP4 Coded Form from the checkpoint's FP4 | MXFP4 Coded Form quantized from bf16 by M2 (GPTQ on the MXFP4 grid, M1 scales, damping 1.0; `ttiom.convert.quant.m2`) |
| `coded-pack-bfp8.gguf` | — | optional: BFP8_b Coded Form (`rtn bfp8`), the 8-bit run; added by `ttiom-convert coded-pack-bfp8` (`docs/formats.md` § Manifest), not by `build` |
| `host-pack.gguf` | optional: IQ2_XS records | — |
| `engram.gguf` | Engram File, version 1 | Engram File, version 2: one table of 160,003,584 rows of 128 values in the 8-bit row format of QUANT-FORMATS, Qwen's hash constants as tensors |
| ISTA shards ×4 | yes (converter input, tokenizer) | — |
| `usage-profile.shipped` | yes | yes (`data/usage-profile-qwen4/`, copied by `build`; `ttiom-convert usage-profile` adds it to a finished directory) |

Settled:

1. **File set per Model:** the table; `ModelDir::open(dir, model.files())` checks the manifest against the Model's roles and the shape in `ModelFiles`, so the ISTA shards and the Host Pack are DeepSeek's, and Qwen's tokenizer keys sit in its Device Pack header (§ 6.7). The loader keeps the role table (each role's files, manifest role, format, major, header coverage); a Model only picks roles. A required role the manifest lacks is an open error naming its file; an optional one not listed is skipped; an entry of no role in the set is a plain entry (size and checksum only). Accessors of a role the directory does not hold (`ista()`, `coded_pack()`, `engram()`, `host_pack()`, `coded_pack_bfp8()`) throw naming its file; `has_host_pack()` and `has_coded_pack_bfp8()` say whether an optional pack is held. `open` refuses (`std::invalid_argument`) a set without a required `device_pack`, with a role twice, or with `host_pack` but not `ista_shards` (its source check reads the shards' entries). A new role was a new `FileRole`, appended, with its row in the table: `QWEN-EXPERT-PACKS`' BFP8_b Coded Pack, `coded_pack_bfp8` (`coded-pack-bfp8.gguf`, version 2 only); `coded_pack` holds form `mxfp4` and `coded_pack_bfp8` form `bfp8_b`, checked at open against the file's `ttiom-coded.form`.

   ```cpp
   namespace ttiom {  // include/ttiom/loader/model_dir.hpp
   enum class FileRole : std::uint8_t { device_pack, coded_pack, engram, usage_profile, ista_shards, host_pack,
                                        coded_pack_bfp8 };
   struct ModelShape {               // no default values: each Model gives its own
       int layers, experts;
       std::uint32_t hidden, intermediate;
       std::uint32_t ista_tensors;   // per ISTA shard; read only when the Model has FileRole::ista_shards
   };
   struct ModelFiles {
       std::vector<FileRole> required, optional;  // each role at most once over both lists
       ModelShape shape;                          // what ModelDir::open checks the files against
   };
   // static ModelDir ModelDir::open(const std::filesystem::path& dir, const ModelFiles& files);  the only overload
   }  // namespace ttiom
   ```
2. **Qwen's n-gram table container:** the Engram File container, a new major version whose keys give the table count, row values, row format and hash family, so `RowReader` reads one row per lookup at `row index × row bytes` from either version. Rejected: tt-hous's flat `.bin` (no header, checksum or manifest entry), a GGUF tensor in the Device Pack (the Device Pack is uploaded whole).
3. **Shared containers, per-Model rule tables:** the rule tables live in `ttiom.deepseek.convert` behind `ModelRules`; `ttiom-convert build` takes the Model from the checkpoint's `config.json` (`model_type`), never a flag, and refuses a missing or unknown one, or another Model's source flag, before the Model Directory is touched; `verify` holds a directory to the rules of its manifest's `model`. Qwen's stored transforms: per-head permutation of q/k projection rows and norms (rotated dims last, adjacent pairs; `docs/architecture.md` § 11.1), the HF value-head order kept (repeat_interleave, never llama.cpp's tiled order), fused `gate_up_proj` split, the GR inject at its pitch-32 layout.
4. **Per-Model config parsing:** the Device Pack keeps each Model's hyperparameters as verbatim strings: DeepSeek's `config.inference` (read by `ModelArgs`), Qwen's `config.hf` (`text_config`, read by `Qwen4Args`). A Model reads only its own key.
5. **Expert forms per run:** a Coded Pack per form. `host.form` names the run's expert form for Qwen on both sides, because a Device and Host Variant hold the same numbers (`docs/adr/004-iquants.md`, "Coded Form Routed Experts are lossless"): `mxfp4` reads `coded-pack.gguf` on the device and its regions as Host Variants, `bfp8_b` reads `coded-pack-bfp8.gguf` likewise. DeepSeek keeps today's meaning (device always MXFP4; host IQ2_XS or MXFP4). The MXFP4 and BFP8_b Host Forms are Host Forms of § 10.5 (`HostForm`); BFP8_b's CPU kernel and form: `BFP8-HOST-FORM`, `QWEN-RUNS/8BIT`.
6. **QUANT-METHODS' method, M2,** is ported into the existing `ttiom.convert.quant` module (shared, beside `rtn.py`; the module FAKE-QUANT's and QUANT-METHODS' Specs name) as `m2` and `METHOD` (`"m2 damp=1.0"`): CPU torch, bit-equal to QUANT-METHODS' `qm.py` at one torch thread (the committed fixture `test/data/quant/`), the caller setting the thread count; Qwen's rules call it for the experts' pages. Its input besides the checkpoint is the expert statistics directory (`$TTIOM_DATA_DIR/expert-stats-qwen4`: per MoE layer the per-expert Hessians of the fp32 Teacher over the Qwen Calibration Set), written by `scripts/qwen4-teacher expert-stats` (`docs/REFDATA.md` § Qwen Teacher).

Docs later: `docs/formats.md` (Model Directory per Model, Device Pack keys), `docs/engine.md` (`host.form`).

### 6.5 Session state

- **Shared:** the Session (index, position, sample count), the KV sets beyond `sessions` for the device Tier, the up-front allocation (`docs/architecture.md` § 4.3).
- **Per-Model:** the device layout of a Session's state and its KV I/O.
- **Directories:** `include/ttiom/dense/session_state.hpp` (interface); `src/models/<model>/dense/`.

```cpp
namespace ttiom::dense {  // include/ttiom/dense/session_state.hpp
class SessionState {  // a Model's per-Session device state; Step Thread only; the Runtime checked session and R
public:
    virtual ~SessionState() = default;
    virtual void reset(int session) = 0;
    // around every call at the chunk shape (chunk step, Prefill Sweep, capture's Session 0 at 0 with 0 rows):
    // begin_call after the tables and E0, before the first segment, at the Session's position before the call;
    // end_call after the last segment (DeepSeek at sessions > 1: the chunk-ring copy-in and copy-out)
    virtual void begin_call(int session, std::int64_t position, int rows) {}
    virtual void end_call(int session) {}
    virtual void warm() {}                              // once at open, after the sweep store, before the hooks' prepare
    virtual bool stale(int session) const { return false; }  // write_rows since the last restore or reset
    virtual std::size_t bytes_per_session() const = 0;  // MemoryReport::kv_session
    // KV I/O in KvPolicy's byte layout (§ 6.6)
    virtual void read_rows(int session, std::int64_t first, std::int64_t end, std::span<std::byte>) = 0;
    virtual void write_rows(int session, std::int64_t first, std::int64_t end, std::span<const std::byte>) = 0;
    // `source`: the KvReachRule's choice of where R's state is held (§ 6.6), opaque to the shared backend
    virtual void read_point(int session, std::int64_t R, std::span<std::byte>, std::uint32_t source) = 0;
    // `position`: the Session's before the restore; R = 0 is reset; the point's size is checked before any change
    virtual void restore(int session, std::int64_t R, std::int64_t position, std::span<const std::byte> point,
                         std::uint32_t source) = 0;
};
}  // namespace ttiom::dense
```

Per Session, at the default precisions (Recurrent State and conv states fp32, KV and index keys BFP8_b, 1,088 B per 1,024 values):

| State | DeepSeek | Qwen | Qwen bytes |
|---|---|---|---|
| Attention KV | KV Groups: window rings (S = 128 + chunk slots) and compressed rows of sources 2/8/14/20 (`docs/architecture.md` § 8.2.2) | per QSA layer (10) K and V `[N, 2, S, 256]` TILE (set u at index u; S = ⌈C/128⌉ · 128, C = `context_length`), `QsaState` (`src/models/qwen4/dense/qsa_state.hpp`) | 10,880 B per position |
| Index keys | per KV source, one per 1 or 2 positions | per QSA layer, pooled per 4 positions `[1, 1, N · S/4 + 32, 128]` TILE, set u's block b at row u · S/4 + b | 340 B per position |
| Index-key tail | — | per QSA layer the unfinished block's raw keys `[1, 1, 3N, 128]` fp32 ROW_MAJOR, set u's slots at rows 3u … 3u + 2 | 15,360 B |
| Compressor state | ratio-2 sources, fp32 | — | — |
| Recurrent State | — | per GDN layer (30) `[32, 128, 128]` fp32 | 62,914,560 B |
| GDN conv state | — | per GDN layer `[3, 8192]` fp32 | 2,949,120 B |
| Engram | 3-id hash history (host) | 2-id hash history (host); conv history `[9, 8192]` fp32 (device) | 294,912 B |

Measured (QSA/BREADTH, `qwen4_qsa_long`, 2026-12-10): a fixture of the 10 QSA layers at C 131,072, N 1 allocates `MemoryReport::kv` 1,470,755,840 B at `bfp8_b` and 2,768,445,440 B at `bf16`, against `QsaState::bytes_for`'s 1,470,643,200 B and 2,768,256,000 B: 112,640 B and 189,440 B more, the 10 layers' 32 shared pooled pad rows (43,520 B and 81,920 B) and the allocator's rounding of the 40 tensors over the DRAM banks. The state behaves as the row rules above assume (`qwen4_qsa`): a step's padded rows change no byte of any set's K, V, pooled keys or tails, only the valid rows' own targets do (K/V rows, tail slot 3u + p mod 4); and a set's output, picks and state are bitwise the same whichever set it occupies and whatever other sets' rows share the step.

Settled:

1. **Layout per Model** behind `SessionState`; the Runtime allocates nothing Model-shaped itself. DeepSeek's `KvState`, `LayerTable`, `kv_io`, `ring_copy` and `KvReach` move into its directory.
2. **Sizing.** Qwen's state per Session is 66,173,952 B (63.1 MiB) fixed plus 11,220 B per position of `context_length` (21,120 B with bf16 KV): in all 1.54 GB at 128k, 3.01 GB at 256k, 5.95 GB at 512k, 11.83 GB at 1M (the KV alone 1.47, 2.94, 5.88 and 11.77 GB). `context_length` is per Session, as for DeepSeek, so `sessions` × `context_length` × 11,220 B + `sessions` × 66.2 MB must leave the Expert Cache its share (`docs/architecture.md` § 11.2 gives the budget at one Session; 4 Sessions at 256k take 12.0 GB). The device Tier's extra sets cost the same per set. The per-position bytes count S, `context_length` rounded up to 128; each layer's 32 pooled-key pad rows (the scorer's) are shared by all sets, not per Session.
3. **Qwen keeps no window ring and no chunk ring:** QSA KV rows are per position for the whole context, so `begin_call`/`end_call` do nothing and the in-place reach is the position (§ 6.6).
4. **The Runtime keeps the Sessions' positions and the call loop; the state does what a call or a restore copies.** The Runtime checks the Session (and R against [0, `context_length`) for `restore`), keeps each position (0 at reset, R at restore), drops the last step after a restore, finishes the queue after one (but at R = 0) and calls `begin_call`/`end_call` around every call at the chunk shape with the call's Session and position; the state gets the positions where its rules need them: `begin_call`'s first position (DeepSeek's ring tables), `restore`'s `position` before the restore (DeepSeek keeps its compressor slots only in place at odd R = position). `restore` checks the point's size before any change, and the Runtime changes nothing of its own until the state returned.
5. **Stale state** (`stale`, default false): rows written by `write_rows` since the Session's last `restore` or `reset`. The Runtime refuses a step with a row of such a Session (`std::logic_error`), and DeepSeek's `read_rows`/`read_point` throw `std::logic_error` while it holds (its index keys' TILE copy is rebuilt only at `restore`).
6. **Open order.** The recipe's `load` makes its `SessionState` and fills the `MemoryReport` entries it allocates (DeepSeek: `kv`, `kv_tile`); the Runtime then sets `kv_session` = `bytes_per_session()` and `kv_shared` = `kv_all()` − `sessions` · `kv_session`, which give `ModelInfo::prompt_cache_device_bytes`. `warm()` runs after the Prefill Sweep's store and before the hooks' `prepare`, so its transients are freed before MoE's `"auto"` budget is measured (DeepSeek: one 1-Block row read and write-back and a retile, so the first restore compiles nothing). DeepSeek's compile of the other Sessions' compressor state-slot slices stays in capture, after the hooks' `prepare`: its first `end_call` (capture's) does it, with no call of its own.
7. **`source` is the Model's encoding.** `LayerStack::read_point` and `restore` take the `KvReachRule`'s `source` as `std::uint32_t` and pass it to the state; DeepSeek's is `deepseek::KvRingSel` (own 0, chunk 1, `src/models/deepseek/dense/kv_io.hpp`), which `KvReach::source` returns.
8. **Qwen's parts** (`src/models/qwen4/dense/session_state.hpp`): `qwen4::SessionState` holds one `StatePart` slot per part in the Restore Point's order (§ 6.6), each filled in one line of `Recipe::load` under its owner: `gdn` (the Recurrent State and conv state; `QWEN-STACK/GDN`), `engram` (the conv history; `QWEN-STACK/ENGRAM`), `qsa` (K/V, pooled keys, index-key tails; `QWEN-STACK/QSA`). `reset` resets each filled part, `bytes_per_session` sums them (0 with none); `read_rows`, `write_rows`, `read_point` and `restore` go through `KvIo` (`src/models/qwen4/dense/kv_io.hpp`, § 6.6) over the three parts, built by `warm` when all are filled and on first use otherwise (`std::logic_error` naming a missing part); `stale` stays false.

Docs later: `docs/architecture.md` § 11, `docs/engine.md` (`context_length`, `sessions` for Qwen).

### 6.6 Prompt Cache layout policy

- **Shared:** the store (`ttiom_prompt_cache`, opaque payloads, Chains, Cache Blocks of 512 positions, Restore Points, Tiers, retention) and the engine's Prompt Cache side (lookup, saves, restores, cuts, break logs), with no per-Model code.
- **Per-Model:** the `KvPolicy` (the byte layout, which R are readable, where calls are cut) and the `KvReachRule` (which R a Session can give a point at, and from where), both made by the Model for the run's configuration.
- **Directories:** `include/ttiom/engine/kv_policy.hpp` (shared); `src/models/deepseek/kv_policy.cpp` (`KvLayout`, format 1's `Format1Policy`), `fake_kv.cpp` (`FakeFormat1Policy`, format 1 at 16-B rows) and `kv_reach.cpp` (`KvReach`); `src/models/qwen4/kv_layout.hpp` (every Qwen KV byte size, host only), `kv_policy.cpp` (`Qwen4KvPolicy`, formats 2 and 3), `kv_reach.cpp` (`QwenReach`, the device's and the fake's), `fake_kv.cpp` (`FakeQwenPolicy`) and `dense/kv_io.cpp` (`KvIo`, the device copies under Qwen's `SessionState`).

```cpp
namespace ttiom::engine {
class KvPolicy {  // a Model's Prompt Cache layout; replaces KvLayout, rows_bytes, point_bytes and slice_rows
public:
    virtual ~KvPolicy() = default;
    virtual std::uint32_t format() const = 0;   // kv_format, part of the namespace key
    virtual std::int64_t row_align() const = 0; // a rows payload starts at a multiple of it (DeepSeek 2, Qwen 32)
    virtual std::size_t rows_bytes(std::int64_t first, std::int64_t end) const = 0;  // first aligned
    virtual std::vector<std::byte> slice_rows(       // rows [first, end) out of rows [begin, end)
        std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const = 0;
    virtual std::size_t point_bytes(std::int64_t R) const = 0;  // the state at R that Cache Blocks do not hold
    // Whether a Session at `position` can give the point at R ≤ position, R within point_reach: DeepSeek R even or
    // R = position (the ratio-2 compressor's state exists only at the position); Qwen R = position.
    virtual bool readable(std::int64_t R, std::int64_t position) const = 0;
};
class KvReachRule {  // a Model's per-Session reach, driven by each backend from its own calls; Step Thread only
public:
    virtual ~KvReachRule() = default;
    virtual void reset(int session) = 0;
    virtual void fed(int session, std::int64_t rows, bool skipped) = 0;        // one call of `rows` from the position;
                                                                                // skipped: its full_from = rows
    virtual void restored(int session, std::int64_t R, bool with_point) = 0;   // in place: R readable now
    virtual std::int64_t point_reach(int session) const = 0;   // the lowest R from which every readable R ≤ position is
    virtual std::uint32_t source(int session, std::int64_t R) const = 0;  // std::invalid_argument unless R is readable
};                                                                         // now (DeepSeek: own 0, chunk 1; Qwen: 0)
struct FakeCell { std::uint64_t tag; std::int64_t position; };  // one 16-B fake row; position < 0: zeros
class FakeKvPolicy : public KvPolicy {  // a policy at the fake's sizes, every payload a run of FakeCells
public:
    virtual std::vector<FakeCell> row_cells(std::int64_t first, std::int64_t end) const = 0;  // rows_bytes / 16 cells
    virtual std::vector<FakeCell> point_cells(std::int64_t R) const = 0;                      // point_bytes / 16 cells
};
}  // namespace ttiom::engine
```

`Backend::kv_layout()` becomes `const KvPolicy* kv_policy() const` (nullptr: no KV I/O); `restore(s, R, tail, point)` keeps its shape, `tail` holding `ModelInfo::restore_ids` ids, the description's `ModelConstants::restore_ids` (DeepSeek 3, Qwen 2; 0 for a Model without Engram), against which the Engram `HashPolicy::history()` is checked at open. `point_reach(s)` stays a Backend virtual, and both shared backends answer it from the `KvReachRule` that `Model::reach_rule(config, sets, layer_skip_tail)` made (the device's sets are settled after its memory ledger and its skip tail at open; the fake passes `kv_sets(config)` and 0), which they drive from their calls: `fed` once per call with its rows (whether a call is a chunk or a window part is the rule's own inference, DeepSeek's rows > 32 at several sets), `restored` with or without a point. `source(s, R)` replaces the old `check` and `ring` at the backends' two uses (`read_point`, an in-place `restore`), so the backends keep their exact acceptance; `DeviceBackend` passes it to the Model's `SessionState`, which alone knows what it means, so `KvRingSel` left the shared interface: it is DeepSeek's encoding of `source` (§ 6.5 item 7). DeepSeek's rule is `KvReach` (S = 128 + max(32, `prefill.chunk_tokens`), lag T − 128); Qwen's keeps the position (`point_reach` = position, `source` 0). The engine's cut rule (`CacheTargets::policy`, `docs/architecture.md` § 8.2.5 rule 7): marks always cut; H or Q at R inside a call cuts the call at R unless `readable(R, R + 1)`, i.e. unless a later call end can still give it; a kept segment end (`CacheTargets::keep`) cuts unless `readable(R, R + 1)` or `readable(R − 1, R + 1)`. A point after a call ending at e is read at R when `readable(R, e)`, a segment end not readable at R − 1 when that is; the lookup's in-place cut is the deepest readable one at the shared prefix or one below, its rows upload starts at a multiple of `row_align`, and `render_point` steps to u − 1 the same way. For DeepSeek that is today's rule (odd H and odd Q are cut; marks are cut for the layer skip's target as before); for Qwen every point target is cut. The Chain needs no change: its even-only keys are a storage choice, `Chain::at(r)` hashes any r.

**Qwen's Cache Block** (512 positions; 10 QSA layers in layer order, per layer K head 0, K head 1, V head 0, V head 1, each its groups as the device's raw tile pages (a group of 32 positions is 8 tiles: 8,704 B BFP8_b, 16,384 B bf16), then its pooled index keys. Pooled keys share a tile row per 128 positions, so each key row is stored as its 4 tile-row slices in column order, a slice being the row's 2 face-row exponent bytes then its 32 mantissa bytes (34 B; bf16 its 64 B). Rows [first, end) are rounded up to whole groups, G = 359,040 B a group (bf16 675,840), the pooled rows [first/4, ⌈end/32⌉ · 8); a read gathers the slices from the covering tile rows, a write merges them into those tile rows, read first where the payload covers them partly):

| Content | Bytes per 512 positions |
|---|---|
| K and V, 10 layers × 2 KV heads × 256 values × 2, BFP8_b | 5,570,560 |
| Pooled index keys, 10 layers × 128 keys × 128 values, BFP8_b | 174,080 |
| **Cache Block** | **5,744,640** (bf16 KV: 10,813,440) |

**Qwen's Restore Point at R** (fixed size, independent of R; the engine adds, as for DeepSeek, the rows [⌊R/512⌋ · 512, R) rounded up to whole 32-position tile groups: at most 5,744,640 B more):

| Content | Layout | Bytes |
|---|---|---|
| Recurrent State | 30 GDN layers × 32 heads × 128 × 128, fp32 | 62,914,560 |
| GDN conv state | 30 layers × the last 3 positions × 8,192 channels, fp32 | 2,949,120 |
| Engram conv history | the last 9 positions × 8,192 (4 streams × 2,048), fp32 | 294,912 |
| Indexer's unfinished block | 10 QSA layers × 3 raw index keys × 128, fp32 (positions 4 · ⌊R/4⌋ … R − 1; the slots past R mod 4 are copied as they are and never read) | 15,360 |
| Engram hash history | the ids R − 2, R − 1: `restore`'s `tail`, from the Chain, not point bytes | 0 |
| **Point** | | **66,173,952** (63.1 MiB) at every R and both formats |

The point's bytes, in that order, are each part's raw device bytes in its own row order, never reordered: per GDN layer its set's Recurrent State block (512 fp32 tile pages), per GDN layer its set's 3 conv rows as `OP-GDN-STEP` holds them, the Engram history's 9 rows at `first_row(set)` in slot order (position p at p mod 9), per QSA layer its set's 3 tail rows. `restore` writes a point into the four parts and leaves rows ≥ R as they are; an empty point is accepted only at R = position (nothing changes) or R = 0; R = 0 is the Session's reset, with or without a point (a point's size is still checked); `stale` is never set (K, V and the pooled keys have no derived copy). Every copy is a whole-page `BufferRegion` on CQ0, allocating nothing; the I/O checks the parts' sets, QSA's S (a multiple of 128, at least C) and each part's tensor form against `kv_layout.hpp` when `SessionState::warm` builds it (`std::logic_error` naming the part). A later change of any part's device form needs a new `format()` number.

DeepSeek's point is 5,201,920 B (+ 12,288 at odd R) and its Block 1,638,400 B: a Qwen point costs ≈ 13 DeepSeek points. Qwen's run, with every Routed Expert Hot at MXFP4, leaves most of the Host Memory Cap to the Host Tier's `"auto"` (the ledger slack), which is where those bytes go; `docs/PROMPT-CACHE.md`'s entries-per-GiB numbers get a Qwen column.

Settled:

1. **The store stays opaque;** `KvLayout`, `rows_bytes`, `point_bytes`, `slice_rows`, the parity rule and the `tail` of 3 become the policy above, `KvReach` the reach rule. Rejected: more fields in `KvLayout` (a ring, a state, a "recurrent" flag) with branches in the free functions and `prompt_cache.cpp`.
2. **Capture of a point at R:** only at the end of a call, where the Session's state is the state at R. Qwen's state cannot be cut back, so `readable` is R = position and the cut rule above ends a prefill call at every point target (marks, segment ends that are kept, the odd-or-even end of prompt H, the pre-token point Q); the point is read right after that call, and a generation-end point after the last decode step. A cut call is padded to the chunk shape as any short chunk; padded rows must leave the Recurrent State, conv states and index-key tail unchanged (β = 0 and g = 0 for GDN rows past the valid ones; `OP-GDN-STEP` and the GDN prefill take the valid row count). Rejected: per-token state snapshots kept during prefill (2 MiB per layer per token), and points only at chunk ends with recompute from there (Strata's grid, which loses exact marks).
3. **Effect on Reproducible Mode:** none by default, since Reproducible Mode turns the Prompt Cache off (`docs/PROMPT-CACHE.md` § Setup) and then no call is cut. With `prompt_cache.reproducible`, a request's cuts are its own marks and targets, part of the request (`docs/architecture.md` § 8.2.5 rule 6), so its calls still depend only on the request, the configuration and the cache state; a hit starts at R and so differs in chunk boundaries from a miss, as for DeepSeek. For Qwen the difference reaches further than for DeepSeek: GDN's chunked scan groups rows in 32s from the call's first row, so a cut changes the floating-point grouping of every later row of that call (Strata measured this, `research/ref-strata.md` § 5).
4. **In-place restore for Qwen:** only at R = position(s): an idle Session (or a device-Tier set) whose tokens the new prompt extends exactly resumes there with no copy; any other R restores a stored point and the rows after the last Block from the host or SSD Tier. There is no cut-back within a resident Session. `point_reach` is the position, so `cache_lookup`'s "deepest in-place match" finds only exact continuations.
5. **FakeBackend** gets the fake Model's policy from `Model::fake_kv_policy()` (`fake.model` picks the Model) and its reach rule from `reach_rule(config, kv_sets(config), 0)`, with the ring of 128 + max(32, `prefill.chunk_tokens`) and no new `fake.*` key. The fake policy is a `KvPolicy` at 16-B rows whose payloads are runs of `FakeCell`s (a tag and the position of the digest the row carries), which `FakeBackend` writes, checks and rebuilds a Session from with no Model's layout of its own, so host tests exercise Qwen's cut and restore rules (§ 6.1) and the shared fake names no Model's directory. A getter of its own, not `kv_policy(config)`: no production policy has cells, and `kv_policy` stays the device's alone (Qwen's may throw until its device policy exists while its fake works).
6. **The policy follows the configuration:** `Model::kv_policy(config)` builds it for the run, and `format()` covers every configuration value that changes the bytes, so runs whose bytes differ never share a Prompt Cache namespace (`kv_identity` + salt + `kv_format`; SSD entries persist across runs): DeepSeek 1; Qwen 2 with `qwen4.kv_format` `bfp8_b`, 3 with `bf16`; the fake DeepSeek uses format 1 like the device, its namespace kept apart by `kv_identity` (`fake`, `fake.model=<id>`, `fake.salt=<n>`), which also keeps the fake Models apart. A later multi-card run adds the card count to `format()` (§ 7).

Docs later: `docs/architecture.md` § 8.2.10 (the policy), `docs/PROMPT-CACHE.md` (Qwen's sizes), `docs/engine.md` § Prompt Cache, `docs/ENGINE-JSONL.md` (nothing on the wire changes).

### 6.7 Codec and end tokens

- **Shared:** `engine::Codec` and `TokenizerCodec`, the tokenizer library (BPE core, unicode tables, pre-tokenizers chosen by `tokenizer.ggml.pre`, `join_start` as a Tokenizer/Codec method: `007-QWEN4-35B/TOKENIZER`'s interface, used as given), `ByteCodec`, `grammar::Vocabulary`, the protocol, the server.
- **Per-Model:** the tokenizer's file and the end-token set (`Model::open_codec`, `Model::end_ids`), the fake Model's special texts.
- **Directories:** `src/tokenizer/`, `src/engine/codec.cpp` (shared); `src/models/<model>/model.cpp`.

Settled:

1. **Tokenizer source per Model:** DeepSeek's from ISTA shard 1's metadata (pre `joyai-llm`), as today; Qwen's from its Device Pack header, the `tokenizer.ggml.*` keys that `ttiom.convert.qwen4_tokenizer` builds (pre `qwen4`, no `merges`). Rejected: a separate `tokenizer.gguf` for Qwen (one more file to list and check, for keys the Device Pack's header already carries and checksums).
2. **End-token set:** `ModelInfo::end_ids`, primary first: DeepSeek {1}; Qwen {248046 `<|im_end|>`, 248044 `<|endoftext|>`} (`generation_config.json`'s list, the primary the tokenizer config's EOS and the Teacher rows' `eos`, TEACHER's interface). The set is the Model's (`Model::end_ids` resolves its texts with `Codec::special`), not a tokenizer key: `tokenizer.ggml.eos_token_id` stays one id, as TOKENIZER defines.
3. **The set wherever the engine knew one EOS:** `grammar::Vocabulary(tokens, end_ids)` (`end_ids()` in the given order; `std::invalid_argument` for an empty set, an id twice, outside the vocabulary or not special; a grammar naming any end token is refusal 6, `<"…"> names an end token`); the engine clears every end id's mask bit after the Matcher's mask and sets them all iff the Matcher accepts or nothing else is allowed; generation ends at any end id with `finish_reason` `stop` unless `ignore_eos`, which ignores all of them, and an end id never advances the Matcher; a score's `logp_eos` is the primary's; `ByteCodec`'s ends are the fake Model's (§ 6.1 Settled 6). A format's `OutputParser` ends at its own end texts (§ 6.8): DeepSeek's drops its one, Qwen's ends at any. No request field changes; the wire meaning of `ignore_eos` and `stop` covers the set.
4. **Engram's EOS cut** is not the end-token set: Qwen's `HashPolicy` cuts at 248044, HF's `config.eos_token_id` (§ 6.12).
5. **Parts runs:** `Codec::joins_strings()` is the codec's rule for a `parts` prompt's strings: DeepSeek's codecs encode each run of adjacent strings as one text, Qwen's (real and fake) each string alone, as `encoding_qwen4.py`'s `to_tokens` tokenizes each segment (joining gives other ids at segment joins: `}` + `\n` after a tool schema, a tool result's `\n` before `\n<|im_end|>`). `check_prompt` (`generate`, `count`, `cache.check_render`) and the Prompt Cache's pre-token point follow it; no wire change. `TokenizerCodec` takes the flag from its Model, `ByteCodec` from `FakeCodec` with its `join_start` rule (`pre`, a `tokenizer.ggml.pre` value). Rejected: a `{"text": …}` parts item that never joins (a request change for a property of the tokenizer).

Docs later: `docs/formats.md` § Model Directory (Qwen's tokenizer).

### 6.8 Chat format

- **Shared:** the neutral types (`include/ttiom/chat/chat.hpp`: `Chat` with `Effort`, `Rendered` with parts, `Start`, segments, anchor and message ends; `OutputEvent`, `ParserOptions` with `tools`, the Rendered's tools, for a format that types call arguments by their parameter schemas (Qwen; DeepSeek's parser ignores them), `OutputConstraint`); `src/chat/parts.hpp`'s `PartsBuilder` (template text split on the special texts the format gives it), `Recorder` and the segment marks; the output grammar's composition (`output_grammar.cpp`: the reasoning before `</think>`, free or JSON content, where the calls block goes, the checks and the loose fallback) around the format's `CallsBlock`; the JSON-Schema grammar (`json_schema_grammar.cpp`, `grammar_writer.cpp`); the cause classifiers' rules over segments (`cache_cause.cpp`) with the format's `CauseRules`; the server's generation path, which calls the format and nothing Model-specific.
- **Per-Model:** the template, the output parser, the calls block of the output grammar, the `CauseRules` (special texts, the effort line, reasoning, argument values and order, the open argument), the effort mapping, sampling defaults, tool-text quirks.
- **Directories:** `include/ttiom/chat/format.hpp`, `src/chat/format.cpp` (interface and `format_for`'s table, the only chat code naming a Model); `src/chat/deepseek/` (namespace `ttiom::chat::deepseek`: `template.cpp`, `output_parser.cpp`'s DSML machine, `output_grammar.cpp`'s DSML calls block, `cause_rules.cpp`, `format.cpp` with the effort mapping and the deepseek-recipe tool texts); `src/chat/qwen4/`; tests `test/chat/<model>/`, oracle data `test/data/chat/<model>/`.

```cpp
namespace ttiom::chat {
enum class Effort : std::uint8_t { none, minimal, low, medium, high, xhigh, max, ultra };  // the server's wire names
struct Sampling {
    double temperature = 1.0;
    double top_p = 1.0;                 // thinking: the floor (sampling.thinking.min_top_p); chat: defaults.top_p
    std::optional<std::int32_t> top_k;  // sent as generate.top_k by mode; nullopt: none sent
    double presence_penalty = 0;
};
struct FormatDefaults { Sampling thinking, chat; };
class OutputParser {  // was a concrete class: methods, events, options and ParseSummary unchanged
public:
    virtual ~OutputParser() = default;
    virtual void push(const protocol::TokenEvent&, std::vector<OutputEvent>& out) = 0;
    virtual void finish(bool length, std::vector<OutputEvent>& out) = 0;
    virtual const ParseSummary& summary() const = 0;
};
class ChatFormat {  // one per Model, stateless, thread-safe
public:
    virtual ~ChatFormat() = default;
    virtual Rendered render(const Chat&) const = 0;                          // throws RenderError
    virtual std::string output_grammar(const OutputConstraint&) const = 0;  // throws std::invalid_argument
    virtual std::unique_ptr<OutputParser> parser(ParserOptions) const = 0;
    virtual BreakCause classify_break(const protocol::CacheBreakEvent&, const Rendered& new_render) const = 0;
    virtual RenderCause classify_render(const RenderCheck&, const Rendered& next, std::int64_t sent_from,
                                        std::int64_t P, const Message& turn) const = 0;
    virtual const FormatDefaults& defaults() const = 0;
    // The function object the server built from a client tool ({name, description?, parameters?}); custom: a
    // Responses custom tool. Returns the object the template renders.
    virtual ordered_json tool(ordered_json function, bool custom) const = 0;
};
const ChatFormat* format_for(std::string_view served_model);  // ready.model; nullptr: none
}  // namespace ttiom::chat
```

Settled:

1. **One per-Model object, chosen from the Model name:** the server's format is `format_for(ready.model)`. A `ready` whose model has no format, that names no model while `model.id` is set, or that names another Model than the first `ready`'s (the Requests already rendered are the first one's) is a persistent failure: the `error` `engine_unknown_model` naming the Model(s), exit 1. A Request that arrives before the first `ready` waits in the Scheduler's FIFO without a generate (deferred: `queue.max`, `queue.timeout_s`, disconnect and keep-alives as a parked Request) and is prepared at the `ready`; a count waits for it first. Every `chat::` call of `generation.cpp` and `cache_log.cpp` that depends on the Model goes through the format. Rejected: a server key naming the format (two settings to keep in step with the engine), `if (qwen)` in the prepare path (`research/serving-coupling.md` § 8).
2. **Neutral types stay neutral:** `Chat::effort` is `Effort` (the resolved effort in thinking mode, `none` in chat mode, default `high`), which each format's `render` maps itself (DeepSeek: the 50/75/100 lines of `docs/SERVER.md`, through `deepseek::render(chat, n)`; Qwen: the system line `Reasoning effort is set to …`: none and minimal → off, low → low, medium → high, high → xhigh, xhigh, max and ultra → xhigh). There is no effort in `FormatDefaults`: nothing outside a format reads the mapping. DeepSeek-only fields of `Chat` (`Role::latest_reminder`, `Task`, `Message::task`, `prefix`) stay optional fields; a format without a rendering for one rejects the Chat with `RenderError`.
3. **Output grammar:** the shared composition takes the format's calls block (`CallsBlock::define(writer, constraint, loose)`, which defines the whole block and returns its rule: DeepSeek's DSML; Qwen's `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>…`); the reasoning wrapper (`</think>`) is shared.
4. **Cause rules:** `classify_break`/`classify_render` keep the generic rules and their order shared and take the format's `CauseRules` for every marker read: `specials()` (a message start), `effort_line`, `in_reasoning`, `args_equal`, `args_reordered`, `open_argument`. EOS and whitespace differences fall under the generic rules.
5. **Sampling defaults:** a key whose `Config::source` is the built-in default takes the format's value for the mode; a key set by the file or `--set` wins. `defaults.temperature` and `defaults.top_p` ← `chat`; `sampling.thinking.temperature` and `.min_top_p` ← `thinking`; `defaults.presence_penalty.chat` and `.thinking` ← each mode's penalty; `generate.top_k` is the resolved mode's `top_k`, with no server key. DeepSeek's defaults are the keys' built-in values (no `top_k`); Qwen's thinking temperature 1.0, top_p ≥ 0.95, top_k 20; chat temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5 (the model card; § 6.10 makes the penalty real). With `sampling.thinking_overrides`, thinking-mode values replace the client's as before.
6. **Tool-text quirks:** the server builds a tool's function object (custom tools get one string `input`) and the format's `tool(function, custom)` may replace its texts: DeepSeek's replaces the description and parameters of a custom `apply_patch` with the deepseek-recipe texts; Qwen's returns the function unchanged until a measured need.
7. **Python client and oracles per Model:** `ttiom.client.chat` takes its `ChatEncoder` from `ttiom.models.model_data(ready.model)` (DeepSeek's over `ttiom.client.encoding`, unchanged; Qwen's renders parts with TEXTS's vendored `encoding_qwen4.py` and `ttiom.qwen4.segment_parts`, and parses replies with the vendored `qwen4_detector.py`); `test/chat/deepseek/` holds DeepSeek's encoding, parser and grammar oracles writing `test/data/chat/deepseek/`, and `test/chat/qwen4/` Qwen's (the shipped encoder, the shipped `qwen4_detector.py`, the grammar), writing `test/data/chat/qwen4/`.

Docs later: `docs/SERVER.md`'s Qwen effort and sampling defaults and its client configs for Qwen in opencode and omp.

### 6.9 Config keys

- **Shared:** the one key registry (`src/engine/config.cpp`), its sources and precedence, the `config` event, the hardware-defaults mechanism (`include/ttiom/engine/hardware_defaults.hpp`, `src/engine/hardware_defaults.cpp`).
- **Per-Model:** each key's owner, a shared key's range (`ModelLimits`), the hardware rows (`Model::hardware_rows()`).
- **Directories:** `src/engine/` (shared); `src/models/<model>/model.cpp` (rows, limits).

Settled:

1. **Ownership:** each `KeyDef` has an owner: none (shared) or a Model id; today `prefill.layer_skip` (`deepseek`), `qwen4.kv_format` and `qwen4.fp32` (`qwen4`) are owned. A key owned by another Model whose source is not `default` (the file, `--set` or a hardware row) is a `ConfigError` naming it and both Models (`prefill.layer_skip: a deepseek key; the Model Directory holds qwen4`; under `--fake-backend` `…; fake.model is qwen4`), exit 2. Other Models' keys keep their defaults in the registry, readable by shared code. Another Model's keys are left out of the `config` event. The Model's own keys reach its recipe Model-free: `Config::model_keys()` (key → value of every key the run's Model owns, strings as written) → `device_params` → `dense::Config::model_keys`, where the recipe reads its own keys (Qwen's through `models::qwen4::kv_format` and `models::qwen4::fp32`); shared code names no key. A shared key's value outside the Model's range is a `ConfigError` too (`host.form: iq2_xs is not a Host Form of qwen4`; `context_length` above `ModelLimits::max_context`; the `moe.skip.*` bounds from `MoeShape`).
2. **When startup knows the Model:** first thing in `Config::finish`, from `model_dir`'s manifest or `fake.model` (§ 6.1). `finish`'s order: the Model → the built-in `host.form` (the Model's first form) and `context_length` (min(131,072, `max_context`)) → the hardware row from the Model's rows → owner and range checks (`context_length` ≤ `max_context`, the chunk granule, `host.form` in `host_forms`) → Reproducible Mode's forced values → the cross-key checks. So a bad value fails with the key it names, and every check sees the Model. `apply_set` and `load_file` stay Model-free; the ownership check happens in `finish`, where the last `model_dir` is known.
3. **Names:** existing DeepSeek-only keys keep their names and are documented as DeepSeek's (`prefill.layer_skip`). New keys only one Model uses go under the Model's prefix, the owner-prefix rule of `docs/architecture.md` § 1.1 with the Model as owner: Qwen's `qwen4.kv_format` (`bfp8_b` or `bf16`; built with default `bfp8_b`, from `QUANT-FORMATS`' finding that the KV stays BFP8_b; `models::qwen4::kv_format` gives the dtype and Prompt Cache format 2 / 3) and `qwen4.fp32` (the parts computed in fp32 on the device, a subset of `hc`, `qsa`, `indexer`, `router`, as the Teacher's `--fp32`; default `hc,qsa,indexer,router`, CEILING's Ceiling precision; `models::qwen4::fp32` gives the `Precision` Qwen's `open_recipe` passes to its recipe) (`docs/architecture.md` § 11.3).
4. **Hardware defaults with a Model column:** the row is chosen by (Model, cores, cap) from `Model::hardware_rows()`; DeepSeek's rows are today's, in `src/models/deepseek/model.cpp`. Qwen starts with one row per measured (cores, cap) holding the built-in values (`host.form` `mxfp4`, chunk 2,048, `sweep_tokens` `"auto"`; no `layer_skip`), replaced by `QWEN-RUNS/BENCH`'s measurements. The `config` event's `hardware` gains `model`.

Docs later: `docs/engine.md` (owner column of the key table, the hardware table's Model column, the new keys), `docs/architecture.md` § 10.9.

### 6.10 Sampler

- **Shared:** protocol 5's `presence_penalty` and `frequency_penalty`, the engine's per-Request counts, `Backend::sample`'s host sampler, the server's fields. No per-Model part.
- **Directories:** `src/protocol/`, `src/engine/generate.cpp`, `src/dense/sampling.*`, `src/engine/fake_backend.cpp`, `src/server/`.

Settled:

1. **Protocol:** `generate` gains `presence_penalty` and `frequency_penalty` (numbers in [−2, 2], default 0, OpenAI's range); a request-side change, so protocol 4 → 5. `logit_bias` stays ignored by the server and is not in the protocol.
2. **Which tokens count:** the Request's own generated tokens so far (reasoning, content and tool-call tokens alike), not the prompt: OpenAI's definition, and the one vLLM and SGLang apply, under which Qwen's recommended presence penalty 1.5 was set. So a penalty reads no KV and no Prompt Cache state, and a cache hit changes nothing.
3. **Math:** after the grammar mask and before temperature, top-k and top-p, `logit[j] −= frequency · c[j] + presence · [c[j] > 0]`, `c[j]` the count of j among the Request's generated ids, in fp32 on the host. Greedy rows too: a row with a penalty is sampled on the host (its logits read back, as a constrained or non-greedy row today; ≈ 1 MB per row for Qwen's vocabulary).
4. **Session state:** none in the Session; the engine's generate keeps a per-Request count map on the Step Thread and passes it in `SampleRow::penalties` (`presence`, `frequency`, the (id, count) pairs ascending by id). The backend applies them; `FakeBackend` alike.
5. **Reproducible Mode:** forces greedy as today, and keeps the request's penalties: the counts and the subtraction are exact host arithmetic in a fixed order, so the run repeats.
6. **Server:** honours both fields in Chat Completions and Responses, with the chat format's defaults when the client gives none (§ 6.8): presence from the keys `defaults.presence_penalty.chat` and `defaults.presence_penalty.thinking` by mode (which `FormatDefaults` fills when the config leaves them unset), frequency 0.

Docs later: `docs/ENGINE-JSONL.md` (protocol 5, the fields), `docs/SERVER.md` (fields table, sampling), `docs/engine.md` § Generation.

### 6.11 Expert placement

- **Shared:** the three tiers and everything under them: `MoeStep`, Expert Cache, Host Cache, Offline Experts and their miss path, the reader, Host Forms and kernels, Placement Policy (`tiered`, `static`, `strata`), Usage Profile and routing trace (`docs/EXPERT-PLACEMENT.md`).
- **Per-Model:** `MoeShape`, the Host Forms the Model offers, its shipped Usage Profile, its ledger constants and hardware rows.
- **Directories:** `src/moe/`, `src/devexp/`, `src/cache/`, `src/hostcache/`, `src/host/`, `src/reader/`, `src/placement/` (shared); the Model's recipe parses `MoeShape` (`RecipeShape::moe`, § 6.3).

```cpp
namespace ttiom::moe {
struct MoeShape {
    int layers, experts, k;  // DeepSeek 40, 384, 6; Qwen 40, 256, 8
    int dim, inter;          // 5,120, 2,304; 2,048, 512
    float swiglu_limit;      // 10 (DeepSeek's clamp); 0: none
    bool round_fp8;          // DeepSeek's FP8 E4M3 rounding of h (its QAT); false for Qwen
};
}  // namespace ttiom::moe
```

Settled:

1. **The existing mechanism for both, Offline Experts kept.** Nothing in placement depends on which Model runs; `MoeStep`, `HotExpertFfn`, `ColdExpertFfn` and the Host Forms take `MoeShape` instead of `kDim`, `kInter`, the clamp, the FP8 rounding and "6 picks per row" (`research/engine-coupling.md` § 5): `MoeStep(shape, host_form, device_form, …)`, which refuses a Coded Pack whose layers or experts differ from the shape's; `HotExpertFfn(device, shape, hot, max_rows)` and its `scan_bytes(shape, slots)`; `ColdExpertFfn(source, shape, pool, max_rows)`. `swiglu_limit` 0 runs `silu(g) · u` without a clamp and `round_fp8` false leaves h (and the MXFP4 form's x) at bf16, on both the device and the CPU. The MoE input `x` (`dense::MoeDeviceInput::x`) arrives as the recipe made it (DeepSeek's FP8-rounded); MoE does not round it. `mxfp4_matmul` takes any K % 64, N % 32, `bfp8_slot_matmul` any K % 32, N % 32. `DeviceBackend::open` takes the shape from the recipe's `RecipeShape::moe` (DeepSeek's: layers, experts, k from its description, dims and clamp from the Device Pack's `ModelArgs`, `round_fp8` true; Qwen's from `Qwen4Args`: 40, 256, 8, 2,048, 512, no clamp, `round_fp8` false).
2. **No "everything fits" case (R5):** at Qwen's MXFP4 and 128k–1M with BFP8_b KV the Expert Cache holds every Routed Expert (`docs/architecture.md` § 11.2): `Policy::initial` places all of them, the tick finds nothing to promote, no pick is Cold and the Cold Expert pool idles; the Host Cache fills by its own rules. The same code runs the 8-bit run and 1M with bf16 KV, where experts are Cold or Offline.
3. **Per-Model shipped Usage Profile:** `usage-profile.shipped` in each Model Directory, its shape (layers × experts) from the file; Qwen's built from routing traces of the fp32 Teacher's router (`scripts/qwen4-teacher trace`, `docs/REFDATA.md` § Routing traces) over Qwen's Calibration Set (`007-QWEN4-35B/CALIB`), so it depends on no placement. The role is required for both Models: a directory without it is refused at `ModelDir::open`, and there is no uniform fallback.
4. **MoE and Host Form dims as parameters:** `MoeShape` above, through `host::make_host_form(kind, dir, shape)`; the IQ2_XS form takes the dims from the shape and keeps its `deepseek41.*` keys for k and the clamp (it is DeepSeek's form); the MXFP4 and BFP8_b forms take dims, k, the clamp and `round_fp8` from `MoeShape` (layers and experts from the pack; BFP8_b refuses `round_fp8`). The BFP8_b form (`host::FormKind::bfp8_b`) reads `coded-pack-bfp8.gguf`'s regions, one class of 3,342,336 B slots at Qwen's dims (`docs/architecture.md` § 10.5).
5. **The device expert form** is chosen beside the `HostForm`, without Model knowledge: the shared startup step `host_form`, after the Host Form, makes a `moe::DeviceForm` `{pack, hot}` from `host.form` (`moe::make_device_form(kind, dir)`, `include/ttiom/moe/device_form.hpp`): `coded-pack.gguf` on `ops::mxfp4_matmul` for `iq2_xs` and `mxfp4`, `coded-pack-bfp8.gguf` on `ops::bfp8_slot_matmul` for `bfp8_b` (a missing pack is `startup_failed` at `host_form`, ModelDir's message). `MoeStep` and `moe::make_backend` take it as they take `MoeShape` (no `ModelDir`); `HotExpertFfn` takes its kernel; the Expert Cache's slot tensors take P per matrix from its pack; `reader::Replicas::open` takes its pack, so the reader's `Pack::coded` and a Replica's copy are the run's Coded Pack and the reader, Promotion and Host Cache need no form logic. The Model only lists the forms it offers (`ModelLimits`); DeepSeek's `iq2_xs` and `mxfp4` both make the MXFP4 device form, as before.
6. **Reproducible Mode independent of placement.** In Reproducible Mode the tiers are frozen after the initial loads, so two runs of one configuration repeat exactly. Across Expert Cache sizes they do not by themselves: a pick computed on the device (`mxfp4_matmul`: fp32 Dest, ascending K tiles) and the same pick on the CPU (the MXFP4 form's `vdpbf16ps` over 8-row groups) give different bits, the Hot sum runs in slot order, and Hot + Cold groups the routed sum by tier. No bit-exactness contract between the Tensix FPU and the CPU kernels is designed here. Instead the shared key `moe.reproducible_tier` chooses: `frozen` (default; today's behaviour: output depends on the Expert Cache's size, as `002-ENGINE` specifies), or `host`: in Reproducible Mode every pick runs on the Cold Expert pool, whatever the Expert Cache holds, the Hot Experts idle and the routed sum is the Cold sum in ascending expert id, as every Cold sum (`docs/architecture.md` § 3.4), so the output does not depend on the Expert Cache's size, and the Host Cache's size changes only where the bytes come from (`docs/architecture.md` § 10.1: bit-identical whichever tier supplied them). Outside Reproducible Mode `host` has no effect: the engine warns `reproducible_tier_inactive` once at startup, before `ready`, and runs as `frozen`. Cost, measured (`qwen4_engine_repro_tier`, 2026-12-11, kReproSets: `moe.host_fill` false, so the first picks of an expert are demand reads): 129.5 ms a decode token at `cache.budget_mib` "auto" (10,240 slots) and 89.9 ms at 4,096 (2,549 slots), against the estimate of 10–20 ms; per decode step `cold_ms` ≈ 39 ms (28 ms of it the stall on 4,428 demand reads, 7.4 GB in all) and the device waits (`device_a_ms`) 85 and 47 ms, so most of it is device time that grows with the slots, not the Cold path; `frozen` at "auto" in the same run decodes at 121 ms a token. A verification mode, not tuned. The key is shared and works for DeepSeek too, on its Host Form's numbers. Tests: `qwen4_engine_repro_tier` (Qwen engines at "auto" and 4,096: 256 ids and score logits bitwise, 0 Hot picks; a `frozen` engine has Hot picks), `moe_repro_fast`'s `host/auto` and `host/0` (DeepSeek), `moe_step_host`'s "MOE: all_cold"; `frozen` across two runs of one configuration: `qwen4_engine_repro`, `moe_repro_*`.

Docs later: `docs/EXPERT-PLACEMENT.md` (Qwen's tiers and defaults), `docs/architecture.md` §§ 5, 10.5.

### 6.12 Engram

- **Shared host machinery:** `engram::Lookup`, `RowReader` and its pools, the page-cache hints, the Host Memory Cap's Engram allowance (sized by the Model's ledger constants), `SessionHashers` (one hasher per Session, `seed(R, tail)`), and the `EngramHook`'s host phases (`begin` hashes the step's tokens and issues every Engram layer's reads; `upload` waits for a layer's rows and writes them into the staging tensor).
- **Per-Model:** the `HashPolicy` (which rows a token reads), the `RowFormat` (row values, bytes, dequantization), the Engram layers (`LayerRecipe::engram_layers`), and the device term, a recipe stage (§ 6.3) on `SegmentHooks::engram_rows`: DeepSeek's `EngramAdd` in `src/models/deepseek/dense/engram_add.cpp`, owned by its recipe (weights loaded with the dense ones, per-shape buffers with each program).
- **Directories:** `src/engram/`, `include/ttiom/engram/` (shared); `src/models/<model>/engram/` (policy and row format), `src/models/<model>/dense/` (the device term).

```cpp
namespace ttiom::engram {  // include/ttiom/engram/policy.hpp
class RowFormat {  // a Model's stored Engram row; const, thread-safe
public:
    virtual ~RowFormat() = default;
    virtual std::string_view name() const = 0;  // the Engram File's row_format: DeepSeek "e4m3", Qwen "q8_0"
    virtual int values() const = 0;             // bf16 values per row: DeepSeek 256, Qwen 128
    virtual std::size_t bytes() const = 0;      // stored bytes per row: DeepSeek 264, Qwen 136
    // One stored row (bytes()) → values() bf16; spans of other sizes throw std::invalid_argument.
    virtual void dequantize(std::span<const std::byte> row, std::span<bfloat16> out) const = 0;
};
class HashPolicy {  // a Model's n-gram hashing; const, thread-safe, allocates nothing after construction
public:
    virtual ~HashPolicy() = default;
    virtual int history() const = 0;  // ids a Session keeps: DeepSeek 3, Qwen 2; checked against ModelConstants::restore_ids
    virtual int layers() const = 0;   // Engram layers (tables), in EngramFile::layers()' order: DeepSeek 2, Qwen 1
    virtual int columns() const = 0;  // row ids per token and Engram layer: DeepSeek 24, Qwen 16
    virtual std::int32_t vocab() const = 0;  // ids 0 .. vocab − 1 hash: DeepSeek the token map's size
    // The row ids of `id` at Engram layer `layer` (0 .. layers() − 1) after `previous`: the Session's last ids,
    // oldest first, at most history() of them (fewer near the sequence start; the policy pads).
    virtual void rows(int layer, std::span<const std::int32_t> previous, std::int32_t id,
                      std::span<std::uint32_t> out) const = 0;
    virtual const RowFormat& row_format() const = 0;
};
// E4M3fn values then one E8M0 scale per 32 → bf16 (value × scale in fp32, RNE; NaN codes and scale give NaN);
// out.size() a multiple of 32, row.size() = out.size() · 33 / 32. Any Model's E4M3 rows decode through it.
void dequantize_e4m3(std::span<const std::byte> row, std::span<bfloat16> out);
// GGUF Q8_0 blocks (fp16 d, 32 int8) → bf16 (int8 × d in fp32, d exact with subnormals, RNE): bit-equal to
// ttiom.convert.rtn.decode_q8_0 then .bfloat16(); row.size() = out.size() · 34 / 32. Any Model's Q8_0 rows decode
// through it (src/engram/dequant.cpp, beside dequantize_e4m3: format codecs, not Model math).
void dequantize_q8_0(std::span<const std::byte> row, std::span<bfloat16> out);
// Shared, borrowing the policy: Hasher(policy), SessionHashers(policy), Lookup(file, policy, config),
// RowReader(file, policy.row_format(), config), EngramStage(file, policy, config); EngramStage(source, width) for a
// plain RowSource of width values per token and layer. RowReader (so Lookup) refuses a file whose row_format,
// row_values or row_bytes differ from the RowFormat's name(), values() and bytes(), std::invalid_argument naming both.
}  // namespace ttiom::engram

namespace ttiom::engine {  // include/ttiom/engine/model.hpp, defined in src/models/registry.cpp
// DeviceBackend::open: policy ? policy->history() : 0 against constants().restore_ids; std::invalid_argument naming
// the Model and both values. A nullptr policy (no Engram) builds no EngramStage.
void check_engram_policy(const Model&, const engram::HashPolicy*);
}

namespace ttiom::models::deepseek::engram {  // src/models/deepseek/engram/
struct HashTables;  // both tables' primes, offsets, multipliers, the token map, the pad id; from the Engram File or ISTA
class HashPolicy final : public ttiom::engram::HashPolicy {
public:
    // Version 1 with 264-B rows, else std::runtime_error naming the file, its version and deepseek.
    static std::unique_ptr<HashPolicy> open(const EngramFile&);
    const HashTables& tables() const;
};
class RowFormat final : public ttiom::engram::RowFormat {};  // "e4m3", 256 values in 264 B
}

namespace ttiom::models::qwen4::engram {  // src/models/qwen4/engram/
struct HashConstants;  // the Engram File's version, hash_family, row_format, layer_ids and table 0's constants, unchecked
class HashPolicy final : public ttiom::engram::HashPolicy {
public:
    HashPolicy(const HashConstants&, const Qwen4Args&);  // every check (item 2); std::runtime_error naming qwen4
};
class RowFormat final : public ttiom::engram::RowFormat {};  // "q8_0", 128 values in 136 B (dequantize_q8_0)
}

namespace ttiom {  // include/ttiom/loader/engram_file.hpp: the file's own layout, per file
class EngramFile {
public:
    std::uint32_t version() const;      // 1 (DeepSeek's) or 2 (§ Version 2 of docs/formats.md § Engram File)
    std::string_view row_format() const;  // version 1: "e4m3", 256 values, 264 B, 15 rows a block
    std::uint32_t row_values() const;
    std::size_t row_bytes() const;
    std::size_t rows_per_block() const;
    std::string_view hash_family() const;  // version 2's key ("qwen4"); "" in version 1
    // primes, offsets, multipliers(layer): spans of their stored lengths (version 1 24, 24, 4; Qwen's 16, 16, 3);
    // token_map() and pad_id(): version 1's, empty and 0 in version 2.
};
}
```

Settled:

1. **Shared vs per-Model:** as above. The shared machinery holds no Model constant: the tables, columns, row values and bytes are `HashPolicy::layers()`, `columns()`, `RowFormat::values()`, `bytes()` (DeepSeek 2, 24, 256, 264), the staging width `columns() · values()` (DeepSeek 6,144), and the n-gram multipliers are DeepSeek's `HashTables`'. The `Hasher` keeps a Session's last `history()` raw ids and calls `rows` per token and layer; DeepSeek's `rows` maps them through its token map. The Engram File's `ttiom-engram.version_major` (`EngramFile::version()`) gives the row format and hash family (§ 6.4); each Model's policy names the versions it reads (DeepSeek: 1).
2. **Qwen's hashing:** raw token ids (no token map); heads 0–7 bigram, 8–15 trigram: `(t0·m0 ⊕ t1·m1 [⊕ t2·m2]) mod prime_h + offset_h` with the checkpoint's multipliers, primes and offsets. Before the sequence start the context is 248044; an EOS (248044) among a token's predecessors replaces it and every older one by 248044, and a token's own EOS does not cut its context. The references disagreed on that last point (`research/deepseek-qwen-overlap.md` § 3); HF's `Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos` decides, and agrees with tt-llama.cpp and Strata. The Engram runs before layer index 1's attention read (HF: `layer_idx + 1 in ple_layer_ids`, `ple_layer_ids` [2] being 1-based). In `src/models/qwen4/engram/hash_policy.*`; `engram_policy(dir)` builds it from the Engram File (`HashConstants::from(dir.engram())`) and the Device Pack's `config.hf` (`Qwen4Args`). Its constructor refuses an Engram File other than version 2, `hash_family` `qwen4`, `row_format` `q8_0`, one table with `layer_ids` [1], 3 multipliers each odd in (0, (2^63 − 1) / 248,320] (no product wraps) and 16 primes and offsets whose row ids fit `uint32`, and a `config.hf` whose `eos_token_id`, `vocab_size`, `ngram_size`, `heads_per_ngram`, `ple_layer_ids`, `ple_embed_dim` or `ple_conv_kernel_size` is not 248044, 248,320, 3, 8, [2], 2,048 or 4.
3. **Qwen's device term and its state:** a stage in the `engram` slot of Qwen's program (`src/models/qwen4/dense/engram_add.*`, `make_engram_add`), run in segment A_1 before the attention read; math, precision, scratch and taps: `docs/architecture.md` § 11.1 rows 3–5. Points `engram.key`, `engram.query`, `engram.value`, `engram.gated`, `engram.conv_in`, `engram.out` (gated + conv). A Session's rows in a step are contiguous at consecutive positions. The history is `EngramHistory` (`engram_history.*`), the `engram` part of Qwen's `SessionState`: `[1, 1, sets · 9, 8,192]` fp32 ROW_MAJOR in DRAM, sets = `dense::Config::sessions`, position p of set s at row 9s + (p mod 9) (`first_row(s)` = 9s); `reset(s)` writes zeros (HF's initial state, so taps before position 0 read zeros); a set's 9 rows (294,912 B) are its Restore Point part as stored, in slot order, never reordered: HF's `[8,192, 9]` (oldest first) at R is slot (R + i) mod 9 for column i (`test/models/qwen4/support/conv_history.hpp` rotates for the golden comparisons). Without `Context::engram_layers` the recipe loads no Engram weights and no history, and the stage allocates nothing and throws on `run`. The 2-id hash history is the Session's hasher, re-seeded by `restore`'s `tail`.
4. **DeepSeek** keeps its hashing, row format and device add (the `wkv` gate with FP8 rounding), moved into its directories (the add: `SEAMS/ENGRAM-STAGE`); its Engram File stays version 1. Its tests stand in for the add with `deepseek::testing::OpenOptions::engram` (`EngramChoice`: `wkv`, the real add; `delta`, the hook's rows added as a `[1,1,R,4·5120]` fp32 delta; `none`), as for the identity stages.

Docs later: `docs/architecture.md` § 3.5 (DeepSeek's) and § 11 (Qwen's).

### 6.13 Perf breakdown

- **Shared:** `perf::Breakdown`, its components and counts (`docs/PERF.md` § Breakdown), the segment skeleton (A_L, B_L, H), the `perf_layers` and `perf_events` diags.
- **Per-Model:** the layer count, from the Model description (equal to `RecipeShape::moe.layers` by the recipe's check).
- **Directories:** `include/ttiom/perf/`, `src/dense/trace.*` (shared).

Settled:

1. The per-layer timings are vectors sized at construction from the description's layers (`perf::Breakdown::Options::layers`); the Traced Segments are the Runtime's 2 · layers + 1 (`dense::segment_order(layers)`), from its parsed hyperparameters. Segment names stay A_L, B_L, H, the shared skeleton of § 6.3; what a segment holds is the recipe's (Qwen's GDN and QSA time sits in `device_a_ms` as DeepSeek's attention does). `FakeBackend` sizes its arrays from the fake Model.
2. A decode step of either 40-layer Model makes 81 replays and 41 readbacks; the write counts differ per recipe (Qwen has one Engram layer): at most 139 for DeepSeek, 138 for Qwen a step, plus the first decode step's zero regions after a short prompt tail (`qwen4_engine`; `docs/PERF.md` § Breakdown).

### 6.14 Eval and golden data

- **Shared:** `ttiom.quality` (rows, metrics, `compare`), `ttiom-eval` and `ttiom.client`, the `score` request, `docs/REFDATA.md`'s layout and its C++ readers (`test/support/ref_dump.hpp`).
- **Per-Model:** the ids files, Teacher rows, request model names, prompts of the speed tools, golden data and its tool, test selections and device bounds.
- **Directories:** `python/src/ttiom/{quality,eval,client}/` (shared) and the registry `python/src/ttiom/models.py` (`ttiom.models`, which imports neither `ttiom.client` nor `ttiom.eval`); `python/src/ttiom/<model>/model_data.py` (each Model's `ModelData` and `ChatEncoder`); `tools/golden/` and `tools/qwen4-teacher/`; `test/support/<model>/`.

```python
@dataclass(frozen=True)
class ModelData:                 # ttiom.models; one instance per Model, defined in ttiom.<model>.model_data
    id: str                      # the Model id ("deepseek", "qwen4"): ttiom.<id>, fake.model, speed-ids --model
    served_name: str             # the key: ready.model ("deepseek-v4.1-flash", "qwen4-35b-a3b")
    encoder: Callable[[], ChatEncoder]  # builds a new encoder; no tokenizer, no checkpoint
    ids: Path                    # the Teacher ids file (data/teacher/set.ids.json; data/teacher/qwen4.ids.json)
    teacher_rows: Mapping[str, Path]  # set name → rows dir under $TTIOM_DATA_DIR (teacher; teacher-qwen4/set, …/long)
    speed_prompts: Path          # python/src/ttiom/eval/data/<model>/: speed-prompt{,-32k}.{txt,ids.json}, batch-prompts.json
    think_end: str               # the reasoning end marker ("</think>" for both)
    call_markers: tuple[str, ...]  # text that marks a tool call in output tokens ("｜DSML｜"; "<tool_call>")
    bos: int | None              # a speed prompt's lead id (0; None: none)
    eos: int                     # the end id of quality rows (1; 248046, `<|im_end|>`)
    generation_prompt: tuple[int, ...] | None  # the ids an assistant turn's prompt ends with: `drift`'s turn
                                 # boundaries (None, unverified; 248045 74455 198 248068, `<|im_start|>assistant\n<think>`)

class ChatEncoder(Protocol):     # ttiom.models
    ends: tuple[str, ...]        # end-token texts, primary first
    def prompt(self, messages: list[dict], *, thinking: bool, effort: int | str | None = None) -> dict: ...
        # {"text": str} or {"parts": [str | {"special": str}]}, generation prompt included; ValueError: the Model refuses
    def parse(self, tokens: Sequence[Token], *, thinking: bool) -> dict | None: ...
        # the reply's tokens (end included) -> {"role": "assistant", "content", "reasoning_content", "tool_calls"}; None: does not parse

def model_data(served_name: str) -> ModelData: ...  # KeyError naming it: no such Model
def by_id(model_id: str) -> ModelData: ...          # by its Model id; KeyError naming it
```

Settled:

1. **`ttiom-eval` per Model:** it reads `ready.model` and takes the Model's data: ids (`data/teacher/set.ids.json` for DeepSeek; `data/teacher/qwen4.ids.json`, TEXTS's), Teacher rows (`$TTIOM_DATA_DIR/teacher/`; `teacher-qwen4/set/` and `teacher-qwen4/long/`), speed prompts (`python/src/ttiom/eval/data/<model>/`), request model names (the served name, never a literal `deepseek-v4.1-flash`), the constrained tools' markers, a speed prompt's lead id and the rows' end id, all from `model_data(ready.model)` above. `runs.Session` resolves it from the first engine's `ready` (a `ready` without `model`, from a build before it, counts as DeepSeek); every later engine of the invocation must serve the same Model, else a `RunError` naming both. Each kind takes its defaults right after that `ready`; given options (`--ids`, `--teacher`) still win and are read before any engine. `quality` and `batch-quality` take `--teacher-set NAME` (default `set`), a key of `teacher_rows`: rows `<dir>/teacher.tsv`, ids `ids` for `set`, else `<dir>/<NAME>.ids.json`. The chat Requests of `server-speed` and `constrained-speed` carry no `model`: it is set to the served name when sent, and their capture's fake engine runs `fake.model` = the Model's id. The markers are Python constants in `ttiom.<model>.model_data`, the Python side's copy of what the C++ chat format emits; a Python test per Model (`python/tests/<model>/test_model_data.py`) encodes a tool call and a reasoning turn with the Model's `encoder` (the oracle the C++ format matches, § 6.8) and checks that the markers appear. No `--model` flag: the engine says which Model runs. The speed prompts' ids files come from `ttiom-quality speed-ids --model ID [--prompt-tokens 8192|32768]`: the Model's tokenizer (as `ids --model`), its lead id, and no 32-id window shared with its Teacher sets (`ids` and each `*.ids.json` in its `teacher_rows` dirs) or its Calibration Set (`$TTIOM_DATA_DIR/calibration/`, `calibration-qwen4/`); both Models' prompts are the same texts.
2. **Teacher rows** come from `scripts/qwen4-teacher rows` in `ttiom.quality`'s format with `<|im_end|>` (248046) as `eos` (TEACHER's interface, as given), so `ttiom-eval quality` compares Qwen like DeepSeek.
3. **Golden data from TEACHER's hooks:** the fp32 Teacher's forward hooks and function wrappers (`ttiom_qwen4_teacher.golden`) dump the sets `s1` and `l1` per layer and per op into `$TTIOM_DATA_DIR/refdata-qwen4/` in `docs/REFDATA.md`'s layout (`model/<set>/` with `manifest.json`, `ids.json`, `prefill/L{ll}.safetensors`, `decode/{kk}/…` and HF's cache state at each call end in `state/{RRRRR}/`; `reports/ceiling/`, each set rerun at CEILING's precision; `SHA256SUMS`), with `source` = `teacher`; written by `scripts/qwen4-teacher golden model --ceiling SPEC` and checked by `golden verify` (`docs/REFDATA.md` § Qwen golden data). No `kernels/` sets: the `OP-` Issues test against host references. No Python REF port of Qwen; DeepSeek's REF and RTX-5090 golden data stay DeepSeek's.
4. **Test directories and support per Model:** § 3; the dense testkit is split: the Model-free metrics, tie rule and `HostTensor` stay `ttiom_dense_testkit` (`test/support/dense/`), shared by both Models' kits; DeepSeek's golden readers, selections, REF's report numbers and `dense_model_config.hpp` are `ttiom_deepseek_testkit` (`test/support/deepseek/`), and its dense tests' device support `ttiom_deepseek_test_support` (`test/models/deepseek/support/`, over the Model-free `ttiom_dense_test_support` in `test/dense/support/`); Qwen's support is `test/support/qwen4/` (`ttiom_qwen4_testkit`: the golden reader, the ceiling report, device bounds and selections), with bounds from the ceiling precision measured on `s1` / `l1` (`reports/ceiling/`) in `docs/REFDATA.md` § Device bounds' form.

## 7. Two to four cards

No code; what each seam must not block when ttiom runs on 2–4 p150a cards (`docs/architecture.md` § 8.3, decision 21: one `ExpertCache` per card, one `HostCache` and one `Reader` per host).

| Seam | DeepSeek | Qwen |
|---|---|---|
| Layer recipe (§ 6.3) | attention projections, Shared Experts and the head split by heads or columns; norms, router, mHC, compressor and indexer weights replicate (§ 8.3) | GDN split by value heads (32: 16, 8 per card), its in-projections by the heads' columns and `out_proj` by rows with a reduce; QSA by KV head (2: at most 2 ways; replicated pairs at 4 cards); GR read/write, router, Engram projections replicate (small); the Shared Expert and the head split by columns |
| Session state (§ 6.5) | KV Groups split by heads where `sparse_sdpa` allows (64 heads: 2 ways), else replicate | the Recurrent State and GDN conv state live with their heads: each card holds its value heads' slice (60 MiB / cards); QSA KV and pooled keys with their KV head; Engram conv history and index-key tails replicate |
| Prompt Cache layout (§ 6.6) | a payload is the cards' parts in card order; `format` includes the card count | the same: per card its state slices and KV parts; the namespace never shares a 1-card object with a 2-card one |
| Routed Experts (§ 6.11) | split by expert, each card's Expert Cache different experts | the same |
| Engram (§ 6.12) | one host lookup per step, rows broadcast to the cards | the same |
| Per-card instances | `ExpertCache`, `SlotTensors`, CQ1, `SessionState`'s device tensors, a `LayerProgram` per card's shapes | the same |

The seams hold for this: `SessionState` and `LayerProgram` are per stack, a `MeshDevice` is passed in (never "the" device), `KvPolicy` bytes are defined by the Model's state, and nothing in § 6 assumes one card.

## 8. Room for vision

Vision is not built (text only). What the seams must not hard-code:

- **Image parts in prompts:** a prompt is ids at the engine; an image becomes a run of positions whose embedding rows come from a vision tower, not from the embedding table. The Runtime's embedding upload (E0) takes rows from the host, so a later Issue can inject image rows there; nothing may assume every row is an `embed.weight` gather.
- **M-RoPE positions:** Qwen's RoPE has three sections (t, h, w; [11, 11, 10]), equal for text. Positions reach the device as per-row step tables, never as `start_pos + i` inside an op (as `docs/architecture.md` § 8.1 already requires), so a later per-row (t, h, w) triple is a wider table.
- **Backbone vs vision tower:** the vision tower is not part of the Backbone (`GLOSSARY.md`); its weights go into their own Model Directory file and component, never into the Device Pack's layer table.
- **Prompt Cache keys over image content:** a Chain step hashes token ids; an image's positions must hash a digest of the image instead of placeholder ids, so the Chain's step input is ids today and must be able to become ids or a digest.

## 9. Room for MTP / a Drafter

The Drafter (Qwen's MTP layer, DeepSeek's DSpark) is not built. What the seams carry and must not block:

- **Stream tap hook:** Qwen's MTP reads the 4 streams after layer 39 (all of them, not their mean) and the next token's embedding; DeepSeek's DSpark taps the stream mean at the inputs of layers 37–39. A tap is a hook call site in the recipe's segments (as the Engram rows are), with the same host/device phase split; the streams buffer is the Runtime's.
- **Multi-row verify Steps:** ≤ 32 rows of one Session with logits for every row, as a Score Window (`Logits::All`); `OP-GDN-STEP` already runs a part of several consecutive rows.
- **Rollback of the Recurrent State:** rejected drafts must leave no trace. Two ways: per-token states (TTNN's `fused_recurrent_gated_delta_rule` has `output_per_token_state`; 2 MiB per layer per draft token) or verify-then-replay (Strata: the verify writes no state, the commit replays the accepted rows' GDN inputs, `research/ref-strata.md` § 2.2). `gdn_step`'s per-part `commit` gives both: 0 is the verify that writes nothing, n the commit of n rows, and it gates the GDN conv history the same way, so the GDN conv state needs no verify save. QSA K/V rows of rejected positions are overwritten by later rows; the index-key tail and Engram conv history are restored from a save the verify step makes (`SessionState`'s save point, as DeepSeek's compressor save of § 8.1).
- **The Drafter's experts as more layers:** Qwen's MTP layer has its own 256 experts; DeepSeek's DSpark 3 × 128. Both are more layers in `Placement`, the Expert Cache's budgets and the Usage Profile (whose shape comes from the file), and more `MoeShape::layers`.
