# Model and engine file formats

The byte-level formats of the portable model GGUF, unmodified upstream overlay GGUFs, the Usage Profile, the Prompt Cache's SSD files, and the Routing Trace. A writer and a reader that both follow this document need no further agreement.

- Terms are those of `GLOSSARY.md`.
- Numbers use `,` as the thousands separator. Byte ranges are half-open: `[a, b)`.
- All GGUF `ne` shapes are listed in GGUF order (`ne[0]` fastest / innermost dimension, matching `gguf::TensorInfo::ne`).

## Writers and readers

| Format | Writers | Readers |
|---|---|---|
| Portable MXFP4 GGUF (`--model`) | `ttiom-convert` (`build`) | `LOADER` (`GgufSet`), `ttiom-convert verify`, standard GGUF tools |
| Upstream overlay GGUF (`--host-model`) | External (ISTA, Unsloth, llama.cpp) | `LOADER` (`GgufSet`) |
| Usage Profile, `usage-profile.shipped` | `PROFILE`; `ttiom-convert strata-profile` | `POLICY` (`UsageProfile::load`), `PROFILE` (`compare`) |
| Usage Profile, `usage-profile.learned` | `POLICY` (`UsageProfile::save`, run by the engine) | `POLICY` |
| Prompt Cache files (`prompt_cache.ssd.dirs`) | `SsdTier` writer | `SsdTier` startup scan and `fetch` |
| Routing trace (`placement.trace`) | `PROFILE` (REF traces), `POLICY` (`TraceRecorder`) | `POLICY` (`TraceReader`), `PROFILE` (`ttiom.ref.traces`), `PLACEMENT` |

`DENSE`, `CACHE`, `HOSTEXP`, `ENGRAM`, `TOKENIZER`, `READER`, `HOST-CACHE`, and `ENGINE` never parse GGUF files directly: they access model metadata, tensor ranges, and shards through `LOADER` (`ttiom::GgufSet` and `ttiom::gguf::Reader`), and usage/trace files through `POLICY`.

## Common rules

### Magic and version

| Format | Magic | Version |
|---|---|---|
| Portable MXFP4 GGUF / overlay GGUF | GGUF v3, `general.architecture` = `deepseek41` (shard 0 only) | GGUF format version 3 |
| Usage Profile | bytes 0–7 = ASCII `TTIOM-UP` | u16 major at byte 8 = 1, u16 minor at byte 10 = 0 |
| Prompt Cache object, Entry file | bytes 0–7 = ASCII `ttiompc1`, `ttiompe1` | u32 at byte 8 = 1 |
| Routing trace | bytes 0–7 = ASCII `TTIOM-RT` | u16 major at byte 8 = 2, u16 minor at byte 10 = 1 (REF traces: 1.0) |

- **Readers** reject a file whose magic or `general.architecture` differs, or whose major version they do not know. They accept any minor version of a major they know and ignore unknown GGUF keys, unknown trace record types (skipped by their size), and binary header bytes beyond the fields they know.
- **Writers** raise the minor version for additions an older reader can safely ignore, and the major version for breaking changes.

### Byte order and GGUF rules

- Little-endian everywhere: GGUF fields, payloads, binary headers, counts, and trace records. JSON is UTF-8 text.
- GGUF files are version 3, written with `gguf-py`'s `GGUFWriter` (the pinned `gguf` package in `python/pyproject.toml`). They must open with `gguf-py`'s `GGUFReader`, `ttiom::gguf::Reader`, and llama.cpp's `gguf.cpp`.
- Tensor names are at most 63 bytes (`GGML_MAX_NAME` 64).
- `general.alignment` is `4096` (`UINT32`) in every portable GGUF written by `ttiom-convert`, so every tensor starts on a 4 KiB boundary for zero-copy `O_DIRECT` reads. Upstream overlay GGUFs may omit `general.alignment` (defaulting to GGUF's 32 bytes) or use another power-of-two alignment; the engine handles alignment < 4096 via 4 KiB `O_DIRECT` widening (§ Unaligned `O_DIRECT` widening).
- No `header_pad` filler keys and no `ttiom-*` metadata keys appear in portable GGUF files. The data section begins immediately at the header end rounded up to `general.alignment`.

### Checksum

Prompt Cache files and verification tools use **pieced XXH3-128**:

- XXH3-128 from xxHash 0.8, seed 0, default secret.
- Pieces of P = 2^28 B (256 MiB). For bytes `b` of length n:
  - n ≤ P: `cs(b) = XXH3_128(b)`, the plain hash;
  - n > P: `cs(b) = XXH3_128(d_0 ‖ d_1 ‖ … ‖ d_{m−1})`, where m = ⌈n / P⌉ and `d_i` is the 16-byte canonical digest of `XXH3_128(b[i·P, min((i+1)·P, n)))`.
- The canonical digest is the 128-bit value in big-endian order: the high 64 bits, then the low 64 bits, each big-endian (`XXH128_canonicalFromHash`). Its **hex form** is 32 lowercase hex digits.
- Test vectors:

  | Input | `cs` (hex form) |
  |---|---|
  | empty | `99aa06d3014798d86001c324468d497f` |
  | ASCII `ttiom` | `cd64e49d26e81f0e365ce8d3160d61be` |
  | 2^28 zero bytes (one piece) | `e7e6e2cfd0fb193c998e510addb2da2d` |
  | 2^28 + 1 zero bytes (two pieces) | `ab48184653c398f724ecb9e333a6902c` |

- Implementations: PyPI `xxhash` (`python/pyproject.toml`) and vendored single-header `xxhash.h` v0.8.3 (`XXH_INLINE_ALL`, BSD-2-Clause, listed in `THIRD_PARTY_NOTICES.md`).

## Portable MXFP4 GGUF (`--model`)

One self-contained, standard llama.cpp-compatible GGUF v3 file (single file or `split.*` shard set) holds all weights, hyperparameters, tokenizer tables, and Engram tables required for lossless MXFP4 inference.

### Sharding and discovery

- **Single-file set**: omits `split.no`, `split.count`, and `split.tensors.count` (or sets `split.count <= 1`). Produced with `ttiom-convert --split-max-size 0`.
- **Multi-shard set**: uses standard llama.cpp shard naming `<prefix>-<NNNNN>-of-<MMMMM>.gguf` (1-based 5-digit zero-padded indices, e.g. `DeepSeek-V4.1-Flash-1017-MXFP4-00001-of-00005.gguf`) and carries three metadata keys on every shard:
  - `split.no` (`UINT16`): 0-based shard index `0 .. split.count - 1`.
  - `split.count` (`UINT16`): total shard count (`MMMMM`).
  - `split.tensors.count` (`INT32`): total tensor count summed across all shards.
- **Default shard cap**: `ttiom-convert` defaults to `128 GiB` (`128 << 30` bytes) per shard (`--split-max-size`). Any positive byte cap is accepted. A single tensor larger than the cap is never split across shards; it is placed whole in its own shard. Under the 128 GiB default cap, dense weights and stacked MXFP4 experts pack into ~3 shards and each ~105 GB Engram table sits whole in its own shard.
- **Discovery**: `GgufSet` accepts any shard path (or a single-file path). It reads that file's GGUF header first; if `split.count` is absent or `<= 1`, `shard_count == 1`. Otherwise it parses `<prefix>-<NNNNN>-of-<MMMMM>.gguf`, resolves sibling paths `00001 .. MMMMM` in the same directory, and opens every shard header.
- **Metadata placement**: `general.architecture`, `deepseek41.*`, and `tokenizer.ggml.*` appear on **shard 0 (`split.no == 0`) only**. Shards `1 .. split.count - 1` carry only `general.alignment` (if non-default) and `split.*` (no `general.architecture` or `deepseek41.*` keys).
- **Header validation**: `GgufSet` checks before returning:
  1. Every shard parses as GGUF v3 with matching `split.count` and `split.tensors.count`, and `split.no` equal to its 0-based filename index.
  2. The sum of per-shard tensor counts equals `split.tensors.count` (for multi-shard sets).
  3. No tensor name is duplicated across shards.
  4. Shard 0 has `general.architecture == "deepseek41"`; shards `> 0` have neither `general.architecture` nor any `deepseek41.*` key.
  5. `deepseek41.block_count`, `deepseek41.expert_count`, `deepseek41.embedding_length`, and `deepseek41.expert_feed_forward_length` are positive `UINT32` values.
  6. Every layer `0 .. block_count - 1` has all three stacked routed expert tensors `blk.<L>.ffn_{gate,up,down}_exps.weight` with expected `ne = [K, N, expert_count]` (`[hidden, intermediate, expert_count]` for `gate` and `up`; `[intermediate, hidden, expert_count]` for `down`).

### Metadata keys

Shard 0 carries the standard `general.*`, `deepseek41.*`, and `tokenizer.ggml.*` keys. Every key marked **upstream** below is verified against upstream llama.cpp / ISTA `DeepSeek-V4.1-Flash-1017` shard 1 headers; keys marked **extension** are `deepseek41.*` additions required by `ModelArgs` that are absent from ISTA shard 1.

#### General keys

| Key | ValueType | Value / Semantics | Origin |
|---|---|---|---|
| `general.architecture` | `STRING` | `"deepseek41"` | upstream |
| `general.type` | `STRING` | `"model"` | upstream |
| `general.name` | `STRING` | `"DeepSeek-V4.1-Flash-1017"` | upstream |
| `general.alignment` | `UINT32` | `4096` (on all shards of portable GGUF) | upstream |

#### `ModelArgs` hyperparameter keys (all 31 fields of `model_args.hpp`)

| `ModelArgs` field | GGUF key | ValueType | DeepSeek-V4.1-Flash value / Semantics | Origin |
|---|---|---|---|---|
| `vocab_size` | `deepseek41.vocab_size` | `UINT32` | `129280`; equals `len(tokenizer.ggml.tokens)` and `token_embd.weight` `ne[1]` | extension |
| `dim` | `deepseek41.embedding_length` | `UINT32` | `5120` | upstream |
| `n_layers` | `deepseek41.block_count` | `UINT32` | `40` | upstream |
| `head_dim` | `deepseek41.attention.key_length` | `UINT32` | `512` (`deepseek41.attention.value_length` carries the same value) | upstream |
| `index_head_dim` | `deepseek41.attention.indexer.key_length` | `UINT32` | `128` | upstream |
| `window_size` | `deepseek41.attention.sliding_window` | `UINT32` | `128` | upstream |
| `compress_ratios` | `deepseek41.attention.compress_ratios` | `ARRAY[INT32]` | `[0, 0, 2, ..., 1]` (length ≥ `block_count`; first `block_count` entries used) | upstream |
| `kv_source_layers` | `deepseek41.kv_source_layer_ids` | `ARRAY[INT32]` | `[2, 8, 14, 20]` | upstream |
| `index_source_layers` | `deepseek41.index_source_layer_ids` | `ARRAY[INT32]` | `[2, 8, 14, 20, 24, 28, 32, 36]` | upstream |
| `candidate_source_layer` | `deepseek41.attention.candidate_source_layer_id` | `UINT32` | `20` | upstream |
| `n_activated_experts` | `deepseek41.expert_used_count` | `UINT32` | `6` | upstream |
| `route_scale` | `deepseek41.expert_weights_scale` | `FLOAT32` | `1.5` | upstream |
| `n_routed_experts` | `deepseek41.expert_count` | `UINT32` | `384` | upstream |
| `moe_inter_dim` | `deepseek41.expert_feed_forward_length` | `UINT32` | `2304` | upstream |
| `swiglu_limit` | `deepseek41.swiglu_clamp_shexp` | `ARRAY[FLOAT32]` | `[10.0, ...]` (`block_count` uniform entries; `ModelArgs::from_gguf` validates uniformity and reads entry 0; `deepseek41.swiglu_clamp_exp` mirrors it) | upstream |
| `engram_layer_ids` | `deepseek41.engram.layer_ids` | `ARRAY[INT32]` | `[1, 14]` | upstream |
| `norm_eps` | `deepseek41.attention.layer_norm_rms_epsilon` | `FLOAT32` | `1e-20` | upstream |
| `hc_eps` | `deepseek41.hyper_connection.epsilon` | `FLOAT32` | `1e-6` | upstream |
| `hc_mult` | `deepseek41.hyper_connection.count` | `UINT32` | `4` | upstream |
| `hc_sinkhorn_iters` | `deepseek41.hyper_connection.sinkhorn_iterations` | `UINT32` | `20` | upstream |
| `n_heads` | `deepseek41.attention.head_count` | `UINT32` | `64` | upstream |
| `q_lora_rank` | `deepseek41.attention.q_lora_rank` | `UINT32` | `1280` | upstream |
| `rope_head_dim` | `deepseek41.rope.dimension_count` | `UINT32` | `64` | upstream |
| `o_groups` | `deepseek41.attention.output_group_count` | `UINT32` | `8` | upstream |
| `o_lora_rank` | `deepseek41.attention.output_lora_rank` | `UINT32` | `1024` | upstream |
| `original_seq_len` | `deepseek41.rope.scaling.original_context_length` | `UINT32` | `65536` | upstream |
| `rope_theta` | `deepseek41.rope.freq_base` | `FLOAT32` | `10000.0` | upstream |
| `compress_rope_theta` | `deepseek41.attention.compress_rope_freq_base` | `FLOAT32` | `160000.0` | upstream |
| `rope_factor` | `deepseek41.rope.scaling.factor` | `FLOAT32` | `16.0` | upstream |
| `beta_fast` | `deepseek41.rope.scaling.yarn_beta_fast` | `FLOAT32` | `32.0` | upstream |
| `beta_slow` | `deepseek41.rope.scaling.yarn_beta_slow` | `FLOAT32` | `1.0` | upstream |

Additional upstream `deepseek41.*` metadata keys written by `ttiom-convert` for llama.cpp compatibility: `deepseek41.context_length` (`UINT32`, `1048576`), `deepseek41.attention.head_count_kv` (`UINT32`, `1`), `deepseek41.attention.value_length` (`UINT32`, `512`), `deepseek41.rope.scaling.type` (`STRING`, `"yarn"`), `deepseek41.expert_gating_func` (`UINT32`, `4`), `deepseek41.expert_shared_count` (`UINT32`, `1`), `deepseek41.expert_weights_norm` (`BOOL`, `true`), `deepseek41.expert_scoring_func` (`STRING`, `"sqrtsoftplus"`), `deepseek41.swiglu_clamp_exp` (`ARRAY[FLOAT32]`), `deepseek41.attention.indexer.head_count` (`UINT32`, `32`), `deepseek41.attention.indexer.top_k` (`UINT32`, `512`), `deepseek41.attention.candidate_block_size` (`UINT32`, `8`), `deepseek41.attention.candidate_topk_blocks` (`UINT32`, `2048`), `deepseek41.hash_layer_count` (`UINT32`, `0`), and `deepseek41.dspark_target_layer_ids` (`ARRAY[INT32]`, `[37, 38, 39]`).

#### Engram metadata keys

All Engram metadata keys match upstream llama.cpp / ISTA shard 1 spellings and types:

| GGUF key | ValueType | Value / Semantics |
|---|---|---|
| `deepseek41.engram.present` | `BOOL` | `true` |
| `deepseek41.engram.layer_ids` | `ARRAY[INT32]` | `[1, 14]`: table `i` serves layer `layer_ids[i]` |
| `deepseek41.engram.num_embeddings` | `ARRAY[INT32]` | `[384006168, 384016682]`: row count per Engram table |
| `deepseek41.engram_head_dim` | `UINT32` | `256` (FP8 E4M3 values per row) |
| `deepseek41.engram_n_heads` | `UINT32` | `8` |
| `deepseek41.engram_max_ngram_size` | `UINT32` | `4` |
| `deepseek41.engram_vocab_size` | `UINT32` | `16000000` |
| `deepseek41.engram_compressed_vocab_size` | `UINT32` | `99092` |
| `deepseek41.engram_pad_token_id` | `UINT32` | `2` (raw token ID; compressed pad ID is `engram_token_map[pad_token_id]`) |

#### Tokenizer metadata keys

| GGUF key | ValueType | Value / Semantics |
|---|---|---|
| `tokenizer.ggml.model` | `STRING` | `"gpt2"` |
| `tokenizer.ggml.pre` | `STRING` | `"joyai-llm"` |
| `tokenizer.ggml.tokens` | `ARRAY[STRING]` | `vocab_size` (`129280`) token strings |
| `tokenizer.ggml.token_type` | `ARRAY[INT32]` | `vocab_size` llama.cpp token type codes |
| `tokenizer.ggml.merges` | `ARRAY[STRING]` | BPE merge pairs (`127741` entries) |
| `tokenizer.ggml.bos_token_id` | `UINT32` | `0` |
| `tokenizer.ggml.eos_token_id` | `UINT32` | `1` |
| `tokenizer.ggml.padding_token_id` | `UINT32` | `1` |
| `tokenizer.ggml.add_bos_token` | `BOOL` | `false` |
| `tokenizer.ggml.add_eos_token` | `BOOL` | `false` |
| `tokenizer.chat_template` | `STRING` | Optional Jinja chat template from `tokenizer_config.json` |

### Tensors

#### Dense, embedding, and head tensors

Every dense tensor is stored row-major in checkpoint (`nk`) orientation and native GGUF types (`BF16 = 30` or `F32 = 0`), with `-0` canonicalized to `+0` and non-finite values rejected. FP8 E4M3 weights with 32×32 E8M0 block scales are folded into `BF16` (exact: lower 16 fp32 mantissa bits zero). Checkpoint `BF16` norm weights widen losslessly to `F32` to match llama.cpp's GGUF convention; `DENSE` uploads them to device in `bf16` (exact narrowing). `blk.L.attn_output_a.weight` stays 2-D `[4096, 8192]` (`[K, N]`) in the GGUF and is split into `o_groups = 8` groups during on-the-fly device upload.

| GGUF tensor name | Checkpoint source | Layers | `gguf::Type` | GGUF `ne` | On-the-fly upload |
|---|---|---|---|---|---|
| `token_embd.weight` | `embed.weight` | — | `BF16` | `[5120, 129280]` | CPU `EmbeddingTable` (row-major) |
| `output.weight` | `head.weight` | — | `BF16` | `[5120, 129280]` | `kn`, `bf16`, DRAM-sharded |
| `output_norm.weight` | `norm.weight` | — | `F32` | `[5120]` | `nk`, `bf16` |
| `blk.L.attn_norm.weight` | `layers.L.attn_norm.weight` | 0–39 | `F32` | `[5120]` | `nk`, `bf16` |
| `blk.L.attn_q_a_norm.weight` | `layers.L.attn.q_norm.weight` | 0–39 | `F32` | `[1280]` | `nk`, `bf16` |
| `blk.L.attn_kv_a_norm.weight` | `layers.L.attn.kv_norm.weight` | 0–39 | `F32` | `[512]` | `nk`, `bf16` |
| `blk.L.attn_sinks.weight` | `layers.L.attn.attn_sink` | 0–39 | `F32` | `[64]` | `nk`, `fp32` |
| `blk.L.attn_q_a.weight` | `layers.L.attn.wq_a.weight` + `.scale` | 0–39 | `BF16` | `[5120, 1280]` | `kn`, `bf16` |
| `blk.L.attn_q_b.weight` | `layers.L.attn.wq_b.weight` + `.scale` | 0–39 | `BF16` | `[1280, 32768]` | `kn`, `bf16` |
| `blk.L.attn_kv.weight` | `layers.L.attn.wkv.weight` + `.scale` | 0–39 | `BF16` | `[5120, 512]` | `kn`, `bf16` |
| `blk.L.attn_output_a.weight` | `layers.L.attn.wo_a.weight` + `.scale` | 0–39 | `BF16` | `[4096, 8192]` | split `o_groups=8`, `kn` `[8, 4096, 1024]`, `bf16` |
| `blk.L.attn_output_b.weight` | `layers.L.attn.wo_b.weight` + `.scale` | 0–39 | `BF16` | `[8192, 5120]` | `kn`, `bf16` |
| `blk.L.ffn_norm.weight` | `layers.L.ffn_norm.weight` | 0–39 | `F32` | `[5120]` | `nk`, `bf16` |
| `blk.L.ffn_gate_inp.weight` | `layers.L.ffn.gate.weight` | 0–39 | `BF16` | `[5120, 384]` | `kn`, `bf16` |
| `blk.L.exp_probs_b.bias` | `layers.L.ffn.gate.bias` | 0–39 | `F32` | `[384]` | `nk`, `fp32` |
| `blk.L.ffn_gate_shexp.weight` | `layers.L.ffn.shared_experts.w1.weight` + `.scale` | 0–39 | `BF16` | `[5120, 2304]` | `kn`, `bf16` |
| `blk.L.ffn_up_shexp.weight` | `layers.L.ffn.shared_experts.w3.weight` + `.scale` | 0–39 | `BF16` | `[5120, 2304]` | `kn`, `bf16` |
| `blk.L.ffn_down_shexp.weight` | `layers.L.ffn.shared_experts.w2.weight` + `.scale` | 0–39 | `BF16` | `[2304, 5120]` | `kn`, `bf16` |
| `blk.L.hc_attn_base.weight` | `layers.L.hc_attn_base` | 0–39 | `F32` | `[24]` | `nk`, `fp32` |
| `blk.L.hc_attn_fn.weight` | `layers.L.hc_attn_fn` | 0–39 | `F32` | `[20480, 24]` | `kn`, `fp32` → `split_bf16` (`.hi`/`.lo`) |
| `blk.L.hc_attn_scale.weight` | `layers.L.hc_attn_scale` | 0–39 | `F32` | `[3]` | `nk`, `fp32` |
| `blk.L.hc_ffn_base.weight` | `layers.L.hc_ffn_base` | 0–39 | `F32` | `[24]` | `nk`, `fp32` |
| `blk.L.hc_ffn_fn.weight` | `layers.L.hc_ffn_fn` | 0–39 | `F32` | `[20480, 24]` | `kn`, `fp32` → `split_bf16` (`.hi`/`.lo`) |
| `blk.L.hc_ffn_scale.weight` | `layers.L.hc_ffn_scale` | 0–39 | `F32` | `[3]` | `nk`, `fp32` |
| `blk.L.attn_compressor_norm.weight` | `layers.L.attn.compressor.norm.weight` | 2, 8, 14, 20 | `F32` | `[512]` | `nk`, `bf16` |
| `blk.L.attn_compressor_gate.weight` | `layers.L.attn.compressor.wgate.weight` | 2, 8, 14 | `BF16` | `[5120, 512]` | `kn`, `bf16` |
| `blk.L.attn_compressor_kv.weight` | `layers.L.attn.compressor.wkv.weight` | 2, 8, 14, 20 | `BF16` | `[5120, 512]` | `kn`, `bf16` |
| `blk.L.indexer.k_norm.weight` | `layers.L.attn.indexer.k_norm.weight` | 2, 8, 14, 20 | `F32` | `[128]` | `nk`, `bf16` |
| `blk.L.indexer.proj.weight` | `layers.L.attn.indexer.weights_proj.weight` | 2, 8, 14, 20, 24, 28, 32, 36 | `BF16` | `[5120, 32]` | `kn`, `bf16` |
| `blk.L.indexer.attn_k.weight` | `layers.L.attn.indexer.wk.weight` | 2, 8, 14, 20 | `BF16` | `[512, 128]` | `kn`, `bf16` |
| `blk.L.indexer.attn_q_b.weight` | `layers.L.attn.indexer.wq_b.weight` + `.scale` | 2, 8, 14, 20, 24, 28, 32, 36 | `BF16` | `[1280, 4096]` | `kn`, `bf16` |
| `blk.L.engram_wkv.weight` | `layers.L.engram.wkv.weight` + `.scale` | 1, 14 | `BF16` | `[6144, 25600]` | `kn`, `bf16`, DRAM-sharded |
| `blk.L.engram_q.weight` | `layers.L.engram.q_weight` | 1, 14 | `BF16` | `[5120, 4]` | `nk`, `bf16` |
| `blk.L.engram_k.weight` | `layers.L.engram.k_weight` | 1, 14 | `BF16` | `[5120, 4]` | `nk`, `bf16` |

Excluded checkpoint tensors (not written to the portable GGUF): `mtp.*` (Drafter), `vision.*`, `aligner.*`, `image_start`, `image_end`, `image_newline`, and `layers.L.ffn.gate.bias_vl`.

#### Stacked Routed Expert tensors (`GGML_TYPE_MXFP4 = 39`)

Each layer `L ∈ 0..39` stores three stacked 3-D tensors packing experts `E = 0..383` back to back in standard `block_mxfp4` format:

| GGUF tensor name | Checkpoint source (`E = 0..383`) | `gguf::Type` | GGUF `ne` | Slice bytes / expert |
|---|---|---|---|---|
| `blk.L.ffn_gate_exps.weight` | `layers.L.ffn.experts.E.w1.{weight,scale}` | `MXFP4` (39) | `[5120, 2304, 384]` | `6,266,880` |
| `blk.L.ffn_up_exps.weight` | `layers.L.ffn.experts.E.w3.{weight,scale}` | `MXFP4` (39) | `[5120, 2304, 384]` | `6,266,880` |
| `blk.L.ffn_down_exps.weight` | `layers.L.ffn.experts.E.w2.{weight,scale}` | `MXFP4` (39) | `[2304, 5120, 384]` | `6,266,880` |

- **`block_mxfp4` (17 B per 32 weights along `K`)**: byte 0 is the shared E8M0 scale `e`; bytes `1..16` are 32 packed FP4 E2M1 nibbles, where byte `1 + j` (`j = 0..15`) holds element `j` in its low nibble (`bits 0..3`) and element `16 + j` in its high nibble (`bits 4..7`), matching ggml's `block_mxfp4`.
- **Canonicalization & validation**: `ttiom-convert` canonicalizes `-0` nibbles (`0x8`) to `+0` (`0x0`) and rejects E8M0 `0xFF` (NaN). Every DeepSeek-V4.1-Flash expert matrix is `6,266,880 B` (`1,530 × 4,096 B`, naturally 4 KiB-aligned), giving `18,800,640 B` per expert and `288,777,830,400 B` across all 15,360 experts.

#### Engram tables and hash-table tensors

| GGUF tensor name | Source | `gguf::Type` | GGUF `ne` | Bytes |
|---|---|---|---|---|
| `blk.1.engram_embed.weight` | `layers.1.engram.embed.{weight,scale}` | `I8` (24) | `[264, 384006168]` | `101,377,628,352` |
| `blk.14.engram_embed.weight` | `layers.14.engram.embed.{weight,scale}` | `I8` (24) | `[264, 384016682]` | `101,380,404,048` |
| `engram_token_map.weight` | `ttiom.ref.engram` (`tokenizer.json`) | `I32` (26) | `[129280]` | `517,120` |
| `engram_primes.weight` | `ttiom.ref.engram` | `I64` (27) | `[24, 2]` | `384` |
| `engram_offsets.weight` | `ttiom.ref.engram` | `I64` (27) | `[24, 2]` | `384` |
| `engram_multipliers.weight` | `ttiom.ref.engram` | `I64` (27) | `[4, 2]` | `64` |

- **Interleaved unpadded rows**: each row `r` of `blk.<L>.engram_embed.weight` is `264 B`: 256 FP8 E4M3 value bytes followed by 8 E8M0 scale bytes (one per 32 values), with no 4 KiB block padding. Row `r` starts at shard byte offset `tensor_data_offset + r * 264` (one buffered `pread` per distinct row ID).
- **Shard placement**: each ~101.4 GB Engram table is kept whole as a single tensor in its own shard under the 128 GiB default cap.
- **Hash tables**: `engram_token_map.weight`, `engram_primes.weight`, `engram_offsets.weight`, and `engram_multipliers.weight` match llama.cpp / ISTA shard 1 names, types, and shapes. In row-major order, `ne = [24, 2]` is `(2, 24)` — one row per Engram table `i`, column `c = 8·(n − 2) + h` for n-gram size `n ∈ {2, 3, 4}` and head `h ∈ 0..7`. Lookup row ID is `hash % primes[i][c] + offsets[i][c]`.

### In-memory device layouts

These layouts exist only in host staging/upload buffers and device DRAM (never on disk in the portable GGUF):

#### Dense `TILED_NFACES` tile layout (`DENSE`)

During startup upload, `DENSE` transforms each row-major GGUF tensor into logical matrices `[B, R, C]` (`B = o_groups` for `attn_output_a`, `B = 1` otherwise; transposed to `[K, N]` for `kn` weights; 1-D `[C]` treated as `[1, 1, C]`), zero-pads `R` and `C` to multiples of 32 (`Rt = ⌈R/32⌉`, `Ct = ⌈C/32⌉`), and packs each 32×32 tile into 4 × 16×16 faces in tt-metal's `TILED_NFACES` order:

- Element `(r, c)`: tile `t = ⌊r/32⌋·Ct + ⌊c/32⌋`, local `(i, j) = (r mod 32, c mod 32)`, face `f = 2·⌊i/16⌋ + ⌊j/16⌋` (0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right), face row `fr = i mod 16`, face column `fc = j mod 16`, in-tile index `m = 256·f + 16·fr + fc`.
- `bf16`: `2,048 B/tile`, element at `t·2048 + 2m`. `fp32`: `4,096 B/tile`, element at `t·4096 + 4m`.
- `hc_attn_fn` and `hc_ffn_fn` (`F32` `[20480, 24]`, padded to `[20480, 32]`) are tilized on host and split via `split_bf16` into `.hi` and `.lo` `BF16` tile tensors before CQ0 upload.

#### Coded Form `1,088 B` page layout (`CACHE` Promotion staging & device DRAM)

`CACHE` converts raw `block_mxfp4` Routed Expert matrices `W [N, K]` (`N % 32 == 0`, `K % 64 == 0`, `Rt = N/32`, `Ct = K/32`) into Coded Form `1,088 B` pages via AVX-512 SIMD in the Promotion staging buffer right before CQ1 upload. Each 32-row strip (`17·K` bytes of `block_mxfp4`) maps 1:1 in byte size to `K / 64` consecutive pages (`17·K` bytes). Page `p` (`0 ≤ p < Rt·Ct / 2`) holds adjacent 32×32 tiles `A = (tr, tc)` and `B = (tr, tc + 1)` (`tr = ⌊2p / Ct⌋`, `tc = 2p mod Ct`):

| Page bytes | Content |
|---|---|
| `0..511` | Tile A codes in `bfp4_b` face order: byte `128f + 8fr + b` (`b = 0..7`) holds elements `m = 256f + 16fr + 2b` (low nibble) and `m + 1` (high nibble) |
| `512..543` | Tile A exponents: byte `512 + i` holds `e[i] = s + 1` for tile row `i = 0..31` |
| `544..575` | Tile B exponents: byte `544 + i` holds `s + 1` for tile row `i = 0..31` |
| `576..1087` | Tile B codes in `bfp4_b` face order |

- **Nibble remap**: `5 ↔ 6`, `13 ↔ 14` (swapping magnitudes 3.0 and 4.0 so the device decode identifies values needing the `+0x600000` correction from mantissa bit 21 alone), `8 (−0) → 0 (+0)` (Blackhole's `bfp4_b` unpacker reads sign-1 magnitude-0 as `−inf`); all other nibbles unchanged.
- **Scale bounds**: any E8M0 scale byte `s < 3 || s > 252` fails the Promotion with an error naming the matrix (never clamped or wrapped).

## Upstream GGUF overlay (`--host-model`)

When `--host-model` / `host_model` is provided, CPU Cold Experts load directly from an unmodified upstream quantized GGUF (single file or `split.*` shard set — e.g. ISTA, Unsloth, or llama.cpp quantizations), while dense weights, Engram, tokenizer/config, and lossless Hot Experts continue to come from `--model`. Omitting `host_model` runs CPU Cold Experts in lossless `MXFP4` directly from `model`.

### Compatibility checks

At startup, `host.validate_overlay(main)` verifies before allocating buffers (failing fast with `LoadError` / `startup_failed` on any mismatch):

1. `host_model` passes all `GgufSet` shard and header checks, including `general.architecture == "deepseek41"` on shard 0.
2. `deepseek41.block_count`, `deepseek41.expert_count`, `deepseek41.embedding_length`, and `deepseek41.expert_feed_forward_length` equal `main`'s values.
3. Every layer `0 .. block_count - 1` has all three stacked expert tensors `blk.<L>.ffn_{gate,up,down}_exps.weight` with `ne` identical to `main`'s (`[hidden, intermediate, expert_count]` for `gate` and `up`; `[intermediate, hidden, expert_count]` for `down`).
4. Every expert tensor's `gguf::Type` is registered in `host::QuantRegistry` and supported by the host CPU's ISA features. Any unrecognized or unregistered quant type fails fast at startup naming the tensor and type.

### Supported GGML types and stacked-slice offset formula

`ttiom::gguf::Type` supports 20 CPU quantization types across five families (plus dense/index types `F32 = 0`, `F16 = 1`, `I8 = 24`, `I32 = 26`, `I64 = 27`, `BF16 = 30`):

| Family | `gguf::Type` | ID | `block_elems` (`b`) | `block_bytes` (`s`) |
|---|---|---:|---:|---:|
| Lossless MXFP4 | `MXFP4` | 39 | 32 | 17 |
| ISTA I-quants | `IQ2_XXS` | 16 | 256 | 66 |
| ISTA I-quants | `IQ2_XS` | 17 | 256 | 74 |
| ISTA I-quants | `IQ2_S` | 22 | 256 | 82 |
| ISTA I-quants | `IQ3_XXS` | 18 | 256 | 98 |
| K-quants | `Q2_K` | 10 | 256 | 84 |
| K-quants | `Q3_K` | 11 | 256 | 110 |
| K-quants | `Q4_K` | 12 | 256 | 144 |
| K-quants | `Q5_K` | 13 | 256 | 176 |
| K-quants | `Q6_K` | 14 | 256 | 210 |
| Remaining I-quants | `IQ1_S` | 19 | 256 | 50 |
| Remaining I-quants | `IQ1_M` | 29 | 256 | 56 |
| Remaining I-quants | `IQ3_S` | 21 | 256 | 110 |
| Remaining I-quants | `IQ4_XS` | 23 | 256 | 136 |
| Remaining I-quants | `IQ4_NL` | 20 | 32 | 18 |
| Legacy / simple quants | `Q4_0` | 2 | 32 | 18 |
| Legacy / simple quants | `Q4_1` | 3 | 32 | 20 |
| Legacy / simple quants | `Q5_0` | 6 | 32 | 22 |
| Legacy / simple quants | `Q5_1` | 7 | 32 | 24 |
| Legacy / simple quants | `Q8_0` | 8 | 32 | 34 |

**Stacked-slice offset formula.** For a stacked tensor `blk.L.ffn_{gate,up,down}_exps.weight` of type `T` with `ne = [K, N, experts]` and block traits `(b, s)`:

- `row_bytes = (K / b) * s`
- `slice_bytes = N * row_bytes`
- `A = shard_data_offset + stored_gguf_offset` (absolute byte offset of the tensor in its shard; `ttiom::gguf::TensorInfo::offset` already holds `A`)
- Expert `E` occupies shard bytes `[A + E * slice_bytes, A + (E + 1) * slice_bytes)`.

A layer's three expert tensors may reside in different shards and may have different quant types (per-layer, per-matrix mixed quants). A Host Cache slot stores an expert's three slices contiguously `[gate | up | down]`, rounded up to a 4 KiB multiple for its `Size Class`.

### Unaligned `O_DIRECT` widening

Upstream GGUFs commonly use `general.alignment = 32` (GGUF's default), so stacked expert slices can start or end off 4 KiB boundaries. `reader::Reader` handles alignment transparently:

- When `offset % 4096 == 0`, `size % 4096 == 0`, and `dst` is 4 KiB-aligned, `Reader` performs a zero-copy `O_DIRECT` `pread` directly into `dst`.
- Otherwise, when `ceil_4k(offset + size) <= file_size`, `Reader` widens the read to `[floor_4k(offset), ceil_4k(offset + size))` (a 4 KiB-multiple count), reads via `O_DIRECT` into a per-worker 4 KiB-aligned scratch buffer, and copies the exact requested sub-range `[offset, offset + size)` into `dst`.
- When `ceil_4k(offset + size) > file_size` (a slice touching a final partial 4 KiB block of an unaligned file), `Reader` falls back to buffered `pread` for `[offset, offset + size)` (matching `DirectReader::read_into`) so Linux `O_DIRECT` never fails with `EINVAL` on a non-block-multiple count.

## Usage Profile

The shipped profile (`usage-profile.shipped`) and the engine's `usage-profile.learned` live outside the GGUF weights as separate local files (`placement.profile.shipped` defaults to `usage-profile.shipped` next to `model`, optional with uniform heat fallback if absent; `placement.profile.learned` defaults to `~/.cache/ttiom/<model-stem>.usage-profile.learned`). Both share one format: a 128-byte header, then one count per (layer, expert).

| Offset | Type | Field | v1 value |
|---|---|---|---|
| 0 | u8[8] | magic | ASCII `TTIOM-UP` |
| 8 | u16 | version major | 1 |
| 10 | u16 | version minor | 0 |
| 12 | u32 | header_bytes: where the counts start | 128 |
| 16 | u32 | layers | 40 |
| 20 | u32 | experts per layer | 384 |
| 24 | u32 | count type | 1 = u64 (the only value in v1) |
| 28 | u32 | picks per token, k | 6 |
| 32 | u64 | tokens counted | |
| 40 | char[56] | source, UTF-8, NUL-padded | e.g. the Calibration Set's name, `strata:data/dsv41/profile-2.25.bin`, or `learned` |
| 96 | char[32] | model name, UTF-8, NUL-padded | `DeepSeek-V4.1-Flash-1017` |
| 128 | u64[layers × experts] | counts, layer-major | |

- The count of expert e in layer l is the u64 at `header_bytes + 8 · (l · experts + e)`.
- The file size is exactly `header_bytes + 8 · layers · experts`: 123,008 B.
- Rows 0–39 are the Backbone layers. The layer count leaves room for the Drafter: rows 40 and up would be its layers. v1 files have 40 rows. A reader takes the layers and experts from `MoeShape` (Python's `usage_profile.check(path, layers, experts)`), uses rows 0 … layers − 1 and rejects files with fewer rows or other experts.
- The shipped profile is built from the golden routing traces of the Calibration Set (`data/usage-profile/`; `docs/REFDATA.md` § Routing traces).
- Layer 0 sums to k · tokens: every counted token adds k picks there. Every later layer sums to a multiple of k of at most k · tokens: a prompt under `prefill.layer_skip` counts no picks from the skip source's FFN on (layers S .. n_layers − 1) for the rows that skipped them (`docs/engine.md`), else each layer sums to k · tokens. PROFILE and `ttiom-convert strata-profile` check this when they write; readers do not rely on it.
- A newer minor version may enlarge the header; readers find the counts through `header_bytes`.
- The engine replaces `usage-profile.learned` atomically: it writes `<learned-path>.tmp`, syncs it and renames it (POLICY § UsageProfile).

**Decision:** u64 counts. *Why:* learned counts grow without bound, and u32 would wrap after 4.3 billion picks of one expert. *Rejected:* u32, Strata's type, whose 61 KB saving does not matter.

**Decision:** a fixed binary header with fixed-length strings. *Why:* one struct read in C++, one `np.frombuffer` in Python, nothing to parse. *Rejected:* a JSON or GGUF header, which needs a parser for a 123 KB file.

**Example:** 2 layers × 4 experts, k = 2, 4 tokens, source `example`, model `example-2x4`, counts [[3, 0, 4, 1], [2, 2, 0, 4]], each layer summing to 2 · 4 = 8. The 192-byte file:

```
00000000  54 54 49 4f 4d 2d 55 50  01 00 00 00 80 00 00 00  |TTIOM-UP........|
00000010  02 00 00 00 04 00 00 00  01 00 00 00 02 00 00 00  |................|
00000020  04 00 00 00 00 00 00 00  65 78 61 6d 70 6c 65 00  |........example.|
00000030  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000040  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000050  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000060  65 78 61 6d 70 6c 65 2d  32 78 34 00 00 00 00 00  |example-2x4.....|
00000070  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000080  03 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000090  04 00 00 00 00 00 00 00  01 00 00 00 00 00 00 00  |................|
000000a0  02 00 00 00 00 00 00 00  02 00 00 00 00 00 00 00  |................|
000000b0  00 00 00 00 00 00 00 00  04 00 00 00 00 00 00 00  |................|
```

**Converting Strata's profile.** Strata's `data/dsv41/profile-2.25.bin` (at `46c152a1`, copied to `third_party/Strata/data/dsv41/profile-2.25.bin`) is 66,048 B of raw little-endian u32, 43 × 384, layer-major, with no header. `ttiom-convert strata-profile`:

- keeps rows 0–39 as the counts, widened to u64;
- drops rows 40–42, the Drafter's, after checking that they are all zero;
- sets k = 6, and tokens = layer 0's sum / 6. Every Backbone row of `profile-2.25.bin` sums to 10,661,238, so tokens = 1,776,873;
- sets the source to `strata:data/dsv41/profile-2.25.bin` and the model to `DeepSeek-V4.1-Flash-1017`.

The result is 123,008 B. Layer 0 starts with the counts 44,694, 21,957, 108,759 and 10,136; the largest count is 863,873.

## Prompt Cache files

The Prompt Cache's SSD Tier (`include/ttiom/prompt_cache/ssd.hpp`) keeps one file per Cache Block, Restore Point and Cache Entry in each directory of `prompt_cache.ssd.dirs`. They are a cache: a file that fails any check below is deleted and counts as a miss. Every directory and file is private (prompts are stored in clear text): directories mode 0700, files 0600.

```
<dir>/<ns>/blocks/<key>-<position>-<payload_bytes>.blk
<dir>/<ns>/points/<key>-<position>-<payload_bytes>.pt
<dir>/<ns>/entries/<XXH3-128(id)>.ent
<dir>/<ns>/tmp/<name>.<seq>.tmp
```

- `<ns>` is the namespace key and `<key>` the object's position key (the Block's at(p), the point's at(R)), both as 32 lowercase hex digits (§ Checksum, hex form); `<position>` (p or R) and `<payload_bytes>` are decimal, with no sign or leading zeros. The startup scan builds the index from these names alone: no object file is opened before its first load. A name that does not parse is deleted.
- The Entry file name is the hex form of XXH3-128 of the Entry id's UTF-8 bytes.
- Every file is written as a temp file in `tmp/`, then renamed into place, so a crash leaves only whole files and temp files; `tmp/` is emptied at startup. With `prompt_cache.ssd.fsync` the file is fsynced before the rename and its directory after it.
- Other namespaces' directories (any 32-hex-digit name beside `<ns>`) belong to other models or formats: they are never read, and their files are the first deleted when a directory is over its limit.

**Decision:** the index lives in the file names. *Why:* a crash can never leave an index file and the object files disagreeing, and the scan of ~10^5 names needs no reads. *Rejected:* an index file beside the objects, which needs its own crash recovery.

### Object file

A header of H = round_up(96 + 4·B, 4096) bytes (B = the namespace's block tokens; 4,096 for B ≤ 1,000), then the payload zero-padded to a 4,096 multiple: the file is H + round_up(payload_bytes, 4096) bytes and every read is O_DIRECT-aligned. A file of any other size is corrupt.

| Offset | Type | Field | Value |
|---|---|---|---|
| 0 | u8[8] | magic | ASCII `ttiompc1` |
| 8 | u32 | format version | 1 |
| 12 | u8 | kind | 0 Block, 1 Restore Point |
| 13 | u8[3] | zero | |
| 16 | u32 | H | the header bytes |
| 20 | u8[16] | ns | the namespace key, canonical digest |
| 36 | u8[16] | key | the object's position key, canonical digest |
| 52 | i32 | position | a Block's end p, a point's R |
| 56 | i32 | first token position | a Block's p − B, a point's ⌊R/B⌋·B |
| 60 | i32 | token count | position − first: B for a Block |
| 64 | u64 | payload bytes | |
| 72 | u8[16] | checksum | canonical digest of XXH3-128 over the H header bytes with this field zeroed, then the padded payload |
| 88 | u8[8] | zero | |
| 96 | i32[count] | token ids | the ids [first, position) |
| 96 + 4·count | | zero | to H |

A load checks magic, version, kind, H, ns, key, position, first, payload bytes (against the name), the token ids (against the chain being restored) and the checksum. The checksum is plain XXH3-128 (one piece: payloads are far below 256 MiB).

### Entry file

Magic `ttiompe1`, u32 version 1, then every field of `Entry` (`include/ttiom/prompt_cache/store.hpp`) in declaration order, then the canonical XXH3-128 of all bytes before it. A string is u32 length + bytes; an array u32 count + items; i32 and f64 (times, TTL seconds) little-endian; enums u8.

| Field | Encoding |
|---|---|
| id, group, parent | strings |
| tokens | array of i32 |
| prompt_tokens, kv_tokens | i32 |
| segments | array of {begin, end, message: i32; kind, tool: strings} |
| marks | array of i32 |
| ttl | mode u8 (0 inherit, 1 fixed, 2 never), seconds f64 |
| created, last_used | f64, Unix seconds |
| turns | array of {prompt_end, prompt_tokens, generation_end, matched: i32} |
| points | array of {position i32, kind u8 (0 segment, 1 mark, 2 prompt_end, 3 generation_end, 4 render), turn i32} |

A bad magic, version or checksum, a length running past the end, or bytes left over make the file corrupt: it is deleted with warning `prompt_cache_entry_corrupt`. The writer rewrites the whole file at each change of the Entry and deletes it when the Entry goes.

## Routing trace

A routing trace records, per step and layer, what the Placement Policy observed, and every Placement Policy tick with its decisions for both caches and the Promotions and Host Cache loads that finished. POLICY's `TraceRecorder` writes it from the engine (`placement.trace`), PROFILE writes REF traces from the Calibration Set, and POLICY's `TraceReader`, PROFILE's `ttiom.ref.traces` and PLACEMENT read it.

- **Binary and append-only.** A writer creates the file (replacing any old one), writes the header, then appends one record per call in call order and never seeks back.
- **Records** start with `u32 size` (the whole record in bytes, a multiple of 8) and `u16 type`. Readers skip unknown types by their size. With the 128-byte header, every record starts 8-byte aligned.
- **Valid records.** A reader stops (or rejects the file) at the first record whose `size`:
  - is below 8 or not a multiple of 8;
  - runs past the end of the file;
  - or, for a known type, is smaller than the type's fixed part plus the arrays its counts give (40 + 6n, plus n with `on_device`, for a step record, with flag bit 2 that rounded up to 8 plus 13T, and with flag bit 3 that rounded up to 8 plus n; 40 + 32 · n_results + 24 · n_hints + 12 · n_promote + 4 · (n_evict + n_prefetch + n_cancel) for a tick; 48 + 8 · n_drives + 4 · (n_prefetch + n_transients + n_admit + n_host_evict + n_release + n_tail_set + n_tail_clear) for a Host tick).
- **Crash-safe.** A crash leaves a valid prefix. A truncated last record, a zero-filled tail (`size` 0) and a corrupt `size` all end the trace there. A reader never loops on `size` 0 and never reads past a record.
- Readable with numpy (`np.frombuffer`, below) and from C++ by copying each fixed part into a packed struct.

### File header (128 B)

| Offset | Type | Field | Value |
|---|---|---|---|
| 0 | u8[8] | magic | ASCII `TTIOM-RT` |
| 8 | u16 | version major | engine: 2; REF: 1 |
| 10 | u16 | version minor | engine: 1; REF: 0 |
| 12 | u32 | header_bytes: where the records start | 128 |
| 16 | u64 | start_unix_ns: wall-clock time at open, nanoseconds since the Unix epoch, UTC; 0 = not recorded | engine: the time; REF: 0 |
| 24 | u16 | layers | 40 |
| 26 | u16 | experts per layer | 384 |
| 28 | u32 | reserved | 0 |
| 32 | char[32] | model, UTF-8, NUL-padded | `DeepSeek-V4.1-Flash-1017` |
| 64 | char[64] | writer, UTF-8, NUL-padded | e.g. `ttiom 0.1.0 placement.policy=strata`, `ttiom.ref calibration`, `ttiom-golden trace` |

**Decision:** REF traces write `start_unix_ns` = 0. *Why:* a REF trace then depends only on its inputs, so a rerun, or a run restarted after a kill, gives a byte-identical file. `t_ns` counts from the open, so it never needs the wall-clock time. *Rejected:* the wall-clock time in every header, which makes two runs over the same input differ in 8 bytes; and no time at all, which loses when an engine trace was taken.

### Step record (type 1)

One per `TraceRecorder::step(LayerStep, LayerTiming)`, that is one per step and layer. It mirrors POLICY's `LayerStep` and `LayerTiming` field for field; n = T · k. The scalars (phase, pos, session) are row 0's; a step whose rows are not uniform (several request numbers or phases, or positions other than pos + i; `docs/architecture.md` § 8.2.6) adds the per-row arrays.

| Offset | Type | Field |
|---|---|---|
| 0 | u32 | size = 40 + 6n, plus n if `on_device` is present, rounded up to 8; with flag bit 2, plus 13T, rounded up to 8; with flag bit 3, plus n, rounded up to 8 |
| 4 | u16 | type = 1 |
| 6 | u8 | phase: 0 prefill, 1 decode, 2 score (POLICY's `Phase`) |
| 7 | u8 | flags: bit 0 = `on_device` present, bit 1 = timings present, bit 2 = per-row arrays present (2.0), bit 3 = tiers present (2.1) |
| 8 | u64 | pos: position of the step's first token |
| 16 | u32 | session: the engine's request sequence number; REF traces: the document index |
| 20 | u32 | tokens T: 1 per decode step, ≤ 16 per score window, the chunk length in prefill; up to 32 in a step of several Sessions |
| 24 | u16 | layer, 0–39 |
| 26 | u16 | k: picks per token, 6 |
| 28 | f32 | cpu_ms |
| 32 | f32 | device_ms |
| 36 | f32 | layer_ms |
| 40 | f32[T][k] | weights: the gate weights as applied |
| 40 + 4n | i16[T][k] | experts: the picks, tokens in order, each in router order |
| 40 + 6n | u8[T][k] | on_device: 1 = ran from the Expert Cache, 0 = ran on the CPU; only if flag bit 0 |
| … | | zero padding to a multiple of 8 |
| A = that offset | u64[T] | pos: each row's position in its request; only if flag bit 2 |
| A + 8T | u32[T] | session: each row's request sequence number; only if flag bit 2 |
| A + 12T | u8[T] | phase: each row's phase; only if flag bit 2 |
| … | | zero padding to a multiple of 8 |
| B = that offset | u8[T][k] | tier: each pick's tier, 0 device, 1 host, 2 offline, 3 skipped (POLICY's `Tier`, `docs/architecture.md` § 10.2); only if flag bit 3 |
| … | | zero padding to a multiple of 8 |

Without flag bit 2, every row has the scalar session and phase and sits at pos + i (every 1.x record, every REF record, and every one-session engine record).

**"Empty" for REF traces.** REF has no residency and no timings, so its records have flags = 0:
- with bit 0 clear, the `on_device` array is absent and the record is n bytes shorter;
- with bit 1 clear, the three timing fields hold a quiet NaN (`0x7FC00000`), and readers ignore them.

Flag bits 4–7 are 0. A minor version may use them for data appended after the arrays, which older readers skip through `size`.

- **Tiers (2.1).** The engine sets flag bit 3 whenever its `LayerStep` carries tiers, and keeps flag bit 0 with it: `on_device` is 1 exactly where the tier is device, so a 2.0 reader still sees the residency. Without flag bit 3 a reader takes the tier from `on_device`: device where it is 1, host where it is 0, as POLICY does for an empty `LayerStep::tiers`.

**Decision:** the per-row arrays raise the major version to 2. *Why:* a 1.x reader would read every row of a mixed record as row 0's session and phase, so the scalars would change meaning for it (§ Magic and version), and a replay needs the per-row phases (StrataPolicy treats a prefill run apart from decode rows). Readers of 2.0 read 1.x files as 2.0 without flag bit 2. REF's `TraceWriter` keeps writing 1.0, so REF reruns stay byte-identical to the Calibration Set's files. *Rejected:* a minor version with bit 2 data appended, which a 1.x reader would misread silently.

**Decision:** "empty" means absent, signalled per record. *Why:*
- A sentinel byte per pick would add 240 B per token to REF traces, about 430 MB per Calibration Set of bytes that carry nothing, and invites being read as data.
- The timings keep their 12 bytes, so the fixed part has one layout.
- The flags byte costs nothing (it fills alignment), and one reader handles engine and REF records alike.

*Rejected:* sentinel values (0xFF residency, NaN timings) in every record; a per-file flag, which saves nothing and stops a tool from merging traces.

### Tick record (type 2)

One per `TraceRecorder::tick(Tick, Decisions, session)`. It mirrors POLICY's `Tick` (phase, tokens, results, hints) and `Decisions` (promote, evict, prefetch, cancel), and adds the tick's time and session. The rest of `Tick` and `Decisions` is in the Host tick record that follows it (2.1).

| Offset | Type | Field |
|---|---|---|
| 0 | u32 | size |
| 4 | u16 | type = 2 |
| 6 | u8 | phase (`Tick.phase`) |
| 7 | u8 | reserved, 0 |
| 8 | u64 | t_ns: nanoseconds from opening the trace to the tick (steady clock) |
| 16 | u32 | session: the request number the tick belongs to: a decode or score step's tick, its first decode or score row's; a prompt's tick (`end_prompt`), that prompt's |
| 20 | u32 | tokens (`Tick.tokens`) |
| 24 | u16 | n_results |
| 26 | u16 | n_promote |
| 28 | u16 | n_evict |
| 30 | u16 | n_prefetch |
| 32 | u16 | n_cancel |
| 34 | u16 | n_hints |
| 36 | u32 | reserved, 0 |
| 40 | Result[n_results] | 32 B each |
| | Hint[n_hints] | 24 B each |
| | Promotion[n_promote] | 12 B each |
| | Eviction[n_evict] | 4 B each |
| | Prefetch[n_prefetch] | 4 B each |
| | u32[n_cancel] | the withdrawn Promotion and prefetch ids |
| … | | zero padding to a multiple of 8 |

| Element | Layout (offset: type field) |
|---|---|
| Result | 0: u64 bytes, 8: u32 id, 12: f32 queue_ms, 16: f32 read_ms, 20: f32 upload_ms, 24: u8 status (0 done, 1 failed, 2 cancelled), 25–31: zero |
| Hint | 0: u64 use_pos, 8: f32 confidence, 12: u16 layer, 14: i16 expert, 16: u8 origin, 17–23: zero |
| Promotion | 0: u32 id, 4: u16 layer, 6: i16 expert, 8: i16 replaces (−1 = none), 10: u8 card (2.1; 2.0 writes 0, which is card 0), 11: zero |
| Eviction, Prefetch | 0: u16 layer, 2: i16 expert |

- The Results are the outcomes of finished Promotions with their transfer costs: bytes moved, and time queued, reading and uploading. They are recorded at the tick that received them. From 2.1 they include the Host Cache's: one per finished prefetch and per fill record (`Placement.host_loads`), with `upload_ms` 0; their ids come from the Promotions' id space, so an id tells which cache it was.
- An Eviction's `card` is not recorded: v1 has one card. A multi-card writer adds it in a later minor version (a per-Eviction byte array in the Host tick record).
- Records keep POLICY's call order: the step records of a step's 40 layers, then the tick that follows the step. A tick follows every step with at least one decode or score row, and one tick follows each whole prompt, never one between prefill chunks (POLICY § Policy contract, `docs/architecture.md` § 8.2.6).

### Host tick record (type 3)

One per tick record, right after it, in 2.1 engine traces. It holds the rest of POLICY's `Tick` (`transients`, `io`) and `Decisions` (`admit`, `host_evict`, `release`, `tail_set`, `tail_clear`, the prefetch ids), `docs/architecture.md` § 10.2. A tick record without one after it (2.0) has no Host Cache input or decision.

| Offset | Type | Field |
|---|---|---|
| 0 | u32 | size = 48 + 8 · n_drives + 4 · (n_prefetch + n_transients + n_admit + n_host_evict + n_release + n_tail_set + n_tail_clear), rounded up to 8 |
| 4 | u16 | type = 3 |
| 6 | u16 | n_drives |
| 8 | u64 | `io.queued` demand: unstarted demand bytes |
| 16 | u64 | `io.queued` Promotion: unstarted Promotion bytes |
| 24 | u64 | `io.queued` prefetch: unstarted prefetch and fill bytes |
| 32 | u16 | n_transients |
| 34 | u16 | n_admit |
| 36 | u16 | n_host_evict |
| 38 | u16 | n_release |
| 40 | u16 | n_prefetch, equal to the tick record's |
| 42 | u16 | n_tail_set |
| 44 | u16 | n_tail_clear |
| 46 | u16 | reserved, 0 |
| 48 | f64[n_drives] | `io.drive_rate_bps`: each drive's measured rate, B/s, in `Budgets.drives` order |
| | u32[n_prefetch] | the ids of the tick record's Prefetches, in their order |
| | ExpertRef[n_transients] | `Tick.transients`, in reuse order |
| | ExpertRef[n_admit] | `Decisions.admit` |
| | ExpertRef[n_host_evict] | `Decisions.host_evict` |
| | ExpertRef[n_release] | `Decisions.release` |
| | ExpertRef[n_tail_set] | `Decisions.tail_set` |
| | ExpertRef[n_tail_clear] | `Decisions.tail_clear` |
| … | | zero padding to a multiple of 8 |

ExpertRef is 4 B: 0: u16 layer, 2: i16 expert. The f64 array starts at 48, so it is 8-byte aligned.

**Decision:** the trace records the tiers and the Host Cache's inputs and decisions, as minor version 2.1. *Why:* TRACE-REPLAY's recorded mode and POLICY-TIERED's property test "decisions are a function of the recorded inputs" need every input the Policy sees, and a 2.0 reader loses nothing: it skips record type 3 by its size, never reaches the tier array (behind its arrays, inside `size`), and reads byte 10 of a Promotion as padding. `heat()` is not recorded: it is an output, recomputed by replay. *Rejected:* a major version, which would make 2.0 readers refuse files they can read; packing the fields into the tick record's reserved bytes, 8 of them, too few for lists.

**Decision:** one record per (step, layer), mirroring `LayerStep` and `LayerTiming`. *Why:* `TraceRecorder::step` writes what it is given and keeps no state, a reader sees exactly what `observe()` saw, and the size stays under 4 KiB for a decoded token with few decisions. *Rejected:* a per-step record holding session, phase and position for its 40 layer records.

**Decision:** binary records framed by size and type. *Why:* append-only and crash-tolerant, read by numpy and plain C++, extensible by new record types. *Rejected:* JSONL, several times larger and slow to parse for 1.8 M tokens × 40 layers; Strata's `DS4_TRACE` records, which have no session, phase, weights, residency or timings.

### Size per decoded token

With StrataPolicy and its default constants:

| Part | Bytes |
|---|---|
| step record, T = 1, k = 6, both flags: 40 + 24 + 12 + 6 = 82, rounded to 88 | 88 |
| × 40 layers | 3,520 |
| tick record: 40, plus 32 per Result and 12 per Promotion | 40 – 1,448 |
| **per decoded token** | **3,560 – 4,968**; ≤ 4,096 with at most 12 Results and Promotions in its tick; 2.1: from 3,936, below |

- StrataPolicy has at most `placement.strata.max_inflight` = 32 Promotions in flight, so a tick carries at most 32 Results and 32 Promotions: 40 + 32 · 32 + 32 · 12 = 1,448. Such ticks are rare: a speed run's 256 decode tokens decide about 2.7 swaps each, and its trace is ≈ 14.7 MB with the 8,192-token prompt. It emits no Evictions, prefetches, cancellations or hints.
- A token without swaps costs 3,560 B; one with one Result and one Promotion costs 3,608 B.
- Score windows (T = 16): 712 B per step record, at most 1,805 B per token.
- A 32-row step of 32 decode rows (32 Sessions, flag bit 2): 1,384 + 416 = 1,800 B per step record, 72,000 B per step, ≈ 2,250 B per token plus the tick.
- REF traces: 40 + 36 · T bytes per layer record, about 1,440 B per token, so about 2.6 GB for a 1.8 M-token Calibration Set.
- One exception: the ticks right after startup carry the Results of the initial background load, one per loaded expert, 32 B each, and, from 2.1, of the Host Cache fill, one per record.
- **2.1 engine traces** (flag bit 3 and a Host tick record): a decode step record takes 94, rounded to 96 B, so 3,840 B per token for the 40 layers; the Host tick record takes 56 B with one drive, plus 4 B per prefetch id, transient, admission, Host eviction, release and tail entry, rounded up to 8. A token without swaps or Host Cache decisions costs 3,936 B; one whose 12 Offline picks are listed and released at the tick 4,032 B; that token with one Result and one Promotion besides 4,076 B, and with two of each 4,120 B, past 4 KiB. The tail duplicates cost only their changes, 4 B each, as `tail_set` and `tail_clear`. A score window's step record takes 808 B, a 32-row step of 32 decode rows 1,992 B.

### Python reading example

`read_trace(path)` reads 1.x, 2.0 and 2.1 files; it skips the Host tick record and ignores the tier array, but checks that the tier array fits its record. It yields `("step", header, experts, weights, on_device, rows)` and `("tick", header, results, promotions)` in file order, and stops at the first record that is not valid (§ Routing trace).

- `header` is the record's fixed part as a dict of Python ints and floats. Offsets and sizes computed from its counts therefore never overflow. Under NumPy 2, a NumPy `uint16` count combined with a Python int stays a `uint16`, which wraps or raises `OverflowError` past 65,535.
- `on_device` is `None` when absent; `rows` is `None` without flag bit 2, else a structured array of (pos, session, phase), one entry per row.
- A tick's Hints sit between its Results and its Promotions; its Evictions, prefetches and cancellations follow the Promotions, as tabled above.

```python
import numpy as np
u = lambda b, o, n: int.from_bytes(b[o:o + n], "little")
dt = lambda names, formats, **kw: np.dtype({"names": names.split(), "formats": formats.split(), **kw})
STEP = dt("size type phase flags pos session tokens layer k   cpu_ms device_ms layer_ms",
          "<u4  <u2  u1    u1    <u8 <u4     <u4    <u2   <u2 <f4    <f4       <f4")
TICK = dt("size type phase _r t_ns session tokens n_results n_promote n_evict n_prefetch n_cancel n_hints",
          "<u4  <u2  u1    u1 <u8  <u4     <u4    <u2       <u2       <u2     <u2        <u2      <u2")
RESULT = dt("bytes id queue_ms read_ms upload_ms status", "<u8 <u4 <f4 <f4 <f4 u1", itemsize=32)
PROMOTION = dt("id layer expert replaces", "<u4 <u2 <i2 <i2", itemsize=12)
ROW = dt("pos session phase", "<u8 <u4 u1")
fixed = lambda b, t, o: dict(zip(t.names, np.frombuffer(b, t, 1, o)[0].item()))  # Python ints and floats
def read_trace(path):
    b = open(path, "rb").read()
    assert b[:8] == b"TTIOM-RT" and (major := u(b, 8, 2)) in (1, 2), "not a 1.x or 2.x routing trace"
    off = u(b, 12, 4)
    while off + 8 <= len(b) and 8 <= (size := u(b, off, 4)) <= len(b) - off and size % 8 == 0:
        if u(b, off + 4, 2) in (1, 2) and size < 40: break  # fixed part past the record: corrupt
        if u(b, off + 4, 2) == 1:
            h = fixed(b, STEP, off)
            n, k = h["tokens"] * h["k"], h["k"]
            end, t = 40 + 6 * n + n * (h["flags"] & 1), h["tokens"]
            a, per_row = (end + 7) // 8 * 8, major >= 2 and h["flags"] & 4  # A: the per-row arrays
            if size < end or (per_row and size < a + 13 * t): break  # arrays past the record: corrupt
            tiers = (a + 13 * t + 7) // 8 * 8 if per_row else a  # B: the tier array (2.1, flag bit 3), not read here
            if major >= 2 and h["flags"] & 8 and size < tiers + n: break
            w = np.frombuffer(b, "<f4", n, off + 40).reshape(-1, k)
            e = np.frombuffer(b, "<i2", n, off + 40 + 4 * n).reshape(-1, k)
            on = np.frombuffer(b, "u1", n, off + 40 + 6 * n).reshape(-1, k) if h["flags"] & 1 else None
            rows = None
            if per_row:
                rows = np.empty(t, ROW)
                for name, f, at in (("pos", "<u8", 0), ("session", "<u4", 8 * t), ("phase", "u1", 12 * t)):
                    rows[name] = np.frombuffer(b, f, t, off + a + at)
            yield "step", h, e, w, on, rows
        elif u(b, off + 4, 2) == 2:
            h = fixed(b, TICK, off)
            pro = off + 40 + 32 * h["n_results"] + 24 * h["n_hints"]  # Promotions follow Results and Hints
            if off + size < pro + 12 * h["n_promote"] + 4 * (h["n_evict"] + h["n_prefetch"] + h["n_cancel"]): break
            res = np.frombuffer(b, RESULT, h["n_results"], off + 40)
            yield "tick", h, res, np.frombuffer(b, PROMOTION, h["n_promote"], pro)
        off += size  # unknown record types are skipped
```
