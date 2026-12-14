# Portable GGUF ingestion with on-the-fly conversion and unmodified upstream overlays

## Models are portable standard GGUF v3 files

_Issue: 011-PORTABLE-GGUF/DESIGN_

Supersedes `docs/adr/002-engine.md`, "Device Variants are frozen in a Device Pack", `docs/adr/004-iquants.md`, "Coded Form Device Variants are frozen in a Coded Pack", and `docs/adr/retire-native.md`, "The Device Pack holds no Routed Experts": a Model is stored as a portable, standard llama.cpp-compatible GGUF v3 file (single file or `split.*` shard set, 128 GiB default shard cap, `--split-max-size 0` for monolithic) with `general.architecture = "deepseek41"`, `general.alignment = 4096`, standard `deepseek41.*` hyperparameters, `tokenizer.ggml.*`, stacked `GGML_TYPE_MXFP4` Routed Experts, row-major `BF16`/`F32` dense weights, and interleaved unpadded `I8` `[264, N_rows]` Engram tables plus four hash-table tensors. Removing `Device Pack`, `Coded Pack`, `Host Pack`, `Engram File`, and `manifest.json` eliminates ~820 GB of Tenstorrent-specific pre-converted files and lets one portable artifact serve both `ttiom` and standard GGUF tooling. Rejected: keeping Tenstorrent-specific packs alongside portable GGUF (doubles storage and maintenance with no measured benefit) and splitting Engram tables across shards (breaks single-`pread` lookup simplicity).

## Dense tilization and MXFP4 to Coded Form conversion happen on the fly

_Issue: 011-PORTABLE-GGUF/DESIGN_

Supersedes `docs/adr/002-engine.md`, "Device Variants are frozen in a Device Pack", and `docs/adr/004-iquants.md`, "Coded Form Device Variants are frozen in a Coded Pack": dense weights are transposed, reshaped (`wo_a`), padded, and tilized (`TILED_NFACES`) on the host during CQ0 startup upload, and Routed Experts are converted from raw `block_mxfp4` to Coded Form (`1,088 B` pages) via AVX-512 SIMD at the Promotion staging boundary (from either SSD or Host Cache RAM). Coded Form exists only in Promotion staging and device DRAM, while the Host Cache holds raw `GGML_TYPE_MXFP4` in lossless mode so `Mxfp4Kernel` computes directly on `block_mxfp4` and Host Cache slots still feed Promotions without SSD re-reads. Both transforms are memory-bound and take milliseconds on Zen 5, so offline pre-conversion is unnecessary. Rejected: pre-converting Coded Form into a separate cache file on first launch (reintroduces mutable weight copies and disk bloat) and converting `block_mxfp4` on the device (adds kernel complexity for a transform already hidden inside host staging).

## Quantized CPU Cold Experts load directly from an unmodified upstream GGUF overlay

_Issue: 011-PORTABLE-GGUF/DESIGN_

Amends `docs/adr/002-engine.md`, "Two variants per Routed Expert", and `docs/adr/005-ssd-streaming.md`, "Host Variants always live in a Host Cache": `--host-model` / `host_model` overlays CPU Cold Experts directly from an unmodified upstream quantized GGUF (single file or `split.*` shard set, e.g. ISTA or Unsloth) onto `--model` (`model`), retiring `host.form` as a manual config key. Per-tensor GGML quant types declared in `host_model`'s headers dispatch through a generic `HostForm` kernel registry covering 20 GGML quant types, reading stacked `(gate, up, down)` slices directly with `O_DIRECT` 4 KiB widening when `general.alignment < 4096`; omitting `host_model` runs lossless `MXFP4` from `model` with `copies_feed_promotions = true`. Rejected: keeping `host.form` as an explicit config selector (redundant with the GGUF header and cannot express per-layer mixed quants) and repacking upstream GGUFs into a `Host Pack` (duplicates tens of gigabytes and adds a conversion step).

## Local mutable state lives outside the GGUF weights

_Issue: 011-PORTABLE-GGUF/DESIGN_

Amends `docs/adr/005-ssd-streaming.md`, "Defaults are chosen per hardware config": mutable or host-local state stays outside the immutable GGUF weight files — `usage-profile.shipped` (optional next to `model`, falling back to uniform heat when absent), `usage-profile.learned` (`~/.cache/ttiom/<model-stem>.usage-profile.learned`), and `reader.calibration_file` (`~/.cache/ttiom/reader-calibration.json`, one per-host JSON cache keyed by drive model and serial, retiring per-directory `.ttiom-reader-calibration.json`). With `host.form` retired, `hardware_defaults` keys per-form tuning rows by `"mxfp4"` (`host_model` omitted) vs `"quantized"` (`host_model` provided). Rejected: storing learned usage counts or drive calibration inside GGUF metadata (mutates shared read-only model files) and keying `hardware_defaults` by every individual GGML quant type (combinatorial explosion across mixed-quant overlays).
