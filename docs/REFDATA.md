# Golden reference data (refdata)

`$TTIOM_DATA_DIR/refdata/` holds the inputs and outputs of DeepSeek's own inference code (`inference/kernel.py` and `model.py`) run on the RTX 5090. It anchors REF, the CPU reference `ttiom.ref`: REF's kernels and model are measured against it (the REF Epic's tier 2 of "identical"). Normal testing compares against this data, not against CPU REF (§ Golden first).

The RTX card leaves this machine after v1. From then on the data **cannot be regenerated**, and CPU REF plus these files stay the reference. The data is written once and made read-only; backing it up is the user's job.

## Layout

```
refdata/
  README.md          this document, as of the last capture
  SHA256SUMS         every file under refdata/ except itself, by relative path
  kernels/<set>/     manifest.json and <case>.safetensors: one kernel.py call per case
  model/prompts.json the golden prompts' ids (§ Prompts)
  model/small/<cfg>/ manifest.json, checkpoint/ and the prompts r0/, r1/ (§ Model sets)
  model/real/<set>/  manifest.json, ids.json, prefill/, decode/{kk}/, calls/ (§ Model sets)
  reports/ref-<c>/   manifest.json and <mode>-<prompt>.json: REF against the model sets at commit c (§ Accuracy assessment)
  traces/calibration/ NNNN.trace, NNNN.json, batches/, index.json, manifest.json: the Calibration Set's routing traces (§ Routing traces)
```

- One safetensors file per case. Metadata (strings): `set`, `case`, `kernel`, `args` (JSON of the non-tensor arguments), `source` = `golden`, plus per-set keys.
- FP8 (E4M3), FP4 (packed `float4_e2m1fn_x2`, two values per byte, low nibble first, as torch stores them) and E8M0 tensors are stored as their raw bytes in U8; the metadata key `dtype.<tensor>` names the torch dtype. Other tensors keep their dtype.
- Inputs come from a CPU `torch.Generator` with one seed per case (from the case's name), then move to the GPU.
- Each set is written to `<set>.tmp/`, renamed, then made read-only (files 0444, directories 0555, nested ones too).
- `manifest.json`: `set`, `inputs` (the input tensor names; the rest are outputs), `cases` (name, kernel, args, tensor shapes and dtypes), `runs_bitwise_equal`, `provenance`, and for `sparse_attn` the `adaptations` and grouping `checks`.

### Provenance

`provenance` in every manifest (`scripts/golden env` prints it):

| Field | From |
|---|---|
| `upstream_sha256` | the pinned sha256 of `inference/{model,kernel,engram,convert}.py`, `inference/config.json`, `encoding/encoding.py`, `tokenizer.json` and the index in `$TTIOM_CHECKPOINT_DIR`; a capture refuses other files |
| `tilelang`, `torch`, `cuda_runtime`, `nvcc` | the golden venv and `$CUDA_HOME/bin/nvcc` |
| `gpu`, `compute_capability` | torch (sm_120 = `[12, 0]`; anything else is refused) |
| `nvidia_kernel_module`, `libcuda`, `libcuda_version` | `/proc/driver/nvidia/version` and the mapped `libcuda.so.1`; they differ while the machine awaits a reboot after a driver upgrade |
| `uv_lock_sha256`, `ttiom_commit`, `tools_golden_tree` | `tools/golden/uv.lock`, `git rev-parse HEAD` (`-dirty` with uncommitted changes), the git tree of `tools/golden` |
| `command`, `utc`, `deviations` | the run; a deviation is any change to upstream code that can change a value (none so far) |

## Reading it

Python, from the CPU project (no GPU needed):

```python
from ttiom.ref import golden

tensors, meta = golden.read(golden.refdata_dir() / "kernels/gemm/fp8_gemm_m77_n256_k5120.safetensors")
golden.manifest("kernels/gemm")["cases"]
golden.identical_fraction(a, b)   # bit-identical share, +0 == -0
golden.ulp_distance(a, b)         # bf16 only, elementwise int64 steps on ordered bits
golden.rel_l2(a, b), golden.max_abs(a, b)   # b is the golden tensor; float64
```

C++: `ttiom::test::RefDump` reads the model sets, which use the REF dump layout. `ttiom::test::dense` reads them by absolute position, derives the points they lack and holds REF's report numbers (DeepSeek's `ttiom_deepseek_testkit`, `test/support/deepseek/`), over the Model-free metrics and tie rule that Qwen's kit shares (`ttiom_dense_testkit`, `test/support/dense/`). Qwen's sets: `ttiom::test::qwen4` (§ Qwen golden data › Reading it (C++)).

Integrity: `scripts/golden verify` (or `cd $TTIOM_DATA_DIR/refdata && sha256sum -c SHA256SUMS`) fails on a changed, missing or unlisted file, a leftover `*.tmp/`, or a writable set.

`python/tests/ref/test_golden_kernels.py` measures REF's kernels against the kernel sets: `uv run --project python pytest -m long python/tests/ref/test_golden_kernels.py -s` (it is `long`) prints the per-case table.

## Capturing (while the RTX 5090 exists)

The tool is `tools/golden/`, its own uv project (torch 2.11.0+cu130, tilelang 0.1.12, upstream's pin), run through `scripts/golden`; tilelang's kernel cache is `<main checkout>/.cswd/venv/golden-cache` in every tree. The venv is never in the tree (`tool_run` in `scripts/lib/machine.sh`, also `scripts/qwen4-teacher`'s): the main checkout syncs the shared venv `<main checkout>/.cswd/venv/golden` to its `uv.lock`. A Worktree never syncs it: when a read-only `uv sync --check` finds the Worktree's locked packages there, the script runs there unsynced with the Worktree's `tools/golden/src` first on `PYTHONPATH`; otherwise it syncs the Worktree's own venv, `$TTIOM_TMP_DIR/<tree>/golden-venv` (minutes and ~5 GB once; `scripts/clean-tmp` removes it), and prints uv's output of the check. `scripts/golden run CMD [ARGS...]` runs CMD in place of `ttiom-golden`, in the same venv and environment. The shared venv's editable paths point only into the main checkout (`tools/golden/tests/test_venv.py`).

```sh
scripts/golden env                     # provenance JSON; checks CUDA and sm_120
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 scripts/golden kernels
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 scripts/golden kernels --check
scripts/golden prompts                 # model/prompts.json, CPU only, no locks (§ Prompts)
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 86400 scripts/golden small
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 86400 scripts/golden model --prompts s1
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 86400 scripts/golden model --prompts l1-inject --managed-memory
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 900 scripts/golden trace --batch FILE --out OUT.trace
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 scripts/golden trace --prompt c1 --out OUT.trace
scripts/golden trace --finish STAGING --set traces/calibration   # CPU only, no locks (§ Routing traces)
scripts/golden verify
scripts/golden reports DIR             # DIR/*.json (REF's comparison reports) as reports/ref-<commit>/, CPU only
scripts/golden readme                  # refdata/README.md from docs/REFDATA.md, CPU only
```

- Take the `ram`, then the `gpu` lock (`.cswd/machine.md`), from a commit: a capture refuses uncommitted changes in `tools/golden/` and `python/src/ttiom/` (whose `ttiom.ref` gives the sites, shapes and weight loading).
- `kernels`, `small` and `model` skip sets that exist; `--force` replaces them (the old set stays until the new one is complete). `prompts` refuses to replace `model/prompts.json` (exit 1) unless given `--force`. Each run copies this document to `refdata/README.md`.
- `kernels` runs every case twice and fails on a rerun mismatch or a NaN output. `--check` reruns the stored inputs in a new process and compares bitwise with the stored outputs; it writes nothing.
- A tilelang failure or a kernel race is never patched or worked around by switching versions: it is the user's decision.
- `scripts/golden` exports `TTIOM_GOLDEN_TREE`, and `ttiom_golden` refuses to import from another tree than the one named (a lost `PYTHONPATH`, or a shared venv re-pointed by an old `scripts/golden`). Run every capture of a Worktree through that Worktree's `scripts/golden`.
- The `tools/golden` unit tests need no GPU but need the CUDA venv, so they are not in the Quickcheck (`G` is the prefix below):
  `G="scripts/golden run"; systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=16G -- $G pytest tools/golden/tests` (safe from the main checkout and from Worktrees)
- The model tests run `model.py` in `python -I` subprocesses (`tools/golden/tests/runner.py`), with REF's CPU kernel shim, so the pytest process never mixes the shim with `kernel.py`.
- The GPU self-checks (§ Model sets, § Routing traces) are marked `gpu` and deselected by default:
  `flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 14400 $G pytest -m gpu tools/golden/tests/test_gpu_selfchecks.py -v`
  `flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 $G pytest -m gpu tools/golden/tests/test_gpu_trace.py -v -s`

## Qwen Teacher

Every Qwen quality number (Teacher rows, ceiling, quantization studies, later eval and golden data) comes from one code path: `tools/qwen4-teacher/`, Qwen4-35B-A3B's bf16 checkpoint teacher-forced in HF transformers 5.26.0 on the RTX 5090 and host RAM, writing `ttiom.quality` rows (`teacher.tsv`, `.seg.json`, `manifest.json` written last). Its own uv project (torch 2.11.0+cu130, transformers 5.26.0, accelerate for `from_pretrained(device_map="cpu")`; no flash-linear-attention, fla-core or causal-conv1d), run through `scripts/qwen4-teacher`: venv and tree guard `TTIOM_QWEN4_TEACHER_TREE` as golden's (§ Capturing): the shared `.cswd/venv/qwen4-teacher`, a Worktree's own `$TTIOM_TMP_DIR/<tree>/qwen4-teacher-venv` (~5 GB once). `scripts/qwen4-teacher run CMD [ARGS...]` runs CMD in place of the Teacher, in the same venv and environment. The shared venv's editable paths point only into the main checkout (`test_tool.py::test_the_shared_venv_points_only_at_the_main_checkout`). The checkpoint is `TTIOM_QWEN4_CHECKPOINT_DIR` (`.cswd/machine.env`) unless `--checkpoint` names one.

```sh
scripts/qwen4-teacher env                                    # provenance JSON; no model, no locks
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 1800 \
    scripts/qwen4-teacher rows --ids FILE --out DIR [--last N] [--chunk 2048] [--compute fp32|bf16] \
                               [--fp32 PART[,PART...]] [--qsa sparse|hf] [--quant CLASS=FORMAT[,...]] [--checkpoint DIR]
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 \
    scripts/qwen4-teacher batch PLAN.json [--checkpoint DIR]  # {"ids": FILE, "runs": [{"out": DIR, <rows options>}, ...]}
systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \
    flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3900 \
    scripts/qwen4-teacher expert-stats [--out DIR] [--calibration DIR] [--tokens 240000] [--checkpoint DIR]
```

- Model commands take the `ram`, then the `gpu` lock, never beside builds or other full-model jobs. Exit codes 0 / 1 failure / 2 usage (also a missing checkpoint).
- `--compute fp32` (default) is the Teacher: bf16 weights upcast on the GPU, every part fp32, the torch GDN path (fp32 state). bf16 compute is noisy for this model (§ measured below), so its rows are never the Teacher's. `--compute bf16 --fp32 PART,...` keeps parts fp32: `hc` (the residual stream and its mixers; `embed_tokens` takes its dtype), `qsa`, `indexer`, `router`, `gdn`, `moe` (routed and shared experts), `engram` (the Engram layer, with the table lookup's output), `head`; `all`. A part's inputs are cast to its dtype at its entry and its outputs to the stream's dtype (fp32 when `hc` is) at its exit; the RoPE tables are fp32.
- `--chunk` (default 2,048) positions per forward, the cache carried between chunks; each segment starts a fresh cache. Rows are made per ≤ 1,024-row `lm_head` slice (float64 log-softmax), positions numbered from each segment's start; `--last N` writes each segment's last N rows (the forward still runs every position), equal to the full run's. Rows' eos is 248046 (`<|im_end|>`); the n-gram EOS cut stays HF's config eos 248044.
- `batch` loads once (load dominates) and skips a run whose `manifest.json` exists, so it resumes; relative paths resolve against the plan's directory.
- Placement (accelerate's fails on the 41 GB n-gram table): Routed Experts pinned bf16 on the host, streamed to the GPU per layer; the n-gram table and `embed_tokens` on the host (lookups there); everything else resident on the GPU in its part's dtype, with pristine bf16 host copies so a new configuration takes seconds. QSA attends only each query's selected KV entries (an `AttentionInterface` function; `--qsa hf` is HF's dense-mask SDPA, for validation only).
- Load checks: missing or unexpected text keys (`mtp.*` and `model.visual.*` ignored), `lm_head` untied and bit-equal to the checkpoint's tensor (the class declares it tied), the GDN kernels on transformers' torch fallbacks.
- **Fake quantization** (`--quant CLASS=FORMAT[,CLASS=FORMAT...]`, `"quant"` in a `batch` run, `configure(quant=)`): round-to-nearest, through the codecs of `ttiom.convert.rtn` (torch, CPU and CUDA; also the Qwen converters'), blocks along the HF tensor's last dim (K of every Linear and of the fused expert tensors, the row of `embed_tokens` and of Engram rows, head_dim of K/V and index keys). Entries apply left to right, so `dense=bfp8,lm_head=bf16` works; an unknown class or format is a usage error. The manifest's `quant` lists every class's format (`null` without `--quant`).
  - Formats: `bf16` (no change); `mxfp4` (E2M1 + E8M0 per 32, OCP floor rule 2^(⌊log2 amax⌋−2), saturating, ties to even; scale bytes 3–252, an all-zero block 3; `ttiom.convert.coded.pages`' input); `mxfp4s` (per block the lower-SSE of that scale and the next one up); `bfp8` (BFP8_b as tt-metal's host packer `convert_u32_to_bfp<Bfp8_b,false>`: shared exponent per 16, mantissa shifted with the dropped bits lost, then ties to even, clamp 127); `bfp8tc` (the device's `ttnn::typecast` to BFLOAT8_B, DeepSeek's KV path: the same with ties away from zero, from fp32 and bf16 alike); `e4m3` (E4M3 + E8M0 per 32, DeepSeek's Engram row format, `ttiom.ref.rounding.fp8_e8m0`); `q8_0` (gguf-py's, bitwise); `iq4_nl` (GGUF IQ4_NL, llama.cpp's `quantize_row_iq4_nl_impl` without imatrix as the research port does it: unweighted 15-candidate scale search with least-squares refit). All but `q8_0` and `iq4_nl` are exact in bf16; those two are rounded to bf16 at a bf16 part's cast. Oracles and fixtures: `python/tests/convert/test_rtn.py`, `test/data/rtn/` (generators `python/tests/convert/rtn_fixtures.py`, `test/convert/rtn_fixtures.cpp`).
  - Weight classes (by owning module and attribute): `expert_gate`, `expert_up`, `expert_down` (the fused `gate_up_proj`'s first and second half of rows quantized separately), `shared_gate`, `shared_up`, `shared_down`, `router`, `shared_expert_gate`, `hc_mix_down`, `hc_mix_up`, `hc_block_inject`, `gdn_qkv`, `gdn_z`, `gdn_a`, `gdn_b`, `gdn_out`, `qsa_q`, `qsa_k`, `qsa_v`, `qsa_o`, `indexer_qk`, `engram_key`, `engram_value`, `lm_head`, `embed`. Never quantized: norms, `conv1d`, `A_log`, `dt_bias`, buffers. Activation classes: `kv` (QSA K after norm and RoPE, and V, as the cache stores them, so every read, also of the same chunk, sees the stored form), `index_keys` (pooled indexer keys, as cached), `engram` (the n-gram table's gathered rows, equal to quantizing the table).
  - Aliases: `experts` (expert_*), `shared` (shared_gate/up/down), `engram_proj` (engram_key, engram_value), `dense` (`qsa_*`, `indexer_qk`, `gdn_qkv`, `gdn_z`, `gdn_out`, `shared`, `hc_mix_down`, `hc_mix_up`, `engram_proj`, `lm_head`).
  - Weight classes are one weight transform, composed with the caller's: Routed Experts are quantized on the GPU from the pristine bf16 copy at every stream-in, so a new spec needs no reload; every tensor is quantized in dim-0 slices of ≤ 32 M elements, which bounds the GPU temporaries. A tensor changed by both the spec and the caller's transform raises: a resident one at `configure` (rolled back), a Routed Expert at its first stream-in.
- **`expert-stats`**: the statistics of Qwen's Coded Pack quantizer (M2, QUANT-METHODS): the fp32 Teacher (sparse QSA) over QUANT-METHODS' stratified sample of the Qwen Calibration Set (`--calibration`, default `$TTIOM_DATA_DIR/calibration-qwen4`; per category its share of `--tokens`, seed 0, each document cut at 16,384 tokens, a fresh cache each, calls of 2,048: 276 documents, 240,409 tokens), every Routed Experts module's input rows rounded to bf16 and its top-8 experts dumped (`DIR/dump/`, ≈ 39.4 GB, deleted at the end), then per MoE layer on the GPU (TF32 off) the unweighted per-expert Hessians: `gate_up` = XᵀX/n of the expert's rows, `down` = AᵀA/n with A = silu(X W_gᵀ) ⊙ (X W_uᵀ) in fp32 from the checkpoint's `gate_up_proj`; an expert with < 256 rows holds the mean of the layer's experts with ≥ 256. Output (`--out`, default `$TTIOM_DATA_DIR/expert-stats-qwen4`): `layer-LL.safetensors` (LL 00–39: `experts.E.gate_up` fp32 [2048, 2048], `experts.E.down` fp32 [512, 512], `rows` int64 [256], the true counts) and `manifest.json` last (`method` `m2`, `statistic` `hessian`, `layers`, `experts`, `calibration` the sha256 of the set's `calibration.json`, `tokens`, `teacher` the ttiom commit, the shapes, the documents, the recipe, provenance, wall and peaks); the format is fixed by `QWEN-EXPERT-PACKS`' plan (§ Expert statistics format), and `ttiom-convert build` of Qwen reads it. Resumes: a present `manifest.json` is a no-op; a complete dump (`dump/done.json`) skips the Teacher and computes the missing layer files; an incomplete one is captured again. Exits 1 before the load when the file system lacks room for the dump and the files (≈ 222 GB on Qwen; run it on /v/data1). Memory slice first (150G), then the `ram` and `gpu` locks; never beside a build or another full-model job, and no Verification or Recheck while it writes. Budgets: wall ≤ 60 min (the measured 3,163 s below + 14 % for load; the user's decision Q1 of 2026-12-07), peak host ≤ 150 GB, GPU ≤ 30 GiB; writes ≈ 39.4 GB dump + 182.5 GB kept. Measured (REAL-BUILD, 2026-12-07, load ≈ 11, checkpoint mostly cold): 3,163 s (52.7 min: load 107 s, Teacher capture 954 s, the Hessian layer phase 2,090 s at 20.5–66 s a layer), peak host 143.4 GB, GPU 14.5 GiB, reads 361 GB, writes 222.0 GB; 23 experts take the fallback. The ≈ 170 GiB of layer files are deleted after the real build (`manifest.json` kept: the Coded Pack records its sha256).
- Python API (`ttiom_qwen4_teacher`): `Teacher.load(checkpoint, device)`; `configure(precision=Precision(...), qsa=, transform=, transform_label=, quant=)` (the weight transform `(name, pristine bf16 on the device) -> values or None`, called at `configure` for resident tensors and at every stream-in for Routed Experts); `forward(ids, chunk)`; `calls(ids, ends, cache=None)` (`(start, end, hidden, cache)` per call: the calls ending at `ends` on one cache, a given cache continued at the positions it holds; `forward` is `calls` with uniform ends); `rows(segments, chunk, last)`; `write(out, ids_file, rows)`; `model` for forward hooks (our cast hooks come first, so a hook on a part module sees its inputs in the part's dtype).
- Tests (`Q` is the prefix; the default ones run a tiny random checkpoint on the CPU in ~3 s and are not in the Quickcheck):
  `set -a; . .cswd/machine.env; set +a; Q="scripts/qwen4-teacher run"; systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=16G -- $Q python -m pytest tools/qwen4-teacher/tests` (safe from the main checkout and from Worktrees)
  `flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model.py -v -s` (one in-process load; single cases by node ID, still with `-m model`)
  `flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_cli.py -v -s` (subprocesses; never beside the other)
  `systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 4500 $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_expert_stats.py -v -s` (the real `expert-stats` capture into the default directory, which the Qwen build reads; a complete directory is only checked: files, shapes, 276 documents and 240,409 tokens, Σ rows = tokens × 8, finite H with a non-negative diagonal, the fallback means, the budgets)
  `systemd-run --user --scope -p MemoryMax=150G flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 900 $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_quant.py -v -s` (the starting quant mix against fp32, one load)
  `N=$TTIOM_TMP_DIR/qwen4-pack.npz; uv run --project python python -m ttiom.qwen4.convert.unpack $TTIOM_QWEN4_MODEL_DIR $TTIOM_QWEN4_CHECKPOINT_DIR $N && systemd-run --user --scope -p MemoryMax=150G flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 env TTIOM_QWEN4_PACK_NPZ=$N $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_pack.py -v -s; rm $N` (the pack check: Qwen's Device Pack, decoded and un-transformed by `ttiom.qwen4.convert.unpack` (5.7 GB of bf16 bits, 65 s, 20 GB peak), as the weight transform, against the mix it stores faked by `--quant`, both against fp32 on the Teacher set, one load; fails when the Pack is significantly worse by QUANT-FORMATS' decision rule)
  `$Q python -m pytest tools/qwen4-teacher/tests/test_teacher.py -k plain_hf` (default: the Teacher's CPU path against a plain `from_pretrained` fp32 forward of the tiny checkpoint in the same calls, eos and special ids at the start and in the middle)
  `systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- flock -w 600 .cswd/locks/ram.lock timeout 3600 nice -n 10 $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_reference.py -v -s` (no gpu lock, ~2.5 min, ~100 GB host: plain HF bf16 on the CPU, no Teacher code, over the long sample's first 2,048 ids against `long/teacher.tsv`; bounds from the Teacher's own bf16-vs-fp32 noise there, § Qwen Teacher data)

Measured (2026-12-05, RTX 5090, warm page cache; ids from the repository's tracked `docs/` and `src/` text, test input only; the QSA and chunking rows at the fixed revision `TEXT_REVISION` 6319a689 of `tools/qwen4-teacher/tests/conftest.py`, earlier runs read the working tree):

| What | Result |
|---|---|
| Load (text-only, checks, placement, pinning) | 44–90 s; host peak 98.7–100.6 GiB (RssAnon + RssShmem: the n-gram table ~38 GiB anonymous, the pinned Routed Experts ~60 GiB shared) |
| Teacher set, 5 × 1,000 positions, fp32, one `batch` | 86 s wall including a 54 s load; rows 23 s |
| 262,144 positions, fp32, `--last 2048`, chunk 2,048 | 518 s wall (load 60 s, rows 449 s); GPU peak 27.5 GiB reserved (`embed_tokens` on the host; 30.35 GiB with it on the GPU); host peak 100.6 GiB; 2.0 MiB written |
| Determinism: two fp32 runs of 2,048 positions in one load | byte-identical `teacher.tsv` |
| bf16 compute against fp32, 2,048 positions | top-1 93.5 %, KL 0.0153 |
| QSA patch against HF's dense-mask SDPA, 65,536 positions, fp32, 2,048-position chunks | layer 3 (first QSA layer): identical selections at every position, attention output max relative difference 1.9e-6; end to end top-1 98.68 %, KL 0.0019, max \|Δlogp(target)\| 1.94, 60,257 positions whose selection differs in some QSA layer (fixed revision; working-tree runs: 98.71–98.78 %, KL 0.0014–0.0019); ~400 s for both modes |
| One-shot 8,192 against 4 × 2,048, fp32 | top-1 99.50 %, KL 6.1e-4 (fixed revision; working tree: 99.48 %, 7.4e-4) |
| Pack check (2026-12-06, QWEN-PACKS): Qwen's Device Pack (QUANT-FORMATS' mix, BFP8_b along N) against `--quant dense=bfp8,qsa_o=bf16,gdn_qkv=bf16,gdn_out=bf16,hc_mix_down=bf16` (along K), Teacher set, 4,995 positions, one load | Pack top-1 93.75 %, KL 0.0364; mix 93.89 %, KL 0.0451; Pack − mix Δtop-1 −0.14 pp [−0.75, +0.45], ΔKL −0.0086 [−0.0163, −0.0007] (95 % block bootstrap): not worse, KL lower; 891 transformed tensors; wall 218 s |
| `--quant experts=mxfp4s,dense=bfp8,kv=bfp8tc,index_keys=bfp8tc,engram=e4m3` against fp32 rows, 2,048 positions (fixed revision), one load | top-1 91.74 %, KL 0.0299; wall 123 s with a 92 s load; configure 1.2 s; rows 20.8 s against fp32's 7.1 s, so the stream-in quantization (`mxfp4s` of every Routed Expert, every chunk) is 66 % of the quantized rows' time |

**Noise floor.** The QSA patch and one-shot rows are the fp32 Teacher's own reduction-order noise on non-memorised text, not a patch error: about 0.5–1.3 % top-1 (KL 6e-4–1.9e-3) at 8k–64k positions. In the first QSA layer (layer 3) the patched and HF attention select identical entries at every position and their outputs differ by ≤ 1.9e-6 (relative; the opt-in test bounds it at 1e-5). Deeper layers' indexers then flip near-tie top-k choices on such differences, and the flips compound with depth (at 8,192 positions: 2 positions in layer 7, 1,522 in layer 39); chunking alone does the same from layer 3 on, through the GDN layers' chunked recurrence. fp32 GEMM, SDPA and grouped expert GEMM are IEEE fp32 (no TF32; relative error ≤ 7e-7 against float64). The feasibility study's 99.94 % was a memorised text with far larger margins. CEILING and QUANT-* read their long-sample numbers against this floor; the Epic's targets are unchanged. The opt-in tests bound it: QSA end to end top-1 ≥ 98.5 %, KL ≤ 2e-3; chunking top-1 ≥ 99.0 %, KL ≤ 1.5e-3.

### Qwen Teacher data

What Qwen's quality is measured on (CEILING, QUANT-*, CALIB, QWEN-RUNS read it):

| File | What |
|---|---|
| `data/teacher/qwen4.ids.json` | the five Teacher texts' first 1,000 Qwen ids each (`set.ids.json`'s format; every special text matched, so `agent`'s `<\|im_start\|>`, `<\|im_end\|>`, `<tool_call>` are single ids; `tokenizer` = the `tiktoken.model` sha256): `ttiom-quality ids --model qwen4` |
| `data/teacher/qwen4-long.json` | the long sample's recipe (Open-SWE-Traces' opencode shard 0 pinned by revision, size and sha256; filters `resolved` 1 and MIT/Apache-2.0/BSD; seed, target 262,144, effort xhigh) and its recorded result (repository, trajectory ids, tokens, shares by category and segment tag for the whole and the last 2,048 positions, sha256 of `long.txt` and of the ids as u32 LE, the four tokenizer and encoder pins) |
| `$TTIOM_DATA_DIR/teacher-qwen4/sources/` | the pinned parquet (194 MB) |
| `$TTIOM_DATA_DIR/teacher-qwen4/long/` | `long.ids.json` (one segment `long`), `long.txt` (for reading only: never re-tokenize it), and their Teacher rows |
| `$TTIOM_DATA_DIR/teacher-qwen4/set/` | the Teacher rows of `qwen4.ids.json` |
| `$TTIOM_DATA_DIR/teacher-qwen4/ceiling/{set,long}/` | CEILING's four-part ceiling rows, copied unchanged from its runs `set-r3-four` and `long-r3-four`: precision `bf16+fp32:hc,qsa,indexer,router` (bf16 compute, fp32 for hc, qsa, indexer and router); long with `--last 2048`. The quantized target is paired against them (`ttiom-eval quality --baseline`, docs/PERF.md § Quality fields) |
| `$TTIOM_DATA_DIR/expert-packs-qwen4/` | REAL-BUILD's records of the real Coded Packs: `fixture-m2d1/` (QUANT-METHODS' GPU fixture of M2, four `L{ll}.E{eee}.npz` and `README.json`; `python/tests/qwen4/convert/test_expert_packs_model.py`'s fixture check), `expert-stats.manifest.json` (the statistics' manifest; its sha256 is `coded-pack.gguf`'s `ttiom-coded.quant`), `rows/<run>/` (Teacher rows of the checkpoint with each pack's decoded experts, `decoded_checkpoint.py`: `mx-*` `coded-pack.gguf`, `b8-*` `coded-pack-bfp8.gguf`; `-set-fp32`, `-set-ceil`, `-long-ceil`; `decoded.json` beside each) and the `batch` plans |
| `data/teacher/qwen4-ceiling.json` | per `set` and `long`: the source run, `precision`, `ids_sha256` and `last` from its manifest, and `teacher_tsv_sha256` |

The long sample (`ttiom.quality.sessions`) chains the kept trajectories of one repository, rendered by Qwen's shipped encoder (`ttiom.qwen4.encoder()`, the vendored `encoding_qwen4.py`) with ids from its segments: repositories in `visit_order(seed, "repo", …)`, the first whose chained session, cut after the first assistant message reaching 262,144 ids, has tool results as its largest category (≥ 40 %) and tool results plus calls ≥ 50 %. It is getmoto/moto: 263,604 ids, 10 trajectories, tool results 53.5 %, calls 13.2 %, reasoning 24.9 %; its last 2,048 positions are reasoning (1,947), a tool call (73) and content.

```sh
uv run --project python ttiom-quality long-sample [--out DIR]   # fetch, build, write long.ids.json and long.txt (~10 s);
                                                               # exit 1 naming the first field that differs from the manifest
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 1200 \
    scripts/qwen4-teacher rows --ids data/teacher/qwen4.ids.json --out $TTIOM_DATA_DIR/teacher-qwen4/set
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 \
    scripts/qwen4-teacher rows --ids $TTIOM_DATA_DIR/teacher-qwen4/long/long.ids.json --out $TTIOM_DATA_DIR/teacher-qwen4/long
# the ceiling rows (regenerate only if lost; then record the new sha256 in data/teacher/qwen4-ceiling.json)
systemd-run --user --scope --slice=ttiom-jobs.slice -p MemoryMax=150G -- flock -w 600 .cswd/locks/ram.lock \
    flock -w 600 .cswd/locks/gpu.lock timeout 2400 scripts/qwen4-teacher rows --ids data/teacher/qwen4.ids.json \
    --out $TTIOM_DATA_DIR/teacher-qwen4/ceiling/set --compute bf16 --fp32 hc,qsa,indexer,router
systemd-run --user --scope --slice=ttiom-jobs.slice -p MemoryMax=150G -- flock -w 600 .cswd/locks/ram.lock \
    flock -w 600 .cswd/locks/gpu.lock timeout 3600 scripts/qwen4-teacher rows --ids $TTIOM_DATA_DIR/teacher-qwen4/long/long.ids.json \
    --out $TTIOM_DATA_DIR/teacher-qwen4/ceiling/long --last 2048 --compute bf16 --fp32 hc,qsa,indexer,router
```

- Both are fp32 rows for every position (no `--last`), one at a time, never beside a build, the Quickcheck or another full-model job (≤ 110 GB host). Budgets: set ≤ 20 min, long ≤ 60 min (measured below).
- `ttiom-eval quality` (QWEN-RUNS) reads them through `--ids` and `--teacher`: `data/teacher/qwen4.ids.json` with `set/teacher.tsv`; `long/long.ids.json` with `long/teacher.tsv`, scoring the last 2,048 positions.
- Measured (2026-12-06, fp32, chunk 2,048, quiet machine): set 2 min 12 s wall (load 100 s, rows 21 s), peak host 103.0 GiB; long 16 min 43 s wall (load 99 s, rows 890 s), peak host 105.1 GiB, GPU 27.5 GiB, `teacher.tsv` 273 MB. Teacher ppl / top-1: code 1.95 / 85.5 %, docs 8.90 / 51.2 %, english 5.41 / 56.2 %, multilingual 3.03 / 76.3 %, agent 35.5 / 56.3 %; long sample, last 2,048 positions 2.65 / 69.9 %, whole 126 / 46.3 % (by the target's category below).
- **The model predicts other roles' text badly inside a chat** (007-QWEN4-35B/TEACHER-NON-ASSISTANT-PPL, its `research/reference-forward.md`). Long sample by target category, Teacher ppl / top-1: system 1,031 / 19.5 %, user 1,092 / 28.1 %, tool results 1,900 / 24.9 %, role frames 28,708 / 22.3 %; reasoning 2.64 / 70.3 %, content 1.78 / 80.0 %, tool calls 1.12 / 96.1 %. It is the checkpoint, not the Teacher: on the first 2,048 ids (all system prompt) the Teacher's fp32 rows (ppl 947), its bf16 rows (897), a plain HF forward without Teacher code (956) and tt-llama.cpp's own implementation and conversion (826, MXFP4 experts, CPU) agree. What sets it is a chat frame at the sequence's start, for the whole sequence after it: the same 500 tool-schema ids score 2.05 alone, 357 after `<|im_start|>system\n` (llama.cpp 364), 292 after `<|im_start|>user\n`, but 3.35 when 64 plain ids precede the frame, and the whole prefix scores 13.9 after 1,024 mid-session ids; `<|endoftext|>` ahead does not help. Generation is coherent. This fits post-training loss on the assistant's tokens only.
- Positions for CEILING and QUANT-*: unchanged, the user's metric of 2026-12-06 (top-1 on the confident positions, margin > 1 nat; KL over all positions) on the set's positions and the long sample's last 2,048, which are model-written (reasoning 1,947, a tool call 73, content). These are paired comparisons, fidelity to the Teacher's distribution, not text prediction, so the badly predicted spans are still valid positions: a quantized model must reproduce the Teacher's predictions there too, and most of them pass the confident filter (tool results 81 %, user 77 %, system 49 %: the model is confidently wrong about the text, not unsure). Read absolute ppl and top-1 only on model-written spans (the long sample's last 2,048, the set's plain texts); `agent`'s 35.5 and the long sample's whole 126 measure this behaviour.
- Tests: `python/tests/quality/test_qwen4_data.py` (the manifests; the built files where present; the ceiling copies' sha256, and `pair` reproducing QUANT-METHODS' `set-ceil` row: top-1 94.23 [93.24, 95.20] %, conf. top-1 99.49 [99.10, 99.80] %, KL 0.0381 [0.0244, 0.0545]), `python/tests/qwen4/test_shipped.py` (opt-in `model`: the shipped transformers tokenizer gives the same ids).

### Qwen golden data

`$TTIOM_DATA_DIR/refdata-qwen4/` holds the fp32 Teacher's values per layer and per op for small prompts, taken through forward hooks and pre-hooks on HF's modules and wrappers of the module-level functions HF's layers call (`ttiom_qwen4_teacher.golden`), plus HF's cache state at every call end: QWEN-STACK's stage and layer tests compare the device against them. Like `refdata/`, it is written once and read-only, and once the RTX 5090 is gone it cannot be rewritten.

```sh
systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \
    flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 \
    scripts/qwen4-teacher golden model --ceiling SPEC [--sets s1,l1] [--force] [--root DIR] [--checkpoint DIR]
scripts/qwen4-teacher golden verify [--root DIR]               # SHA256SUMS, read-only modes, every set's ceiling report
```

- `--ceiling SPEC` (required) is CEILING's precision as the `precision` string (`bf16`, `bf16+fp32:hc,qsa,indexer,router`), parsed by `Precision.parse`; a malformed or fp32 SPEC, or an unknown set, is a usage error (exit 2). Each set written records it as `ceiling`, and is rerun at it for its ceiling report (§ Ceiling report below).
- Before the model loads: on the default root, uncommitted changes (untracked files too) under `tools/qwen4-teacher/` or `python/src/ttiom/` exit 1 naming them; the plans are resolved against the checkpoint's `config.json` (vocabulary, eos position, layer kinds, calls; a mismatch exits 1 naming the field); a root whose `reports/ceiling/manifest.json` names another `ceiling` exits 1 (a new SPEC needs a new root); existing sets are skipped when their ceiling report exists too (`--force` replaces one, the old set staying until the new one is complete); a set whose estimate exceeds its budget, or whose held values exceed 4 GiB, exits 1 with nothing written.
- The Teacher runs `configure()`d: fp32, sparse QSA, no quant or transform. Memory slice first, then the `ram` and `gpu` locks; never beside builds or other full-model jobs.

```
refdata-qwen4/
  SHA256SUMS            every file but itself
  model/<set>/          manifest.json, ids.json, prefill/L{ll}.safetensors, prefill/top.safetensors,
                        decode/{kk}/L{ll}.safetensors, decode/{kk}/top.safetensors,
                        state/{RRRRR}/L{ll}.safetensors (one per layer and R of state_at, R in 5 digits)
  reports/ceiling/      manifest.json, <set>.json: each set's ceiling report (§ Ceiling report)
```

- Files follow § Model sets › Layout: B dropped, one row per position from `first_pos` (`first_pos.<point>` where a point starts later), `ids.json` `{"prompt", "decode"}` with `n_decode` + 1 greedy ids (lowest id on ties). Metadata: `fixture` (`model/<set>`), `prompt`, `phase`, `step` (empty in the prefill), `start_pos`, `first_pos`, `layer` (`0`… or `top`), `precision` = `fp32`, `commit`, `source` = `teacher`. Tensors are fp32 in HF's layout (heads and dims as HF's modules hold them); `router.picks`, `engram.ids`, `ids` and `argmax` are I64, `indexer.topk` I32. State files: § State below.
- `manifest.json`: `set`; `prompt` (`name`, `n_tokens`, `n_decode`, `sources`: the ids files with their sha256 and slices); `calls` (the prefill calls); `plan` (the rules); `select` (`{"prefill" | "decode": {"L00" … | "top": {point: first_pos}}}`, `decode` being step 0's; step k holds the same points from n + k); `points`; `logits_rows` (half-open, absolute positions); `state_at` (ascending R); `absent` and `derived` (`{point: reason}`, below the points table); `cache_layout` (§ State); `budget`, `estimate_bytes` (from the points' and state points' shapes, equal to the tensor bytes written), `bytes`; `ceiling`; the run: `wall_seconds`, `peak_gpu_bytes`, `peak_host_bytes`, `load`, `argv`, and the Teacher's `tool`, `checkpoint`, `precision`, `qsa`, `versions` (with `ttiom_commit`).

| Set | Prompt ids | Calls | Decode | Points | Budget |
|---|---|---|---|---|---|
| `s1` | 96: `qwen4.ids.json` `agent`[:63], 248044 (HF's eos, the Engram's cut, at 63), `code`[:32] | [0, 64), [64, 96) | 8 | `core` at every layer, `kv` at the QSA layers, top every row; `all` at layers 0, 1, 2, 3, 7, 38, 39 every row | 1.5 GB (estimate 1.12 GB) |
| `l1` | 2,560: `long.ids.json` `long`[:2560] | [0, 2048), [2048, 2496), [2496, 2560) | 8 | `kv` at the QSA layers every row; `core` at the QSA layers from 2,048, at the GDN layers from 2,496; `ids` every row; `embed`, `final.x`, `logits`, `argmax` from 2,496; the QSA and indexer points of `all` at the QSA layers from 2,048 (no GR: with it, 2.77 GB) | 2.5 GB (estimate 2.08 GB) |
| `tiny` | 48 ids of the tiny test checkpoint, `torch.randint(0, 290, seed 0)` with its eos 300 at 14 | [0, 16), [16, 48) | 3 | `core`, `kv`, top as `s1`; `all` at layers 1, 2, 3 from 40 (11 rows, all sparse, so the set and its ceiling report fit the committed 2 MiB) | 2 MiB |

The decode steps are 1-position calls on the same cache, each fed the previous argmax (HF runs GDN's recurrent rule there, as the device's decode). Points (T rows; per-row shapes in the real dims; `in`/`out` and the other stream points are hc_count × hidden = 8,192 wide):

| Tier | Points (shape; site) |
|---|---|
| `core` | `in`, `out` [T, 8192] (decoder layer input, before the Engram at layer 1, and output); `attn.x` [T, 2048], `attn.post` [T, 4] (`attn_hyper_connection` outputs 0 and 2); `attn.y` [T, 2048] (mixer output); `mid` [T, 8192] (`mlp_hyper_connection` input); `ffn.x`, `ffn.post` (`mlp_hyper_connection` outputs 0 and 2); `router.logits` [T, 256], `router.weights` [T, 8], `router.picks` [T, 8] (`mlp.gate` outputs 0, 1, 2); `shared.out` [T, 2048] (`shared_expert`); `shared.gate` [T, 1] (`shared_expert_gate`, before sigmoid); `routed.out` [T, 2048] (`mlp.experts`); `ffn.y` [T, 2048] (`mlp` output) |
| `core`, Engram layer 1 | `engram.ids` [T, 16] (`ngram_embedding` input); `engram.rows` [T, 2048] (`ple_embedding` output); `engram.key`, `engram.query` [T, 8192] (`norm_key`, `norm_query` outputs); `engram.value` [T, 2048] (`value_proj`); `engram.gated` [T, 8192] (`norm_conv` input); `engram.conv_in` [T, 8192] (`norm_conv` output); `engram.out` [T, 8192] (`ple` output) |
| `kv` | `qsa.k`, `qsa.v` [T, 2, 256]: the QSA layer's cache after each call, rows [start, end), after norm and RoPE (as cached) |
| `all`: GR, h in `attn`, `ffn` | `h.gr.norm` [T, 8192] (`hc_norm`); `h.gr.down` [T, 256] (`input_mix_weight_down`, before `/ hc_count` and SiLU); `h.gr.up` [T, 8192] (`input_mix_weight_up`, before sigmoid); `h.gr.inject` [T, 4] (`block_inject_weight`, before `/ hc_count` and sigmoid); every layer |
| `all`: GDN | `gdn.qkv` [T, 8192], `gdn.z` [T, 4096], `gdn.a`, `gdn.b` [T, 32] (in-projections); `gdn.q`, `gdn.k` [T, 16, 128], `gdn.v` [T, 32, 128], `gdn.g`, `gdn.beta` [T, 32] (the inputs of `torch_chunk_gated_delta_rule` in the prefill, `torch_recurrent_gated_delta_rule` in decode: after conv and SiLU, before the kernel's L2 norm); `gdn.core` [T, 32, 128] (the rule's output 0); `gdn.normed` [T, 4096] (`out_proj` input) |
| `all`: QSA | `qsa.q_normed` [T, 16, 256], `qsa.k_normed` [T, 2, 256] (`q_norm`, `k_norm` outputs, before RoPE); `qsa.q` [T, 16, 256] (the attention function's query, after RoPE); `qsa.gate` [T, 4096] (`q_proj` output, each head's second half of 2 × 256, as HF's chunk); `qsa.attn` [T, 16, 256] (the attention function's output); `qsa.gated` [T, 4096] (`o_proj` input) |
| `all`: indexer | `indexer.qk` [T, 640] (`index_qk_proj`); `indexer.q_normed` [T, 4, 128] (`q_layernorm`); `indexer.scores` [T, ⌈end / 4⌉] (`select_compression_indices`' `scores`, unmasked; `end` is the file's end, rows of an earlier call right-padded with 0: a reader masks blocks b ≥ (p + 1) // 4 for row p); `indexer.topk` [T, 2051] I32 (its result: positions of the top ≤ 512 blocks in HF's order, then the unfinished block's positions; −1 for none) |
| top | `ids` [T] (what the model was fed); `embed` [T, 2048] (`embed_tokens`); `final.x` [T, 2048] (`hyper_connection_mixer` output, the head's input); `logits` [T, 248320] (`lm_head` on ≤ 1,024-row slices from each call's start, as the Teacher's rows); `argmax` [T] (the lowest id among the maxima) |

- `absent`: `routed.each` (HF's grouped expert kernel has no per-expert site), `indexer.q` (the indexer's q after RoPE, computed inline). `derived` (readers compute them): `router.probs` (fp32 softmax of `router.logits`), `indexer.blocks` (`indexer.topk`'s first 2,048 entries ≥ 0, divided by 4), `attn.gr.in` (the attention GR's input: `in` + `engram.out` at layer 1, `in` elsewhere).
- The function sites are wrappers installed only while a point of them is attached (`sites.attach`), the original put back by the last handle; a forward pre-hook on the owner (`linear_attn`, `self_attn.indexer`, `self_attn`) tells the wrapper its layer. `Teacher.configure()` re-registers the QSA attention function, so attach after configuring.
- Every set dumps the state at each call end and after decode: `state_at` = the calls' ends and n + n_decode (`s1` 64, 96, 104; `l1` 2,048, 2,496, 2,560, 2,568; `tiny` 16, 48, 51), about 70 MB per R in the real dims.
- Tests: `tools/qwen4-teacher/tests/test_golden.py` (the tiny set and its ceiling report through `golden model` on the CPU, with 1 torch thread; both ceiling modes at fp32 reproducing the capture bitwise; the committed `golden-tiny`'s currency; `s1`/`l1` resolved against the real `config.json` and ids files, skipped without them). The tiny checkpoint is `ttiom_qwen4_teacher.tiny` (seeded, byte-identical on every build).

#### State

`state/{RRRRR}/L{ll}.safetensors` holds HF's cache after the call that ends at R (after decode: after the last step), in HF's layout without B and in its cached dtype. Metadata: `fixture`, `prompt`, `phase` = `state`, `step` = "", `layer`, `position` = R, `precision`, `commit`, `source`; no `start_pos` or `first_pos`.

| Layers | Points (shape; HF getter) |
|---|---|
| GDN (30) | `gdn.state` [32, 128, 128] (`get_recurrent_state(l, 0)`); `gdn.conv` [8192, 4] (`get_conv_state(l, 0)`, the conv state of qkv's channels, HF's stored width w = 4) |
| Engram layer 1 (also GDN) | `engram.conv` [8192, 9] (`get_conv_state(1, 1)`: (kernel − 1) × dilation 3 positions); `engram.history` [2] I64 (`get_conv_state(1, 2)`: the last 2 ids) |
| QSA (10) | `indexer.keys` [⌊R/4⌋, 128] (`layers[l].compressed_states["indexer"]`, the complete groups' pooled keys; HF may keep a partial group's pool and padding past them, which the next call overwrites before reading); `indexer.tail` [4, 256] (`get_compression_tail(l, "indexer")`: the unfinished group's raw keys with HF's cos/sin columns, 128 + 2 × 64) |

- QSA K and V at R are the `kv` rows [0, R) of the prefill and decode files; they are not stored again.
- `cache_layout` in the manifest holds per state point `layers`, `get`, `set` (the setter call), `shape` (`"R // 4"` for `indexer.keys`) and `dtype`; `kv` (rows [0, R) of `qsa.k` / `qsa.v`, set through `update`); `from_R` (each attribute set from R, with its rule).
- `ttiom_qwen4_teacher.golden.restore(set_dir, R, model)` → `DynamicCache(config=model.config)`, filled through HF's setters (each state point's `set`, run by its `write` in `golden.sites.STATE`; the `kv` and GDN layers from the manifest's `cache_layout`), whose first-update branch stores the given tensor: per GDN layer `update_conv_state(gdn.conv[None], l, state_idx=0, conv_kernel_size=w)` then `update_recurrent_state(gdn.state[None], l, state_idx=0)`; at layer 1 also `update_conv_state` of `engram.conv` (state 1, w 9) and `engram.history` (state 2, w 2); per QSA layer `update(k, v, l)` with the `kv` rows as [1, 2, R, 256], then `update_compressed_states(indexer.keys[None], l, None, R, group_size=4, name="indexer", tail=indexer.tail[None])`. Last, every GDN layer's `cumulative_length_linear` is set to R: `update_conv_state` adds w, and `get_seq_length()` reads layer 0's counter, from which HF's positions and masks come. A cache rebuilt from `state/{R}` and the `kv` rows reproduces the next calls bitwise (a default test, from R = 16 of `tiny`).

#### Ceiling report

After a set's fp32 capture, `golden model` configures the Teacher to `--ceiling` and reruns the set's calls (decode fed `ids.json`'s ids, sparse QSA) twice, then configures it back to fp32 (`ttiom_qwen4_teacher.golden.ceiling`). Each mode measures the run's own value at every point the set holds against the set's files, before any forcing; the device bounds of TESTKIT and QWEN-STACK are set from these numbers.

| Mode | Forced to the fp32 capture's value | Measures |
|---|---|---|
| `per-layer` | each layer's `in` (cast to the stream's dtype); `router.picks` (each `mlp.gate`'s `forward` is wrapped: it records HF's own picks and fp32 probs, then returns the held picks with weights = the own probs gathered at them, divided by their sum, cast to the logits' dtype, as `Qwen4MoeTextTopKRouter.forward`); `indexer.topk` (the `select_compression_indices` wrapper: the own result is recorded, then the held one returned) | one layer at the ceiling on the fp32 input and choices |
| `free` | nothing | the drift of a free run |

- Held values: during the fp32 capture, observers keep on the host `in` (F32), `router.picks` (I64) and, at QSA layers, `indexer.topk` (I32) of every layer and position, prompt and decode, whatever the plan's files hold; they are freed after the set's report. `Resolved.held_bytes()` estimates them from the shapes (`l1` 3.3 GiB, `s1` 0.14 GiB); a set over 4 GiB is refused before the load. Golden values are read from the staged set one file at a time.
- Compared: every point the set's files hold at that phase, layer and row except `ids`, `engram.ids`, `argmax`, `logits` (their own section), the state files, and `in` in `per-layer`. Float points: `rel_l2` and `max_abs` (float64, over the entries finite in both) over the phase's rows; a phase spanning calls has `max_abs` the calls' maximum and `rel_l2` = √(Σ_c ‖d_c‖²) / √(Σ_c ‖g_c‖²) (`inf` when a call's golden norm is 0 and its difference is not). `indexer.scores` is compared on each row's complete blocks only, b < (p + 1) // 4 (the others zeroed on both sides; HF masks them before the selection).
- Set points, sets modulo ties (§ Accuracy assessment › Top-k choices) of the run's own scores: `router.picks` on the own fp32 probs, ties exact; `indexer.topk` on its blocks (the first 16 entries in the tiny dims, 2,048 in the real ones, ≥ 0, divided by 4) and the own `indexer.scores` with the incomplete blocks −inf, ties within `TIE_TOL` = 1e-2; its last 3 (tail) entries must be equal, or the row is unequal and untied. `gap` is the largest relative gap over the untied rows (0 without one).
- Logits on `logits_rows` and every decode step, from the run's own head on the capture's slices: KL(fp32 ‖ ceiling) and top-1 (lowest id on ties) per position, and the Teacher's margin per position: the golden logits' top-1 minus top-2 value in nats (float64). A position is confident when its margin is over `confident_margin` = 1 nat; `confident_top1_agreement` is the top-1 over the confident positions (the user's decision of 2026-12-06: the ceiling's top-1 is scored there only), beside the KL over all positions.

`reports/ceiling/<set>.json`, strict JSON (a non-finite metric is the string `"inf"`, `"-inf"` or `"nan"`):

```
{ "format": 1, "set": "s1", "ceiling": "<SPEC>", "golden": "fp32", "qsa": "sparse",
  "n_tokens": 96, "n_decode": 8, "calls": [[0, 64], [64, 96]], "logits_rows": <the set manifest's>,
  "tie_tol": {"router.picks": 0.0, "indexer.topk": 0.01}, "confident_margin": 1.0,
  "modes": {
    "per-layer": {
      "forced": ["in", "router.picks", "indexer.topk"], "wall_seconds": <float>,
      "points": {<phase>: {<layer>: {<point>: <metrics>}}},
      "logits": {<phase or "decode">: {"positions": [int], "kl": [float], "top1": [0|1], "margin": [float],
                                       "mean_kl": f, "max_kl": f, "top1_agreement": f,
                                       "confident": int, "confident_top1_agreement": f}}},
    "free": { "forced": [], ... the same keys ... } } }
```

- `<phase>`: `prefill` or `decode/kk`; in `logits`, `decode` gathers every decode step. `<layer>`: `"0"`… or `"top"` (`embed`, `final.x`). `<metrics>`: `{"rows", "rel_l2", "max_abs"}` for a float point, `{"rows", "unequal", "untied", "gap"}` for `router.picks` and `indexer.topk`. An entry appears exactly where the set holds the point and the mode compares it; `positions` are absolute (a row's logits predict the next id).
- In `per-layer`, `router.weights` is compared as the gate returns it (the own probs at the held picks), and `router.picks` on the wrapper's record of the own picks.
- `reports/ceiling/manifest.json`: `format`, `ceiling`; `findings` (`{"issue": "007-QWEN4-35B/CEILING", "file": "findings.md", "precision": "bf16+fp32:hc,qsa,indexer,router"}`) and `matches_findings` (`ceiling` equals it); `sets` (`{set: {"file", "wall_seconds" (both modes), "held_bytes"}}`); the last run's `peak_gpu_bytes`, `peak_host_bytes`, `argv`, and the Teacher's `tool`, `checkpoint`, `versions` (with `ttiom_commit`), `load`.
- Files: the report and the rewritten manifest are written read-only through `ttiom.refdata.write_file` and listed in `SHA256SUMS`, then the set is adopted. `reports/ceiling/` is 0555 except while a report is written (`refdata.verify` fails on a write bit under a `manifest.json`). A set counts as present only with its report: a `model/<set>/` without one is redone. `golden verify` also exits 1 when a `model/<set>/` has no `reports/ceiling/<set>.json` or no entry in the manifest.

`test/data/qwen4/golden-tiny/` (`model/tiny/`, `reports/ceiling/` at `bf16`, `SHA256SUMS`; ≤ 2 MiB, committed) is TESTKIT's fixture. Its currency test (`test_the_committed_golden_tiny_is_current`) compares it with the same command run in-process on the session's tiny checkpoint: tensors bitwise, metadata but `commit`, manifests and reports without `wall_seconds`, `versions`, `argv`, `load`, `peak_*` and `checkpoint.dir`. CPU matmul bits can depend on the thread count, so both run with 1 thread. Regenerate it after a change to the capture, the metrics or the tiny checkpoint (each command in the memory slice, `systemd-run … -p MemoryMax=16G --`):

```sh
T=$(mktemp -d -p /v/data1/tmp)
$Q python -m ttiom_qwen4_teacher.tiny $T/tiny     # $Q: § Qwen Teacher's test command; writes the tiny checkpoint
rm -rf test/data/qwen4/golden-tiny
TTIOM_QWEN4_TEACHER_DEVICE=cpu OMP_NUM_THREADS=1 scripts/qwen4-teacher golden model --sets tiny --ceiling bf16 \
    --root test/data/qwen4/golden-tiny --checkpoint $T/tiny
chmod -R u+w test/data/qwen4/golden-tiny                    # 0555 directories block git's checkout and rm
rm -rf $T
```

#### Reading it (C++)

`ttiom_qwen4_testkit` (`test/support/qwen4/`, namespace `ttiom::test::qwen4`, headers included as `"qwen4/<name>.hpp"`) is the host-only kit through which QWEN-STACK's tests read these sets. It uses `ttiom_dense_testkit`'s `dense/metrics.hpp` (metrics and tie rule) and does not copy it.

- `Golden` reads by absolute position, as `dense::Golden` does: p < n from `prefill/` (row p − `first_pos`, or `first_pos.<point>`), else `decode/{p − n}/` row 0. Layers and points come from the set's files and manifest, never the constants, so the tiny set reads the same way.
- `kv` rows [0, R) of `qsa.k`/`qsa.v` are QSA's cache at R; `state(R, …)` reads `state/{R}/L{ll}` per R.
- `router_probs` is the derived `router.probs`, a float64 softmax of `router.logits` rounded to fp32; the other two derived points are left to the consumer.
- `CeilingReport` (`ceiling_report.hpp`) is the source of every c below.
- Tests: `host_qwen4_testkit` (`host`) checks the kit on the committed `golden-tiny`. `host_qwen4_testkit_golden` (`host`, `NEEDS TTIOM_DATA_DIR`) checks the real sets and selections; without `refdata-qwen4/` it prints `skipped: no <path>` and exits 77, which ctest reports as skipped.

#### Device bounds (Qwen)

§ Device bounds' form, with the ceiling in REF's place (`qwen4/bounds.hpp`). c is the ceiling report's number for the same set, mode, phase (decode: the worst step; the chained bound's c is the report's gathered `decode` entry), layer and point; a device test prints it beside its own (`report_line`), and a missing c throws. No test relaxes a bound: a QWEN-STACK test that misses one stops and reports, and the user sets it.

| Check | Bound |
|---|---|
| `per-layer` (golden `in`, picks and `indexer.topk` fed): `mid`, `out` rel L2 | ≤ max(8.8e-2, 4c) (`point_bound`) |
| `per-layer`: every other float point | ≤ max(5e-2, 4c) |
| `routed.out`, `ffn.y` | reported only (MXFP4 is not in the ceiling; QWEN-STACK/MOE bounds them against `ttiom_devexp_testkit`) |
| own `router.picks`, `indexer.topk` before feeding | untied rows ≤ max(1 %, 2 × c's untied fraction) (`untied_bound`; 0 rows: 1 %) |
| chained (`free`), per set and phase (decode: every step's positions) | mean KL over all positions ≤ max(0.05, 2 × c's mean KL); top-1 disagreement on the confident positions (report `margin` > 1 nat, `ChainedBound::top1_positions`) ≤ max(15 %, 2 × (1 − c's `confident_top1`)), the 15 % floor alone where the report has no confident position (`chained_bound`; user decision of 2026-12-06) |
| chained (`free`) with real MXFP4 Routed Experts (`qwen4_layers_full`) | mean KL ≤ max(0.05, 2 × max(c, h)), h the same Coded Pack's host reference: the ceiling's free mode on the pack's decoded checkpoint with the device's dense, KV and Engram mix (`test/models/qwen4/free_mxfp4_ref.py`; `free_kl_bound`; h with the pack identity and the c it was measured beside in `layer_drivers.cpp`, and another pack or c is a miss; 007-QWEN4-35B/QWEN-STACK/FREE-KL-GAP); top-1 as above, on c |

A NaN or infinite c is never replaced by the floor: a NaN c gives a NaN bound, which fails the device test, and `host_qwen4_testkit_golden` rejects any non-finite bound before a device test runs.

The selections (`qwen4/selection.hpp`, DeepSeek's descriptor form; a schedule may start at a state R: restore `state/{R}` and the `kv` rows [0, R), then compare the positions the set holds):

| Selection | Label | Runs |
|---|---|---|
| `qwen4-fast` | `device` | `s1` per-layer at layers 0, 1, 2, 3, 39: Chunk [0, 96) + Decode, and Rows32 [0, 64) + Score16 [64, 96) + Decode; `l1` per-layer at 3, 39 from state 2,048: Chunk [2048, 2560) + Decode |
| `qwen4-full` | `model` | `s1` per-layer at every layer (both schedules); `l1` per-layer at the QSA layers from 2,048 and at every layer from 2,496 (Chunk [2496, 2560) + Decode); `s1` and `l1` free, Chunk [0, n) + Decode |

#### Device points (Qwen's program)

The points Qwen's program emits through its `PointSink` (`ShapeEnv::point`), at QWEN-GOLDEN's names; the stage-test driver (`test/models/qwen4/support/driver.hpp`) captures them through `dense::EagerMode` in the golden layout and compares them per shape bucket with the bounds above. GR's:

- `in`, `mid`, `out`: the program's `streams` and `mid` [R, 8,192] fp32 (stream s in columns s · 2,048); `in` at layer 0 is E0's rows, four times.
- `h.x` (h = `attn`, `ffn`): `x32` [R, 2,048] fp32, before its cast into the bf16 `x`, so an override reaches both.
- `h.post`, `h.gr.inject`: [R, 128] fp32 with stream s at column 32s, [T, 4] through a `PointMap{4, kColumnPitch}`; `h.gr.inject` before `/ 4`.
- `h.gr.norm` [R, 8,192] (bf16, or fp32 under `Precision::hc`); `h.gr.down` [R, 256] fp32 before `/ 4` and SiLU; `h.gr.up` [R, 8,192] fp32 before sigmoid.
- `routed.out`, `ffn.y` [R, 2,048] fp32 (the program's, around `ffn_combine`).

The top points, at layer `kTop` (−1):

- `embed`: the program's `e0` [R, 2,048] bf16 (ROW_MAJOR), every row in both shapes; emitted by the Runtime after its E0 write (`src/dense/layer_stack.cpp`), not by the program; the driver writes E0 itself and checks `in` at layer 0 instead.
- `final.x`: the final mix's `x32` [R, 2,048] fp32, every row in both shapes.
- `logits`: the head's fp32 TILE logits [rows, 248,320] (their vocabulary page view) at R 32 (the step's rows); at a chunk (R > 32) one row, the chunk's last valid row. An override feeds H's head-row read and the fill of `logits_rm` outside H.
- `argmax`: [1] u32, the head row's argmax.

#### Measured

The run that wrote `refdata-qwen4/` (2026-12-06, commit `b4f94a8d` on main, RTX 5090; one attempt, exit 0, no resume):

```sh
systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \
    flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 \
    scripts/qwen4-teacher golden model --ceiling bf16+fp32:hc,qsa,indexer,router
scripts/qwen4-teacher golden verify            # 1025 files verified
```

| Part | Wall | Peak host | Peak GPU | Size (`du -sb`) |
|---|---|---|---|---|
| load | 108.3 s | 100.6 GiB | | |
| `s1` capture + ceiling report | 26.7 s + 51.2 s | 102.4 GiB | 12.5 GiB | 1,123,892,289 B |
| `l1` capture + ceiling report | 61.7 s + 122.4 s | 110.1 GiB (report run; capture 107.0) | 14.7 GiB | 2,083,055,312 B |
| `reports/ceiling/` | | | | 3,168,585 B |
| in all | 370.3 s (6 min 47 s with venv sync and imports) | 110.1 GiB | 14.7 GiB | 3,210,220,022 B |

Peak host is the tool's measure (RssAnon + RssShmem); max RSS was 138.5 GiB, the mapped checkpoint pages included.

The ceiling report's headline numbers. `per-layer`, worst rel L2 over layers and phases (layer, phase):

| Point | `s1` | `l1` |
|---|---|---|
| `out` | 4.67e-3 (L25, decode/04) | 4.25e-3 (L25, decode/05) |
| `attn.x` | 8.76e-3 (L1, decode/02) | 4.10e-3 (L1, decode/03) |
| `attn.y`, GDN layers | 1.02e-2 (L30, decode/01) | 1.04e-2 (L30, decode/00) |
| `attn.y`, QSA layers | 0 | 0 |
| `mid` | 4.67e-3 (L25, decode/04) | 4.25e-3 (L25, decode/05) |
| `ffn.x` | 6.35e-3 (L0, decode/03) | 6.38e-3 (L0, decode/05) |
| `routed.out` | 1.15e-2 (L1, decode/02) | 1.01e-2 (L37, decode/00) |
| `ffn.y` | 1.12e-2 (L1, decode/02) | 1.01e-2 (L37, decode/00) |
| `engram.out` | 8.41e-3 (L1, decode/02) | 1.01e-2 (L1, decode/03) |
| `final.x` | 4.10e-3 (top, decode/05) | 3.77e-3 (top, decode/00) |
| `router.picks` untied, prefill | 4.2 % (L30, 4/96); 48/3,840 in all | 9.4 % (L36, 6/64); 138/7,040 in all |
| `router.picks` untied, decode | 1/1 at 2 of 320 (step, layer): L0, L6 | 1/1 at 5 of 320 (step, layer): L11, L22, L25, L36 |
| `indexer.topk` untied | 0 / 312 | 0 / 5,200 |

At the QSA layers every point of the attention side (`attn.x`, `attn.y`, the `qsa.` and `indexer.` points) is bitwise the fp32 capture's: the ceiling keeps hc, QSA and the indexer at fp32.

`free` logits, with the chained bounds and the device's confident top-1 floor they give:

| Set | Phase | Positions | Mean KL | Top-1 | Confident | Confident top-1 | KL bound | Device confident top-1 floor |
|---|---|---|---|---|---|---|---|---|
| `s1` | prefill | 96 | 0.166 | 86.5 % | 46 | 95.7 % | 0.331 | 85 % |
| `s1` | decode | 8 | 0.153 | 75.0 % | 3 | 100 % | 0.306 | 85 % |
| `l1` | prefill | 64 | 0.597 | 43.8 % | 27 | 74.1 % | 1.19 | 48.1 % |
| `l1` | decode | 8 | 0.418 | 50.0 % | 2 | 50.0 % | 0.837 | 0 % |

- Per-layer bounds: every float point's c stays under its floor's quarter, so every `per-layer` bound is its floor (8.8e-2 for `out`, `mid`; 5e-2 for the rest). `routed.out` and `ffn.y` are reported only.
- Untied bounds: `router.picks` prefill at its worst layer 8.3 % (`s1` L30) and 18.8 % (`l1` L36), above the 1 % floor at the layers with an untied row; in decode a step holds one row, so a layer whose worst step has an untied row gets 200 %, i.e. no check. `indexer.topk`: 1 %.
- Chained: `l1`'s decode has 2 confident positions, one of them disagreeing, so its top-1 bound is 100 % (no check); its KL bound still applies.

## Kernel sets

All calls use model.py's conventions: `scale_fmt="ue8m0"`, `scale_dtype=float8_e8m0fnu`, block 32, bf16 default dtype.

### `kernels/rounding/`

`x` = `ttiom.ref.rounding.cases(variant, 2**20)`: REF's edge-case blocks, then 2^20 random values (2,048 rows), bf16 [N, 512].

| Case | Call | N |
|---|---|---|
| `fp8_e8m0_32` | `act_quant(x, 32, "ue8m0", float8_e8m0fnu)` | 2,077 |
| `fp4_e8m0_32` | `fp4_act_quant(x, 32)` | 2,096 |
| `fp4_e4m3_16` | `fp4_act_quant(x, 16, scale_dtype=float8_e4m3fn)` | 2,055 |

Saved: `x`, `y` (the in-place call), `scale` f32 (decoded from the out-of-place scale tensor), `code` u8 [N, 512] (E4M3 bytes, or E2M1 nibbles unpacked low nibble first). Metadata `variant`, `block`, `n_random`, `seed` as REF's `rounding` fixture. The capture checks that `y` equals code × scale.

### `kernels/gemm/`

`fp8_gemm` and `fp4_gemm`, M ∈ {1, 32, 77, 300}, (N, K) ∈ {(256, 5120), (5120, 2304)}; cases `<kernel>_m<M>_n<N>_k<K>`.

- `a`, `a_s`: `act_quant` of random bf16 rows with magnitudes log-uniform in [2^-4, 2^4] (computed with REF's bitwise-equal rounding).
- `b`: random finite E4M3 codes [N, K], or random FP4 bytes [N, K/2]; `b_s`: E8M0 in [2^-7, 2^2], per 32×32 block (FP8) or per 32 along K (FP4).
- `c`: bf16 [M, N].

### `kernels/sparse_attn/`

h = 64, d = 512, 16 queries, softmax scale 512^-0.5; `q`, `kv` bf16 standard normal, `attn_sink` f32 uniform in [−4, 4].

| Case | KV positions | top-k | −1 slots |
|---|---|---|---|
| `n900_topk640` | 900 | 640 | about 10 % of rows 2–15 |
| `n4096_topk640` | 4096 | 640 | rows 0–1 only |
| `n300_topk128` | 300 | 128 | rows 0–1 only |

`topk_idxs` int32 [1, 16, k]: unique indices per row in random order; row 0 is all −1, row 1 is valid only in slots 0–47 (before the kernel's 64-wide tile ends). `o` bf16 [1, 16, 64, 512].

`kernel.py`'s `sparse_attn` needs 141 KB of shared memory at h = 64 and sm_120 allows 99 KB, so it is called in 16-head groups (`ttiom_golden.sparse_attn_grouped`), an adaptation that changes no value. Each capture checks it bitwise and records it in `checks`: four direct 16-head calls equal the grouped result, and the first 8 heads alone (padded to 16 by `kernel.py`) equal heads 0–7.

### `kernels/sinkhorn/`

`rows1024`: `hc_split_sinkhorn(mixes, hc_scale, hc_base, 4, 20, 1e-6)` (config.json), `mixes` f32 [1, 1024, 24] standard normal, `hc_scale` uniform in [0, 1), `hc_base` standard normal. Saved: `pre`, `post` [1, 1024, 4], `comb` [1, 1024, 4, 4], f32.

## Prompts

`model/prompts.json` holds the token ids of the golden prompts (the REF Epic's § Golden data) and of TEACHER's five quality segments. `scripts/golden prompts` builds it on the CPU (`ttiom_golden/prompts.py`) from a commit, like `kernels`. The file holds no time or commit, so a rerun with `--force` writes the same bytes.

| Prompt | Recipe | Ids |
|---|---|---|
| `s1`, `s2`, `m1`, `l1` | REF's parity prompts, `ttiom.ref.prompts.ids(name)` (the Epic's § Fixtures) | 200, 1,200, 17,000 for `s2`, `m1`, `l1` |
| `c1` | BOS plus the first 1,999 tokens of `$TTIOM_CHECKPOINT_DIR/inference/kernel.py` | 2,000 |
| `c2` | BOS plus the first 1,999 tokens of DeepGEMM's `csrc/apis/gemm.hpp` at `5081f851` (copied to `third_party/DeepGEMM/`) | 2,000 |
| `cs1`, `cs2` | `encode_messages(messages, thinking_mode="thinking")` of `tools/golden/prompts/cs{1,2}.json`, then tokenized | ≈ 4,000, ≈ 15,000 |
| `teacher-code`, `-docs`, `-english`, `-multilingual`, `-agent` | the first 1,000 ids of Strata's `data/quant_quality/v1/<segment>.txt` at `46c152a1` (copied to `data/teacher/<segment>.txt`), **no BOS** | 1,000 |

- Tokens come from HF `tokenizers` on the checkpoint's `tokenizer.json`, with no special tokens added; BOS is id 0.
- The DeepGEMM and Strata files are read from their in-repo copies, never from an upstream checkout; each file's sha256 is pinned, and the command refuses others.
- `cs1.json` and `cs2.json` are coding-agent sessions in `encoding.py`'s test-case format (`{thinking_mode, tools, messages}`), with the tools `read_file`, `run_command` and `apply_patch`. `source` records the ttiom commit whose files the `read_file` results show, and in `modified` the files the scenario changed. Command outputs are real runs on that commit. Each session ends after a tool result, where the assistant continues.
- Each entry is `{ids, source_files, n_tokens, logits_only}`, in the table's order. `source_files` maps each source to its sha256: `$TTIOM_CHECKPOINT_DIR/<path>`, `DeepGEMM@<sha>/<path>`, `Strata@<sha>/<path>`, or a repository path.
- `logits_only` is true for the Teacher segments only: their capture keeps the prefill logits, with no points and no decode.

```python
from ttiom_golden import prompts

prompts.load()          # {name: ids}, after checking the file's sha256 against SHA256SUMS
prompts.logits_only()   # the names flagged logits_only
```

## Model sets

DeepSeek's unmodified `model.py`, `engram.py` and `kernel.py` on the RTX 5090: the logits, the dump points `model.py` exposes, and kernel-call records. They are REF's model-level golden standard (GOLDEN-CHECK compares REF against them).

### Layout

Each set directory uses REF's dump layout (the REF Epic's § Dumps, `ttiom.ref.dump`): `prefill/L{ll}.safetensors`, `prefill/top.safetensors`, `decode/{kk}/L{ll}.safetensors`, `decode/{kk}/top.safetensors` and `ids.json` (`{"prompt": [...], "decode": [...]}`, `n_decode` + 1 greedy ids, ties to the lowest id). `ttiom.ref.golden.read`, `ttiom.ref.dump.read` and `RefDump` read the files.

- Tensors drop B (B = 1) and keep `model.py`'s dtypes and the shapes of `ttiom.ref.points`.
- Metadata: DUMP's nine keys (`fixture` = the set path, `prompt`, `phase`, `step`, `start_pos`, `first_pos`, `layer`, `rounding` = `official`, `commit`) plus `source` = `golden`.
- With `last_n` = N, the prefill keeps the last N rows of the positional points (`first_pos` = T − N) and the head computes only those N rows; `C`/`Ctot`/window/state points stay whole.
- Where a file's positional points keep different rows (a rule plan, below), `first_pos` is the earliest first row of the file, and each point that starts later adds `first_pos.<point>`. Rows are always the last ones of the call.
- `calls/prefill/L{ll}/NNNN-<kernel>.safetensors` and `calls/decode/{kk}/L{ll}/...`: one file per `kernel.py` call, numbered in call order per layer. Tensors: the arguments by parameter name (`a`, `a_s`, `x`, `q`, `kv`, `topk_idxs`, `mixes`, ...), the outputs `out` or `out.0`, `out.1`, ...; an in-place call (`inplace=True`) has `before.x` and `after.x`. Weight operands are not copied: the metadata `weights` (JSON) names their checkpoint tensors (`b` = `layers.2.attn.wq_a.weight`, `b_s` = `...scale`). More metadata: `kernel`, `call`, `module` (the running submodule, e.g. `layers.2.attn.wq_a`) and `args` (JSON of the other arguments). The `sparse_attn` record is the grouped call (below).
- `manifest.json`: `set` (its path), the prompt (`name`, `n_tokens`, `n_decode`, `logits_only`, `cut`), `points` (every point some file holds), `layers`, `last_n` (null for a rule plan), `logits_rows`, `absent` (requested points without a site, with the reason), `derived` (derived points and how), `calls`, `max_seq_len`, `adaptations`, `deviations` (none), `allocator`, `prompts_sha256`, `wall_seconds`, `peak_gpu_bytes` and `provenance`. A small config's manifest holds its `config` and one such entry per prompt.
- `select` in the manifest (`l1-inject`'s; the other sets' manifests lack it): `{"prefill" | "decode": {"L00" … "L39" | "top": {point: first_pos, or null for C, Ctot, window and state points}}}`, from the files written. `decode` is step 0's; every step holds the same points. A point a layer lacks is not listed.

### Prompts and points

`ttiom_golden.sets.PLAN`, keyed by set name, the REF Epic's § Golden data. A set's `Plan` is uniform (its points at every layer, all 40, with one `last_n`) or made of `Rule`s: points at given layers (top points take none) with the last N prefill rows or every position, in given phases; where rules overlap, the most rows win. `Plan.prompt` names the prompts.json entry when it differs from the set's name. `ttiom-golden model --prompts` takes set names.

| Prompt | Points | `last_n` | Decode | Call records |
|---|---|---|---|---|
| `s1` | `all` | | 4 | |
| `s2` | `all` | | 4 | layers 0, 2, 14, 20, 39; prefill and decode step 0 |
| `m1` | `core` | | 4 | |
| `l1` | `core` + `indexer.candidates` (layer 20 only) | 64 | 4 | |
| `c1` | `all` | | 32 | |
| `c2` | `core` | | 32 | |
| `cs1` | `all` | | 32 | as `s2` |
| `cs2` | `core` | 256 | 32 | |
| `l1-inject` (prompt `l1`) | rules, below | | 32 | |
| `teacher-*` (the `logits_only` entries) | `logits` only, no layer file | | 0 | |

- `l1-inject`: `l1`'s 17,000 ids again with points at every position for long-context per-layer and injected tests (GOLDEN-EXTRA), captured with `--managed-memory` as `l1` was, ≈ 45 GB. Its prefill:

  | Layers | Rows | Points |
  |---|---|---|
  | all 40 | every position | `routed.out` (derived), `router.picks`, `router.weights`, `attn.topk` |
  | 1, 14 | every position | `in`, `engram.in`, `engram.hash`, `engram.rows`, `engram.kv`, `engram.gate` |
  | 2, 3, 8, 14, 20, 21, 24, 39 | every position | every `all` point except `attn.q`, `attn.o`, `attn.o_a`, `routed.h`, `routed.each`; C-row and `cache.*` points whole |
  | all 40 | last 1,024 | `core` |
  | top | last 1,024 | `logits`, `argmax`, `final.x`, `final.norm`; `ids` and `embed` at every position |

  Each decode step holds `all` at every layer, with `routed.out` derived. The last 64 prefill rows, the logits and the first 4 decode steps equal `l1`'s bitwise (same ids, kernels, allocator and `max_seq_len`).
- The teacher sets hold only `manifest.json`, `ids.json` (`decode` = the argmax at the last position) and `prefill/top.safetensors` with `logits` [1000, 129280] f32: the source of the Teacher rows (`ttiom-quality teacher`).
- `model/small/{noengram,engram}/`: `checkpoint/` (`ttiom.ref.testing.write_checkpoint(dir, config, seed=0)`; `noengram` is MODEL's acceptance config, `engram` adds Engram before layers 1 and 3), and prompts `r0`, `r1`: 300 ids, `torch.randint(0, vocab, (300,), generator=torch.Generator().manual_seed(i))`. Each is a prefill and 8 greedy decode steps, points `all`, every layer, call records in every layer and call.
- `ttiom-golden model` refuses to run unless every prompts.json entry is a set's prompt or flagged `logits_only`, and every set's prompt is in prompts.json. It also refuses, before it builds the model, a set whose estimated size (`sets.estimate_bytes`, from `ttiom.ref.points`) is over its plan's `budget`; only `l1-inject` has one, 60·10^9 bytes.

**Point map.** The sites are PORT-CHECKS's `ttiom.ref.testing.SITES` (module hooks, wrappers on the `kernel` functions `model.py` imported, a wrapper on `select_candidate_blocks`, and `torch.sigmoid` while `Engram.forward` runs). `ttiom_golden.capture.Capture` subclasses its `Recorder`, so the golden capture and REF's port-equivalence test record the same sites; a CPU test checks that the two give bitwise equal values.

**Absent points** (`testing.NO_SITE`), with no module, kernel or module-level-function boundary in `model.py`:

| Point | Why |
|---|---|
| `attn.stream` | `hc_post`'s result inside `Block.forward` (L988) |
| `router.scores` | the scores inside `Gate.forward` (L813-818) |
| `routed.out` | `y` inside `MoE.forward` before the shared expert is added (L902-905); derived in `l1-inject` (below) |
| `indexer.weights` | `weights_proj`'s output lacks the scale L556 applies inline |

**Derived `routed.out`** (`l1-inject` only, listed under `derived`): the fp32 sum of `routed.each` in ascending expert id of `router.picks`, from +0, as `MoE.forward`'s `y[idx] += …` (L896-901) adds them: the same IEEE adds, so it is exact on any device (`ttiom_golden.capture.routed_out`). The capture checks bf16(`routed.out` + `shared.out`) = `ffn.out` bitwise in every file that holds all three, before writing it; a test checks the derivation on all of `s2`.

Absent by layer: `indexer.score` and `indexer.candidates` exist only at the candidate source, layer 20, where `select_candidate_blocks` runs. The other index sources never call it, and layers 21–24 reuse layer 20's candidates, so the Epic's "`indexer.candidates` in layers 20–24" for `l1` is layer 20's file. A manifest's `absent` lists only the points with no site at all; its `points` and `layers` do not say which layers a point exists in (the files do; `ttiom.ref.points.layers` does too, except for `indexer.score`, which exists only at layer 20).

### Adaptations

Each manifest lists those it used. Only the head's can change a value, in the last bits; any other change to upstream code would be a deviation (none).

- `sparse_attn` runs in groups of 16 heads (`ttiom_golden.sparse_attn_grouped`, § Kernel sets), installed as `model.sparse_attn`.
- `l1-inject`'s head runs on its last 1,024 rows in 64-row chunks aligned to the end, so its last chunk is `l1`'s exact call (one 1,024-row call matched `l1`'s 64-row call in only ~7 % of the logits, GOLDEN-EXTRA's probe).
- The head runs with `full_logits=True`, on the last `logits_rows` positions when `last_n` is set: model.py's `full_logits` path, one fp32 `F.linear` over those rows. generate.py's head computes only the last row (M = 1), and cuBLAS's result for a row depends on M, so the prefill's last row of `logits` can differ from generate.py's in the last bits (about 95 % of the elements, by up to ~1e-5, in a probe at T = 16 to 1,000). `decode[0]` in `ids.json` is the argmax of this path, and the decode steps continue from it.
- The real model is layer-streamed (`ttiom_golden.stream.Streamed`): `Transformer.forward`'s loop, one `Block` at a time. All 40 Blocks and their caches live on the GPU; their parameters are placeholders until a call loads that layer's tensors (through convert.py's mapping with MP = 1, which renames nothing: `wo_a` dequantized as convert.py does, experts viewed as FP4) and frees them after it. Every call passes all layers in order (`shared_attn` hands data down).
- Routed Experts are loaded in a `Gate` hook, the picked ones only; `MoE.forward` skips the others.
- Engram rows are gathered on the host by byte range and dequantized by `ParallelEngramEmbedding.forward` itself, on a table of just those rows.
- `max_seq_len` = max(4,096, T + `n_decode` rounded up to 1,024): only cache sizes change. `temperature` = 0 (greedy).
- `NgramHashState` gets `ttiom.ref.tokenizer`'s adapter of HF `tokenizers` in place of transformers' `AutoTokenizer`.
- `--managed-memory`: torch allocates through `cudaMallocManaged` (`ttiom_golden.managed`, a pluggable allocator built with `nvcc`), so a prompt over the card's 32 GB spills to host RAM. Used only for the prompts whose manifests name it. `--cut` (the fallback) keeps the first 1,024·k ids that fit and records `cut`.

### Self-checks

`tools/golden/tests/test_gpu_selfchecks.py` (marked `gpu`, command in § Capturing), each model run in its own process:
- `small/engram`: the streamed driver equals `Transformer.forward` bitwise in every point and the logits, in the prefill and 2 decode steps; the gathered Engram rows equal the full table;
- determinism: `s1` with 4 decode steps, captured twice, gives identical files: every tensor's bytes and every metadata entry (safetensors writes metadata keys in a per-process hash order, so the files' bytes differ);
- managed memory: the `s2` prefill (with its call records) is identical in the same sense under both allocators.

The GPU-free tests check the same driver and capture on the CPU with REF's kernel shim, against `ttiom.ref.testing.DeepSeekReference.points(SITES)`.

`tools/golden/tests/test_gpu_trace.py` (marked `gpu`, through `scripts/golden`, from a clean commit) checks the trace driver against these sets (§ Routing traces).

`python/tests/ref/test_golden_model_format.py` checks the captured sets from their headers: metadata, required points, shapes, the teacher layout, `s2`'s argmax chain and stream continuity, and `l1-inject`'s table, rows and `first_pos`. Its tests marked `model` read `l1-inject`'s values (GBs): the derived `routed.out`, the equality with `l1`, the candidate filter beyond 16,384 positions and stream continuity at every position.

## Calibration Sets

The documents the Usage Profile and the quantizers calibrate on (`ttiom.ref.calibration`; the original rules: `.cswd/issues/002-ENGINE/PROFILE/spec.md` § Calibration Set). Each set is `ids.u32`, `documents.jsonl` and `calibration.json` (`calibration.load` reads either), with its pinned downloads in `sources/`.

| Set | Sources file | Tokens | Model |
|---|---|---|---|
| `$TTIOM_DATA_DIR/calibration/` | `python/src/ttiom/ref/calibration_sources.json` | 1.75–1.85M: code, chat, agent, multilingual, math, long | DeepSeek: `tokenizer.json`, `encode_messages`, BOS |
| `$TTIOM_DATA_DIR/calibration-qwen4/` | `python/src/ttiom/ref/calibration_sources_qwen4.json` (`"model": "qwen4"`) | 2.11–2.21M: DeepSeek's six sources and pins, then `coding-session` (Open-SWE-Traces' claudecode shard 0, 360,000 tokens, documents ≤ 32,768) | Qwen: the shipped encoder (chat at effort off, thinking at xhigh), raw text with no BOS and no control ids |

```sh
# DeepSeek's: the defaults
uv run --project python ttiom-ref profile fetch
uv run --project python ttiom-ref profile check
# Qwen's: seed the cache with hard links (only the 389 MB claudecode parquet downloads)
mkdir -p $TTIOM_DATA_DIR/calibration-qwen4
cp -al $TTIOM_DATA_DIR/calibration/sources $TTIOM_DATA_DIR/calibration-qwen4/sources
cp -al $TTIOM_DATA_DIR/teacher-qwen4/sources/nvidia $TTIOM_DATA_DIR/calibration-qwen4/sources/
uv run --project python ttiom-ref profile fetch --sources python/src/ttiom/ref/calibration_sources_qwen4.json
uv run --project python ttiom-ref profile check --dir $TTIOM_DATA_DIR/calibration-qwen4   # the Model from calibration.json
```

- `fetch` (CPU only) samples deterministically: a rerun gives byte-identical `ids.u32` and `documents.jsonl`, and `calibration.json` equal but for `commit` and `dirty` (the opt-in tests of `python/tests/ref/test_calibration_qwen.py` rerun both sets). Budgets: ≤ 60 min, ≤ 16 GB, writes ≤ 20 MB besides the download; measured 2026-12-06 with a warm cache: Qwen 27 s and 6.3 GB peak RSS, DeepSeek 22 s and 5.8 GB.
- `profile trace`, `build`, `compare` and `all` work on DeepSeek's set only and refuse Qwen's (exit 1).
- Overlap with the Teacher, by token 13-grams:
  - DeepSeek: any 13-gram shared with the five Teacher texts (tokenized raw) drops a document.
  - Qwen: the reference grams are the five Teacher texts' (tokenized as `qwen4.ids.json`) and the long sample's (`long.ids.json`, checked against `qwen4-long.json`). Every coding session shares the chat template and the SWE-rebench task boilerplate with the long sample, so grams of a template stoplist are exempt: the 13-grams in ≥ 3 of 400 reference sessions (the first 200 kept rows of the long sample's opencode file outside its repository, and of the claudecode file, in seed order, rendered at xhigh and cut to 32,768). The 200 claudecode rows are never documents (`drops.reference`). Any other shared 13-gram drops a document; the tokens the exempt grams cover stay ≤ 5 % of the set (`overlap.exempt`), and `check` rebuilds the stoplist from the pin-checked files in `sources/` (a missing or changed file is a problem; `check` never downloads) and compares its sha256.

## Routing traces

`ttiom-golden trace` records only the Gate's `router.picks` and `router.weights` of `model.py` layer-streamed, into routing traces (`docs/formats.md` § Routing trace), for the Usage Profile. `ttiom-ref profile trace --source golden` (PROFILE/PIPELINE) runs it once per batch, each under its own `ram` and `gpu` locks, and stages the run in `$TTIOM_DATA_DIR/staging/traces/calibration/`.

- `trace --batch FILE --out NNNN.trace [--layers N] [--managed-memory]`: the batch file is `{"batch", "layers", "documents": [{"session", "ids", "decode"}]}`. Its documents (several B = 1 prefills, teacher-forced; the `decode` spans only label records) run in one pass over the checkpoint. `layers`, when given, must equal `--layers` (default 40). Managed memory is used when the longest document has more than 12,288 tokens, or with `--managed-memory`.
- `trace --prompt NAME --out OUT.trace`: one golden prompt as session 0, prefill only.
- Writes `OUT.trace.tmp` (`ttiom.ref.traces.TraceWriter`, writer `ttiom-golden trace`), then the sidecar `OUT.json` (through `.tmp`), then renames the trace. A batch is complete when `OUT.trace` exists: an existing one is refused before CUDA is touched, and a leftover `.tmp` or a sidecar without its trace is replaced. Exit 1 on a refusal (also for a malformed batch or uncommitted changes, before any GPU work), 3 when the GPU runs out of memory, with nothing written.
- The sidecar: `batch` (null for `--prompt`), `layers`, `documents` (`session`, `tokens`), `tokens`, `wall_s` (from the process start to the trace written and hashed), `build_s` (to the model built), `load_s` (reading weights), `tokens_per_s`, `peak_gpu_bytes`, `allocator`, `max_seq_len`, `adaptations`, `trace_sha256`, `provenance`.
- `trace --finish STAGING --set traces/calibration` (CPU only) checks, before anything moves, that every `batches/NNNN.json` has its `NNNN.trace` and `NNNN.json` and nothing else is a trace or `*.tmp`; each `trace_sha256`; `layers` 40 (fast runs are never finished); one clean `ttiom_commit`, `uv_lock_sha256` and `upstream_sha256` for all; `index.json`; no existing set; STAGING outside `refdata/` on its filesystem. It writes `manifest.json` (`set`, the shared `provenance` with `utc_first` and `utc_last`, `layers`, per batch its file, sessions, tokens, `wall_s`, `build_s`, `peak_gpu_bytes` and `allocator`, total `tokens` and `wall_s`, `adaptations`, `index`), renames STAGING to `refdata/traces/calibration/` and makes it read-only (`store.adopt`). An interrupted finish completes on a rerun.

**Adaptations** of the trace driver (`ttiom_golden.trace`), on top of the model sets' (§ Model sets › Adaptations), none of which changes a value:
- layer-major: layer i runs for every document of the batch, then layer i + 1. Between layers each document keeps its `h`, `pre_mix`, Engram hashes and `model.py`'s `shared_attn` fields (`topk_idxs`, `candidates`, and copies of the source caches' rows that `compress_kv` and `index_k` alias), restored before its next layer;
- a layer's Routed Experts are loaded once per batch, the union of its documents' picks;
- the pass stops after the last layer's Gate: that layer's Routed Experts, the final norm and the head never run;
- `max_seq_len` from the longest document (cache sizes only).

`test_gpu_trace.py` checks `c1` alone, and one batch of `s2`, `c1`, the first 6,000 ids of `l1` and `m1` (`max_seq_len` 6,144), bitwise against their sets' `router.picks` and `router.weights`, and prints the sidecar's timings. It skips when `tools/golden/uv.lock` differs from the sets'. The GPU-free tests (`test_trace.py`) check the driver against `Streamed.forward` on the CPU with REF's kernel shim.

### Qwen's routing traces (the Teacher)

`ttiom-ref profile trace --calibration $TTIOM_DATA_DIR/calibration-qwen4` (`--source teacher`, Qwen's only one) traces the fp32 Teacher's router over Qwen's Calibration Set, for `data/usage-profile-qwen4/usage-profile.shipped`. It is not refdata: the full run writes in place to `$TTIOM_DATA_DIR/traces/calibration-qwen4/` (`manifest.json` last; a rerun skips finished batches, and one with a manifest has nothing to do), and there is no reference profile to compare with.

- Each batch is one `scripts/qwen4-teacher trace --batch FILE --out NNNN.trace [--layers N] [--chunk 2048]` under the `ram` lock, then the `gpu` lock, then `timeout` (2,700 s). The batch file and its documents are golden's; every document is prefilled in calls of at most `--chunk` tokens. Forward hooks on each layer's router record the picks as a softmax in fp32, a stable descending sort (ties go to the lower expert id), the first 8, and weights renormalized to sum 1. The sidecar counts `ties_order_rows` (rows whose order differs from HF's `router_indices`) and `ties_set_rows` (rows whose set differs; only these change the profile). Trace header: writer `ttiom.ref teacher`, model `Qwen4-35B-A3B`, 256 experts, k 8.
- The sidecar: `batch`, `layers`, `documents`, `tokens`, `wall_s`, `load_s`, `forward_s`, `tokens_per_s`, `forward_tokens_per_s`, `chunk`, `peak_gpu_bytes`, `peak_host_bytes`, the two tie counts, `trace_sha256`, `provenance`.
- Cost (QWEN-RUNS/USAGE-PROFILE runs-log.md, smoke run of 60,000 tokens): the Teacher's load is ~110–135 s per batch. The forward is ~3.0 s per call whatever its length, because every call streams each layer's bf16 experts to the GPU. Peak host is 109 GB, peak GPU 16.6 GB.
- The full run (2026-12-11, QWEN-RUNS/USAGE-PROFILE runs-log.md § step 6; budget ~3 h of lock time, the user's decision over the Spec's 2 h): 12 batches, 2,145,274 tokens in 2,787 calls, **9,064 s ≈ 2.52 h of lock time** (9,847 s elapsed), 4.14 GB written, tie rows 1,296 in order and 0 as sets; a rerun of batch 0011 is byte-identical. The batch rule (`models.py`: 900 s from 135 s fixed and 250 tok/s) is per token, but the cost is per call: batches of many short documents took up to 1,327 s and those of long ones down to 323 s (0.4–1.5 × 900 s), all within the 2,700 s timeout. A per-call rule would fit better if the run is repeated.
- `profile build` builds the 40 × 256, k 8 profile from the full run (default out `data/usage-profile-qwen4/usage-profile.shipped`, only from the full-run traces with `manifest.json`). `profile compare` refuses Qwen's set, and `profile all` ends after the build.

## Accuracy assessment

How a later Issue judges an implementation (a device path, a quantized format, a C++ port) against `refdata`. REF, CPU `ttiom.ref`, is itself measured against the same sets (§ Noise floor): an implementation is judged against REF's own gap to the GPU, not against zero.

### Which set answers which question

| Question | Set | How |
|---|---|---|
| Is one kernel right? | `kernels/*` | the case's inputs through the kernel; bitwise for the roundings, the bounds of `python/tests/ref/test_golden_kernels.py` for the others |
| Is one layer right? | `model/real/s2`, `cs1` (every point, every layer), `small/*` | `per-layer` (each layer on the golden input) or `chain` (each point on the golden value of the previous one) |
| Is a kernel inside a layer right? | the call records of `s2`, `cs1` (layers 0, 2, 14, 20, 39; prefill and decode step 0) and `small/*` (every call) | `replay_calls` |
| Is the model right end to end? | `s1`, `s2`, `c1`, `c2`, `cs1`, `cs2` | `forced`: KL and top-1 of the logits with the golden top-k choices; `free` for the drift |
| Long-context coding | `cs1` (3,800 ids), `cs2` (15,217 ids, `core` points of the last 256 rows), `c1`, `c2` (code, 2,000 ids, 32 decode steps) | `forced` |
| Long prompts | `m1`, `l1` (`core`, `l1`: last 64 rows), `l1-inject` (17,000 ids, every position at layers 2, 3, 8, 14, 20, 21, 24 and 39) | device runs; `per-layer` and injected tests on `l1-inject` (GOLDEN-EXTRA). REF needs hours of CPU for them |
| The Teacher's quality segments | `teacher-*` (prefill logits only) | `ttiom-quality teacher` writes the Teacher rows from them into `$TTIOM_DATA_DIR/teacher/` |

### The modes

The comparison hook is registered before any forcing, so every mode measures the implementation's own value at each point, then hands on what the mode says. Decode always feeds the golden ids (`ids.json`'s `decode`).

| Mode | Replaced by the golden value | Measures |
|---|---|---|
| `free` | nothing | the drift of a free run |
| `forced` | `attn.topk`, `router.picks` | the arithmetic of the whole model on the GPU's discrete choices |
| `per-layer` | `forced` plus each layer's input: `in` (at Engram layers `engram.in`, the Engram step's input), `attn.pre_mix` (the previous Block's ffn pre mix, half of a layer's input), and at each KV source `cache.compress_kv` and `cache.index_k`, after that layer: the source runs on its own compressor, the later layers on the golden shared KV | one layer on the golden input |
| `chain` | every captured point, after its comparison | the ops between two captured points |

Why `forced` and `free` cannot have tight bounds: every FP8/FP4 activation rounding turns a last-bit difference into a whole code step near a rounding boundary, and the differences grow layer by layer. REF against REF with one fp32 summation-order change in its GEMM gives the same size of gap as REF against the GPU (planning probes of GOLDEN-CHECK). Only `chain` and `per-layer` isolate an implementation's error from this amplification.

### The tools

```python
from ttiom.ref import golden

info = golden.golden_prompt("cs1")                 # or "small/engram/r0": ids, decode, n_tokens, last_n, points, path
golden.load("cs1", "decode", 20, step=3)           # one dump file as {point: tensor}; layer "top" for the head
golden.kl(golden_logits, other_logits)             # per position, float64, KL(golden || other)
golden.top1_agreement(a, b)
golden.topk_sets_equal_modulo_ties(golden_idx, other_idx, other_scores)
forcing = golden.TeacherForcing(model, "cs1", points=("attn.topk", "router.picks"), inputs=False); ...; forcing.close()
report = golden.compare(model, "cs1", "forced")    # the JSON report; golden.failures(report), golden.BOUNDS
golden.replay_calls("s2", "prefill", 14)           # the layer's kernel-call records rerun through ttiom.ref.kernels
```

- `ttiom-ref golden-compare --prompt P --mode M [--decode N] [--json OUT]` runs `compare` on REF and prints the summary and the first failure (exit 1). A small prompt runs on its set's own `checkpoint/`.
- `compare` takes any object with REF's `Model` hook interface (`add_hook`, `prefill`, `decode`, `args`, `source`). A device path that cannot run hooks compares through its own dumps: C++ reads the same files with `ttiom::test::RefDump`, and the metrics are the ones above.
- A report holds per position the KL and top-1; per (phase/step, layer, point) the rel. L2, max abs and identical fraction of float points (over the entries finite in both, with `nonfinite_equal`), the equality of `ids`, `engram.hash` and `argmax`, and for the set points `rows`, `unequal`, `untied` and the `gaps` of the untied rows; `sets` sums them per layer; `missing` lists golden points the model never fired.
- Under `last_n` (`cs2`, `l1`) only the stored rows are compared and forced; the logits are compared on `logits_rows` and the decode steps.

### Top-k choices: sets modulo ties

`attn.topk`, `router.picks` and `indexer.candidates` are choices, compared as sets of valid indices (−1 dropped): two rows agree when the sets are equal, or have the same size k and every index in their symmetric difference scores exactly the k-th largest score. The order inside a row is not compared, but forcing hands on the golden order, since `sparse_attn`'s online softmax depends on it.

The scores are the model's own, as the choice saw them: `router.scores` + `ffn.gate.bias` for `router.picks` (golden has no `router.scores`); for `attn.topk`, the window columns must be equal and the compressed ones, minus the window offset (T in the prefill, `window_size` in decode), are judged on the `indexer.score` of the layer's index source; for `indexer.candidates`, the block maxima of `indexer.score` with the query's newest block pinned, as `select_candidate_blocks` ranks them. `gaps` tells how far from a tie an untied row is: the largest |score − k-th score| of a differing index, relative to the row's largest |score|.

Ties are exact for `router.picks` and `indexer.candidates`, and for `attn.topk` where its index source's scores are the forced golden ones (layer 20, the only layer with a golden `indexer.score`, in `chain`). Elsewhere (layers 2, 8, 14, 24, 28, 32, 36 and the layers that reuse them, and layer 20 when not forced) the model's own bf16 scores decide, and they differ from the GPU's by about 3e-3 (rel. L2): there a differing `attn.topk` index ties when its score is within `golden.TIE_TOL` = 1e-2 of the row's largest |score| from the k-th score (`tie_tol` in the report; user's decision of 2026-11-02). Measured on the small sets in `chain`, the gaps of the rows exact ties do not explain are at most 4.4e-3.

### Noise floor

REF's measured gap to the GPU, `reports/ref-0ebe2be93af7ceb32af461234dfa48ce35aa7a24/` (REF's `python/src/ttiom/ref` tree `721551cd`, the manifest's `ref_tree`; CPU torch 2.15.0, official rounding; one JSON per run, with every point, layer and position). Bounds are the user's decisions of 2026-11-02 (`golden.bound`: `BOUNDS`, less `REPORTED_ONLY`); runs without a bound are measurements only. The coding sessions' `forced` runs are reported only: their gap is far over the short prompts' bound with every layer within its own (below). The run commit is kept by the git tag `refdata/reports-0ebe2be`. Each report's `bound` and `failures`, and the manifest's per-run `bound` and `pass` (null for a run that is reported only), come from `ttiom.ref.golden` at the manifest's `bounds_tree` (`4aec6757`), which re-evaluated the stored reports without a rerun; where the run commit's own bounds judged otherwise (`per-layer` `cs1`, L14 `out` over 5e-3, with that layer's call replay; `forced` `cs1` and `cs2`), the report keeps that verdict as `failures_at_run`.

End to end, real model (KL(golden‖REF) and top-1 over every position with golden logits; the decode steps are fed the golden ids):

| Mode | Prompt | Positions | Mean KL, prefill / decode | Max KL | Top-1, prefill / decode | Bound: mean KL ≤ 0.05, top-1 ≥ 85 % | Wall | Peak RssAnon |
|---|---|---|---|---|---|---|---|---|
| `forced` | `s1` | 16 + 4 | 1.3e-2 / 2.8e-2 | 0.10 | 93.8 % / 100 % | met | 316 s | 18.8 GB |
| `forced` | `s2` | 200 + 4 | 6.2e-3 / 1.9e-2 | 0.12 | 97.0 % / 100 % | met | 935 s | 30.9 GB |
| `forced` | `c1` | 2,000 + 32 | 4.2e-3 / 8.4e-5 | 0.60 | 98.8 % / 100 % | met | 2,475 s | 35.6 GB |
| `forced` | `c2` | 2,000 + 32 | 6.7e-3 / 6.9e-6 | 0.95 | 98.6 % / 100 % | met | 2,349 s | 28.0 GB |
| `forced` | `cs1` | 3,800 + 32 | 0.32 / 5.3e-3 | 17 | 83.4 % / 96.9 % | reported only (0.32, 83.5 %) | 3,055 s | 35.9 GB |
| `forced` | `cs2` | 256 + 32 | 1.3 / 4.1e-3 | 13 | 58.2 % / 96.9 % | reported only (1.18, 62.5 %) | 3,003 s | 34.5 GB |
| `free` | `s2` | 200 + 4 | 1.8e-2 / 7.5e-3 | 0.45 | 96.0 % / 100 % | — | 930 s | 25.7 GB |
| `free` | `cs1` | 3,800 + 32 | 0.81 / 1.1e-2 | 20 | 73.9 % / 96.9 % | — | 3,073 s | 37.0 GB |
| self-gap: REF against REF′ (GEMM K summed in two fp32 halves), both `forced` | `cs1` | 3,800 | 0.32 (median 2.2e-2) | 11.5 | 82.9 % | reported only: noise | 1,890 s + 1,887 s | 23.1 GB |

- The coding sessions' prefills are far from the GPU although every layer is close (below). The gap is spread over the whole prefill (`cs1`: median KL 2.4e-2, 332 of 3,800 positions over 1), not at a few positions, and the hidden states are no further from golden than in decode, where KL stays at 5e-3 (`out` rel. L2 about 0.1 from layer 12 on, in both). The self-gap row settles it: a last-bit change in REF's own GEMMs moves `cs1`'s forced logits as far from REF (mean KL 0.317, median 2.2e-2, 330 positions over 1, top-1 82.9 %) as REF is from the GPU (0.319, 2.4e-2, 332, 83.4 %), so the gap is noise that this prompt amplifies, not a defect (GOLDEN-CHECK `research/cs1-self-gap.md`). `cs2` also keeps REF's own top-k in its first 14,961 rows (only the last 256 have golden choices), so the attention of the compared rows sees a drifted cache.
- `forced` `out` grows from 2–6e-3 at layer 0 to 0.3 at layer 39 on every real prompt (0.5 for `cs2`).

One layer at a time, prefill (`per-layer`: bound `out` ≤ 1e-2, other points ≤ 5e-2; `chain`: every point ≤ 5e-3, sets modulo ties):

| Mode | Prompt | `out`, max (layer) | Worst other points | Logits | Bound |
|---|---|---|---|---|---|
| `per-layer` | `s2` | 2.0e-3 (L0) | `shared.out` 3.7e-2, `attn.out` 3.6e-2 (L20) | mean KL 1.2e-5, top-1 99.5 % | met |
| `per-layer` | `cs1` | 5.6e-3 (L14); L0–L13 2.4–5.0e-3, L15–L39 ≤ 2.4e-3 | `shared.out` 4.2e-2, `attn.out` 3.9e-2 (L20) | mean KL 2.9e-4, top-1 99.4 % | met |
| `chain` | `s2` | 0 | `attn.latent` 2.3e-3 (L20), `indexer.score` 2.1e-3 (L20) | mean KL 1e-11 | met |
| `chain` | `cs1` | 0 | `attn.latent` 2.3e-3 (L20), `indexer.k` 1.1e-3 (L2) | mean KL 4e-12 | met |

- Within a layer the gap grows at each activation rounding: `cs1` L14, from inputs 3e-6 away, `attn.o` 5.8e-4, FP8, `attn.o_a` 4.4e-3, FP8, `attn.out` 1.0e-2, and `shared.out` 2.6e-2. The kernel-call records of L14 (and of L20 and L39 of `s2`) replay within the kernel sets' bounds (worst rel. L2 9.2e-5, `act_quant` bitwise): the gap is not inside a kernel.
- Layer 20 is the noisiest point source: its compressor (ratio 1) is a bf16 `F.linear`, `attn.latent` differs by 2.3e-3, and FP4 rounding makes `attn.compress_kv` 2.0e-2. Layers 21–39 attend over it, which is why `per-layer` forces the shared KV.

Top-k choices, REF's own against golden (rows whose sets differ / of those, not explained by ties):

| Run | `attn.topk` | `router.picks` | `indexer.candidates` |
|---|---|---|---|
| `chain` `s2` / `cs1` | 0 / 0; 70,402 / 0 of 152,000 (all within `TIE_TOL`) | 7 / 0; 14 / 0 | 0 |
| `per-layer` `s2` / `cs1` | 0; 77,038 / 7,020 of 152,000 | 39 / 33 of 8,000; 1,521 / 1,509 of 152,000 | 0 |
| `forced` `s1`, `s2` | 0 | 21 %, 22 % of the rows | 0 |
| `forced` `c1`, `c2`, `cs1` | 59 %, 59 %, 76 % of the rows | 30 %, 29 %, 45 % | 0 |

Small configs (`model/small`, 5 layers with random weights, prefill of 300 and 8 decode steps; each run takes 3–6 s):

| Prompt | `chain`: worst point | `chain`: sets | `forced`: mean KL, top-1 | `free`: mean KL, top-1 |
|---|---|---|---|---|
| `noengram/r0` | `indexer.score` 3.3e-3 | `attn.topk` 59 differing rows, all ties | 2.9e-3, 79.2 % | 3.7e-2, 66.2 % |
| `noengram/r1` | `indexer.score` 3.4e-3 | 52, all ties | 2.4e-3, 85.1 % | 2.8e-2, 73.7 % |
| `engram/r0` | `indexer.score` 3.4e-3 | 59, all ties | 2.9e-3, 78.6 % | 3.3e-2, 70.8 % |
| `engram/r1` | `indexer.score` 3.4e-3 | 61, all ties | 2.3e-3, 84.4 % | 3.3e-2, 68.8 % |

The random-weight configs amplify a last-bit difference about ×10 per layer, so their `forced` and `free` numbers say little about the real model; their `chain` runs (`python/tests/ref/test_golden_small.py`, `long`: `ctest --test-dir build -R '^pytest_long$'`) are exact except for the bf16 score points.

### Adding a golden set (while the RTX 5090 exists)

- Add the prompt to `model/prompts.json` (`tools/golden/src/ttiom_golden/prompts.py`, `scripts/golden prompts --force`) and its plan to `ttiom_golden.sets.PLAN`, commit, then `scripts/golden model --prompts <name>` under the `ram` and `gpu` locks (§ Capturing). Existing sets are skipped; the capture writes `<set>.tmp/`, renames it, makes it read-only and adds its files to `SHA256SUMS`. `scripts/golden verify` checks the whole tree.
- Budget: 500 GB for `refdata/`; 184 GB are in use with `l1-inject` and the reports. `du -sb $TTIOM_DATA_DIR/refdata` is the current use. An `all`-points set costs 15–20 MB per prompt id over 40 layers (`cs1`: 74 GB for 3,800 ids and 32 decode steps), a `core` set about a third of that (`c2`: 9 GB for 2,000 ids).
- A new REF comparison: run `compare` (or `python/tests/ref/test_golden_real.py`) from a clean commit, then `scripts/golden reports <dir>` publishes it as a new `reports/ref-<commit>/`; earlier reports stay.

### After v1, when the RTX card is gone

Everything here keeps working on the CPU: reading the sets, the metrics, `compare`, `replay_calls`, the reports and `verify`. Only new captures (`kernels`, `small`, `model`, `--check`, the GPU self-checks) need the card. The sets cannot be regenerated: back them up.

## Golden first

A CPU REF run of the real model takes hours, and this data cannot change, so tests compare against the golden sets:

- Device and host tests read the golden sets: `ttiom.ref.golden` in Python, `ttiom::test::RefDump` in C++.
- A test runs CPU REF only for what the data cannot hold: other weights (REF-ISTA's ISTA weights), PRECISION's format emulation, and work after v1.
- CPU REF's fixtures `fast`, `full` and `long` are not rebuilt for v1; `ttiom-ref fixtures` stays as the path for v2. `rounding` is rebuilt alone, in seconds, when ROUNDING extends it.
- REF on ISTA's IQ2_XS GGUF (`--source ista`, `ttiom.ref.ista`) builds `$TTIOM_DATA_DIR/ref/ista/`: `ista-rows` (REF-ISTA's Teacher rows in both roundings, their KL to the Teacher, and llama.cpp KL base files; `ttiom-ref ista-crosscheck` adds `crosscheck.json`, llama-perplexity on the same weights, on ISTA's llama.cpp-layout copy, given as `--model`) and `ista-experts` (the Host Variant expert FFNs on the golden `ffn.x` and router picks, plain and with Q8_K activations, for HOSTEXP and MOE). Both take hours; any change under `python/src/ttiom/ref/` makes them stale.

### Which set tests which part

| Part | Golden source |
|---|---|
| rounding | `kernels/rounding` and the `calls/` records |
| GEMMs | `kernels/gemm` and `calls/` |
| `sparse_attn` | `kernels/sparse_attn` and `calls/` |
| Sinkhorn and mixes | `kernels/sinkhorn` and the mix points |
| attention, compressor, indexer, router, Shared and Routed Experts, Engram, caches, head | the `all` sets `s1`, `s2`, `c1`, `cs1` |
| chained end-to-end runs | every prompt |
| long context | `l1-inject`, `l1`, `cs2` |
| Teacher | `teacher-*` |

The sets are described in § Kernel sets and § Model sets.

### Points the sets lack

- `routed.out`: the fp32 sum of `routed.each` in ascending expert id, from +0, bitwise on any device (§ Model sets, "Derived `routed.out`").
- `attn.stream`: `hc_post(attn.out, in, attn.mix.post, attn.mix.comb)` in bf16 (`ttiom.ref.model.hc_post`, `Block.hc_post` L971-975); `in` is the stream after the Engram step at Engram layers.
- `router.scores`, and `indexer.score` outside layer 20: the tie rule takes the scores of the implementation under test (§ Top-k choices).

The full list of absent points is § Model sets, "Absent points".

### Device bounds

A device bound is set by REF's measured gap to the GPU, never against zero. REF's number for the same prompt, mode and phase comes from `refdata/reports/` (§ Noise floor), and a device test prints it beside the device's.

- Per layer, with the golden inputs fed (`per-layer`'s forcing, § The modes): block `out` rel. L2 ≤ 8.8e-2 (user, 2026-11-06: 1.25 × the worst a run measures, rounded up): the worst is 7.03e-2, `l1-inject` L39 decode at ~17,000 positions (DENSE/STACK; its Shared Expert output is 1.3e-1 there); on `s2` and `c1` the worst is 4.35e-2 (`c1` L15 decode), and the block's `out` follows the device's streams after the attention's `hc_post` (ATTN: 2.85e-2 at `s2` L0 decode). REF itself meets 1e-2 (REF's worst: 5.6e-3, `cs1` L14).
- Chained end to end (`forced`), on the same prompt and phase as REF's number:
  - mean KL ≤ max(0.05, 2 × REF's mean KL);
  - top-1 disagreement ≤ max(15 %, 2 × REF's disagreement), i.e. top-1 ≥ min(85 %, 1 − 2 × (1 − REF's top-1)).

The top-1 floors this gives for the prefill (§ Noise floor):

| Prompt | REF's top-1 | Device floor |
|---|---|---|
| `s1`, `s2`, `c1`, `c2` | 93.8–98.8 % | 85 % |
| `cs1` | 83.4 % | 66.8 % |
| `cs2` | 58.2 % | 16.4 % |

In decode every prompt's REF top-1 is ≥ 96.9 %, so the floor is 85 %. On the coding sessions the chained bounds catch only gross bugs; the per-layer bound is the precise check.
