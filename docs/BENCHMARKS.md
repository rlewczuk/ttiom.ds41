# Benchmarks

Measured results of the current engine and how to reproduce them. How to read the tools' output in detail, and the studies behind the defaults: `docs/PERF.md`. Why the numbers are what they are: `docs/EXPERT-PLACEMENT.md`.

## Setup

- AMD Ryzen 9 9950X (16 cores), 186 GiB of RAM, no swap, one Blackhole p150a on PCIe 4.0 x4, the Model Directory on one Intel 660p (1.29 GB/s calibrated).
- Memory caps (`memory.cap_mib`) are the engine's whole host-memory budget, enforced by a cgroup, **not RAM sizes**: a machine with that much RAM runs at a smaller cap (README § Sizing). "8 cores" pins the engine to one CCD.
- Unless noted: 1 Session, 8,192-token prompt, 256 decode steps, cold page cache, quiet machine, `placement.profile.read_only=true`, an already loaded Host Cache, the defaults of `docs/engine.md` § Hardware defaults. Decode is the median of three runs (a range when shown).
- Quality is EVAL `default`: KL and top-1 agreement against the Model's Teacher over 4,995 teacher-forced positions of its Teacher set. DeepSeek: the Teacher rows of `data/teacher/set.ids.json`; noise between runs of one configuration ≈ 0.002 KL. Qwen: the fp32 Teacher (HF transformers) on `data/teacher/qwen4.ids.json`, paired against CEILING's four-part ceiling at ceiling precision (§ Qwen quality).
- Engine builds `aae06b6` and `15b950a` (2026-11-25 to 27), tt-metal `ttiom/main`. The Prompt Cache landed later; § Prompt Cache gives its cost. The matrix has not been rerun since; the bold cells, quality, 32 Sessions and the Prompt Cache's restore were rerun A-B-B-A across the Model seams (§ Rerun after the Model seams), and the rows below keep their builds.

## Speed and quality by configuration

| cores | cap | Host Form | decode tok/s (range) | prefill tok/s | TTFT s | KL | top-1 | Hot / Host / Offline picks | stall ms/step |
|--:|--:|:--|:--|--:|--:|--:|--:|:--|--:|
| 8 | 64 GiB | iq2_xs | 4.59 (4.55–4.60) | 64.2 | 128 | 0.0902 | 88.5 % | 8 / 84 / 8.0 % | 133 |
| 8 | 64 GiB | mxfp4 | 1.43 (1.43–1.44) | 58.6 | 140 | 0.0249 | 94.3 % | 6 / 74 / 19.6 % | 657 |
| 8 | 128 GiB | iq2_xs | 8.60 (8.59–8.61) | 65.1 | 126 | 0.0926 | 88.5 % | 9 / 91 / 0.4 % | 6 |
| 8 | 128 GiB | **mxfp4** | 2.91 (2.84–2.92) | 80.0 | 102 | 0.0266 | 93.7 % | 7 / 86 / 7.2 % | 240 |
| 8 | 160 GiB | **iq2_xs** | 9.87 (9.80–9.92) | 83.4 | 98 | 0.0804 | 89.6 % | 38 / 62 / 0 % | 0 |
| 8 | 160 GiB | mxfp4 | 3.73 (3.70–3.74) | 98.5 | 83 | 0.0234 | 94.5 % | 8 / 88 / 4.5 % | 149 |
| 8 | 173 GiB | mxfp4 | 4.17 (4.13–4.28) | | | | | Offline 3.6 % | 119 |
| 16 | 64 GiB | iq2_xs | 4.62 (4.60–4.62) | 122.7 | 67 | | | 8 / 85 / 7.9 % | 132 |
| 16 | 64 GiB | mxfp4 | 1.46 (1.45–1.46) | 59.0 | 139 | 0.0251 | 94.5 % | 6 / 75 / 18.4 % | 620 |
| 16 | 128 GiB | iq2_xs | 8.85 | 135.6 | 60 | | | | |
| 16 | 128 GiB | **mxfp4** | 2.92 | 80.2 | 102 | | | | |
| 16 | 160 GiB | iq2_xs | 9.87 (9.87–9.90) | 173.3 | 47 | 0.0813 | | 35 / 65 / 0 % | 0 |
| 16 | 160 GiB | **mxfp4** | 3.72 (3.69–3.79) | 101.7 | 81 | | | 8 / 88 / 4.3 % | 143 |

- Bold: the Host Form the hardware table picks. MXFP4 (lossless) fails no quality gate; IQ2_XS passes the gate (KL ≤ 0.0808) only at 8 cores and 160 GiB, narrowly.
- The 8-core, 173 GiB row (MXFP4) has an unlocked Host Cache and leaves ≈ 7.5 GiB of RAM free: an otherwise idle machine only. The 16-core 128 GiB rows are one run each. IQ2_XS at 16 cores and 160 GiB: median KL of four runs (0.0804–0.0820).
- 64 GiB caps are not a target configuration.
- The cap was honoured in every run: no OOM kill, peak RSS ≤ 0.982 × cap.

### Rerun after the Model seams

The refactor that made the engine's Model a seam (`007-QWEN4-35B/SEAMS`) against the build before it, 2026-12-08/09: build A `659ba98` (main before the first SEAMS merge), build B `5ff2c78` (main after every other SEAMS leaf), both clean, tt-metal `670c211f1e`, Model Directory `ds-41-flash-1017-pack2`. Method: `ttiom-eval abba`, one round (A, B, B, A, one fresh engine each) per invocation, `--cold`, `placement.profile.read_only=true`, the Host Form set (cache-restore: the hardware row's MXFP4), every engine in its own memory-capped scope. A round with a run ending at load1 ≥ 16 does not count; at 16 cores, where the engine's own threads hold load1 near 16, the limit is 17 when no other job ran in the jobs' memory slice and no build ran during the run (user's rule, 2026-12-09). Speed: two counted rounds per cell; r per round = (B₁ + B₂) ÷ (A₁ + A₂), gain = median r − 1, noise = the largest same-arm spread; a cell passes when gain ≥ −noise. An abba slot is one run per arm, so these means are not the table's medians of three.

| cores | cap | Host Form | decode tok/s A → B | gain (noise) | prefill tok/s A → B | gain (noise) | verdict |
|--:|--:|:--|:--|:--|:--|:--|:--|
| 8 | 128 GiB | mxfp4 | 2.81 → 2.88 | +2.5 % (5.3 %) | 77.2 → 77.6 | +0.6 % (10.1 %) | same |
| 8 | 160 GiB | iq2_xs | 9.72 → 9.81 | +0.9 % (3.1 %) | 82.4 → 82.5 | +0.2 % (1.2 %) | same |
| 16 | 128 GiB | mxfp4 | 2.78 → 2.76 | −0.8 % (3.1 %) | 80.7 → 80.9 | +0.2 % (2.6 %) | same |
| 16 | 160 GiB | mxfp4 | 3.61 → 3.70 | +2.6 % (7.4 %) | 102.0 → 103.1 | +1.1 % (2.6 %) | same |

- **16 cores, 128 GiB:** two earlier attempts did not count (another job's tests during a run); the two counted rounds split, decode r 0.956 then 1.029.
- **Quality** (8 cores, 160 GiB, KL and top-1 over 4,995 positions, mean of two runs per arm): MXFP4 KL 0.0237 → 0.0248, top-1 94.4 → 94.3 %; IQ2_XS KL 0.0795 → 0.0797, top-1 89.3 → 89.3 %. |ΔKL| ≤ 0.002: same.
- **Reproducible Mode** (`reproducible=true`, MXFP4, 8 cores, 160 GiB, one run per build): KL 0.02430 and top-1 94.41 % in both, bit for bit.
- **32 Sessions** (`batch-speed`, 16 cores, 160 GiB, IQ2_XS): aggregate 33.89 → 33.71 tok/s, −0.6 % (noise 0.8 %): same.
- **Prompt Cache restore** (100,000 tokens, 16 cores, 150 GiB, A B B A, three restores per Tier each): host Tier 65.7 → 65.0 ms, SSD Tier 361 → 366 ms (≤ 1.1× A on both).
- **Memory:** no OOM kill, peak RSS ≤ 0.981 × cap (the Reproducible Mode runs). The 160 GiB IQ2_XS runs (speed, quality, 32 Sessions) read `cap_honoured` false in both builds only because the rule then counted the untouched auto Prompt Cache host pool (14.7–15.8 GB) in the ledger: `ledger_ratio` 1.10–1.11; without it (the rule since `007-QWEN4-35B/LEDGER-RATIO-PROMPT-CACHE-POOL`, docs/PERF.md § `memory`) 1.002–1.003, and every run of the rerun 1.001–1.004.
- The `config` events differ only by the build, `hardware.model` (`deepseek`, new in B) and `prompt_cache.ssd.min_free_pct` (added between A and B).

### What limits it

- **MXFP4 decode is SSD-bound** wherever experts are Offline: ≈ 14.5 ms per read of an 18.8 MB record on this drive. At 8 cores and 160 GiB a step has ≈ 148 ms of stall, ≈ 84 ms of Cold Expert compute and ≈ 56 ms of device time (partly overlapping). At 173 GiB, 741 more records in RAM cut the stall by 29 ms and changed nothing else.
- **IQ2_XS at 160 GiB has no Offline experts:** Promotions are its only SSD traffic, and the step is the Cold Experts and the device.
- **Prefill** is bound by the drive in MXFP4 (59–102 tok/s; 16 cores don't help) and by the CPU in IQ2_XS.

## Qwen quality

Qwen4-35B-A3B's default configuration against the fp32 Teacher (HF transformers) over the 4,995 positions of `data/teacher/qwen4.ids.json` (3,522 confident: Teacher top-1/top-2 margin > 1 nat), each run paired against CEILING's four-part ceiling (the same Teacher at ceiling precision, `$TTIOM_DATA_DIR/teacher-qwen4/ceiling/set`): 64-position blocks, 4,000 resamples, 95 % intervals. Build `cdd1115` (2026-12-11), clean; 16 cores, 128 GiB cap, 1 Session, `context_length` 131,072, `host.form` mxfp4, `qwen4.kv_format` bfp8_b, `qwen4.fp32` hc,qsa,indexer,router (the defaults); `ttiom-eval quality --model-dir $TTIOM_QWEN4_MODEL_DIR --cap-gib 128 --baseline $TTIOM_DATA_DIR/teacher-qwen4/ceiling/set`.

| configuration | conf. top-1 | top-1 | KL | KL p99 | Δconf. top-1 vs ceiling | ΔKL vs ceiling |
|:--|--:|--:|--:|--:|:--|:--|
| ceiling (CEILING) | 99.49 % | 94.23 % | 0.0381 | 0.5653 | | |
| `default` | 97.96 % | 90.37 % | 0.1012 | 1.3511 | −1.53 pp [−2.03, −1.06] | +0.0631 [+0.0496, +0.0779] |
| `cpu-repro` (Reproducible Mode, every Routed Expert on the CPU) | 97.76 % | 89.87 % | 0.1008 | 1.3077 | −1.73 pp [−2.28, −1.19] | +0.0627 [+0.0486, +0.0790] |
| `default`, `qwen4.kv_format` bf16 | 97.76 % | 89.71 % | 0.1015 | 1.4287 | −1.73 pp [−2.27, −1.19] | +0.0634 [+0.0483, +0.0802] |
| `default`, `host.form` bfp8_b (the 8-bit expert run; build `87cfcb1`) | 98.95 % | 93.55 % | 0.0479 | 0.8317 | −0.54 pp [−0.99, −0.15] | +0.0098 [+0.0036, +0.0168] |

Per segment (`default`; conf. top-1 / top-1 / KL, ceiling in brackets): code 99.18 / 96.10 % / 0.0322 (100 / 97.80 % / 0.0061), docs 99.04 / 88.69 % / 0.0588 (100 / 92.79 % / 0.0165), english 98.05 / 84.68 % / 0.0951 (100 / 91.79 % / 0.0268), multilingual 98.99 / 94.69 % / 0.0513 (99.87 / 96.90 % / 0.0154), agent 94.81 / 87.69 % / 0.2686 (97.85 / 91.89 % / 0.1258). `cpu-repro`: code 99.18 / 95.80 % / 0.0315, docs 98.85 / 87.79 % / 0.0585, english 98.05 / 84.48 % / 0.0960, multilingual 98.74 / 93.99 % / 0.0507, agent 94.30 / 87.29 % / 0.2671. KL p99 is over the whole set only: `ttiom-quality compare` gives none per segment. Δtop-1 vs the ceiling: `default` −3.86 pp [−4.79, −2.95], `cpu-repro` −4.36 pp [−5.26, −3.50], bf16 KV −4.52 pp [−5.49, −3.60].

- **The quantized target is missed by the mxfp4 default**, narrowly: it asks confident top-1 ≥ ceiling − 1.5 pp and KL ≤ ceiling + 0.06 on the point estimates; `default` misses by 0.03 pp and 0.003 (bf16 KV does not help). The target is not relaxed (user decisions 2026-12-06, 2026-12-11).
- **`host.form` bfp8_b meets the quantized target** (conf. top-1 −0.54 pp, KL +0.0098 against the ceiling's −1.5 pp and +0.06), with every Routed Expert in the BFP8_b pack (`coded-pack-bfp8.gguf`): 7,926 of the 10,240 experts Hot on `bfp8_slot_matmul`, the rest Cold on the BFP8_b CPU kernel; Hot / Host / Offline picks 96.2 / 3.8 / 0 % (1,598,400 routed). Its `cpu-repro` (all Cold): 99.01 % / 93.31 % / 0.0457, −0.48 pp [−0.96, −0.08], +0.0076 [+0.0010, +0.0146]. Paired against the same BFP8_b pack in HF at ceiling precision (`b8-set-ceil`: 98.95 % / 93.13 % / 0.0454), `default` is +0.00 pp [−0.35, +0.34] and +0.0025 [−0.0032, +0.0104]: the device adds nothing measurable. Against the mxfp4 `default`: +0.99 pp [+0.57, +1.43] confident top-1, −0.0533 [−0.0647, −0.0425] KL. Per segment (conf. top-1 / top-1 / KL): code 100 / 97.40 % / 0.0071, docs 100 / 93.39 % / 0.0195, english 99.65 / 89.79 % / 0.0347, multilingual 100 / 97.30 % / 0.0159, agent 95.57 / 89.89 % / 0.1621. `mxfp4` stays the default (no default form chosen yet); peak RSS 33.8 GiB at the 128 GiB cap, ledger ratio 0.998.
- **The miss is the expert quantization's, not the device's.** Paired against the same MXFP4 pack run in HF at ceiling precision (`expert-packs-qwen4/rows/mx-set-ceil`: 97.87 % / 89.69 % / 0.0923), `default` is +0.09 pp [−0.15, +0.33] confident top-1 and +0.0089 [+0.0019, +0.0176] KL.
- Reproducible Mode repeats exactly on Qwen (`ttiom-eval repro`: 3 × 256 tokens, two engines, identical). Speed on this build, not final: prefill 330 tok/s, decode 7.9 tok/s on the 8,192-id prompt (`ttiom-eval speed`; Qwen's speed work and its rows are later).

## Long prompts

MXFP4 and IQ2_XS at 16 cores, a 32,768-token prompt; default sweep (8,192; IQ2_XS at 160 GiB: chunks of 4,096) against `prefill.sweep_tokens=auto` (32,768), single runs:

| cap | Host Form | prefill tok/s, default | prefill, auto | TTFT s, default → auto | decode, default → auto |
|--:|:--|--:|--:|:--|:--|
| 64 GiB | mxfp4 | 59.0 | 180.3 | 556 → 182 | 1.47 → 1.25 |
| 128 GiB | mxfp4 | 81.3 | 201.4 | 403 → 163 | 2.79 → 2.61 |
| 160 GiB | mxfp4 | 101.7 | 204.2 | 322 → 161 | 3.46 → 3.46 |
| 64 GiB | iq2_xs | 122.5 | 133.6 | 268 → 245 | 4.68 → 4.17 |
| 128 GiB | iq2_xs | 132.7 | 134.5 | 247 → 244 | 8.52 → 8.28 |
| 160 GiB | iq2_xs | 129.9 | – | 252 | 9.64 |

## Replicas

16 cores, 128 GiB, three Replicas (Model Directory's drive, SN3000 and a second 660p; ≈ 7 GB/s together), against one drive, single runs:

| Host Form | decode tok/s | prefill tok/s |
|:--|:--|:--|
| mxfp4 | 2.92 → 4.88 | 80.2 → 201.1 |
| iq2_xs | 8.85 → 9.17 | 135.6 → 135.0 |

## Expert skipping (opt-in, lossy)

8 cores, 128 GiB, MXFP4, `moe.skip.candidates=offline`, `moe.skip.mass_budget`=0.30: decode 5.67 tok/s (from 2.91), KL 0.058, top-1 91.7 %, 11–12 % of the picks skipped. 0.31 and 0.32 gave no better speed. Between MXFP4 and IQ2_XS in both speed and quality.

## Concurrent requests

`batch-speed`: 16 cores, 160 GiB, IQ2_XS, greedy, 512-token prompts, 1,024 tokens each, every request sent at once (`aae06b6`):

| sessions | context | aggregate tok/s | per-session tok/s (median) | decode ms p50 | TTFT p50 / max s |
|--:|--:|--:|--:|--:|:--|
| 1 | 131,072 | 10.4 | 10.5 | 95 | 4.9 / 4.9 |
| 8 | 16,384 | 24.2 | 3.0 | 329 | 30.9 / 57.3 |
| 32 | 4,096 | 34.0 | 1.06 | 947 | 138.5 / 291.2 |

TTFT grows because the prompts queue behind each other's chunks; aggregate at 32 Sessions is reproducible within 1 % (33.8–34.5). Rerun at 32 Sessions after the Model seams: § Rerun after the Model seams.

## Prompt Cache

150 GiB cap, 16 cores, MXFP4, 1 Session (`5a48e68`, `c86f9a4`, 2026-11-29). Restoring a 100,000-token prompt, against prefilling it cold (1,096 s, 91 tok/s):

| restore from | cost |
|:--|--:|
| host RAM Tier | 65 ms |
| SSD Tier (a 660p) | 343 ms |

On top come the new tokens: 20–24 s for a 64-token suffix at 100K context, MXFP4. Rerun after the Model seams (`659ba98` against `5ff2c78`): host 65.0 ms, SSD 366 ms (§ Rerun after the Model seams).

- **Cost of having it on** (cache off against on, A-B-B-A, 4 runs per arm): host Tier decode −1.9 % and prefill +0.1 %; host and SSD Tier decode −1.6 % (−2.2 % pooled with an earlier, noisier pass) and prefill −0.3 %. All within the noise of the runs. The cost is the 1 GiB of RAM it takes from the Host Cache.
- A cache mark that cuts a prompt call in two costs an extra SSD pass: ≈ 71 s with MXFP4 and ≈ 20 s with IQ2_XS for the 8,192-token prompt.
- Agent harness hit ratios: `docs/PROMPT-CACHE.md` § Tested.

## Server and constrained decoding

- **Server overhead** (`efb497a`, 2026-11-22): decode through `ttiom-server` 10.55 tok/s against 10.57 direct (0.998×); TTFT + ≈ 90 ms, mostly prefill variance between phases.
- **Grammar-constrained decoding** (`c7c6216`, 2026-11-23): 0.975× for JSON Schema output (mask 3.5 ms per token), 1.0× for tool calls; at 32 Sessions 27.3 → 25.0 tok/s aggregate.

Qwen4-35B-A3B (2026-12-11, at SERVING's branch commit `6d1b5d8`, squashed into its merge (Issue 007-QWEN4-35B/QWEN-RUNS/SERVING); with its shipped Usage Profile; `ttiom-eval server-speed --runs 5` and `constrained-speed --runs 3`, Qwen's default sampling, presence 1.5 in chat mode):

- **Server overhead:** decode through `ttiom-server` 7.856 tok/s against 7.843 direct (1.002×); TTFT + 9 ms on a 1,021-token prompt (≈ 5.0 s).
- **Grammar-constrained decoding:** 0.986× for JSON Schema output, 0.959× for tool calls (reasoning, then the calls block, 6 of 6); mask 2.9 ms per row with one Session, 3.9–4.1 ms at 8 and 32. Aggregate decode, unconstrained → constrained: 44.0 → 33.6 tok/s at 8 Sessions, 94.7 → 64.3 at 32.

## Running benchmarks

`ttiom-eval` runs the engine on the Model Directory and writes a report. The Model is the one the Model Directory holds (the engine's `ready.model`): each kind takes that Model's speed prompts, Teacher set and Request names (`docs/MODELS.md` § 6.14), so the commands are the same for both Models; give `--model-dir $TTIOM_QWEN4_MODEL_DIR` for Qwen. Build the engine from a clean tree first, so the report's `ttiom_dirty` is false; run on a quiet machine:

```sh
set -a; . .cswd/machine.env; set +a
cmake --build build --target ttiom
uv run --project python ttiom-eval speed --timeout 1350 --runs 3     # prefill and decode
uv run --project python ttiom-eval quality --timeout 3600            # KL, top-1 and perplexity against the Teacher
uv run --project python ttiom-eval repro --timeout 1350              # Reproducible Mode gives the same tokens
uv run --project python ttiom-eval batch-speed --timeout 3600 --set host.form=iq2_xs  # 1, 8 and 32 concurrent requests
uv run --project python ttiom-eval batch-quality --timeout 3600 --set host.form=iq2_xs  # quality at sessions=1 and at 32, idle and loaded
```

Each engine run is its own `scripts/device-run --device --ram` job, which the tool starts. `quality` and `repro` run two engines each. The ctest entries `batch_bench` and `batch_quality` (label `model`) run the batch commands, pinned to IQ2_XS like these: the hardware table's MXFP4 makes them run over their 3,600 s limit.

| Option | Effect |
|:--|:--|
| `--out DIR` | the report directory |
| `--set K=V` | an engine key for every run, repeatable |
| `--runs N` | `speed`: N fresh engines, the results their median |
| `--timeout S` | per engine job; lock waits come on top |
| `--cold` | wait for a quiet machine and drop the Model Directory from the page cache before each engine |
| `--cap-gib N\|default` | run each engine under that memory cap, in a cgroup |
| `--cores 8\|16` | 8 pins the engine to the first 8 cores of CPU 0's L3 |
| `--configs`, `--sessions` | `quality`: the configurations (`default`, `cpu-repro`); `batch-speed`: a subset of 1, 8, 32 |
| `--teacher-set NAME` | `quality`, `batch-quality`: the Model's Teacher set (default `set`; Qwen also `long`) |

The speed prompts are committed per Model in `python/src/ttiom/eval/data/<model>/`; `uv run --project python ttiom-quality speed-ids --model deepseek|qwen4 [--prompt-tokens 32768]` rewrites an ids file from its text (DeepSeek's byte-identical).

More commands: `matrix` (cores × cap × Host Form, resumable, `--dry-run`), `abba` (paired comparison of two settings or builds), `cache-restore`, `server-speed`, `constrained-speed`; `ttiom-eval <command> --help`, and `docs/PERF.md` for the method. Exit 0: the tool completed, whatever the numbers; 1: a tool or engine failure; 2: a usage error.

Every report goes to `$TTIOM_DATA_DIR/eval/<YYYYMMDD-HHMMSS>-<kind>/` (or `--out`): `summary.json` and `summary.md`, each configuration's engine events, and a line in `$TTIOM_DATA_DIR/eval/history.jsonl`. `host.memlock_ok` is false when a run had `memory.lock_host_variants` off; where the machine has swap that can change its speed. For a long run turn off systemd-oomd (`docs/SETUP.md`).
