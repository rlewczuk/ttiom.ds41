# Benchmarks

Measured results of the current engine and how to reproduce them. How to read the tools' output in detail, and the studies behind the defaults: `docs/PERF.md`. Why the numbers are what they are: `docs/EXPERT-PLACEMENT.md`.

## Setup

- AMD Ryzen 9 9950X (16 cores), 186 GiB of RAM, no swap, one Blackhole p150a on PCIe 4.0 x4, the Model Directory on one Intel 660p (1.29 GB/s calibrated).
- Memory caps (`memory.cap_mib`) are the engine's whole host-memory budget, enforced by a cgroup, **not RAM sizes**: a machine with that much RAM runs at a smaller cap (README § Sizing). "8 cores" pins the engine to one CCD.
- Unless noted: 1 Session, 8,192-token prompt, 256 decode steps, cold page cache, quiet machine, `placement.profile.read_only=true`, an already loaded Host Cache, the defaults of `docs/engine.md` § Hardware defaults. Decode is the median of three runs (a range when shown).
- Quality is EVAL `default`: KL and top-1 agreement against the Teacher over 4,995 teacher-forced positions of `data/teacher/set.ids.json`; noise between runs of one configuration ≈ 0.002 KL.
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

### Portable GGUF (`011-PORTABLE-GGUF`)

2026-12-14/15, `ttiom.ds41` `6f82aca7` (lossless MXFP4, containing `FIX-STACKED-SLICE-READ-QD` `191a18c8` and `FIX-MXFP4-KERNEL-8C` `6f82aca7`) and `99780ef5` (conversion, unmodified upstream ISTA overlay, and `reader.replica_dirs`), `RelWithDebInfo`, `tt-metal` `e2c005851b`, on `beha` (`nvme0n1` calibrated at `6,266,880 B` slices: `depth=1` `1.024 GB/s`, `depth=2` `1.144 GB/s` → `base=2`, `depth=4` `1.250 GB/s`, Engram drive cap `depth=1`), 4-shard portable lossless MXFP4 GGUF (`/v/data1/models/ds-41-flash-1017-gguf/`, 473.3 GiB, built in 3,010 s) with standalone `usage-profile.shipped` and unmodified upstream ISTA `IQ2_XS` shards (`--host-model`, `/v/data2/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/`). Full microbenchmarks (`cache_mxfp4_bench`, `hostexp_bench` across all 5 quant families) and startup timings: `docs/PERF.md` § Portable GGUF conversion, microbenchmarks, and E2E.

| cores | cap | mode | commit | decode tok/s | prefill tok/s | KL | top-1 | Hot / Host / Offline | stall ms/step | Cold FFN ms/step | repro |
|--:|--:|:--|:--|--:|--:|--:|--:|:--|--:|--:|:--|
| 8 | 128 GiB | lossless MXFP4 (`--host-model ""`) | `6f82aca7` | 2.38 | 67.5 | | | 7.1 / 85.4 / 7.5 % | 327.7 | 85.8 | |
| 8 | 128 GiB | lossless MXFP4 (`engram_drive_depth=3`, 1 run) | `6f82aca7` | 2.43 | 75.7 | | | 6.9 / 85.7 / 7.3 % | 313.2 | 83.5 | |
| 8 | 160 GiB | lossless MXFP4 (`--host-model ""`) | `6f82aca7` | 3.21 | 79.0 | 0.02483 | 94.11 % | 7.9 / 87.6 / 4.6 % | 199.3 | 87.4 | identical |
| 8 | 160 GiB | upstream ISTA `IQ2_XS` overlay | `99780ef5` | 10.15 | 81.6 | 0.08060 | 89.33 % | 37.8 / 62.2 / 0.0 % | 0.0 | — | identical |

- **Concurrent requests:** unmodified upstream ISTA `IQ2_XS` overlay (`batch_bench`, 16 cores, 160 GiB, `99780ef5`, `20261215-032148-batch-speed`): 1 / 8 / 32 sessions aggregate **10.95 / 23.66 / 33.53 tok/s**, TTFT p50 **4.0 / 25.4 / 93.1 s** (baseline `10.4 / 24.2 / 34.0 tok/s`, TTFT `4.9 / 30.9 / 138.5 s`). Lossless MXFP4 `batch-speed --sessions 1` (16 cores, 160 GiB, `6f82aca7`, `20261215-122203-batch-speed`): aggregate **3.75 tok/s**, per-session **4.32 tok/s**, decode p50 **231.4 ms** (`stall_ms` `130.7 ms/step`), TTFT p50 **29.2 s**.
- **Quality and reproducibility:** both lossless MXFP4 (`KL 0.02483` vs `0.0234–0.0248` baseline) and unmodified upstream ISTA overlay (`KL 0.08060` vs `0.0804`) match baseline within ±0.002 and pass `ttiom-eval repro` bit-for-bit (`20261215-112839-repro`, `20261215-025016-repro`).
- **Throughput:** resident-RAM overlay mode matches or exceeds baseline (`10.15` vs `9.87 tok/s` decode, `33.53` vs `34.0 tok/s` 32-session aggregate). In lossless MXFP4, `FIX-MXFP4-KERNEL-8C` (`6f82aca7`) recovered Cold FFN CPU compute (`83.5–87.4 ms/step`, within `1.035×` of the `84.4 ms/step` baseline) and `hostexp_bench --form mxfp4` (`decode 2.441 ms / 46.2 GB/s`, `chunk 2048 314.0 ms`). On a single Intel 660p QLC SSD, reading each Offline expert as 3 separate 6.27 MB slices from standard 3D stacked GGUF tensors incurs a physical ~14–20 % SSD stall penalty (`199.3` vs `149.1 ms/step` at 160 GiB; `327.7` vs `239.7 ms/step` at 128 GiB; `engram_drive_depth=3` lifts 8c/128 GiB prefill `67.5 → 75.7 tok/s` and decode `2.38 → 2.43 tok/s`). Replicating shard 1 of 4 to `/v/data2` (`reader.replica_dirs`, `99780ef5`) lifted 8c/128 GiB MXFP4 from `2.52 → 2.80 tok/s` decode and `66.2 → 71.2 tok/s` prefill (`20.7 %` of demand bytes from `nvme2n1`).
- **Memory:** no OOM kill in any run; peak RSS ≤ 98.0 % of cap, `ledger_ratio` `1.004–1.006`, `cap_honoured` true.

### What limits it

- **MXFP4 decode is SSD-bound** wherever experts are Offline: ≈ 14.5 ms per read of an 18.8 MB record on this drive. At 8 cores and 160 GiB a step has ≈ 148 ms of stall, ≈ 84 ms of Cold Expert compute and ≈ 56 ms of device time (partly overlapping). At 173 GiB, 741 more records in RAM cut the stall by 29 ms and changed nothing else.
- **IQ2_XS at 160 GiB has no Offline experts:** Promotions are its only SSD traffic, and the step is the Cold Experts and the device.
- **Prefill** is bound by the drive in MXFP4 (59–102 tok/s; 16 cores don't help) and by the CPU in IQ2_XS.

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

## Running benchmarks

`ttiom-eval` runs the engine on the Model Directory and writes a report. Build the engine from a clean tree first, so the report's `ttiom_dirty` is false; run on a quiet machine:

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
| `--teacher-set NAME` | `quality`, `batch-quality`: the Teacher set (default `set`) |

The speed prompts are committed in `python/src/ttiom/eval/data/deepseek/`; `uv run --project python ttiom-quality speed-ids [--prompt-tokens 32768]` rewrites an ids file from its text (byte-identical).

More commands: `matrix` (cores × cap × Host Form, resumable, `--dry-run`), `abba` (paired comparison of two settings or builds), `cache-restore`, `server-speed`, `constrained-speed`; `ttiom-eval <command> --help`, and `docs/PERF.md` for the method. Exit 0: the tool completed, whatever the numbers; 1: a tool or engine failure; 2: a usage error.

Every report goes to `$TTIOM_DATA_DIR/eval/<YYYYMMDD-HHMMSS>-<kind>/` (or `--out`): `summary.json` and `summary.md`, each configuration's engine events, and a line in `$TTIOM_DATA_DIR/eval/history.jsonl`. `host.memlock_ok` is false when a run had `memory.lock_host_variants` off; where the machine has swap that can change its speed. For a long run turn off systemd-oomd (`docs/SETUP.md`).
