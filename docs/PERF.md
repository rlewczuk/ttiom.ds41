# Performance tools

The committed tools for measuring and profiling ttiom's speed: how to prepare and run each one and how to read its results. Speed runs and benchmarks use a build configured from the `default` preset (RelWithDebInfo; check `grep CMAKE_BUILD_TYPE build/CMakeCache.txt`), on a quiet machine (1-minute load under 16, `/proc/pressure/io` `full avg60` under 5), and take both locks.

## Breakdown

The engine splits each request's prefill, decode and score time into components measured by host-side timers on the Step Thread (`perf::Breakdown`, `include/ttiom/perf/breakdown.hpp`). They come in every `final` as `timings.breakdown` (fields: `docs/ENGINE-JSONL.md` § stdout) and in `ttiom-eval speed`'s report as `results.breakdown` and `per_run[i].breakdown` (`docs/BENCHMARKS.md` § Running benchmarks).

### Running

- On by default (`perf.breakdown=true`). Its cost is ≤ 1 % of a decode step (§ Baseline). `--set perf.breakdown=false` turns the timers off; the counts stay.
- `uv run --project python ttiom-eval speed --timeout 1350`: the report's `summary.md` has the table, `summary.json` the numbers, `default/events.jsonl` every `final`.
- `--set perf.sync_segments=true` (diagnosis only): a `Finish` on CQ0 after every segment, so each segment kind's device time is exact and each readback's time is pure transfer. The engine warns `perf_sync_segments` at startup and writes one `diag` `perf_layers` per phase after each `final`, into the report's `default/engine.stderr.jsonl`: per-layer medians of A_L and B_L and the H time, in ms. Decode is slower (the Cold Experts no longer overlap B_L), so its numbers are never speed results.

### Components

Each timer is a scope on the Step Thread; an inner scope pauses the outer one, so no interval counts twice, and what no scope covers is `other_ms`.

| Component | What it times |
|---|---|
| `device_a_ms`, `device_b_ms`, `device_h_ms` | the host waiting for the device, by the segment whose output it waits for: the whole blocking L1 (staging) readback after A_L, wait and transfer together; MOE's `wait_device` with `overlap` off, or the `perf.sync_segments` Finish after B_L; the Finish before the T (argmax) readback or the logits |
| `dispatch_ms` | enqueueing a segment: the trace replay in decode; the eager ops' host dispatch in prefill chunks and score windows, which overlaps the device's execution (an op that blocks on a full queue counts here) |
| `cold_ms` | the Step Thread's part of the Cold Experts: the `x` conversion and the job's start in MoE `route`, the wait for the job in `cold`; the pool's work between them, alongside the L2 write and B_L's dispatch, is not charged (`dispatch_ms` and `sync_ms` keep those) |
| `promotion_ms` | the Expert Cache's write gate (`pause_writes`, `resume_writes`), `commit()` in `begin` and `apply()` in the tick |
| `engram_ms` | `EngramStage::begin` (starting the lookup) and `upload`'s wait for the layer's rows |
| `sync_ms` | host → device writes (P tables with their computation, E0 with the embedding gather, E, L2 pick tables, L3 Cold staging) and the T, logits and score readbacks' copies once the head's Finish has ended (under `perf.sync_segments` also the L1 readbacks, then pure transfers) |
| `routing_ms` | the router's host `pick`, MOE's Hot/Cold split, the Policy's `observe` and `tick`, `UsageProfile::count`, the routing trace |
| `sampling_ms` | host sampling (`temperature` > 0); a score request's host log-softmax and top-64 |
| `other_ms` | the rest: request handling, events, a score window's logits copy |

- **`engram_ms` in Decode** is layer 1's wait. `begin` issues both layers' reads at the step's head, and layer 1's rows are due at its `upload`, after A_0, routing, B_0 and `cold(0)` (≈ 2.3 ms); layer 14's come ≈ 40 ms later and never wait. The 48 rows a step reads are in the page cache or come from the SSD (nvme0) that also holds the pack the Promotions read with O_DIRECT (≈ 0.6–0.9 GB/s over the first ≈ 190 steps after an 8,192-token prefill). Each reader hints all rows of its task with `POSIX_FADV_WILLNEED` before its preads, so a cold step's rows are in flight at once, and `reader.part_kib` caps each Promotion read (a part, 4,177,920 B at the default 4096: 32 requests of 128 KiB; `cache.staging_mib` 1 gave 8 until PROMOTION-READS) queued ahead of them. With 16 MiB reads and serial preads a cold step waited ≈ 11.5 ms (decode 7.52 tok/s), with the hint alone 3.75 ms, with both 0.11 ms (8.42 tok/s; ENGRAM-DECODE-WAIT's `runs-log.md`). With 4,177,920 B parts it is ≈ 1 ms, with no change in decode tok/s (§ Promotions through the reader).
- **A speed run repeated back to back finds its rows cached** (the greedy tokens are the same up to step ≈ 140–190), so its `engram_ms` is ≈ 0 whatever the reads cost. New prompts read new rows: a run after a file-scoped `POSIX_FADV_DONTNEED` on `engram.gguf` is the honest one. Prefill `engram_ms` tells them apart: ≈ 15 ms when the prompt's rows are cached, hundreds of ms when they are not.
- **`cold_ms` and the pool size.** Decode `cold_ms` is DRAM-bound from 8 workers up: 44.7 ms per step at 14, 46.1 at 8, 48–49 at 6, 65–66 at 4 (the branch squashed into 83772b5), 42.0 at the default 16 against 42.7 at 14 (64fa5a7); prefill's scales with the workers (§ Host kernels, Pool size and placement).

- **`stall_ms`** (MOE's miss path, `docs/engine.md` § Request statistics) lies inside `cold_ms`: the part of each layer's Cold wait spent past the job's resident work, waiting for Offline Experts' reads. It is not a component of its own, so `other_ms` does not subtract it; `cold_ms` − `stall_ms` is the wait the Cold Experts' compute alone would give. At the default cap with the fill done it is ≈ 0.

Counts beside them: `writes`, `readbacks` (blocking reads) and `replays`. A decode step makes 2 · layers + 1 replays (an A and a B per layer, H) and layers + 1 readbacks (an L1 per layer, one T): for either Model's 40 layers 81 and 41 (`perf_layers` 40 for both). A prefill chunk makes an L1 per layer (the scores only, at 128 rows or more) plus one more per layer with a Cold pick (its x rows, `docs/architecture.md` § 3.2 step 2), and T for the prompt's last chunk. Writes are at most 16 P + 1 E0 + E (one per Engram layer: DeepSeek's 2, Qwen's 1) + 40 × (2 L2 + 1 L3): DeepSeek's 139, Qwen's 138 (no L2 for a layer without slots), plus one zero region each of E0, E and L3 on the first decode step after a prompt tail of more rows on the 32-row shape; `qwen4_engine` measures Qwen's decode means p 11.9, e0 1.03, e 1.03, l2 48.2, l3 40.03 per step (the shipped Usage Profile; the uniform one gave l2 4.2, l3 39.4); the P, L2 and L3 writes whose bytes the device already holds are skipped (§ Transfers). The miss path's counts are `demand_reads` and `demand_bytes` (MOE's demand and wave reads of Offline Experts), with `demand_queue_ms` and `demand_read_ms`: sums over the reads of each read's queue and service time, so they are not shares of the wall time (reads overlap each other and the step). `demand_read_ms` ÷ `demand_reads` is the mean service time, which the drive's calibrated `record_latency_ms` at `demand_bytes` ÷ `demand_reads` bounds.

### Reading the numbers

- The L1 readback's transfer is inside `device_a_ms`. Splitting it off takes an event recorded after A_L and waited on before the read; that cost 130–190 µs per readback (5–8 ms per decode step, measured by the baseline's on/off runs), against a 10 µs budget, so normal mode does not split it. At ~30 µs per small blocking read (one row of 5,504 fp32, `docs/architecture.md` § 3.7) the 40 reads hold ≈ 1.2 ms of a decode step's `device_a_ms`; the exact split is `perf.sync_segments`' (its `sync_ms` holds the pure transfers).

- Attribution: in normal mode B_L's device tail, the L3 write and layer L's combine show up in A_{L+1}'s wait, so `device_b_ms` is ≈ 0 and `device_a_ms` holds nearly all device compute. Promotion traffic on CQ1 and on the link shows up in the device and sync times, not in `promotion_ms`, which times only the Step Thread's gate calls; the Promotions' reads and uploads run off the Step Thread and are not components.
- The first sample after prefill counts in `decode`, as `decode_ms` does: per-step decode values are over 256 windows and 257 samples.
- `summary.md`'s table: one row per component, prefill ms over the whole 8,192-token prompt with its share of prefill's `total_ms`, decode ms per step with its share; then the counts (prefill: over the prompt, decode: per step). The median over runs, per component.
- `perf_layers` (sync_segments) and `perf_events` (layer_events): their per-layer arrays hold one entry per layer of the Model (40 for both DeepSeek and Qwen). `a_ms[L]` is A_L from its enqueue to the end of its Finish, layer L−1's combine at its head; `b_ms[L]` the Shared Expert and the Hot Experts; the gap between `device_a_ms` per step and Σ `a_ms` is what the normal mode overlaps.

### Baseline

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-09, ttiom (the branch squashed into bcc48f6) on the RelWithDebInfo tt-metal packages 9d0df20ca0, this machine (PCIe Gen4 x4), quiet (1-min load under 8 before each engine); reports in `$TTIOM_DATA_DIR/eval/`.

- `20261109-004653-speed` (default): prefill **70.5 tok/s**, decode **3.52 tok/s**, p50 284.1 ms. Per decode step: `device_a_ms` 231.1 (81 %), `cold_ms` 46.6 (16 %), `device_h_ms` 6.1, `sync_ms` 1.3, everything else under 0.2 each, `other_ms` 0.05; 139 writes, 41 readbacks, 81 replays. Prefill (8,192 tokens, 116.2 s): `cold_ms` 92.4 s (80 %), `device_a_ms` 15.5 s, `dispatch_ms` 7.4 s.
- `20261109-003640-speed` (`perf.breakdown=false`, two engines): decode p50 284.25 ms, so the timers cost < 1 % (×0.9995).
- `20261109-005208-speed` (`perf.sync_segments=true`): A_L 4.5–8.2 ms (median 5.2; layers 1 and 14 with the Engram add are the largest), B_L 0.86–2.1 ms (median 0.96), H 6.0 ms; Σ 272 ms of device time per step, against 1.0 / 0.21 / 3.8 ms in `docs/architecture.md` § 3.8.

### Transfers

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

The writes by class come in a `diag` after each request's `final` (with `perf.breakdown` on, at `log.level` `info`), one per phase that ran: `{"id", "perf_writes": {"phase", "steps", "p", "l2", "l3", "e0", "e"}}`, each the mean writes per step (`docs/ENGINE-JSONL.md` § stderr). In a speed report they are in `default/engine.stderr.jsonl` (`grep perf_writes`). The classes are `docs/architecture.md` § 3.7's: P the step tables, L2 the Hot pick tables (mask and weights), L3 the Cold sum staging, E0 the embedding rows, E the Engram rows; their sum is `writes`.

- P, L2 and L3 skip a write whose bytes the device already holds (§ 3.7), so their counts depend on the step: P ≈ 9.15 per decode step past position 1,023 (16 at a step after another shape), L2 2 per layer whose Hot picks changed since its last step, L3 one per layer with Cold picks plus one per run of layers without them.
- Most of a small write's cost is its call. A write's cost is Δ`sync_ms` ÷ Δ`writes` between two runs that differ only in the skips: ≈ 2.7 µs for the L2 writes (run 4 against run 3 below), while P's 6.85 skipped writes were under the noise (≈ 0.01 ms). Removing the host `Tensor::from_vector` of each L2 write saved ≈ 6.4 µs a write, more than skipping it.

SYNC's runs (2026-11-09, ttiom on the RelWithDebInfo packages 9d0df20ca0, one engine each; `.cswd/issues/002-ENGINE/PERF/SYNC/runs-log.md`):

| run | change | decode `sync_ms` | P | L2 | L3 | E0 | E | writes | decode tok/s |
|---|---|---|---|---|---|---|---|---|---|
| `20261109-072751-speed` | base | 1.185 | 16 | 80 | 40 | 1 | 2 | 139.00 | 3.42 (`engram_ms` 7.8, slow reads) |
| `20261109-073318-speed` | P skip | 1.194 | 9.15 | 80 | 40 | 1 | 2 | 132.15 | 3.51 |
| `20261109-073759-speed` | L2 from preallocated bytes | 0.687 | 9.15 | 80 | 40 | 1 | 2 | 132.15 | 3.52 |
| `20261109-074333-speed` | L2 and L3 skip | 0.638 | 9.15 | 61.58 | 40 | 1 | 2 | 113.73 | 3.52 |

## Benchmark harness (`ttiom-eval matrix`, `abba`)

### Telemetry

`python/src/ttiom/eval/telemetry.py` turns a `final` event's streaming counters (`docs/ENGINE-JSONL.md` § stdout: `stats` and `timings.breakdown`, with HOST-TIER/PHASE-COUNTERS' per-phase picks and bytes) into 21 flat fields; `matrix` and `abba` print them with its `table` and `fmt`. In `summary.json`: `speed` `results.per_run[i].telemetry` and `results.telemetry` (their median); `batch-speed` `results.telemetry` per configuration (its finals pooled). `summary.md` shows them as one row per field, one column per run (and the median) or per configuration.

P is `prefill` or `decode`, `bd[P]` is `timings.breakdown[P]`; the order is that of the table.

| Field | Value | Unit (`fmt`) |
|:--|:--|:--|
| `hot_rate`, `host_rate`, `offline_rate` | `stats.hot_picks`, `host_picks`, `offline_picks` ÷ `stats.routed_picks` (the request, all phases) | % |
| `decode_hot_rate`, `decode_host_rate`, `decode_offline_rate` | `bd.decode.hot_picks`, `host_picks`, `offline_picks` ÷ `bd.decode.routed_picks` | % |
| `decode_ssd_demand_bytes_per_token`, `decode_ssd_promotion_bytes_per_token`, `decode_ssd_prefetch_bytes_per_token` | `bd.decode.ssd_<class>_bytes` ÷ `bd.decode.steps` | MB (10⁶ B) |
| `decode_demand_read_ms_mean`, `decode_demand_queue_ms_mean` | `bd.decode.demand_read_ms`, `demand_queue_ms` ÷ `bd.decode.demand_reads`: mean service and queue time per demand read | ms |
| `prefill_hot_rate`, `prefill_host_rate`, `prefill_offline_rate` | as decode's, from `bd.prefill` | % |
| `prefill_ssd_demand_bytes_per_token`, `prefill_ssd_promotion_bytes_per_token`, `prefill_ssd_prefetch_bytes_per_token` | `bd.prefill.ssd_<class>_bytes` ÷ `prompt_tokens` | MB |
| `prefill_demand_read_ms_mean`, `prefill_demand_queue_ms_mean` | as decode's, from `bd.prefill` | ms |
| `decode_stall_ms_per_step` | `bd.decode.stall_ms` ÷ `bd.decode.steps` | ms |
| `prefill_stall_ms` | `bd.prefill.stall_ms` (the whole prompt's) | ms |

- **`n/a`** (`null` in `summary.json`): an input field is absent from the `final` (an older build; the per-phase picks and bytes before PHASE-COUNTERS), or the divisor is 0 (a phase that did not run, no routed pick, no demand read). A median over runs is `n/a` when any run's is.
- **Read efficiency** is `decode_demand_read_ms_mean`, the service time per read; the queue time is reported, not bounded (a layer's reads queue on one lane).
- **Pooled** (`batch-speed`): the 9 rate fields from the configuration's summed picks (Σ numerator ÷ Σ divisor over its requests), every other field the median of the per-request values.
- **Shared steps:** bytes, stall and read times count a step whole in each request it carries, so at N Sessions a `*_bytes_per_token` figure is per step of N tokens; it is not divided by N. At 1 Session it is per token.
- The existing `hot_share` keys stay; `hot_rate` equals them.

### Cold cache and the quiet gate

`--cold` (every `ttiom-eval` command; `matrix` and `abba` always) prepares each engine start (`python/src/ttiom/eval/hygiene.py`):

- **Gate first.** It waits for a quiet machine: `load1` < 16, `/proc/pressure/io` `full avg60` < 5 (an unreadable value is not quiet) and no busy process, polled every 30 s with a `ttiom-eval: gate: waiting (…)` line on stderr at the first busy check and every 5 min. After 30 min without a quiet check it gives up: `ttiom-eval: error: gate_timeout: …` (the last load, I/O pressure and first busy process), exit 1, no engine started, no report.
- **Candidates**, by `/proc/<pid>/cmdline`: argv[0] under a directory named `build*`, `cmake --build`, or a program named `ttiom-eval`, `device-run`, `quickcheck`, `fullcheck`, `ctest`, `pytest`, `ninja`, `cc1plus`, `clang++`, `g++`, `c++`, `ttiom-convert`, `apt-get` or `dpkg` (argv[1]'s name when argv[0] is `sh`, `bash`, `env` or `python*`). The tool's own ancestors and descendants never count. A candidate is **busy** unless every process of its tree is neither running (`R`) nor in disk sleep (`D`) and is a wrapper (`sh`, `bash`, `uv`, `python`, `python3`, `ttiom-eval`, `device-run`, `quickcheck`, `fullcheck`, `ctest`, `flock`, `sleep`, `timeout`): a `device-run` waiting in `flock` is idle, a `build/ttiom` or `ninja` is busy even when sleeping.
- **Then the drop.** `POSIX_FADV_DONTNEED` on every regular file under the Model Directory (each inode once, directory symlinks not followed), so pages another job read during the wait go too. Unprivileged: no `drop_caches`, and pages of files elsewhere (the build, the checkout) stay. Under `--fake` nothing is dropped.
- The gate and the drop come before the run's deadline, so a wait never eats `--timeout`.
- **`machine`**, per config in `summary.json`: `start` (the first run's), `end` (the last run's) and `per_run` [{`start`, `end`}]. Each state has `time`, `load1`, `io_full_avg10`, `io_full_avg60`, `cached` (bytes, `/proc/meminfo` `Cached`) and `nvme_temp_c` ({`nvme0`: °C, …}), null when unread; `start` adds `cold`, `gate_wait_s`, `fadvised_files` and `fadvised_bytes` (null without `--cold`). `end` is read after the engine's exit. `summary.md` has one `- machine <config>:` line with the start→end values. Only these two states are recorded: a run that becomes noisy midway is not detected.

### Cap, cores and the scope runner

`--cap-gib N|default` and `--cores 8|16` (every `ttiom-eval` command; `python/src/ttiom/eval/scope.py`):

- **The scope.** Under `--cap-gib` each engine runs alone in a systemd user scope: `scripts/device-run --device --ram --timeout S -- systemd-run --user --scope --quiet --unit=ttiom-eval-<client pid>-<n> -p MemoryMax=<bytes> -- [taskset -c <cpus>] build/ttiom … --set memory.cap_mib=<N×1024>` (`n` counts the invocation's engine runs from 1; under `--fake` the same without device-run). `systemd-run` and `taskset` exec in place, so device-run's signals reach the engine; the client is not charged. `MemoryMax` is N GiB; `default` is the engine's own rule, min(soft `RLIMIT_MEMLOCK`, MemAvailable − 8 GiB), and passes no cap key. It is read inside device-run's job, after both locks are held, right before `systemd-run`: the client puts `<python> -P -m ttiom.eval.default_cap --unit=<unit> --` in systemd-run's place, and that helper reads the rule, writes `ttiom-eval: --cap-gib default: MemoryMax=<bytes> at the start (RLIMIT_MEMLOCK <m>, MemAvailable <a>)` to stderr (plain text; the run's `cap_bytes` comes from it) and execs `systemd-run … -p MemoryMax=<bytes> --` with the rest. Under 1 GiB (or with MemAvailable unreadable) the helper exits 3 and the engine never starts; the run fails with the helper's reason, `ttiom-eval: error: --cap-gib default: …`, exit 1 (also a matrix cell's `failed.json` message). A value read before the lock wait could be far off: another session's engine may hold most of the RAM until the locks are granted. The cap key comes after the configuration's keys, so it wins over a `--set` of it. Without `--cap-gib`: no scope, no sampler, `memory` null.
- **Cores.** `--cores 8` adds `taskset -c` with the first 8 cores (by first CPU) of CPU 0's L3 (`cache/index*` of `level` 3, `shared_cpu_list`) and their SMT siblings: `0-7,16-23` here; fewer than 8 cores is an error before any engine. The engine limits its topology to its affinity mask, so the CPU keys follow their rule over those CPUs (`docs/architecture.md` § 2). `--cores 16` pins nothing. It needs no `--cap-gib`.
- **`memory.tsv`** (`<out>/<config>/memory.tsv`, one header): a row per second from the engine's start to its exit, its scope found by `systemctl --user show <unit>.scope -p ControlGroup` (only a path ending in `/<unit>.scope` is read, so rows before the scope exists, e.g. during a lock wait, have the machine columns alone). Columns: `run` (the engine's number within the config), `t` (s from the first row), `procs` (PIDs in `cgroup.procs`; the engine is the lowest), `VmRSS`, `VmLck`, `HugetlbPages` (its `/proc/<pid>/status`), `memory.current`, `memory.peak`, `anon`, `file`, `shmem`, `unevictable` (the scope's `memory.stat`), `MemAvailable`, `Cached`, `load1`, `io_full_avg10`, `prompt_cache_host_used` (the Prompt Cache host Tier's `used_bytes`, the latest answer of the `cache.stats` command the client polls each second under id `ttiom-eval-pool` when `ready` has `prompt_cache`; empty when the Prompt Cache is off or before its first answer; polling ends at the engine's exit or the first failed answer, rows then keep the last value), `<nvmeN>_temp` (°C). Bytes but where noted; an empty field was not read.
- **Working set vs `memory.peak`.** Buffered page cache (Engram) is charged to `MemoryMax` and reclaimed under it, so `memory.current`/`memory.peak` sit near the cap under buffered reads: they are not the working set. The working set is `anon` + `shmem` (the mlocked Host Cache included); `VmRSS` is the RSS of the Epic's verdict. The scope's files vanish at exit, so `memory.peak` is the last value sampled. **Hugepages** (tt-metal's 1 GiB pages) are neither in `VmRSS` nor charged to the cgroup; `HugetlbPages` is reported apart and never added.
- **OOM kill.** After every exit (also on an error after the start) the client reads `systemctl --user show <unit>.scope -p Result -p ActiveState` (up to 5 s while still active): `Result=oom-kill` is an OOM kill; when `show` fails, `journalctl --user -u <unit>.scope --since @<the run's start>` with "killed by the OOM killer". Then always `systemctl --user reset-failed <unit>.scope`. Exit 137 alone is no proof (a device-run timeout gives it too) and the parent's `memory.events` is shared, so neither is used. An OOM kill is `ttiom-eval: error: engine run <config>: OOM-killed in <unit>.scope (cap N GiB)`, exit 1, no report.
- **`memory`**, per engine run (`summary.json` per config: `per_run`): `cap_bytes`, `memory_max` (the scope's `memory.max`, read once), `peak_rss` (max `VmRSS`), `peak_anon` (max `anon` + `shmem`), `ledger_total` (the `memory_ledger` event's `anonymous`; null without it, e.g. `--fake`), `ledger_ratio` (only the filled part of the Prompt Cache host Tier's pool counts: under `"auto"` the pool takes the Host Cache's slack and is only touched as Cache Blocks and Restore Points are stored, so a speed, quality or batch run leaves it out of the RSS, a drift run fills it. From `host_cache_loaded` on, each row with `prompt_cache_host_used` gives (`ledger_total` − the ledger's `prompt_cache_host` entry + that row's `prompt_cache_host_used`) ÷ its `VmRSS`, and the ratio is their median; with no such row (the Prompt Cache off, a run before the column), (`ledger_total` − the `prompt_cache_host` entry) ÷ the median `VmRSS`), `pool_filled` (the largest `prompt_cache_host_used`, null without one), `oom_killed`, `cap_honoured` (false on an OOM kill or `peak_rss` > `cap_bytes`, else null without a ratio, else true when |ratio − 1| ≤ 0.03; else, with `pool_filled` null and a pool in the ledger, null when 1 − pool ÷ median `VmRSS` − 0.03 ≤ ratio, a miss an unmeasured pool fill can explain; else false). Per config: the max peaks, the first run's `ledger_total`, the ratio farthest from 1, the max `pool_filled`, `oom_killed` any, `cap_honoured` false if any run's is, else null if any is, else true. `summary.md` has one `- memory <config>:` line per capped config. A `cap_honoured` false does not change the exit code.
- **Lock waits.** A run's client deadline is `--timeout` + 2 × `TTIOM_DEVICE_WAIT` (default 600 s; device-run's wait for each of its two locks); a value device-run would reject is an error.

**Device check** (2026-11-22, RUNNER, `ttiom-eval speed --cap-gib 128 --cores 8 --timeout 2700`, no `--cold`, load1 ≈ 7, report `$TTIOM_DATA_DIR/eval/20261122-012214-speed`): `memory.tsv` 345 rows at a median interval of 1.00 s, the scope found at the 27th (device-run's start before it), `procs` 1 in every row while the engine lived (0 in the last, after its exit); `memory_max` 137,438,953,472; the `config` event shows `memory.cap_mib` 131072 (`set`) and step CPU 0, `host.cpus` "2-7", `threads.aux_cpus` "16,18-23", `reader.cpus`/`engram.cpus` "1,17". `memory`: peak RSS 125.2 GiB (97.8 % of the cap), peak anon 125.1 GiB, `ledger_total` 125.6 GiB, `ledger_ratio` 1.003, no OOM kill, `cap_honoured` true; `HugetlbPages` 1 GiB apart. Prefill 55.9 tok/s, decode 7.91 tok/s on 6 pool workers.

### Quality fields (`quality`)

`ttiom-eval quality [--configs default,cpu-repro] [--teacher-set NAME]` (`python/src/ttiom/eval/quality.py`) scores the Teacher's segments per config (`--configs` picks a subset, in that order; an unknown or repeated name is a usage error, exit 2) and compares them with the Teacher rows. Per config, `summary.json` `results` holds, for `all` and under `segments` for each segment, `positions`, `kl`, `top1`, `ppl`, `ppl_teacher`, and `nll` and `nll_teacher`: the mean teacher-forced NLL per position in nats (ln of the PPLs), the measure skip calibration reads besides KL; `all` adds `kl_p99`, and `skipped_share` and `substituted_share`, Σ `stats.skipped_picks` or `substituted_picks` over Σ `routed_picks` of the config's score finals (0 with skipping off). `--set moe.skip.…` applies to every config run. The table shows NLL and the skipped share beside KL and PPL.

- **Defaults from the Model.** The ids and Teacher rows are the served Model's (`ready.model`, `docs/MODELS.md` § 6.14), taken right after the first engine is ready: `--teacher-set NAME` (default `set`) picks one of its Teacher sets (DeepSeek: `set`, rows `$TTIOM_DATA_DIR/teacher/`; Qwen: `set` and `long`, `teacher-qwen4/set/` and `teacher-qwen4/long/`), rows `<dir>/teacher.tsv`, ids the Model's `ids` for `set`, else `<dir>/<NAME>.ids.json`; a set the Model lacks is an error listing its sets. `--ids` and `--teacher` override them and are read before any engine starts. The run rows' end id is the Model's (`eos`: DeepSeek 1, Qwen 248046). `batch-quality` takes the same three options.
- **`--last N`, `--first M`, `--prefix-prefill`** (long samples; § Long-horizon checks). `--first M` cuts each segment to its first M ids before scoring (len′ = min(len, M)); the Teacher keeps its numbering, and its rows P … len′ − 2 stay valid (row p depends on ids ≤ p + 1). `--last N` keeps the last N positions of each segment, P = len′ − 1 − N … len′ − 2: every position is still scored from 0, the client drops the rows below P as they arrive (`Engine.score(keep_from=P)`, counted in `Score.dropped`, which must equal P), and the Teacher and `--baseline` rows are read line by line keeping only those positions (`read_rows(keep=)`); the run must give Σ min(N, len′ − 1) rows. `--prefix-prefill` (with `--last`) instead runs per segment a generate of its first P ids (`max_tokens` 1, temperature 0, `cache.history_end` P), then the score with `start` P (protocol 6, `docs/engine.md` § Score requests), which must report `cached_tokens` P: one prefill plus N/16 windows instead of len′/16, and the history built by the prefill path, as in an agent session. It needs protocol 6 and the Prompt Cache on (`ready.prompt_cache`), else an error before the first request. `compare.txt` then comes from the filtered rows; `summary.json` `options` records the three.
- **DeepSeek's reference.** Strata's KL on DeepSeek's set is 0.107 (the bound the gates below quote); the table does not print it.

- **Confident top-1.** `results` (`all` and each segment) also holds `confident`, the count of confident positions (the Teacher row's top-1/top-2 logp margin over `CONFIDENT_NATS` = 1.0 nat, so the set is the same for every run), and `top1_confident`, the top-1 agreement over them (NaN at 0). The table and the console line show conf. top-1 beside top-1; `ttiom-quality compare` has a `conf top1` column after `top1`, and its `--json` the same two keys.
- **`--baseline DIR`** (rows: `DIR/teacher.tsv` and its `.seg.json`, e.g. `$TTIOM_DATA_DIR/teacher-qwen4/ceiling/set`; checked before the first engine starts, so a missing file fails at once, and read once the segments are known) adds `paired` {`baseline`, `top1`, `top1_confident`, `kl`} to each config's `results`, each {`delta`, `lo`, `hi`} of run − baseline over the run's positions (`ttiom.quality.paired.pair`; the baseline must hold each of them, more is fine), and the Δconf. top-1, Δtop-1 (pp) and ΔKL columns with their intervals. The interval: 64-position blocks within each segment, 4,000 resamples of the blocks with replacement (`default_rng(0)`), Σ block sums / Σ block counts, 2.5th–97.5th percentiles; confident top-1 as a ratio estimator over each block's confident positions.

### Matrix driver (`matrix`)

`ttiom-eval matrix [--cores 8,16] [--caps 64,128,default] [--host-forms iq2_xs,mxfp4] [--kinds speed,batch-speed,quality] [--cells C:CAP:FORM,…] [--speed-runs N] [--dry-run]` plus the common options but `--cap-gib` and `--cores` (`python/src/ttiom/eval/matrix.py`) runs each kind over cells of cores × cap × Host Form:

- **Cells.** The `--host-forms` default `iq2_xs,mxfp4` is DeepSeek's: a Qwen matrix names its forms (`mxfp4`, `bfp8_b`); a form the Model refuses fails its cell as a config error. The defaults give 12 cells × 3 kinds, ordered by cores, then cap, then form (in the lists' order), each cell's kinds in `--kinds` order. A cell is named `<cores>c-<cap>-<form>` (`8c-64-iq2_xs`, `16c-default-mxfp4`). `--cells 8:64:iq2_xs,16:default:mxfp4` lists them in its order and excludes `--cores`, `--caps` and `--host-forms`. A malformed or repeated cell, a core count other than 8 or 16, a cap other than a positive integer or `default`, an unknown form or kind, or `--cap-gib` is a usage error (exit 2).
- **Runs.** Each cell × kind is the kind's own code in process (`cli.run_kind`, shared with `abba`): `<kind> --out <out>/<cell>/<kind> --cold` with `speed --runs <speed-runs>` (default 3), `quality --configs default` or `batch-speed` as it is, then `--cap-gib <cap> --cores <c>`, the common options, every `--set`, and `--set host.form=<form>` last (the cell's form, so neither a `--set` nor the hardware table's row, docs/engine.md § Hardware defaults, picks it). Engines per cell: `speed` N, `batch-speed` 3, `quality` 1 (84 by default). `--timeout` given applies to every engine job; omitted, each kind's own.
- **Failures and resume.** A failed cell × kind (`oom_killed`, `gate_timeout`, `error`) leaves its `failed.json` and the next one runs; the exit is 1 after all have run, 0 when all are `ok`. With an existing `--out`, a cell × kind that has `summary.json` is skipped and its numbers read; any other existing `<kind>/` directory is renamed `<kind>.failed-<n>` (first free n) before it runs again. Nothing is deleted.
- **`--dry-run`** prints each cell × kind with its directory, the engine count and, per kind, an estimate: the median `wall_s` ÷ `engines` of that kind's non-`fake` lines in `$TTIOM_DATA_DIR/eval/history.jsonl` times the plan's engines of the kind ("no estimate" without such lines). It starts no engine and writes nothing. Every history line has `wall_s` (the report's finished − started, s), `engines` (the invocation's engine runs) and `fake`.
- **Report.** `<out>/summary.json` and `summary.md` are rebuilt from the cell directories after every cell × kind, so a stopped matrix keeps its partial report and a resumed one reads the same. `summary.json`: the common header (from the first `ok` kind's report), `plan` {`cells`, `kinds`, `speed_runs`, `engines`} and `cells` [{`name`, `cores`, `cap`, `host_form`, `kinds` {kind: {`status` (`ok`, a failure, or `not_run`), `reason`, `out`, `wall_s`}}, `row`, `telemetry` (`speed`'s median, the 21 fields)}]. One `history.jsonl` line at the end, also on exit 1: `kind` `matrix`, headline per cell `decode_tok_s` and `status`. `summary.md` has one row per cell, then one line per kind that is not `ok`; a value whose kind did not run, failed, or lacks the field is `n/a`:

| Column (`row` name) | Source |
|:--|:--|
| cores, cap, Host Form | the cell |
| decode tok/s (`decode_tok_s`), prefill tok/s (`prefill_tok_s`) | `speed` `decode_tok_s_median`, `prefill_tok_s` |
| TTFT p50 s at 1 and 32 (`ttft_ms_p50_1`, `ttft_ms_p50_32`), aggregate tok/s at 32 (`aggregate_tok_s_32`) | `batch-speed` `sessions-1`, `sessions-32` |
| KL, top-1, NLL (`kl`, `top1`, `nll`) | `quality` `default` |
| Hot, Host Cache, Offline | telemetry `decode_<tier>_rate` (`prefill_<tier>_rate`) |
| SSD MB/tok demand, Promotion, prefetch | telemetry `decode_ssd_<class>_bytes_per_token` |
| stall ms/step (prefill s) | `decode_stall_ms_per_step` (`prefill_stall_ms` ÷ 1000) |
| demand read ms (queue ms) | `decode_demand_read_ms_mean` (`decode_demand_queue_ms_mean`): the read efficiency; queue time is reported, not bounded |
| peak RSS ÷ cap (`peak_rss_ratio`) | max over the cell's per-config `memory` objects of `peak_rss` ÷ `cap_bytes` |
| ledger ratio (`ledger_ratio`) | the value farthest from 1 |
| cap honoured (`cap_honoured`) | yes if every `memory` says true, no if any says false, else `n/a` |
| OOM kills (`oom_kills`) | `oom_killed` runs, the `failed.json` of the current and the `.failed-<n>` directories included |
| max drive °C (`max_drive_temp_c`) | max over the current directories' `memory.tsv` `<nvmeN>_temp` and the `machine` states |
| max end load1 (`load1_end_max`) | max `load1` at the end of the cell's engine runs (`machine.per_run`): a cell is valid when it is < 16 |
| wall min (`wall_s`) | Σ the cell's kinds' `wall_s` |
| status (`status`) | `ok`, or each kind that is not, with its status |

#### Device run 1 (2026-11-22)

`set -a; . .cswd/machine.env; set +a; export TTIOM_TEST_LOCK_WAIT=1800 TTIOM_DEVICE_WAIT=1800; uv run --project python ttiom-eval matrix --cells 8:128:iq2_xs,16:default:iq2_xs --kinds speed --out /v/data1/ttiom/eval/20261122-053004-matrix`, ttiom 085d81be (clean; this Issue's head before its rebase, with the same engine source as the merged commit), tt-metal 670c211f1e, model `ds-41-flash-1017-pack2`, 3 speed runs per cell. Report `/v/data1/ttiom/eval/20261122-053004-matrix/summary.md`.

- **Invocations.** Five invocations on the same `--out`: the gate timed out (30 min) on a busy machine until invocation 4 ran 16c-default and invocation 5 resumed 8c-128 (exit 0); the `.failed-<n>` directories are kept.
- **Load.** Another session (003-SERVER and its fixes' `fullcheck`/`quickcheck`) was active throughout, so the machine was not quiet. Per-run load1 at engine start → end: 16c-default 2.3 → 13.8, 8.5 → 13.3, 5.7 → 13.4 (io full avg60 up to 15.5 at its end). 8c-128 4.3 → 18.1, 1.5 → 7.8, 2.5 → 16.8.
- **Validity.** 16c-default is valid by the load rule (max end load1 13.79 < 16), but its I/O pressure at the end was high. **8c-128 breaks the quiet rule** (max end load1 18.14, two of three runs ≥ 16), so its numbers are indicative only; the planned single rerun of 8c-128 was skipped because another session kept the machine loaded. FINAL-BENCH reruns both on a quiet machine.

| cores | cap | Host Form | decode tok/s | prefill tok/s | Hot | Host Cache | Offline | SSD MB/tok demand | SSD MB/tok Promotion | SSD MB/tok prefetch | stall ms/step (prefill s) | demand read ms (queue ms) | peak RSS ÷ cap | ledger ratio | cap honoured | OOM kills | max drive °C | max end load1 | wall min | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 128 | iq2_xs | 7.69 | 53.5 | 37.7% (7.0%) | 60.9% (87.6%) | 1.4% (5.3%) | 31.7 MB | 69.7 MB | 0.0 MB | 28.04 ms (52.21 s) | 7.84 ms (1.40 ms) | 0.978 | 1.003 | yes | 0 | 73 | 18.14 | 48.9 | ok |
| 16 | default | iq2_xs | 9.85 | 128.8 | 35.6% (7.0%) | 64.4% (93.0%) | 0.0% (0.0%) | 0.0 MB | 66.3 MB | 0.0 MB | 0.02 ms (0.00 s) | n/a | 0.888 | 1.003 | yes | 0 | 69 | 13.79 | 25.3 | ok |

The TTFT, aggregate, KL, top-1 and NLL columns are `n/a` because only `speed` ran, and they are left out above. 16c-default's demand read ms is `n/a` because it had no demand read (Offline 0 %). The decode and prefill hit-rate triples sum to 100.0 % in both cells (from `summary.json` telemetry).

### A-B-B-A runner (`abba`)

`ttiom-eval abba --kind speed|batch-speed|quality [--rounds N] [--a K=V]… [--b K=V]… [--a-arg ARG]… [--b-arg ARG]… [--a-engine F] [--b-engine F] [--a-model-dir D] [--b-model-dir D]` plus the common options (`python/src/ttiom/eval/abba.py`) measures arm B against arm A on one kind:

- **Runs.** Round k runs slots 1–4 as A, B, B, A (default 2 rounds), each the kind's own code in process (`cli.run_kind`, shared with `matrix`) on one fresh engine: `<kind> --out <out>/r<k>-<slot>-<arm> --cold` with `speed --runs 1`, `batch-speed --sessions 32` or `quality --configs default`, the cell and common options passed through, the arm's `--engine` and `--model-dir` (default: the common ones), every common `--set`, the arm's keys as `--set` (so they win), then the arm's `--a-arg`/`--b-arg` arguments at the end (a kind option of one arm: `--b-arg=--cache-mark=4000`). With neither `--a` nor `--b` the arms are equal: an A-A check. `--timeout` given applies to every engine job; omitted, each kind's own. Each run directory is an ordinary kind report, and the kinds' own `history.jsonl` lines stay.
- **Metrics** (direction d: +1 higher is better, −1 lower): `speed` `decode_tok_s_median` and `prefill_tok_s` (+1); `batch-speed` `sessions-32` `aggregate_tok_s` (+1); `quality` `default` `kl` (−1) and `top1` (+1).
- **Statistic.** Per round r = ((B₁ + B₂) ÷ (A₁ + A₂))^d (A₁ slot 1, B₁ slot 2, B₂ slot 3, A₂ slot 4); `gain` = median of the rounds' r − 1, positive when B is better; `noise` = the largest |X₁ − X₂| ÷ ((X₁ + X₂) ÷ 2) over both arms of every round; `beyond_noise` = |`gain`| > `noise`. Example: A 10.0, 10.2 and B 10.6, 10.5 give r = 21.1 ÷ 20.2 = 1.04455, `gain` +0.0446, `noise` 0.2 ÷ 10.1 = 0.0198, `beyond_noise` true. A metric missing or `null` in any run of a complete round has null statistics.
- **A failed run** (`oom_killed`, `gate_timeout`, `error`, with its `failed.json`) ends the invocation: no later run starts, the report has the runs so far and statistics over complete rounds only, no `abba` history line, exit 1.
- **Older builds.** A build whose `config` event lacks `moe.host_fill` (before the Host Cache fill) is served after `cache_loaded`, without waiting for `host_cache_loaded`. It has no cap key and no affinity-mask topology, so it runs only at `--cap-gib default --cores 16`; its telemetry fields are `n/a`. `speed`, `quality` and `batch-speed` (so `abba` over them) serve protocols 1 to 6, since they send only protocol 1's requests; the pre-Epic build `98dea9f` speaks 1. Every other kind requires protocol 6. A build without the SSD counters gets batch-speed's four SSD figures `n/a`, and one without the skip counters quality's skip shares 0.
- **Report.** `summary.json`: the common header (from the first run's), `abba` {`kind`, `rounds`, `arms` {`A`, `B`: {`engine`, `model_dir`, `keys`, `args`}}, `cell`}, `runs` [{`round`, `slot`, `arm`, `out`, `status`, `reason`, `started`, `finished`, `metrics`, `telemetry` (the 21 fields; not for `quality`), `memory`, `machine`}] and `statistics` {metric: {`direction`, `ratios`, `gain`, `noise`, `beyond_noise`}}. `summary.md`: the runs in order with start time, load1 start→end, status, the metrics and (not for `quality`) the decode Hot / Host Cache / Offline rates, stall ms per step, prefill stall, demand read and queue means and SSD bytes per decode token by class; then one row per metric. One `history.jsonl` line, `kind` `abba`, headline per metric `gain`, `noise`, `beyond_noise`.

**Device run 2** (2026-11-22, an A-A check: `export TTIOM_TEST_LOCK_WAIT=1800 TTIOM_DEVICE_WAIT=1800; uv run --project python ttiom-eval abba --kind speed --rounds 1 --cap-gib 128 --cores 8`, ttiom `cb8d0d62fb74` clean, tt-metal `670c211f1e`, Model Directory `ds-41-flash-1017-pack2`). Each run started quiet (load1 < 16, io full avg60 < 5), but other Workers' Quickchecks arrived after the gate in both invocations (load1 at the end ≥ 16), so the spec's re-run was taken and both are recorded. A first attempt (`20261122-024527-abba`) ended `gate_timeout` before any engine, with four Quickchecks running.

| invocation | run | decode tok/s | prefill tok/s | load1 start→end |
|---|---|---|---|---|
| `$TTIOM_DATA_DIR/eval/20261122-032137-abba` | r1-1-A | 7.71 | 56.35 | 13.68→7.68 |
| | r1-2-B | 7.34 | 41.39 | 4.77→48.54 |
| | r1-3-B | 7.54 | 40.39 | 7.46→44.82 |
| | r1-4-A | 7.22 | 53.61 | 12.78→12.31 |
| `$TTIOM_DATA_DIR/eval/20261122-040702-abba` (the re-run) | r1-1-A | 6.74 | 44.88 | 6.76→70.04 |
| | r1-2-B | 7.68 | 55.09 | 6.91→8.06 |
| | r1-3-B | 6.66 | 43.11 | 8.06→120.98 |
| | r1-4-A | 6.50 | 53.03 | 11.35→36.19 |

- First invocation: decode `gain` −0.0033, `noise` 0.0662; prefill `gain` −0.2562, `noise` 0.0498, `beyond_noise` true. Both B runs ran under the load of a build that arrived after their gate, and it took a quarter of prefill: the same-arm `noise` cannot see load that falls on one arm's pair.
- Re-run: decode `gain` +0.0828, `noise` 0.1416; prefill `gain` +0.0029, `noise` 0.2441; `beyond_noise` false for both, so |`gain`| ≤ max(`noise`, 0.02). The noise is the load's, not the engine's. No OOM kill; peak RSS 125.2 GiB of the 128 GiB cap in every run. The telemetry's pick rates and SSD bytes are `n/a` until HOST-TIER/PHASE-COUNTERS; demand read 7.65–8.16 ms, queue 1.32–2.16 ms per read.
- So on a shared machine the gate at the start does not keep a run quiet. Read an `abba` only together with its runs' end load, and re-run when any end load1 is ≥ 16.

## Long-horizon checks (`007-QWEN4-35B/QWEN-PERF/FIXES/LONG-CHECK`)

Two checks every QWEN-PERF fix and REMEASURE run against main, beside the Teacher set, so that a change that keeps short-context quality but drifts in long agent sessions is caught. Both use the Qwen long agent sample (`$TTIOM_DATA_DIR/teacher-qwen4/long/`, one segment `long` of 263,604 ids, Teacher rows at every position) cut to the first 129,024 ids, what fits `context_length` 131,072 with room to decode.

### Check 3: long-sample KL at depth (`quality --last`)

```sh
ttiom-eval quality --model-dir $TTIOM_QWEN4_MODEL_DIR --teacher-set long --first 129024 --last 2048 --prefix-prefill \
    --configs default --cap-gib 128 --baseline $TTIOM_DATA_DIR/eval/LONG-CHECK-baseline-long
```

Positions 126,975 … 129,022 (2,048 rows), the 126,975-id history prefilled by one generate, the rows scored from its Restore Point. Pass (`QWEN-PERF/plan.md` decision 3): KL ≤ main's + 0.002 and no confident top-1 drop whose 95 % paired interval excludes 0; a bit-exact change: `default/run.tsv` byte-identical to the baseline's `teacher.tsv` (`cmp`).

### Check 4: multi-turn drift (`ttiom-eval drift`)

`ttiom-eval drift [--teacher-set NAME | --ids FILE] [--first M] [--start S] [--depths K] [--tokens T] [--baseline DIR]` plus the common options (`python/src/ttiom/eval/drift.py`; one config, `default` plus `--set`; not Reproducible Mode; `--timeout` 1800). It replays the transcript as the agent session it was and decodes greedily at K depths:

- **Transcript:** the set's one segment (default `long`), its first M ids (default `context_length` − 2,048 = 129,024). **Turn boundaries:** the position right after each occurrence of the Model's `generation_prompt` (`docs/MODELS.md` § 6.14; Qwen `<|im_start|>assistant\n<think>`, 280 in the sample; a Model without one is refused), found on the original ids.
- **Depths:** targets tₖ = S + k(E − S)/(K − 1), E = M − T, each depth bₖ the last boundary ≤ tₖ; K distinct, else an error. Defaults S 8,192, K 8, T 512 give 7,795; 24,469; 42,533; 56,668; 76,930; 92,201; 111,235; 128,270 (115 turns up to the last).
- **Replay** (one engine; every request `tokens` with `cache.history_end` its prompt length, so the Prompt Cache carries each turn from the previous one): per boundary b in order a generate of ids[0:b] (`max_tokens` 1, temperature 0), request `r<turn>`. At a depth instead: `d<k>-pre`, a generate of ids[0:b − 1] (a Restore Point at b − 1); `d<k>-gen`, ids[0:b] with `max_tokens` T, temperature 0, `ignore_eos` → tokens D; `d<k>-score`, `score(ids[0:b] + D, start=b − 1)` → T rows, positions b − 1 … b + T − 2 (its `cached_tokens` must be b − 1). The next turn continues the transcript (D dropped).
- **Report:** `summary.json` `drift` {`sha256` of the cut ids, `M`, `S`, `K`, `T`, `boundaries`, `depths`, `targets`}; `results` `depths` [{`depth`, `target`, `turn`, `tokens` (D), `finish_reason`, `decode_tok_s`, `rows`}], `requests` [{`id`, `type`, `prompt`, `cached_tokens`, `prefill_ms`, `wall_s`}], `walls` {`replay_s`, `decode_s`, `score_s`}; `default/rows.tsv` (segments `d1` … `dK`, absolute positions) and `default/events.jsonl` (the score events as received).
- **`--baseline DIR`** (another drift report; the same `sha256`, M, S, K, T, boundaries and depths, else an error before the first request): where D ≠ D_base, `d<k>-forced` scores ids[0:b] + D_base too (`default/forced.tsv`); where equal, the own rows serve. Per depth: `first_difference` (token index, or null), `tokens_equal`, `rows_equal` (every score event field but `id`), and `forced` {`positions`, `mean_kl` KL(baseline ‖ this) over the baseline's top 64, `agreement` top-1}; `compare` {`bitwise_equal` (tokens, rows and the `cached_tokens` sequence of the non-forced requests), `mean_kl` over all K·T positions, `max_depth_mean_kl`, `agreement`}.
- **Pass rules** (user-approved): a bit-exact change: every token and row bitwise equal at every depth (`compare.bitwise_equal`). A numerics-changing change: `compare.mean_kl` ≤ max(0.005, R) = 0.00693 overall, and at each depth k `forced.mean_kl` ≤ 2 · max(max(0.005, R), R_k), where R_k is R's run at that depth (user decision 2026-12-12; table below). A miss goes to the user with the numbers before merge. `drift` reports the numbers; it gives no verdict.

### Baselines and R

Main's baselines were built from main 636b8e4f plus LONG-CHECK (the pre-rebase build 47748993, the reports' `ttiom_commit`), with main's numerics. They hold for a change whose base has no later numerics-changing merge; otherwise run them anew at the base.

| baseline | path | from |
|---|---|---|
| check 3 | `$TTIOM_DATA_DIR/eval/LONG-CHECK-baseline-long/teacher.tsv` (+ `.seg.json`, 2,048 rows, sha256 2b9a040d…) | run 4: KL 0.13353, top-1 93.70 %, conf. top-1 98.04 % against the Teacher |
| check 4 | `$TTIOM_DATA_DIR/eval/LONG-CHECK-baseline-drift/` | run 5 |

LONG-CHECK's runs on 2026-12-12 (A = B with DECODE-MOE-COMPACT and PREFILL-MOE-COMBINE reverted):

| run | what | wall | written | result |
|---|---|---|---|---|
| 2 | check 3 on A | 491 s | 2.3 MB | 2,048 rows, `cached_tokens` 126,975 |
| 3 | drift on A | 1,316 s | 13.1 MB | decode 7.9 tok/s; replay 700 s, decode 524 s, score 46 s |
| 4 | check 3 on B, baseline run 2 | 203 s | 2.2 MB | `run.tsv` byte-identical, paired deltas 0 |
| 5 | drift on B, baseline run 3 | 575 s | 13.0 MB | bitwise equal at all 8 depths; decode 16.2 tok/s; replay 225 s, decode 256 s, score 46 s |
| 6 | drift on B with `qwen4.kv_format=bf16`, baseline run 5 | 621 s | 17.4 MB | R |

R is the mean KL(B ‖ B with bf16 KV) over the 4,096 decoded positions: **R = 0.00693**, top-1 agreement 97.78 %. The overall threshold is therefore max(0.005, R) = 0.00693. The per-depth values R_k, and the per-depth bounds of the pass rule that follow from them:

| depth | 7,795 | 24,469 | 42,533 | 56,668 | 76,930 | 92,201 | 111,235 | 128,270 |
|---|---|---|---|---|---|---|---|---|
| R_k mean KL | 0.016586 | 0.021652 | 0.003346 | 0.002398 | 0.001848 | 0.001767 | 0.005870 | 0.001982 |
| agreement | 96.88 % | 95.51 % | 99.02 % | 97.27 % | 99.41 % | 97.85 % | 98.63 % | 97.66 % |
| first difference | 115 | 87 | 55 | 52 | 17 | 109 | 5 | 35 |
| per-depth bound 2 · max(0.00693, R_k) | 0.03317 | 0.04330 | 0.01386 | 0.01386 | 0.01386 | 0.01386 | 0.01386 | 0.01386 |

Drift runs 3, 5 and 6 (before the `prompt_cache_host_used` column) read `ledger_ratio` about 0.78 and `cap_honoured` null under the rule of § memory fields; new drift runs pair the pool's fill with each row's RSS and read true. Peak RSS was 27–29 GiB under a 128 GiB cap, with no OOM.

## Streaming prefill (`005-SSD-STREAMING/PREFILL-STREAM`)

A chunk step's Offline Experts are read through `prefill.stream_slots` stream slots in ascending id, once each (`docs/architecture.md` § 10.7). Four `ttiom-eval speed` runs (8,192-token prompt, 4 chunks of 2,048, 257 tokens; the fill waited for; no `--cold`), 2026-11-23, build stamp `cf036ce` with `ttiom_dirty` true (the uncommitted fullcheck fixes, so the engine code is this Issue's Round 1 head; Round 2 changed only the fallback of a class with no free reserve slot, which these single-prompt runs do not reach, the 32-row steps' claim order back to gate + up first, and the watchdog's marks), one 660p (`nvme0n1`, `/v/data1`) unless noted, `prefill.stream_slots` "auto". Command (`/v/data2/tmp/prefill-stream-runs.sh` runs all four, `/v/data2/tmp/prefill-stream-read-eff.py <run dir> [--compute-bound T] [--replicas]` computes the figures):

```sh
uv run --project python ttiom-eval speed --timeout 1350 --cap-gib <N|default> --cores <8|16> --set host.form=<form> \
    [--set reader.replica_dirs="$TTIOM_REPLICA_DIRS"]
```

The bound is min(compute-bound rate, chunk tokens × drive rate ÷ the chunk's Offline bytes, averaged over the chunks); the drive rate is the `reader` diag's calibrated rate at start, summed over the drives holding the form's pack. IQ2_XS's compute-bound rate is run (1)'s; MXFP4's is prompt tokens ÷ (prefill wall − `stream_stall_ms`). The span gap is prefill wall − Σ `stream_span_ms` (the time between layers' read spans).

| Run | Form, cap, cores | Drive rate | Prefill tok/s | Bound tok/s | Ratio (≥ 0.8) | demand ÷ Offline bytes | `stream_stall_ms` | `stream_span_ms` | Span gap | Read ms mean (queue) | Decode tok/s | Load, io full avg60 (start → end) |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|
| (1) | IQ2_XS, default (every Host Variant resident), 8 | 1.29 GB/s | 59.85 | (compute-bound) | — | — (no Offline) | 0 | 0 | — | — | 9.58 | 25.2 → 7.4, 2.2 → 3.1 |
| (2) | IQ2_XS, 64 GiB, 8 | 1.29 GB/s | 40.84 | 37.74 (disk) | 1.08 | 1.00 (279.2 GB) | 75,357 | 191,950 | 4.3 % | 6.46 (31.8) | 1.83 | 7.4 → 8.4, 3.1 → 7.5 |
| (3) | MXFP4, 64 GiB, 8 | 1.29 GB/s | 16.79 | 13.96 (disk; compute 93.4) | 1.20 | 1.00 (754.7 GB) | 400,116 | 479,360 | 1.7 % | 11.93 (68.7) | 0.64 | 8.4 → 7.9, 7.5 → 9.9 |
| (4) | MXFP4, 64 GiB, 16, three Replicas | 1.29 + 4.34 + 1.32 = 6.95 GB/s | 65.63 | 75.34 (disk; compute 157.9) | 0.87 | 1.00 (755.5 GB) | 72,924 | 116,643 | 6.6 % | 8.57 (37.9) | 1.92 | 7.4 → 18.5, 9.6 → 3.0 |

- **Read efficiency:** the measured rates exceed the calibrated ones on the 660p (stream bytes ÷ spans 1.45 GB/s in (2), 1.57 GB/s in (3)), so (2) and (3) lie above their disk bound. Each Offline Expert is read once per chunk: `ssd_demand_bytes` = `stream_bytes` = `stream_offline_bytes`.
- **Three Replicas (4):** `stream_bytes ÷ stream_span_ms` = 6.48 GB/s = 0.932 × the 6.95 GB/s calibrated sum (≥ 0.85). Bytes per drive 155.1 GB (660p `/v/data1`), 449.1 GB (SN3000 `/`), 151.3 GB (660p `/v/data2`). The SN3000's rate as the reader measured it, 4.25 GB/s, is 2 % below its calibrated 4.34 GB/s: no throttling, no repeat (`spec.md` § Measurements). NVMe temperatures at start 48, 65, 47 °C.
- **No read-ahead follow-up:** the span gaps (4.3 %, 1.7 %, 6.6 % of the prefill wall) stay under the 10 % that `exclusions.md` sets for capturing read-ahead into the next layer.
- Memory: every capped run `cap_honoured` true, peak RSS 61.3-62.0 GiB at 64 GiB.
- Reports: `$TTIOM_DATA_DIR/eval/prefill-stream-run{1,2,3,4}-20261123-*`.

## Prefill layer-skip (`005-SSD-STREAMING/LAYER-SKIP`)

`prefill.layer_skip` (off by default; `docs/architecture.md` § 3.1) skips the source's FFN and the layers after it for the chunks that end at or before P − 2,414: 2 of the speed prompt's 4 chunks at chunk 2,048. Gate (2026-11-25): `ttiom-eval abba --kind speed --cores 16 --b prefill.layer_skip=true` with `--cap-gib default` and `--cap-gib 64` (IQ2_XS, the Model Directory's one drive), 2 rounds each, build `37e9414` (the engine code of `5bd223b`), tt-metal `670c211f1e`; reports under `/v/data2/tmp/layer-skip-gate/` (script `/v/data2/tmp/layer-skip-gate.sh`). Every run started past the quiet gate; other Workers' jobs arrived during several (end load1 up to 103).

| cell | chunk | round | off (A) prefill tok/s | on (B) prefill tok/s | ratio | run ids (start) | end load1 of the runs |
|---|---|---|---|---|---|---|---|
| 16 cores, default cap ("186 GB"), IQ2_XS | 2,048 | 1 | 109.0, 93.6 | 167.5, 170.4 | 1.668 | `abba-default/r1-*` (00:42-01:08) | 20.7, 14.1, 12.7, 102.9 |
| | | 2 | 129.4, 128.9 | 171.7, 171.5 | **1.329** | `abba-default/r2-*` (01:08-02:08) | 11.4, 12.1, 13.3, 12.6 |
| 16 cores, 64 GB, IQ2_XS, one drive | 2,048 | 1 | 39.7, 39.1 | 50.9, 51.6 | **1.301** | `abba-64/r1-*` (02:08-02:50) | 17.8, 29.3, 18.9, 16.8 |

- The default cell's round 1 has both A runs under later load (they lost up to a third of prefill), so its 1.668 overstates; round 2, whose runs all ended below load1 16, gives 1.329 against the prediction's 1.327 (`../LAYER-SKIP-CHECK` findings § 8, `research/predict_skip.py`: 130.0 → 172.5). Decode is unchanged: 9.78-9.90 tok/s in every run.
- The 64 GB cell is SSD bound: 1.301 against the predicted 1.343 (37.8 → 50.8). Its round 2 stopped at a `gate_timeout` (another Worker's speed run) after `r2-1-A` (39.5).
- Streamed MXFP4 at 64 GB over the three Replicas (`engine_layer_skip_stream`, Reproducible, one run each): prefill 118.8 s → 84.4 s (×1.41), streamed Offline bytes 699.2 → 525.6 GB, demand bytes equal to them.
- **Under Prefill Sweeps** (`005-SSD-STREAMING/LAYER-MAJOR-SWEEP`, after these runs): a sweep call never skips (`docs/architecture.md` § 3.1). The default cell keeps every record resident, so "auto" runs no sweep there and its ratio stands. The 64 GB cells keep Host Form records Offline, so "auto" makes the speed prompt one sweep that skips nothing; the ratios above hold there with `prefill.sweep_tokens` set to the chunk, while the sweep alone reads each Offline Expert once per prompt (§ Prefill Sweep, run (g): 219.6 GB against the chunks' 754.7 GB in run (c) of § Prefill chunk growth). In `engine_layer_skip_stream`'s cell (three Replicas, head `3a18912`), the key on with "auto" (one 8,192-row sweep, nothing skipped) took prefill 41.9 s and 204.1 GB of demand, against 85.9 s skipping at sweep_tokens 2,048 and 113.3 s off.

## Prefill chunk growth (`005-SSD-STREAMING/PREFILL-WINDOW`)

A grown chunk (`prefill.chunk_tokens` > 2,048, the R shape at open) reads each Offline Expert once per more rows, at the cost of Expert Cache slots; at `sessions` > 1 a chunk takes at most `prefill.shared_chunk_tokens` rows while another request has a part ready (`docs/engine.md` § Generation). Five `ttiom-eval speed` runs as in § Streaming prefill (8,192-token prompt, 257 tokens, the fill waited for, no `--cold`, one 660p `nvme0n1`, 8 cores, `prefill.stream_slots` "auto", `sessions` 1), 2026-11-23/24, build stamp `b0a06c0` (`ttiom_dirty` false), one device job each, 5.1–16.4 min of engine time; each wrote under 0.3 MiB (its report; `placement.profile.shipped_only`, so no Usage Profile save). Command (`/v/data2/tmp/prefill-window-runs.sh <worktree> [a b c d r]` runs them, `/v/data2/tmp/prefill-stream-read-eff.py <run dir> [--compute-bound T]` computes the figures):

```sh
uv run --project python ttiom-eval speed --timeout 1350 --cap-gib <64|default> --cores 8 --set host.form=<form> \
    --set prefill.chunk_tokens=<R>
```

For a longer prompt add `--prompt-tokens 32768`: the 32,768-id pair (`python/src/ttiom/eval/data/<model>/speed-prompt-32k.ids.json`, the served Model's), `005-SSD-STREAMING/LAYER-MAJOR-SWEEP`'s cell. `--cache-mark P` sends the prompt with one Prompt Cache mark at token position P (`cache.marks` [P]; `results.cache_mark`), a cut of its prefill there (§ Prompt Cache).

Bound and ratio as in § Streaming prefill. IQ2_XS's compute-bound rate is run (r)'s at 4,096 and PREFILL-STREAM's run (1), 59.85, at 2,048; MXFP4's is prompt tokens ÷ (prefill wall − `stream_stall_ms`). TTFT is `prefill_ms` (the first sample adds < 0.1 s).

| Run | Form, cap, chunk | `cache_slots` (reserve MiB) | Prefill tok/s | TTFT s | Bound tok/s | Ratio (≥ 0.8) | demand ÷ Offline bytes | `stream_stall_ms` | Span gap | Decode tok/s | Peak RSS (cap honoured) | Load, io full avg60 (start → end) |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|:--|
| (a) | IQ2_XS, 64 GiB, 2,048 | 824 (600) | 40.95 | 200.1 | 37.74 (disk) | 1.09 | 1.00 (279.2 GB) | 80,538 | 4.3 % | 1.85 | 61.4 GiB (yes) | 2.0 → 7.4, 3.6 → 8.4 |
| (b) | IQ2_XS, 64 GiB, **4,096** | 737 (600) | **61.22** | 133.8 | 63.2 (compute, (r)) | **0.97** | 1.00 (157.4 GB) | 5,641 | 8.8 % | 1.84 | 61.4 GiB (yes) | 7.4 → 7.4, 8.1 → 8.4 |
| (c) | MXFP4, 64 GiB, 2,048 | 824 (600) | 16.98 | 482.4 | 13.96 (disk; compute 105.3) | 1.22 | 1.00 (754.7 GB) | 404,580 | 1.6 % | 0.63 | 61.3 GiB (yes) | 7.4 → 7.8, 8.4 → 9.9 |
| (d) | MXFP4, 64 GiB, **8,192** | 533 (1,112) | **57.60** | 142.2 | 48.46 (disk; compute 124.0) | **1.19** | 1.00 (217.4 GB) | 76,153 | 5.4 % | 0.57 | 61.4 GiB (yes) | 7.8 → 7.4, 9.9 → 10.4 |
| (r) | IQ2_XS, default (every Host Variant resident), 4,096 | 737 (600) | 63.2 | 129.7 | (compute-bound) | — | — (no Offline) | 0 | — | 10.03 | 141.9 GiB (yes) | 7.4 → 6.6, 10.4 → 6.3 |

- **Drive rate** 1.29 GB/s calibrated at start in every run. No allocation failure; every run's `cap_honoured` true.
- **Against PREFILL-MEASURE's no-window model** (findings § No-window predictions): (b) 61.2 against 60.9 predicted, (d) 57.6 against 50.8; slots 737 and 533 against 738 and ≈ 537. A grown chunk is worth 1.5× at IQ2_XS / 64 GB (40.9 → 61.2) and 3.4× at MXFP4 / 64 GB (17.0 → 57.6), for 87 and 291 Expert Cache slots, which shows in decode (MXFP4 0.63 → 0.57 tok/s).
- **Layer-major sweep (Spec § Layer-major sweep, SSD-bound when prefill < 0.9 × compute-bound):** IQ2_XS at 4,096 is not SSD-bound (61.2 ≥ 0.9 × 63.2 = 56.9); MXFP4 at 8,192 is (57.6 < 0.9 × 124.0 = 111.6; disk share 0.95, `stream_stall_ms` 54 % of the wall), captured as `005-SSD-STREAMING/LAYER-MAJOR-SWEEP`.
- **All resident at 8,192 (8 cores):** IQ2_XS at the default cap opens at `cache.reserve_mib` 1,112 (533 slots) and completes at 62.5 tok/s with the default `step_timeout_ms` (120 s), though its one chunk takes 131.0 s: each layer of a chunk step marks progress (`docs/ENGINE-JSONL.md` § Lifecycle). Before that mark the chunk was `step_timeout` (62.6 tok/s only with `--set step_timeout_ms=300000`). Rerun 2026-11-24, build `341179b`, `/v/data2/tmp/step-watchdog-grown-chunk-runs.sh <worktree>`, load 2.0 → 6.0, I/O `full avg60` 4.4 → 5.9.
- Reports: `$TTIOM_DATA_DIR/eval/prefill-window-run{a,b,c,d,r}-2026112*`, the all-resident 8,192 runs `prefill-window-runs1-20261123-231209` (300 s timeout) and `step-watchdog-grown-chunk-run-20261124-021229` (default).

## Prefill Sweep (`005-SSD-STREAMING/LAYER-MAJOR-SWEEP`)

A Prefill Sweep (`prefill.sweep_tokens`, `docs/architecture.md` § 3.2) runs one call's W chunks of the R shape layer by layer, so each Offline Expert is read once per sweep instead of once per chunk. Five `ttiom-eval speed` runs as in § Prefill chunk growth (MXFP4, 64 GiB, 8 cores, one 660p `nvme0n1` calibrated at 1.29 GB/s, 257 tokens, the fill waited for, `sessions` 1), 2026-11-25, build stamp `d91072b` (dirty with test-only changes; its `src/`, `include/` and `app/` are those of the Issue's last commit), one device job each, 10.8–18.9 min, in the order f, e, g, h, d′. Load (1-min) 2.5–11.6 and I/O `full avg60` 7.1–13.2 across them, the machine otherwise idle but for another Worker's queued device jobs. `/v/data2/tmp/layer-major-sweep/runs.sh <worktree> [e f dp g h]` runs them, `/v/data2/tmp/layer-major-sweep/read-eff.py <run dir>` computes the figures (the disk bound over the whole prompt: prompt tokens × drive rate ÷ Offline bytes read). Compute-bound = prompt tokens ÷ (prefill wall − `stream_stall_ms`).

| Run | Prompt, chunk, `sweep_tokens` | `cache_slots` | Host Cache GB | Prefill tok/s | TTFT s | Compute-bound tok/s | Disk bound tok/s | demand ÷ Offline bytes | `stream_stall_ms` | Decode tok/s | Peak RSS (cap honoured) |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|
| (e) | 32,768, 8,192, 8,192 (no sweep) | 533 | 62.22 | 57.02 | 574.6 | 122.9 | 48.5 | 1.00 (868.9 GB) | 307,999 | 0.55 | 61.4 GiB (yes) |
| (f) | 32,768, 2,048, "auto" = **32,768** | 588 | 59.98 | **110.89** | 295.5 | 114.1 | 186.9 | 1.00 (225.5 GB) | 8,409 | 0.53 | 61.3 GiB (yes) |
| (d′) | 8,192, 8,192, 8,192 (no sweep) | 533 | 62.22 | 57.59 | 142.3 | 123.9 | 48.5 | 1.00 (217.4 GB) | 76,133 | 0.57 | 61.4 GiB (yes) |
| (g) | 8,192, 2,048, "auto" = 32,768 | 588 | 59.98 | 56.97 | 143.8 | 124.4 | 48.0 | 1.00 (219.6 GB) | 77,928 | 0.56 | 61.1 GiB (yes) |
| (h) | 8,192, 2,048, 8,192 | 777 | 62.79 | 57.54 | 142.4 | 126.1 | 48.6 | 1.00 (216.6 GB) | 77,378 | 0.63 | 61.3 GiB (yes) |

- **32,768 tokens:** the sweep is 0.97 × its compute-bound rate (≥ 0.9), 1.94× the 8,192 chunk, which reads the Offline set 4 times (868.9 GB against 225.5 GB) and stalls 54 % of its wall. The sweep's stall is 2.8 % of its wall; its span gap (wall − Σ stream spans) is 12.4 %, where the drive idles, which includes each layer's segments A before its job starts (`docs/architecture.md` § 10.7, late start). Decode drops to 0.53 tok/s on 588 slots.
- **8,192 tokens:** the prompt is one chunk at 8,192, so a sweep saves nothing but slots: all three are SSD-bound at 57.0–57.6 tok/s. The 8,192 sweep store keeps 777 slots and decodes at 0.63 tok/s (run (c)'s rate at 824); "auto"'s 32,768-row store keeps 588 (0.56 tok/s).
- **Against § 10.7's Expected cells:** (f) 110.9 against ≈ 90–105 predicted, 588 and 777 slots against ≈ 589 and ≈ 777; the store costs 236 slots at 32,768 rows. `memory_ledger` shows "auto" at 32,768 in (f) and (g), the sweep's host entries 2.35 GB (`prefill_sweep`) and a Host Form scratch of 1.24 GB (at 32,768 rows), so against chunk 8,192's ledger ((e), (d′)) a Host Cache 2.23 GB smaller (3,190 against 3,309 MXFP4 records resident).
- The default `step_timeout_ms` (120 s) held through (f)'s 295 s sweep.
- Reports: `$TTIOM_DATA_DIR/eval/layer-major-sweep-run{e,f,dp,g,h}-20261125-*`.

## Prompt Cache (`006-CACHE/PERF`)

What the Prompt Cache (`docs/engine.md` § Prompt Cache) costs and saves on the device. Runs of 2026-11-29, one at a time, each with `--cap-gib 150 --cores 16 --cold` (`MemoryMax` 150 GiB: hardware row `16c-128`, whose MXFP4 values, chunk 2,048, sweep 8,192, no skip, are the default row's), `sessions` 1, `TTIOM_DEVICE_WAIT=1800`; build stamps per run below (all clean: `2f70965` and `5a48e68` are `main` with the Python tools of `006-CACHE/PERF` on top, before and after `006-CACHE/HOST-TIER-SPEED-COST`'s 1 GiB "auto" host Tier; `c86f9a4` is that Issue's branch, the same engine code as `5a48e68`), tt-metal `670c211f1e`, Model Directory `ds-41-flash-1017-pack2` (MXFP4 Host Form, on `nvme0n1`, `/v/data1`). Cache dirs on `nvme2n1` (`/v/data2`, `$TTIOM_TMP_DIR`'s drive, the same 660p model as the pack's drive; `packs` [] in the `reader` diag, as § Prompt Cache of `docs/engine.md` advises). Reports under `$TTIOM_DATA_DIR/eval/`. Load1 and I/O `full avg60` are start → end of each engine; an engine's own 16 cores take load1 to ≈ 15–17 by its end.

### Restore cost (`ttiom-eval cache-restore`)

`ttiom-eval cache-restore [--prompt-tokens N] [--repeats K] [--cache-dir D] [--keep-cache]` (`python/src/ttiom/eval/cache_restore.py`) prefills P0 (N = 100,000 token ids: BOS + the 32K speed pair's ids, repeated) cold in engine 1, then K times a 1,024-token side prompt Q (which takes P0's chain out of the one Session) and P0 + a distinct 64-id suffix: a host restore. The engine's clean exit flushes the store to D (`prompt_cache.ssd.dirs` [D, 16 GiB], `persist` true); before each of K fresh engines D's files are fsynced and dropped (`POSIX_FADV_DONTNEED`), and each restores P0 + a new suffix from the SSD Tier. `max_tokens` 1, temperature 0. Restore cost: `restore_ms` from the host Tier; from the SSD Tier the client's wall time from writing the request to its admission `progress` − `tokenize_ms` (the arrival lookup and prefetch come before `queue_ms`). `summary.json` `results` {`cold`, `host`, `ssd`, the medians, `host_ok` (≤ 500 ms), `ssd_ok` (≤ 1.5 s)}, `cache_dir` {`path`, `drive`, `mount`, `bytes`}.

Command: `uv run --project python ttiom-eval cache-restore --timeout 5400 --cap-gib 150 --cores 16 --cold`; build stamp `5a48e68` (`937aa24` with this Issue's tools: the 1 GiB "auto" host Tier), report `20261129-122848-cache-restore` (39.9 min). Cold prefill of P0: 1,095.7 s (91.3 tok/s); its Entry stored 100,000 tokens. The host Tier ("auto") was 1 GiB (1,073,741,824 B) taken from the Host Cache, `source` `host_cache`; D held 372.4 MB after the run.

| restore | Tier | matched / cached | `restore_ms` | wall ms | cost ms | drive bytes | suffix prefill s | load1, io avg60 start → end |
|---|---|---|---|---|---|---|---|---|
| host 1 | host | 100,000 / 100,000 | 64.9 | 74.1 | 64.9 | 0 | 24.3 | engine 1: 0.29 → 16.29, 0.08 → 3.95 |
| host 2 | host | 100,000 / 100,000 | 64.9 | 73.9 | 64.9 | 0 | 23.2 | |
| host 3 | host | 100,000 / 100,000 | 64.8 | 74.1 | 64.8 | 0 | 21.7 | |
| SSD 1 | ssd | 100,000 / 100,000 | 316.0 | 364.2 | 364.2 | 284,938,240 | 23.1 | 9.95 → 6.72, 2.39 → 50.63 |
| SSD 2 | ssd | 100,000 / 100,000 | 296.5 | 343.3 | 343.3 | 284,938,240 | 23.3 | 0.57 → 5.43, 4.17 → 49.98 |
| SSD 3 | ssd | 100,000 / 100,000 | 296.5 | 342.6 | 342.6 | 284,938,240 | 20.4 | 0.57 → 4.47, 4.11 → 52.21 |
| **median** | | | | | **host 64.9** (≤ 500), **SSD 343.3** (≤ 1,500) | | | |

- A host restore of 100K tokens copies ≈ 325 MB in 65 ms: 5.0 GB/s, near the 6.5 GB/s measured for tiled PCIe writes on this link; `queue_ms` 0, `tokenize_ms` 0 (token ids). The host Tier's size (1 GiB here, 2 GiB at `2f70965`: 65.0 ms, `20261129-034922-cache-restore`) does not change it.
- An SSD restore is the drive's: 285 MB at ≈ 0.8 GB/s wall (≈ 1.0 GB/s after the ≈ 65 ms upload), under the 660p's 1.29 GB/s calibrated pack rate. The client sees 46–48 ms more than `restore_ms` (the arrival lookup and prefetch). At `2f70965`: 287–303 MB, median 364.9 ms.
- A restore turns 1,096 s of prefill into 0.07–0.36 s plus the suffix's 20–24 s (64 tokens at 100K context, MXFP4).
- The SSD engines' end I/O pressure (≈ 50) is their own startup fill of the Host Cache, before the restore. Engine 1 ends at load1 16.29: its own 18-minute prefill on 16 cores, no other job.

### No slowdown (`abba`, cache off as A)

`ttiom-eval abba --kind speed --cap-gib 150 --cores 16 --cold --a prompt_cache.host.mib=0` (B: the defaults, no `prompt_cache` key: host Tier "auto"), and the same with `--b 'prompt_cache.ssd.dirs=[{"path":"/v/data2/tmp/ttiom-eval-cache/abba-ssd","max_gib":16}]' --b prompt_cache.ssd.persist=false` (host + SSD; `persist` false so every B prompt is cold; one 8,448-token Entry, ≤ 33 MB, written per B run). 2 rounds, 8,192-token speed prompt. Build stamp `c86f9a4` (`006-CACHE/HOST-TIER-SPEED-COST`'s branch, whose engine code is the merged `937aa24`'s: the "auto" host Tier takes 1 GiB from the Host Cache, B's `ready.prompt_cache.host` 1,073,741,824 B, source `host_cache`, Host Cache slots 8,241 → 8,184); these are that Issue's runs, with the same commands, taken here.

| cell, report | run | decode tok/s | prefill tok/s | Offline rate (decode) | load1 start → end | io avg60 start → end |
|---|---|---|---|---|---|---|
| host, `20261129-095131-abba` | r1-1-A | 3.251 | 95.60 | 0.0555 | 9.32 → 15.14 | 3.71 → 5.83 |
| | r1-2-B | 3.334 | 96.58 | 0.0538 | 9.18 → 15.38 | 3.54 → 5.98 |
| | r1-3-B | 3.457 | 96.61 | 0.0503 | 9.32 → 14.98 | 3.62 → 6.35 |
| | r1-4-A | 3.446 | 96.19 | 0.0505 | 9.27 → 15.09 | 3.85 → 6.24 |
| | r2-1-A | 3.515 | 95.53 | 0.0488 | 9.14 → 15.64 | 3.78 → 6.29 |
| | r2-2-B | 3.250 | 95.43 | 0.0545 | 9.63 → 15.67 | 3.81 → 5.92 |
| | r2-3-B | 3.347 | 95.78 | 0.0525 | 9.50 → 15.61 | 3.59 → 6.11 |
| | r2-4-A | 3.438 | 96.88 | 0.0504 | 9.46 → 15.11 | 3.70 → 6.37 |
| host + SSD, `20261129-112745-abba` | r1-1-A | 3.432 | 96.61 | 0.0498 | 8.06 → 15.31 | 2.96 → 6.26 |
| | r1-2-B | 3.437 | 95.84 | 0.0507 | 9.28 → 15.64 | 3.80 → 6.22 |
| | r1-3-B | 3.416 | 96.51 | 0.0508 | 9.48 → 15.08 | 3.77 → 6.25 |
| | r1-4-A | 3.426 | 96.64 | 0.0515 | 9.14 → 15.24 | 3.79 → 6.27 |
| | r2-1-A | 3.428 | 96.32 | 0.0503 | 9.24 → 14.88 | 3.68 → 6.13 |
| | r2-2-B | 3.317 | 96.37 | 0.0546 | 9.02 → 15.77 | 3.72 → 5.97 |
| | r2-3-B | 3.264 | 95.78 | 0.0535 | 9.55 → 15.35 | 3.62 → 6.05 |
| | r2-4-A | 3.366 | 96.16 | 0.0537 | 9.30 → 15.39 | 3.67 → 5.99 |
| host + SSD, the first invocation, `20261129-103918-abba` | r1-1-A | 3.436 | 97.51 | 0.0500 | 9.15 → 15.10 | 3.74 → 6.22 |
| | r1-2-B | 3.262 | 94.44 | 0.0525 | 9.15 → 15.19 | 3.77 → 6.05 |
| | r1-3-B | 3.344 | 96.33 | 0.0516 | 9.20 → 15.16 | 3.67 → 6.20 |
| | r1-4-A | 3.459 | 96.24 | 0.0500 | 9.18 → 15.61 | 3.76 → 6.30 |
| | r2-1-A | 3.267 | 95.54 | 0.0532 | 9.46 → 15.62 | 3.82 → 6.14 |
| | r2-2-B | 3.313 | 95.72 | 0.0521 | 9.46 → 15.51 | 3.72 → 6.11 |
| | r2-3-B | 3.336 | 95.24 | 0.0523 | 9.40 → 15.52 | 3.71 → 6.22 |
| | r2-4-A | 3.462 | 95.22 | 0.0494 | 9.41 → 15.32 | 3.77 → 6.17 |

| cell | decode `gain` (noise) | prefill `gain` (noise) | bound ≥ −0.02 |
|---|---|---|---|
| host | −0.0185 (0.0582) | +0.0005 (0.0140) | met, both |
| host + SSD | −0.0160 (0.0182) | −0.0032 (0.0069) | met, both |
| host + SSD, first invocation | −0.0269 (0.0578) | −0.0072 (0.0197) | decode missed, within its noise |

- The cost left is the Host Cache's: at this cap "auto" has no ledger slack, so it takes 1 GiB from the Host Cache, 57 of 8,224 Host Variants Offline (≈ 1 % decode, ≈ 0.7 % cold prefill per GiB, `docs/engine.md` `prompt_cache.host.mib`). The cache's own work per request: `save_ms` ≈ 8 ms, `snapshot_ms` 0.
- At `2f70965` (4 GiB taken, 2 GiB with SSD dirs) the host cell missed: decode −0.0390 (0.0114), prefill −0.0286 (0.0148), `20261129-042906-abba`; host + SSD +0.0115 (0.0440) / −0.0161 (0.0306), `20261129-071856-abba`. Captured and fixed as `006-CACHE/HOST-TIER-SPEED-COST`.
- The host + SSD cell's first invocation at 1 GiB ended every run at load1 < 16 and missed on decode by 0.007, inside its 0.058 noise (one B run at 3.262, round 1); the second, S′, run once more under `006-CACHE/HOST-TIER-SPEED-COST`'s one-re-run rule, meets the bound with 3× less noise. Both invocations pooled (4 rounds) give decode ≈ −0.0216, just past −0.02 but within either's noise, so "met" means not shown to miss. Both prefill gains meet it.

### Mark cut (`speed --cache-mark`, cache on in both arms)

`ttiom-eval abba --kind speed --rounds 1 --cap-gib 150 --cores 16 --b-arg=--cache-mark=4000`, and the same with `--set host.form=iq2_xs --set prefill.chunk_tokens=4096 --set prefill.sweep_tokens=4096 --set prefill.layer_skip=true` (the default row's IQ2_XS values). A mark at 4,000 of the 8,192-token prompt is out of the ring's reach of its call's end, so it cuts the prefill there. Cost per cut = B's prefill s − A's (means of the round; prefill s = `prompt_tokens` ÷ `prefill_tok_s`).

| cell, build, report | run | prefill calls | prefill s | prefill tok/s | stream GB | decode tok/s | load1 start → end | io avg60 start → end |
|---|---|---|---|---|---|---|---|---|
| MXFP4 (defaults), `5a48e68`, `20261129-130843-abba` | r1-1-A | 1 | 87.51 | 93.62 | 114.2 | 3.285 | 0.36 → 15.04 | 4.30 → 5.98 |
| | r1-2-B | 2 | 158.89 | 51.56 | 218.9 | 3.385 | 9.18 → 16.16 | 3.63 → 3.10 |
| | r1-3-B | 2 | 159.01 | 51.52 | 218.9 | 3.360 | 9.79 → 15.66 | 1.88 → 3.01 |
| | r1-4-A | 1 | 87.51 | 93.61 | 114.2 | 3.389 | 15.66 → 14.74 | 3.01 → 6.06 |
| MXFP4, `2f70965` (4 GiB host Tier), `20261129-080706-abba` | r1-1-A | 1 | 87.39 | 93.74 | 117.4 | 3.329 | 7.93 → 15.55 | 3.13 → 5.86 |
| | r1-2-B | 2 | 161.76 | 50.64 | 225.1 | 3.270 | 9.42 → 16.39 | 3.55 → 2.96 |
| | r1-3-B | 2 | 159.31 | 51.42 | 225.1 | 3.278 | 9.93 → 16.50 | 1.79 → 3.08 |
| | r1-4-A | 1 | 88.13 | 92.95 | 117.4 | 3.374 | 10.00 → 15.07 | 1.80 → 5.85 |
| MXFP4, `2f70965`, the first invocation, `20261129-060808-abba` | r1-1-A | 1 | 87.34 | 93.80 | 117.4 | 3.344 | 11.18 → 15.73 | 4.36 → 5.77 |
| | r1-2-B | 2 | 161.79 | 50.63 | 225.1 | 3.315 | 9.53 → 15.97 | 3.50 → 2.92 |
| | r1-3-B | 2 | 160.03 | 51.19 | 225.1 | 3.269 | 15.97 → 16.40 | 2.92 → 3.00 |
| | r1-4-A | 1 | 88.38 | 92.69 | 117.4 | 3.305 | 9.94 → 15.62 | 1.75 → 5.68 |
| IQ2_XS + layer skip, `2f70965`, `20261129-063358-abba` | r1-1-A | 2 | 47.20 | 173.58 | 0 | 9.859 | 13.22 → 12.79 | 4.97 → 20.68 |
| | r1-2-B | 3 | 67.25 | 121.81 | 0 | 9.804 | 2.84 → 12.45 | 4.62 → 15.03 |
| | r1-3-B | 3 | 67.28 | 121.76 | 0 | 9.841 | 2.77 → 11.35 | 3.36 → 15.01 |
| | r1-4-A | 2 | 47.26 | 173.34 | 0 | 9.923 | 2.52 → 11.82 | 3.35 → 20.87 |

| cell | prefill `gain` (noise) | cost per cut | decode `gain` (noise) |
|---|---|---|---|
| MXFP4 (defaults), `5a48e68` | −0.4494 (0.0007) | **71.4 s** | +0.0108 (0.0312) |
| MXFP4, `2f70965`: two invocations | −0.4533 (0.0152); −0.4540 (0.0119) | 72.8 s; 73.0 s | −0.0231 (0.0132); −0.0097 (0.0142) |
| IQ2_XS + layer skip, `2f70965` | −0.2979 (0.0014) | **20.0 s** | −0.0070 (0.0064) |

- The MXFP4 cell's B runs end at load1 15.7–16.5 in all three invocations (one run at 16.16 in `5a48e68`'s, both at 16.4–16.5 in `2f70965`'s second): their own 159–162 s prefill on 16 cores, as the cell's A runs reach 14.7–15.7 with half of it; the invocations agree within 2.5 % on the cost per cut, so the last one is taken and not re-run.
- MXFP4 (defaults): the cut splits the prompt's one 8,192-row Prefill Sweep into two calls, and each reads the Offline set: 114.2 → 218.9 GB streamed at 1 GiB of host Tier (117.4 → 225.1 GB at 4 GiB), so a cut costs one more sweep's reads.
- IQ2_XS with the layer skip: everything is resident (0 GB streamed), so the host Tier's size does not enter; the cut makes the first chunk end at 4,000, before 8,192 − 2,414, where it ran all layers: `prefill_skipped_rows` 4,096 → 0.

### Cache off is the old path (Reproducible Mode)

`ttiom-eval speed --cap-gib 150 --cores 16 --cold --set reproducible=true` with the base build (`--engine`, `main` at `7513d2c`, before 006-CACHE's first merge, built in a scratch worktree), with this build, and with this build `--set prompt_cache.reproducible=true` (the cache on: a cold miss, `ready.prompt_cache.host` 4 GiB from the Host Cache, warning `prompt_cache_reproducible`).

| build | report | prefill tok/s | decode tok/s | load1 start → end | io avg60 start → end |
|---|---|---|---|---|---|
| `7513d2c` | `20261129-065431-speed` | 97.2 | 1.46 | 2.14 → 16.31 | 3.45 → 3.69 |
| `2f70965` | `20261129-070312-speed` | 96.0 | 1.46 | 9.22 → 16.42 | 2.24 → 3.67 |
| `2f70965`, `prompt_cache.reproducible=true` | `20261129-071054-speed` | 94.5 | 1.37 | 9.95 → 16.53 | 2.22 → 3.57 |

- The 257 generated token ids of the three runs are equal.
- Run at `2f70965`, not repeated at `5a48e68`: `006-CACHE/HOST-TIER-SPEED-COST` changes only how much of the Host Cache the "auto" host Tier takes (4 → 1 GiB); the third run already took 4 GiB that the first two keep, with equal ids, and its cold miss reads nothing from the Tier.

## 32 Sessions (`ttiom-eval batch-speed`)

`python/src/ttiom/eval/batch.py`: 1, 8 and 32 Sessions on one engine each (`docs/architecture.md` § 8.2), the committed prompts cut to 512 ids, all written at once, greedy with `ignore_eos`. Options beside the common ones (`--cap-gib`, `--cores`, `--set`, `--cold`, `--timeout`, `--fake`):

- `--sessions N[,N…]`: a subset of 1, 8, 32 (default all), run in that order.
- `--tokens T`: each request's `max_tokens` (default 1,024); every request must end `length` with T tokens, and each Session needs max(1, 128 · T ÷ 1,024) tokens in W.

W runs from the last Session's first token to the first `final`. Columns per configuration: aggregate tok/s (W's tokens ÷ its length), the per-Session median tok/s, decode ms p10/p50/p90/p99 (the tokens' `ms` in W, pooled), `chunk_stall_ms_p99`, TTFT p50 and max, `kv_mib`, `cache_slots`, the Hot share and the SSD columns below. `chunk_stall_ms_p99` is the decode stall across streamed chunks: the p99 of every Session's token intervals after its first that end at or before W's start, while later Sessions still prefill (each holds another Session's prefill call, § 8.2.5 rule 1); null at one Session. The telemetry table (§ Telemetry, pooled) gives the per-tier pick shares. Its `*_ssd_*_bytes_per_token` fields divide each request's engine-wide bytes since its previous call by its own tokens, so above one Session they also carry the other Sessions' reads (about N times too high at N Sessions) and are not comparable across Session counts.

The SSD columns, from the finals (`stream_figures`) and the `reader` diag:

- `ssd_bytes_per_token` (SSD MB/token): the reader's bytes of every class over the longest-lived request's lifetime (`stats.ssd_*_bytes`; every request is admitted at once, so it spans the run) ÷ all requests' prompt and generated tokens. This is the SSD bytes per token to compare across Session counts.
- `decode_demand_bytes_per_step`: Σ decode (`demand_bytes` − `stream_bytes`) ÷ Σ decode `steps`, the 32-row steps' demand reads per step (per call, so a shared step counts whole for each of its Sessions).
- `demand_ratio`, the 32-row steps' read efficiency: Σ decode (`demand_bytes` − `stream_bytes`) ÷ Σ decode `demand_offline_bytes`, 1.00 when each distinct Offline Expert is read once a step; null without Offline bytes. Both counts are per call, unlike the `ssd_*` bytes, which are engine-wide since the request's previous call and so also carry other Sessions' chunk reads.
- `step_time_ratio`: the mean 32-row step time against the time its demand bytes take at the drives' calibrated aggregate rate (Σ `rate_bps` of the `reader` diag): the mean over the finals of decode (`total_ms` − `other_ms`) ÷ `steps`, divided by the mean of their decode (`demand_bytes` − `stream_bytes`) ÷ `steps` ÷ the rate; null without a calibrated rate (`--fake`). The step time leaves out `other_ms`: a decoding Session's `decode_ms` spans the other Sessions' prefill calls run between its steps, and they land there (in the 64 GB run below, 615.8 s of s0's 616.2 s of decode `other_ms`), so `decode_ms ÷ steps` (1.40× there) is no 32-row step time while Sessions still prefill; without them it is 1.17×.

The capped run (MXFP4 at 64 GB, three Replicas, 16 cores; `tiered`, whose G1 keeps MXFP4 Promotions off the SSD):

```sh
set -a; . .cswd/machine.env; set +a
scripts/device-run --device --ram --timeout 7800 -- uv run --project python ttiom-eval batch-speed --sessions 1,32 \
  --tokens 256 --cap-gib 64 --cores 16 --cold --set host.form=mxfp4 --set placement.policy=tiered \
  --set reader.replica_dirs="$TTIOM_REPLICA_DIRS" --timeout 7200
```

## Server overhead (`ttiom-eval server-speed`)

`python/src/ttiom/eval/server_speed.py` measures what `build/ttiom-server` adds over the engine driven directly over JSONL (`docs/SERVER.md`, `docs/ENGINE-JSONL.md`):

```sh
uv run --project python ttiom-eval server-speed --fake --runs 5        # host: the wiring only
scripts/device-run --device --ram --timeout 3000 -- uv run --project python ttiom-eval server-speed --runs 5 --out DIR
```

- **One Request**, committed as `python/src/ttiom/eval/data/server-speed-request.json` (no `model`: the served name is set when it is sent): a 990-token user message (a passage of the speed prompt and a request to continue it), chat mode, `temperature` 0, `seed` 1, `max_tokens` 257, streaming with `include_usage`. A run counts only if both sides finish `length` with 257 completion tokens.
- **The same prompt:** first a fake host server with `log.traffic` `all` gets the Request; its engine `generate` line, without the id, is `DIR/capture/generate-line.json`, and the direct side sends it.
- **Phases S1 D1 D2 S2**, each a fresh engine with the same keys (`Session.command()`, so `placement.profile.shipped_only` last), 1 warm-up and `--runs` measured Requests one at a time. S: the server (`DIR/<phase>/ttiom-server.json`: `docs/SERVER.md` § On this machine with port 0, one random API key, `log.engine` `all` so the phase waits for `host_cache_loaded` as a direct run does, `log.traffic` `off`), a new connection per Request. D: `ttiom.client.Engine`, then `--runs` `count` requests of the same prompt. The outer device-run holds the device lock over all four, so no other job runs between them; each phase's engine has its own 600 s limit (`--timeout`).
- **Timestamps** are `time.monotonic()` at sending and at each SSE line or engine line as it arrives. TTFT: to the first non-empty content delta (S) or the first `token` with non-empty, non-special text (D). Decode tok/s: (completion_tokens − 1) / (t_end − t_first), t_first the TTFT instant, t_end the chunk with `finish_reason` (S) or the `final` (D). S's TTFT includes the TCP connect and the server's `count` before dispatch (`docs/SERVER.md` § Scheduling and timing).
- **`summary.md`:** the start and end load and I/O pressure; the two criterion lines, over the medians of the 2 × N pooled runs per side (decode: server ≥ 0.98 × direct; TTFT: server − direct ≤ median `count` ms + 100 ms), each PASS only when every run counted; the `prompt_tokens` line (`agree` or `DIFFER` over both sides and the counts); each S phase's server exit and stop time; one row per run with the engine's own queue, prefill and decode ms (S: the `access` line's, D: `final.timings`), so engine variance shows apart from the server's overhead; the `count` times. `summary.json` adds `criterion`, `prompt_tokens_agree` and per phase `results` {`warmup`, `runs`, `counts` or `server_exit`, `stop_s`}. Raw data: `DIR/<phase>/runs.jsonl` (per run the timed SSE events or tokens), `server.jsonl`, `engine.stderr.jsonl`.
- Under `--fake` the decode line is meaningless (the fake decodes in µs, so the server's per-token cost dominates).

### Device run (2026-11-22)

efb497a, N = 5, `--timeout 600` per phase (357, 354, 369, 351 s), load1 2.8 at the start, up to 17 during D2 (other jobs); 990-token Request, 994 prompt tokens on both sides and in every count.

| phase | TTFT ms (median) | decode tok/s | engine prefill ms |
|---|---|---|---|
| S1 | 8269.9 | 10.553 | 8255.3 |
| D1 | 7881.9 | 10.565 | 7868.7 |
| D2 | 8281.2 | 10.610 | 8268.2 |
| S2 | 7806.7 | 10.549 | 7791.1 |

- Decode: server 10.551 tok/s vs direct 10.573 (pooled medians), ratio 0.998 ≥ 0.98: PASS.
- TTFT: server 8033.9 ms − direct 7942.7 ms = 91.2 ms ≤ `count` 1.1 ms + 100 ms: PASS. The gap is the engine's prefill variance between phases (its own prefill medians differ by 89 ms); TTFT minus the engine's queue and prefill ms is 12.8 ms through the server and 13.1 ms direct, and the server's count before dispatch shows as 2.1 ms of `queue_ms`. With a margin this thin, a rerun on a busier machine can fail the TTFT line on prefill noise alone: compare the engine columns before blaming the server.

## Constrained decoding (`ttiom-eval constrained-speed`)

`python/src/ttiom/eval/constrained_speed.py` measures what an Output Constraint's grammar (`docs/ENGINE-JSONL.md` § Grammars) costs in decode, on the engine driven directly, so the constrained (C) and unconstrained (U) sides have exactly the same prompt:

```sh
uv run --project python ttiom-eval constrained-speed --fake --runs 1 --out DIR      # host: the wiring only
scripts/device-run --device --ram --timeout 3600 -- uv run --project python ttiom-eval constrained-speed --runs 3 --out DIR
```

- **Two Requests**, committed as `python/src/ttiom/eval/data/constrained-speed-{tool,json}.json`. `tool`: thinking mode (`reasoning_effort` low; the server's sampling defaults, temperature 1, `top_p` 0.95), three agent-like tools and a task that leads to a call. `json`: chat mode, temperature 0 (so constrained rows take the greedy readback path, `docs/architecture.md` § 3.6), a `json_schema` asking for an array of 10 objects. Both `seed` 1 and `max_tokens` 512 (a raise is a change to the committed file).
- **Capture:** once sessions-1's engine is ready and has named the Model (so the capture runs inside that engine's window and `--timeout`), a fake host server whose fake engine serves that Model (`fake.model`) gets each Request once, with the Model's served name as `model`; its `generate` line, without the id, is `DIR/capture/<name>-line.json`. C sends it as it is, U without `grammar`. A line without a grammar fails the run.
- **1 Session** (`sessions-1`, one engine): per Request one uncounted U warm-up of 32 tokens, then the phases U C C U, `--runs` Requests each. A run counts with ≥ 64 completion tokens. **Criterion per Request:** median C `final.timings.decode_tok_s` ≥ 0.95 × median U, over ≥ 2 counted runs per side.
- **Mask ms per row:** one engine per K = 1, 8, 32 (`sessions` K, `context_length` as `batch-speed`'s), K concurrent copies of `json` at temperature 1 with seeds 1..K, first without the grammar (U), then with it (C). For each C Request `mask_ms` / completion tokens; the table gives their median and p90, and K × median, the mask's host ms per step (masks run one row after another on the Step Thread). The aggregate decode tok/s of each batch (decode tokens over first token to last final) is context, with no criterion.
- **`summary.md`:** the start and end load and I/O pressure; the two criterion lines; how many `tool` C runs reached `</think>` and the DSML calls block (below that, the mask was timed on the reasoning's any-text fast path only, and `max_tokens` must be raised); one row per run with `decode_tok_s`, completion tokens, finish, `mask_ms`, `grammar_ms`, the decode breakdown's `sampling_ms`, `sync_ms` and `device_h_ms`, and the special tokens seen; the mask table beside GRAMMAR's host figure. `summary.json` adds `criterion`, `mask`, `aggregate_tok_s` and per engine `results`. Raw data: `DIR/sessions-1/runs.jsonl` (each run's sent fields, tokens and final), `DIR/sessions-K/batch-finals.jsonl`, the engines' `engine.stderr.jsonl`.
- **Reading it:** C − U per token, against `mask_ms` / completion tokens, says how much of the gap the mask itself is; the rest shows in `sampling_ms` (the masked sampling) and, on the greedy path, `sync_ms` and `device_h_ms` (a constrained greedy row reads its logits back instead of the device's argmax). Under `--fake` the numbers mean nothing (the fake decodes in µs).

### Device run (2026-11-23)

c7c6216 (clean), `--runs 3`, one outer device-run (`--timeout 3600`; 1843 s from the lock to the exit, three engines at `--timeout 2400` each); load1 13.1 at the start and 13.8 at the end (other Issues' host jobs), io full avg60 13.6 → 0.0. Report `$TTIOM_DATA_DIR/server-acceptance/20261123T212457Z-constrained-speed`.

| Request | completion tokens | U decode tok/s (median) | C decode tok/s (median) | ratio | C `mask_ms` / token | C − U `sampling_ms` / token | C − U `device_h_ms` / token |
|---|---|---|---|---|---|---|---|
| `tool` | 79–86 | 10.554 | 10.626 | 1.007: PASS | 0.013 | −0.68 | ≈ 0 |
| `json` | 225–226 | 10.465 | 10.200 | 0.975: PASS | 3.49 | +0.16 | −0.77 |

- **The 5 % line holds on both** (6/6 counted per side). Every `tool` C run reached `</think>` and the calls block within 512 tokens (`max_tokens` unchanged). `tool`'s mask is nearly free: the reasoning and the DSML structure are on the any-text fast path or pruned at once, and its masked sampling is cheaper than the unconstrained top_p walk (`sampling_ms` 28 vs 82 per run). `json`'s 3.5 ms per token fits the JSON-string trie walk (GRAMMAR's 10.3 ms per string-state mask) on about a third of the tokens; it is ≈ 3.6 % of a ≈ 95 ms step. A constrained greedy row also waits ≈ 0.8 ms per token less in `device_h_ms` (no device argmax) and pays a little in `sync_ms` (the 517,120 B logits readback, +0.14 ms per token).
- **Mask ms per row** (`json` at temperature 1): K = 1: 3.50 (one Request); K = 8: median 3.02, p90 3.25, 24.1 ms per step; K = 32: median 2.85, p90 3.06, 91.3 ms per step. Aggregate decode tok/s U → C: 10.56 → 10.36 at 1, 19.67 → 18.71 at 8, 27.32 → 25.01 at 32 (context, no criterion; masks run one row after another on the Step Thread, so at 32 constrained JSON rows the mask is a visible share of the step).

## Overlap gap (`scripts/overlap-gap`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

How much a decode layer costs beyond its device work and its Cold Experts: per decode layer step L < 39,
**gap = `layer_ms`(L) − (A_{L+1} + max(B_L, `cpu_ms`(L)))**, `layer_ms` and `cpu_ms` from the routing trace (`docs/architecture.md` § 1.5), A and B from `perf_layers` (§ Breakdown). A gap near 0 means the Step Thread adds nothing between the segments; the step is then bound by A + max(B, Cold).

- **Two runs**, both `--set reproducible=true` so that their picks match step for step (`set -a; . .cswd/machine.env; set +a` first):
  - the reference: `uv run --project python ttiom-eval speed --timeout 1350 --set reproducible=true --set perf.sync_segments=true`; OVERLAP's device times do not depend on the host order, so one reference serves later normal runs of the same device work;
  - the normal run: `… --set reproducible=true --set perf.layer_events=true --set placement.trace=$TTIOM_TMP_DIR/overlap/<name>.trace` (≈ 20 MB a trace).
- **Run it:** `scripts/overlap-gap --reference <reference report dir> --trace <trace> --events <normal report dir> [--json]` (`python/src/ttiom/eval/gap.py`).
- **Reading it.** The first lines: the median gap over all decode layer steps, the largest per-layer median, and the inputs' medians. Then per layer the median gap, `layer_ms`, `cpu_ms`, A_{L+1} and B_L (A and B are the reference's per-layer medians: BREAKDOWN keeps no per-step device times). Last, from `perf_events` (`docs/ENGINE-JSONL.md` § stderr), the Step Thread's events in time order: the median ms after the layer's L1 readback returned and the step from the event before. `pool_start → pool_first_task` is the pool's wake-up, `pool_first_task → pool_done` its work, `pool_done → wait_returned` the Step Thread's delay in noticing the end, `wait_returned → a_next_enqueued` the L3 write and the next replay's dispatch. `perf.layer_events` costs ≈ 12 clock reads a layer: compare event runs with event runs.

Recorded (2026-11-09, RelWithDebInfo packages 9d0df20ca0, this machine; `.cswd/issues/002-ENGINE/PERF/OVERLAP/runs-log.md`), reference `20261109-085834-speed` (base tree 3ff6e24; A_{L+1} median 5.193 ms, B_L 0.843):

| normal run | tree | median gap | largest layer | `layer_ms` | `cpu_ms` | start → first task |
|---|---|---|---|---|---|---|
| `20261109-090427-speed` | base order (Cold after B_L's enqueue, blocking `run`) | 0.026 | 0.032 | 6.631 | 1.351 | 0.009 |
| `20261109-091958-speed` | Cold first, `host.decode_spin_us` 10,000 | 0.020 | 0.043 | 6.577 | 1.287 | 0.002 |

- A decode layer is bound by A + Cold, not by the gap: `cpu_ms` (≈ 1.3 ms, DRAM-bound) exceeds B_L (0.84 ms) in every layer.
- Spinning: with `host.decode_spin_us` the 16 pool workers spin through each decode step, so the engine alone keeps the 1-minute load at ≈ 15–16 during decode; read a run's load lines with that in mind.

## Host kernels (`hostexp_bench`)

`hostexp_bench` (`test/host/hostexp_bench.cpp`) times the IQ2_XS Host Form's `HostKernel`, the Cold Experts' FFN on the CPU, on the real Host Pack records of layers 0, 17, 23 and 25 (their four gate/up–down type pairings), in turn; `--form mxfp4` the MXFP4 form's instead. The tables below dated before HOST-CUTOVER timed `ColdExpertFfn::run()` on the mapped ISTA shards (`--form ista`, gone with the mapping; the kernel's y bits are the same, decision 12).

- **Build and run.** `cmake --build build --target hostexp_bench`, then
  `set -a; . .cswd/machine.env; set +a; scripts/device-run --device --ram --timeout 900 -- build/test/host/hostexp_bench --cpus 2-15 --stream`.
  It opens no device, but takes both locks so no other locked job shares the machine (unlocked processes still can: check the load lines). About 1.6 minutes per core set with `--kernels own` (both paths) at the default 2 s per case; ggml's vec_dots take much longer at many rows (they decode the weights once per row). The cases' records are read at start by O_DIRECT from `$TTIOM_MODEL_DIR/host-pack.gguf` into one mlocked region (at most 16 GB), as a Host Cache holds them.
- **Options.** `--cpus LIST` (repeatable; default `0-15` and `2-15`, a worker on the first CPU of each core but the step and I/O cores): one pinned pool per core set. `--unpinned N` (repeatable, in order with `--cpus`): a pool of N workers that the OS places over the process's affinity at start, no pinning. Each row's `placement` names the L3 groups its CPUs are on (`L3 1`, `L3 0+1 (4+4)`), from `/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list`, printed at start (on the 9950X: L3 0 = CCD0, CPUs 0–7 and 16–23; L3 1 = CCD1, 8–15 and 24–31). `--seconds S`: time per case. `--kernels ggml|own|both` (default `both`): the kernels of the vec_dot path (experts with fewer than `detail::tiled_min_rows` rows: every expert): ggml's AVX2 vec_dots (`detail::force_ggml_vec_dots`), ttiom's AVX-512 rows (`src/host/iq_avx512.cpp`), or both in turn, so both are measured in one run on the same load; their outputs are the same bits. `--path auto|vec_dot|tiled|both` (default `both`): every expert's path, by its rows as in the engine (`auto`), forced to the vec_dots or to ggml's tiled kernel (`detail::force_path`), or both in turn for the cases from R = 7 on (below that as `auto`); the `path` column names it, and `kernels` is `-` on the tiled path. `--stream`: after the cases, the DRAM read ceiling of each core set.
- **Forms.** `--form records` (the default, the IQ2_XS form above) or `mxfp4`; with `--synthetic`, `bfp8_b` or `mxfp4` on synthetic records. The `end` line's io pressure includes the records' own read at start.
- **MXFP4 form.** `--form mxfp4 [--cases decode,G,chunk,R]` (with `--cpus`, `--unpinned`, `--seconds`, `--stream`): the MXFP4 Host Form's `HostKernel` (`make_host_form(mxfp4, …)`, the K-BF16 kernel) alone on Coded Pack records, MXFP4-KERNEL-BENCH's cases: `decode` (experts 17 + 61i), `G=8 spread` and `G=32 spread` (32 rows of 6 distinct experts uniform over 384, seed 132; G=8 their first 8 rows), on layers 0, 17, 23 and 25 in turn; `chunk` (as above, layer 0) and `R=r` (r = 1, 2, 4, …, 256; layer 0). The records of decode and G (608, 11.4 GB), then of chunk and R (layer 0's 384, 7.2 GB), are read by O_DIRECT from `$TTIOM_MODEL_DIR/coded-pack.gguf` in turn, at most 12 GB mlocked at once. Per case: ms per run, rows/s, GB/s of records read (each distinct expert's 18.8 MB once per run), `% stream` of the core set's own ceiling with `--stream`, and the y hash of the case's first layer (FNV-1a with the branch's basis, so it equals the findings' K-BF16 hash: decode `6e29773b63112b02`).
- **Synthetic records.** `--form bfp8_b|mxfp4 --synthetic --dim D --inter I --k K --experts E [--cases decode,G,chunk,R]` (with `--cpus`, `--unpinned`, `--seconds`, `--stream`; no model): the BFP8_b kernel (`make_bfp8_kernel`) or the MXFP4 one (`make_mxfp4_kernel`, `round_fp8` false, no clamp) on one layer of E synthetic records in RAM at the given dims: one page set per matrix (`make_bfp8_pages`, `make_coded_pages`), expert e's rotated by e tile rows, at a 4 KiB stride (Qwen's dims: 855 MB BFP8_b, 428 MB MXFP4). The MXFP4 mode's cases at K picks a row: `decode` (1 row; E/K pick sets of K experts spread over E, rotated per run so the runs read every record, not one L3's worth), `G=8 spread` and `G=32 spread` (rows of K distinct uniform experts, 4 seeds rotated), `chunk` (2,048 such rows) and `R=r` (64 experts, every E/64-th, × r rows; not rotated, so R ≤ 8 partly hits L3). The same columns; `experts` is the first pick set's, GB/s counts every set's distinct records.
- **Wake mode.** `--idle-us N [--spin-us N]` (with the same `--cpus` and `--unpinned`): the decode case only, the way the engine runs it: the caller sleeps N µs (A_L: 5,000), starts the job and waits for it. Per core set the medians of `wake` (start call → first task claimed: the workers' wake-up), `cpu` (start call → last task's end, the trace's `cpu_ms`) and `seen` (last task's end → the wait's return). `--spin-us` sets the pool's spin (default `host.spin_us`'s 2,000 µs; above N the workers never sleep). It compares wake options without the device. Recorded (2026-11-09, 2-15, `--idle-us 5000 --seconds 4`, load 3.9–7.0): wake / cpu ms 0.0108 / 1.588 (spin 2,000 µs), 0.0017 / 1.270 (`--spin-us 6000`): a worker woken from its futex runs the decode job ≈ 0.3 ms slower.
- **Cases.** `decode`: 1 row with 6 experts, the decode shape. `R=n`: 64 experts with exactly n rows each (⌈64n/6⌉ rows; n = 1–16, 24, 32, 48, 64, 128, 256). `G=n shared` and `G=n spread` (n = 8, 32): n Sessions in decode, n rows, row i in group i with 6 picks; `shared`: every row picks the decode case's 6 experts, `spread`: 6 distinct experts per row drawn uniform over the layer's 384 (seeded); on the vec_dot path only (one path for every row). `chunk`: a prefill chunk, 2,048 rows of 6 distinct experts drawn uniform over 384 (seed 2048), layer 0 only (all 384 experts, 32 rows each on average). On the tiled path `--kernels` does not apply.
- **Reading it.** `ms per run` is one layer's Cold FFN; `rows/s` the rows it serves; `GB/s` the expert weights it reads (the record, gate, up and down slices, of each distinct picked expert, once per run). Compare GB/s with the `stream ceiling` line: a case near it is bound by DRAM, and a faster kernel no longer helps it; a case well below it is bound by compute or by the pool's phases. The decode case can read above the ceiling: its 4 layers × 6 experts (~250 MB) partly stay in the 64 MiB L3 between passes. The `start`/`end` lines give the 1-minute load and the io pressure: a run with load ≥ 16 or io ≥ 5 is not a valid record.

Recorded table, ggml against own rows (commit `3045106`, 2026-11-09, 7-row groups and the tiled path from 8 rows on, AMD Ryzen 9 9950X, `--cpus 2-15 --cpus 0-15 --stream`, 2 s per case; load 6.90 at start and 14.76 at end, io full avg60 1.21 and 0.16):

| core set | threads | case | rows | ms ggml | ms own | rows/s ggml | rows/s own | GB/s ggml | GB/s own |
|---|---|---|---|---|---|---|---|---|---|
| 2-15 | 14 | decode | 1 | 1.253 | 1.212 | 798 | 825 | 51.2 | 52.9 |
| 2-15 | 14 | R=1 | 11 | 15.615 | 15.365 | 704 | 716 | 43.8 | 44.5 |
| 2-15 | 14 | R=2 | 22 | 16.528 | 15.430 | 1331 | 1426 | 41.4 | 44.3 |
| 2-15 | 14 | R=3 | 32 | 23.382 | 15.498 | 1369 | 2065 | 29.3 | 44.1 |
| 2-15 | 14 | R=4 | 43 | 30.962 | 15.585 | 1389 | 2759 | 22.1 | 43.9 |
| 2-15 | 14 | R=5 | 54 | 38.852 | 15.796 | 1390 | 3419 | 17.6 | 43.3 |
| 2-15 | 14 | R=6 | 64 | 46.455 | 16.089 | 1378 | 3978 | 14.7 | 42.5 |
| 2-15 | 14 | R=7 | 75 | 54.647 | 16.267 | 1372 | 4610 | 12.5 | 42.1 |
| 2-15 | 14 | R=8 | 86 | 72.886 | 72.851 | 1180 | 1180 | 9.4 | 9.4 |
| 2-15 | 14 | R=16 | 171 | 74.267 | 74.240 | 2303 | 2303 | 9.2 | 9.2 |
| 2-15 | 14 | R=64 | 683 | 173.400 | 174.212 | 3939 | 3921 | 3.9 | 3.9 |
| 2-15 | 14 | R=256 | 2731 | 580.820 | 579.782 | 4702 | 4710 | 1.2 | 1.2 |
| 0-15 | 16 | decode | 1 | 1.303 | 1.272 | 767 | 786 | 49.2 | 50.4 |
| 0-15 | 16 | R=1 | 11 | 15.625 | 15.448 | 704 | 712 | 43.8 | 44.3 |
| 0-15 | 16 | R=2 | 22 | 16.130 | 15.516 | 1364 | 1418 | 42.4 | 44.1 |
| 0-15 | 16 | R=3 | 32 | 21.784 | 15.632 | 1469 | 2047 | 31.4 | 43.8 |
| 0-15 | 16 | R=4 | 43 | 28.832 | 15.646 | 1491 | 2748 | 23.7 | 43.7 |
| 0-15 | 16 | R=5 | 54 | 36.177 | 15.813 | 1493 | 3415 | 18.9 | 43.3 |
| 0-15 | 16 | R=6 | 64 | 43.348 | 16.025 | 1476 | 3994 | 15.8 | 42.7 |
| 0-15 | 16 | R=7 | 75 | 50.993 | 16.174 | 1471 | 4637 | 13.4 | 42.3 |
| 0-15 | 16 | R=8 | 86 | 66.424 | 66.546 | 1295 | 1292 | 10.3 | 10.3 |
| 0-15 | 16 | R=16 | 171 | 67.594 | 67.619 | 2530 | 2529 | 10.1 | 10.1 |
| 0-15 | 16 | R=64 | 683 | 161.484 | 161.650 | 4230 | 4225 | 4.2 | 4.2 |
| 0-15 | 16 | R=256 | 2731 | 544.027 | 544.693 | 5020 | 5014 | 1.3 | 1.3 |

Stream ceiling (`--stream`): 44.7 GB/s on 2-15 (14 threads), 44.4 GB/s on 0-15 (16 threads).

- Decode is bound by DRAM on either kernel set: both read at about the stream ceiling, so the own kernels gain only ~3 % there.
- From 2 to 7 rows per expert the own kernels decode each weight block once for all the expert's rows, so they stay near the ceiling, where ggml's vec_dots re-read and re-decode every block per row.
- The step from R = 7 (own rows) to R = 8 (then ggml's tiled path) was large: the tiled path costs the same from 8 to 16 rows (its weight unpacking dominates). The subsection below replaces that split.

### Every Cold Expert on the own rows (`002-ENGINE/HOSTEXP-TILED-THRESHOLD`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

- **Decision.** The own rows take 8 activation rows a pass (`max_group_rows` in `src/host/iq_avx512.cpp`), and `detail::tiled_min_rows` is `1 << 30`: the own rows beat ggml's tiled kernel at every bench case up to 256 rows per expert on both core sets, so there is no crossover, and no expert takes the tiled path; it stays for the bench and the tests (`detail::force_path`). The user accepted the output change of experts with 8 or more rows (they now get ggml's vec_dot bits, as 1–7-row experts did), under the quality bounds below.
- **Group size.** 8-row groups against 7 (on 2-15, own rows only): R = 8 17.1 against 24.4 ms (7 + 1 passes), R = 16 33.3 against 39.8–41.0, R = 64 132 against 146–154, R = 256 539 against 566; R = 1–7 run the same code. Blocking the columns (16, 32 or 64 weight rows per pass of every group) gained under 2 %: a gate/up task's 256 weight rows and a down task's 64 already stay in L2 between the groups.
- **Reading it.** From 9 rows on the own rows need two passes and are bound by compute (≈ 5,100 rows/s on 2-15, ≈ 5,500 on 0-15, flat from R = 16 to 256), the tiled kernel by its per-window unpacking (flat from 7 to 16 rows, 4,800–5,100 rows/s only at 256 rows).

Recorded table (this change on 985eb1c, 2026-11-14, `--cpus 2-15 --cpus 0-15 --kernels own --stream`, 2 s per case, both paths from R = 7; load 12.80 at start and 16.37 at end, io full avg60 0.35 and 0.00; not fully quiet: other Workers' unlocked host tests ran. A run just before it, load 8.92–15.13, io 11.48 at start and 0.43 at end, agreed within 1 % on every case):

| core set | threads | case | rows | ms vec_dot | ms tiled | rows/s vec_dot | rows/s tiled | GB/s vec_dot | GB/s tiled |
|---|---|---|---|---|---|---|---|---|---|
| 2-15 | 14 | R=7 | 75 | 16.410 | 72.551 | 4570 | 1034 | 41.7 | 9.4 |
| 2-15 | 14 | R=8 | 86 | 17.090 | 72.656 | 5032 | 1184 | 40.0 | 9.4 |
| 2-15 | 14 | R=9 | 96 | 24.745 | 72.876 | 3880 | 1317 | 27.6 | 9.4 |
| 2-15 | 14 | R=10 | 107 | 26.598 | 73.097 | 4023 | 1464 | 25.7 | 9.4 |
| 2-15 | 14 | R=11 | 118 | 26.743 | 73.275 | 4412 | 1610 | 25.6 | 9.3 |
| 2-15 | 14 | R=12 | 128 | 27.761 | 73.450 | 4611 | 1743 | 24.6 | 9.3 |
| 2-15 | 14 | R=13 | 139 | 28.910 | 73.574 | 4808 | 1889 | 23.7 | 9.3 |
| 2-15 | 14 | R=14 | 150 | 30.460 | 73.771 | 4924 | 2033 | 22.5 | 9.3 |
| 2-15 | 14 | R=15 | 160 | 31.925 | 73.945 | 5012 | 2164 | 21.4 | 9.3 |
| 2-15 | 14 | R=16 | 171 | 33.260 | 74.096 | 5141 | 2308 | 20.6 | 9.2 |
| 2-15 | 14 | R=24 | 256 | 49.737 | 103.742 | 5147 | 2468 | 13.8 | 6.6 |
| 2-15 | 14 | R=32 | 342 | 66.234 | 105.319 | 5163 | 3247 | 10.3 | 6.5 |
| 2-15 | 14 | R=48 | 512 | 99.384 | 138.322 | 5152 | 3702 | 6.9 | 4.9 |
| 2-15 | 14 | R=64 | 683 | 133.851 | 171.127 | 5103 | 3991 | 5.1 | 4.0 |
| 2-15 | 14 | R=128 | 1366 | 268.375 | 303.861 | 5090 | 4495 | 2.5 | 2.3 |
| 2-15 | 14 | R=256 | 2731 | 539.096 | 566.317 | 5066 | 4822 | 1.3 | 1.2 |
| 0-15 | 16 | R=7 | 75 | 16.227 | 66.139 | 4622 | 1134 | 42.2 | 10.3 |
| 0-15 | 16 | R=8 | 86 | 16.580 | 66.329 | 5187 | 1297 | 41.3 | 10.3 |
| 0-15 | 16 | R=9 | 96 | 23.461 | 66.408 | 4092 | 1446 | 29.2 | 10.3 |
| 0-15 | 16 | R=10 | 107 | 24.967 | 66.615 | 4286 | 1606 | 27.4 | 10.3 |
| 0-15 | 16 | R=11 | 118 | 25.320 | 66.710 | 4660 | 1769 | 27.0 | 10.3 |
| 0-15 | 16 | R=12 | 128 | 26.152 | 66.844 | 4895 | 1915 | 26.2 | 10.2 |
| 0-15 | 16 | R=13 | 139 | 27.172 | 67.043 | 5115 | 2073 | 25.2 | 10.2 |
| 0-15 | 16 | R=14 | 150 | 28.451 | 67.163 | 5272 | 2233 | 24.0 | 10.2 |
| 0-15 | 16 | R=15 | 160 | 29.821 | 67.273 | 5365 | 2378 | 22.9 | 10.2 |
| 0-15 | 16 | R=16 | 171 | 31.103 | 67.380 | 5498 | 2538 | 22.0 | 10.2 |
| 0-15 | 16 | R=24 | 256 | 46.829 | 96.048 | 5467 | 2665 | 14.6 | 7.1 |
| 0-15 | 16 | R=32 | 342 | 62.572 | 97.042 | 5466 | 3524 | 10.9 | 7.1 |
| 0-15 | 16 | R=48 | 512 | 93.608 | 127.367 | 5470 | 4020 | 7.3 | 5.4 |
| 0-15 | 16 | R=64 | 683 | 124.272 | 158.184 | 5496 | 4318 | 5.5 | 4.3 |
| 0-15 | 16 | R=128 | 1366 | 248.297 | 284.076 | 5501 | 4809 | 2.8 | 2.4 |
| 0-15 | 16 | R=256 | 2731 | 502.147 | 534.024 | 5439 | 5114 | 1.4 | 1.3 |

Stream ceiling: 45.4 GB/s on 2-15, 45.1 GB/s on 0-15.

Engine, base 985eb1c against the change (2026-11-14, one engine each, alone on the device, load 5–13 from other Workers' host tests; `.cswd/issues/002-ENGINE/HOSTEXP-TILED-THRESHOLD/runs-log.md`):

| run | base | after |
|---|---|---|
| `ttiom-eval speed`: prefill tok/s | 79.7 | 114.7 (+44 %) |
| `ttiom-eval speed`: decode tok/s (median) | 9.72 | 9.73 |
| `ttiom-eval quality`: `cpu-repro` KL | 0.10509 | 0.10541 (+0.00032; bound + 0.002) |
| `ttiom-eval quality`: `default` KL | 0.08276 | 0.08460 (bounds ≤ 0.0922, ≤ 0.107) |
| `ttiom-eval repro` | — | identical |

### Many sessions in decode (`002-ENGINE/BATCH/MOE-ROWS`)

Every Cold row takes the vec_dots, so a row's bits do not depend on the other Sessions' rows (`docs/architecture.md` § 8.2.7 row 1); the `G=` cases measure what n decode rows of n Sessions cost on that one path. Recorded (the branch squashed into `93141c5`, 2026-11-14, `--cpus 2-15`, both kernel sets, 2 s per case; load 5.92 at start and 14.70 at end, io full avg60 2.80 and 2.37; its `R=7`–`R=256` own-row times agree with the HOSTEXP-TILED-THRESHOLD table above within 1 %, its `decode` within 3 % of the first table):

| core set | threads | case | rows | distinct experts | ms ggml | ms own | rows/s ggml | rows/s own | GB/s ggml | GB/s own |
|---|---|---|---|---|---|---|---|---|---|---|
| 2-15 | 14 | decode | 1 | 6 | 1.276 | 1.240 | 783 | 806 | 50.3 | 51.7 |
| 2-15 | 14 | G=8 shared | 8 | 6 | 6.027 | 1.611 | 1327 | 4965 | 10.6 | 39.8 |
| 2-15 | 14 | G=8 spread | 8 | 47 | 11.284 | 11.316 | 709 | 707 | 44.5 | 44.4 |
| 2-15 | 14 | G=32 shared | 32 | 6 | 23.576 | 6.275 | 1357 | 5099 | 2.7 | 10.2 |
| 2-15 | 14 | G=32 spread | 32 | 149 | 36.289 | 35.870 | 882 | 892 | 43.9 | 44.4 |

- **Spread** reads at the stream ceiling (≈ 44.5 GB/s) on either kernel set: ≈ 0.24 ms per distinct expert, so it is bound by DRAM and the own kernels gain nothing there.
- **Shared** keeps 6 experts with 8 or 32 rows each: the own rows decode each weight block once per 8 rows, ggml's vec_dots once per row (3.7× slower).
- **32-Session decode Cold time:** `G=32 spread`, 35.9 ms per layer, is the uniform-routing case; × 40 layers × 0.945 (the Cold share of § 8.2.5) ≈ 1,356 ms per step, against `docs/architecture.md` § 8.2.5's estimate of 1,154 ms (Cold, 32 Sessions): 149 distinct experts as the estimate's 151.8 expected, but 0.241 ms each instead of decode's 0.201 (decode partly reads from L3). Skewed real routing reads fewer experts, so this stays an upper bound.

### Pool size and placement (`002-ENGINE/PERF-EXTRAS/COLD-POOL-SIZE`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-13, ttiom (the branch squashed into 83772b5), this machine; each job alone on a quiet machine (1-min load < 2 at its start, no other job during it); `.cswd/issues/002-ENGINE/PERF-EXTRAS/COLD-POOL-SIZE/runs-log.md`. The bench pools run one after another in one process (`--kernels own --stream`, 2 s per case; wake mode `--idle-us 5000 --spin-us 10000 --seconds 4`, the engine's decode spin); each speed run is one engine with `--set host.cpus=<set>`. L3 groups from sysfs: L3 0 (CCD0) = CPUs 0–7, 16–23; L3 1 (CCD1) = 8–15, 24–31; the Step Thread (0) and the I/O thread (1) are on CCD0.

| core set | threads | placement | decode ms | GB/s | stream ceiling GB/s | wake-mode cpu ms | R=256 ms | speed `cold_ms` / step | / layer | decode tok/s | prefill tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2-17 | 16 | L3 0+1 (8+8) | — | — | — | — | — | 44.38 | 1.109 | 9.22 | 90.77 |
| 0-15 | 16 | L3 0+1 (8+8) | 1.280 | 50.1 | 44.9 | 1.330 | 550.0 | — | — | — | — |
| 2-15 | 14 | L3 0+1 (6+8) | 1.252 | 51.2 | 45.2 | 1.304 | 583.7 | 44.69 | 1.117 | 9.32 | 85.44 |
| 8-15 | 8 | L3 1 | 1.409 | 45.5 | 46.0 | 1.435 | 947.5 | 46.11 | 1.153 | 9.28 | 53.93 |
| 2-5,8-11 | 8 | L3 0+1 (4+4) | 1.337 | 48.0 | 46.1 | 1.365 | 919.2 | 46.07 | 1.152 | 9.24 | 55.10 |
| unpinned 8 | 8 | OS, over 0–31 | 1.321 | 48.6 | 46.3 | 1.410 | 930.9 | — | — | — | — |
| 2-7 | 6 | L3 0 | 1.640 | 39.1 | 46.8 | 1.579 | 1254.4 | 48.19 | 1.205 | 9.08 | 39.37 |
| 8-13 | 6 | L3 1 | 1.665 | 38.5 | 46.4 | 1.630 | 1259.9 | — | — | — | — |
| 2-4,8-10 | 6 | L3 0+1 (3+3) | 1.712 | 37.5 | 47.0 | 1.618 | 1244.8 | 49.27 | 1.232 | 9.00 | 41.72 |
| unpinned 6 | 6 | OS, over 0–31 | 1.613 | 39.8 | 46.9 | 1.569 | 1226.2 | — | — | — | — |
| 8-11 | 4 | L3 1 | 2.447 | 26.2 | 47.4 | 2.476 | 1829.9 | 66.46 | 1.661 | 7.93 | 28.44 |
| 2-5 | 4 | L3 0 | 2.548 | 25.2 | 47.8 | 2.346 | 1769.8 | — | — | — | — |
| 2-3,8-9 | 4 | L3 0+1 (2+2) | 2.391 | 26.8 | 47.7 | 2.375 | 1788.8 | 65.01 | 1.625 | 8.11 | 29.02 |
| unpinned 4 | 4 | OS, over 0–31 | 2.356 | 27.2 | 47.8 | 2.340 | 1766.9 | — | — | — | — |

- **DRAM.** A decode Cold layer reads ≈ 64 MB (the bench's GB/s × ms: the gate, up and down slices of 6 experts at their IQ types). Against each set's own stream ceiling (≈ 45–48 GB/s, nearly the same from 4 to 16 threads): 14 and 16 threads read at or above it (≈ 49 GB/s in wake mode; the bench's 4 layers partly stay in L3), so they are DRAM-bound; 8 threads at 97–102 % of it, DRAM-bound; 6 threads at 84–87 %, nearly; 4 threads at ≈ 55–57 %, bound by compute, not by DRAM. Four cores can stream at the full ceiling, but the IQ kernels cannot decode that fast on four.
- **Pool size.** Decode `cold_ms` grows by 3 % at 8 threads (46.1 vs 44.7 ms per step; decode tok/s within 1 %), 8–10 % at 6 and ≈ 46 % at 4. Prefill's Cold FFN is compute-bound (R=256) and scales with threads: 8 threads give 54–55 tok/s, 6 give 39–42, against 85.4 at 14. So the pool keeps one worker per core from the third (`002-ENGINE/PERF-EXTRAS/COLD-POOL-SIZE` plan, decision 1); the default adds the step and I/O cores' siblings (below).
- **16 workers, the default** (`002-ENGINE/PREFILL-HOST-CPUS-16`): `host.cpus` 2-17 with `threads.aux_cpus` 18-31 (16, 17 are the siblings of the step thread's 0 and the I/O thread's 1, so CQ0's spinning reader stays off the pool's CPUs), against 2-15 with 16-31. 2026-11-14, ttiom 64fa5a7, `ttiom-eval speed --runs 2` in the order A B B A, each job behind the quiet-machine gate; valid runs: 3 at 2-15 and 2 at 2-17 (one A and one B job were spoiled by another worktree's build and Quickcheck; `.cswd/issues/002-ENGINE/PREFILL-HOST-CPUS-16/runs-log.md`). Medians, decode per step:

  | `host.cpus` | runs: prefill / decode tok/s | prefill tok/s | prefill `cold_ms` | prefill `dispatch_ms` | decode tok/s | decode `cold_ms` | `dispatch_ms` | `sync_ms` | step `total_ms` |
  |---|---|---|---|---|---|---|---|---|---|
  | 2-15 | 121.87, 121.69, 121.57 / 9.811, 9.793, 9.726 | 121.69 | 52.2 s | 8.65 s | 9.793 | 42.67 | 0.217 | 0.849 | 103.32 |
  | 2-17 | 127.86, 127.84 / 9.712, 9.763 | 127.85 (+5.1 %) | 45.4 s | 12.16 s | 9.737 (−0.6 %) | 42.01 | 0.429 | 1.409 | 103.86 |

  The two extra workers cut prefill's compute-bound Cold FFN by 13 % and decode's DRAM-bound one by 1.5 %. The step thread's own host time rises with a worker spinning on its sibling (decode `dispatch_ms` + `sync_ms` +0.77 ms per step, prefill `dispatch_ms` +3.5 s), which in decode cancels the Cold gain: `cold_ms` + `dispatch_ms` −1.0 %, decode tok/s −0.6 %. That meets the plan's rule for a new default (prefill ≥ +3 %, decode ≥ −1 %, `cold_ms` + `dispatch_ms` not worse). Earlier trees, one run each: the table above's S7/S9 (the branch squashed into 83772b5, +6.2 % / −1.1 %); a17a9c2 (4 runs at 2-15, 2 at 2-17): +6.4 % prefill, −0.6 % decode.
- **Placement.** At each size ≤ 8 the one-CCD, the two-CCD spread and the unpinned pool are within ≈ 3 % of each other in the engine-spin bench and in the speed runs (8 threads: 46.11 vs 46.07 ms; 6: 48.19 on CCD0 vs 49.27; 4: 66.46 on CCD1 vs 65.01), at noise level. A shared L3 brings nothing measurable, and the unpinned pool is never faster than both pinned ones by > 3 %, so the engine keeps pinned workers (the bench's `--unpinned` stays the way to check).
- **An 8-core/16-thread Zen 5** (one CCD, siblings n + 8): ARCH § 2's rule gives it step 0, I/O 1, a pool of 6 on 2–7, the service CPUs 1 and 9 (the reader's pools and Engram's readers), aux 8 and 10–15 (`test_config`'s `smt8`). With 8 cores the rule adds no siblings to the pool. This machine's `2-7` (6 threads on CCD0 with step and I/O) is its proxy: decode 9.08 tok/s against 9.32 at 14, prefill 39.4 tok/s (the branch squashed into 83772b5).

### Host Pack records (`005-SSD-STREAMING/HOST-TIER/HOST-FORM`)

The IQ2_XS Host Form's `HostKernel` (the ordered sweep, `src/host/sweep.cpp`, over records read into one region) against `ColdExpertFfn` on the ISTA mapping, `--form both` (A-B-B-A per case, 2 s per case). Recorded at commit `b244585`, 2026-11-20, `--cpus 2-17 --cpus 2-15`, the records read in 6.1 s (909 records, 9.39 GB, mlocked); load 9.07 at start and 13.89 at end, io full avg60 1.06 and 2.73 (other Workers' unlocked sanitizer tests ran beside it):

| core set | threads | case | rows | experts | ms ista | ms records | records / ista | y hash (both) |
|---|---|---|---|---|---|---|---|---|
| 2-17 | 16 | decode | 1 | 6 | 1.409 | 1.411 | 1.0009 | `dd9320a4032d6c74` |
| 2-17 | 16 | G=8 shared | 8 | 6 | 1.644 | 1.538 | 0.9355 | `45918ddb83cb6de1` |
| 2-17 | 16 | G=8 spread | 8 | 47 | 12.276 | 12.381 | 1.0085 | `c0110b2c8fa877e1` |
| 2-17 | 16 | G=32 shared | 32 | 6 | 6.374 | 6.071 | 0.9524 | `211f5ce5a42692a1` |
| 2-17 | 16 | G=32 spread | 32 | 149 | 38.869 | 38.990 | 1.0031 | `28f7189f440fdf0e` |
| 2-17 | 16 | chunk | 2048 | 384 | 389.599 | 368.901 | 0.9469 | `b0c64aa5b2059807` |
| 2-15 | 14 | decode | 1 | 6 | 1.651 | 1.632 | 0.9889 | `dd9320a4032d6c74` |
| 2-15 | 14 | G=8 shared | 8 | 6 | 1.707 | 1.622 | 0.9504 | `45918ddb83cb6de1` |
| 2-15 | 14 | G=8 spread | 8 | 47 | 12.007 | 12.177 | 1.0141 | `c0110b2c8fa877e1` |
| 2-15 | 14 | G=32 shared | 32 | 6 | 6.336 | 6.180 | 0.9753 | `211f5ce5a42692a1` |
| 2-15 | 14 | G=32 spread | 32 | 149 | 38.037 | 38.011 | 0.9993 | `28f7189f440fdf0e` |
| 2-15 | 14 | chunk | 2048 | 384 | 386.416 | 385.124 | 0.9967 | `b0c64aa5b2059807` |

- Every case's records path is within 1.02 × the ista path (the worst, `G=8 spread`, 1.009–1.014, DRAM-bound at ≈ 0.26 ms per expert), and each case gives the same y hash on both forms: the sweep's claim loop costs nothing measurable over the fixed phases, so no job runs a static schedule.
- The shared cases and 16-worker `chunk` are 3–7 % faster on records; the decode and spread cases, bound by DRAM, are equal within noise.

### MXFP4 form (`005-SSD-STREAMING/HOST-TIER/MXFP4-FFN`)

The MXFP4 Host Form's `HostKernel` (K-BF16 on the ordered sweep) on Coded Pack records, `--form mxfp4 --cases decode,G,chunk,R --cpus 2-15 --cpus 2-15,18-31 --cpus 2-17 --stream`, 2 s per case, 2 repetitions back to back under both locks. Commit `d2576a0`, 2026-11-20. Rep 1: load 8.60 / io full avg60 0.10 at start, 17.47 / 3.64 at end; rep 2: 6.52 / 1.21 and 15.39 / 3.68 (the end values are the bench's own 14–28 workers and its 18.6 GB O_DIRECT record read, as in the findings). Medians of the 2 runs, against MXFP4-KERNEL-BENCH's K-BF16 medians (`.cswd/issues/005-SSD-STREAMING/MXFP4-KERNEL-BENCH/findings.md`); raw log: `.cswd/issues/005-SSD-STREAMING/HOST-TIER/MXFP4-FFN/bench-record-run.log`.

| core set | workers | case | rows | experts | ms per run | rows/s | GB/s | % stream | findings' K-BF16 ms | Δ | y hash |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2-15 | 14 | decode | 1 | 6 | 2.386 | 419 | 47.2 | 106 % | 2.340 | +1.9 % | 6e29773b63112b02 |
| 2-15 | 14 | G=8 spread | 8 | 45 | 19.317 | 414 | 43.8 | 98 % | 19.181 | +0.7 % | e7ef44c33a97e898 |
| 2-15 | 14 | G=32 spread | 32 | 149 | 63.778 | 502 | 43.9 | 99 % | 63.724 | +0.1 % | dd114483991c5f57 |
| 2-15,18-31 | 28 | chunk | 2048 | 384 | 253.943 | 8065 | 28.4 | 65 % | 250.962 | +1.2 % | 369a195a5bc4c11c |
| 2-15,18-31 | 28 | decode | 1 | 6 | 2.459 | 407 | 45.9 | 104 % | — | — | 6e29773b63112b02 |
| 2-17 | 16 | decode | 1 | 6 | 2.435 | 411 | 46.4 | 105 % | — | — | 6e29773b63112b02 |
| 2-17 | 16 | G=32 spread | 32 | 149 | 64.124 | 499 | 43.7 | 99 % | — | — | dd114483991c5f57 |
| 2-15 | 14 | chunk | 2048 | 384 | 270.107 | 7582 | 26.7 | 60 % | — | — | 369a195a5bc4c11c |
| 2-17 | 16 | chunk | 2048 | 384 | 268.662 | 7623 | 26.9 | 61 % | — | — | 369a195a5bc4c11c |
| 2-15 | 14 | R=16 | 171 | 64 | 28.463 | 6008 | 42.3 | 95 % | — | — | d0aa18589bfc198b |
| 2-15 | 14 | R=256 | 2731 | 64 | 274.353 | 9955 | 4.4 | 10 % | — | — | 6b0cb92101fa5d71 |
| 2-17 | 16 | R=256 | 2731 | 64 | 258.206 | 10577 | 4.7 | 11 % | — | — | 6b0cb92101fa5d71 |

- **Against the prototype:** the four picks are within 2 % of the findings' medians, and every case has one y hash across the three core sets and both repetitions, equal to the findings' K-BF16 hashes: the sweep's per-(expert, block) units cost no measurable speed and change no bit.
- **Stream ceilings:** 44.5 (2-15), 43.9–44.0 (2-15,18-31), 44.3 GB/s (2-17). Decode, G and R ≤ 16 read at the ceiling (DRAM-bound); chunk and R ≥ 32 are compute-bound (≈ 10,000 rows/s from R=64 on).

### BFP8_b form (`007-QWEN4-35B/BFP8-HOST-FORM`)

The BFP8_b kernel (`src/host/bfp8_kernels.cpp`) against the MXFP4 kernel at Qwen's dims, `--synthetic --dim 2048 --inter 512 --k 8 --experts 256 --cases decode,G,chunk,R --cpus 2-15 --cpus 2-15,18-31 --stream`, 2 s per case, `--form bfp8_b` then `--form mxfp4`, 2 repetitions back to back under both locks. Commit `96f057d`, 2026-12-06. Load / io full avg60: 5.80 / 0.02 at start, 19.90 / 0.00 after bfp8_b rep 1, 23.87 / 0.00 after mxfp4 rep 1, 25.98 / 0.00 after bfp8_b rep 2, 27.56 / 0.00 at end (the bench's own 14–28 spinning workers; no other job was locked, unlocked ones could run). Means of the 2 repetitions; raw log: `.cswd/issues/007-QWEN4-35B/BFP8-HOST-FORM/bench-record-run.log`.

| core set | workers | case | rows | experts | ms bfp8_b | ms mxfp4 | rows/s bfp8_b | rows/s mxfp4 | GB/s bfp8_b | GB/s mxfp4 | % stream bfp8_b | % stream mxfp4 | y hash bfp8_b | y hash mxfp4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2-15 | 14 | decode | 1 | 8 | 0.757 | 0.308 | 1330 | 3242 | 35.5 | 43.3 | 88 % | 98 % | fd6ef78fb6cd4815 | cdc90feb59c40a87 |
| 2-15 | 14 | G=8 spread | 8 | 58 | 5.038 | 1.977 | 1590 | 4050 | 38.9 | 49.5 | 97 % | 111 % | 9e9233ae28522b9b | 9cd73d56bf3a416b |
| 2-15 | 14 | G=32 spread | 32 | 166 | 14.636 | 6.941 | 2186 | 4664 | 37.9 | 40.4 | 94 % | 90 % | c254fb859acf7e8f | cda2c4aa0f3ab362 |
| 2-15 | 14 | chunk | 2048 | 256 | 49.055 | 45.227 | 41800 | 48135 | 17.5 | 10.1 | 44 % | 22 % | 31216d9677dc770d | 9b01347cfcaa0ae7 |
| 2-15 | 14 | R=1 | 8 | 64 | 5.321 | 1.870 | 1532 | 4279 | 41.0 | 57.2 | 102 % | 128 % | 24e9805a31e765dc | 432e4a04a8189b14 |
| 2-15 | 14 | R=2 | 16 | 64 | 4.810 | 1.915 | 3342 | 8372 | 44.7 | 56.0 | 111 % | 126 % | ec5aac00e456921d | 91d2eb434cd26965 |
| 2-15 | 14 | R=4 | 32 | 64 | 5.235 | 2.084 | 6126 | 15425 | 41.0 | 51.5 | 102 % | 116 % | e1c0191ea423ddd9 | 38cc8444ba0c58ce |
| 2-15 | 14 | R=8 | 64 | 64 | 5.027 | 2.462 | 12733 | 26472 | 42.5 | 44.2 | 106 % | 99 % | 596cb69e6956a3e1 | 4d2ea9299f670d68 |
| 2-15 | 14 | R=16 | 128 | 64 | 5.691 | 2.742 | 22574 | 47040 | 37.8 | 39.3 | 94 % | 88 % | 8e6ee3466446bbbe | 819d5bd8ed2f82bf |
| 2-15 | 14 | R=32 | 256 | 64 | 8.820 | 4.312 | 29034 | 59482 | 24.2 | 24.9 | 60 % | 56 % | 9021dc9d2b89ed1b | 3b3081d7c83ba93f |
| 2-15 | 14 | R=64 | 512 | 64 | 13.502 | 7.731 | 38039 | 66306 | 15.9 | 13.9 | 40 % | 31 % | 0306c79c5bbbc807 | bdf4b0b716c3235c |
| 2-15 | 14 | R=128 | 1024 | 64 | 25.379 | 14.841 | 40973 | 69060 | 8.6 | 7.2 | 22 % | 16 % | 38af720e4003c064 | 1593cc0729391eb6 |
| 2-15 | 14 | R=256 | 2048 | 64 | 48.502 | 29.514 | 42829 | 69435 | 4.5 | 3.6 | 11 % | 8 % | 20b65c7350b52e3b | 6954b588373ce5a5 |
| 2-15,18-31 | 28 | decode | 1 | 8 | 1.481 | 0.338 | 790 | 2966 | 21.1 | 39.7 | 52 % | 93 % | fd6ef78fb6cd4815 | cdc90feb59c40a87 |
| 2-15,18-31 | 28 | G=8 spread | 8 | 58 | 5.421 | 2.330 | 1478 | 3487 | 36.1 | 42.6 | 90 % | 100 % | 9e9233ae28522b9b | 9cd73d56bf3a416b |
| 2-15,18-31 | 28 | G=32 spread | 32 | 166 | 14.822 | 7.766 | 2160 | 4262 | 37.4 | 36.9 | 94 % | 86 % | c254fb859acf7e8f | cda2c4aa0f3ab362 |
| 2-15,18-31 | 28 | chunk | 2048 | 256 | 48.282 | 37.075 | 42449 | 55627 | 17.8 | 11.6 | 45 % | 28 % | 31216d9677dc770d | 9b01347cfcaa0ae7 |
| 2-15,18-31 | 28 | R=1 | 8 | 64 | 4.958 | 2.840 | 1632 | 2960 | 43.6 | 39.5 | 110 % | 92 % | 24e9805a31e765dc | 432e4a04a8189b14 |
| 2-15,18-31 | 28 | R=2 | 16 | 64 | 4.944 | 2.803 | 3255 | 6196 | 43.5 | 41.4 | 110 % | 97 % | ec5aac00e456921d | 91d2eb434cd26965 |
| 2-15,18-31 | 28 | R=4 | 32 | 64 | 5.281 | 2.897 | 6114 | 12249 | 40.9 | 41.0 | 102 % | 96 % | e1c0191ea423ddd9 | 38cc8444ba0c58ce |
| 2-15,18-31 | 28 | R=8 | 64 | 64 | 5.623 | 2.898 | 11474 | 23827 | 38.3 | 39.9 | 96 % | 93 % | 596cb69e6956a3e1 | 4d2ea9299f670d68 |
| 2-15,18-31 | 28 | R=16 | 128 | 64 | 5.449 | 3.196 | 23590 | 41979 | 39.4 | 35.1 | 99 % | 82 % | 8e6ee3466446bbbe | 819d5bd8ed2f82bf |
| 2-15,18-31 | 28 | R=32 | 256 | 64 | 7.505 | 4.985 | 35079 | 53290 | 29.3 | 22.2 | 73 % | 52 % | 9021dc9d2b89ed1b | 3b3081d7c83ba93f |
| 2-15,18-31 | 28 | R=64 | 512 | 64 | 11.495 | 8.989 | 45110 | 57068 | 18.9 | 11.9 | 48 % | 28 % | 0306c79c5bbbc807 | bdf4b0b716c3235c |
| 2-15,18-31 | 28 | R=128 | 1024 | 64 | 21.663 | 26.163 | 47690 | 43317 | 9.9 | 4.5 | 25 % | 10 % | 38af720e4003c064 | 1593cc0729391eb6 |
| 2-15,18-31 | 28 | R=256 | 2048 | 64 | 41.282 | 47.049 | 49850 | 46626 | 5.2 | 2.5 | 13 % | 6 % | 20b65c7350b52e3b | 6954b588373ce5a5 |

Stream ceilings: 2-15 42.4 and 37.9 GB/s (bfp8_b reps), 44.5 and 44.6 (mxfp4 reps); 2-15,18-31 39.2, 40.5, 41.6, 43.6.

- **Expectation met** (`BFP8-HOST-FORM/spec.md` § Speed, on 2-15): decode reads at 91 % and 86 % of its rep's ceiling (0.693 and 0.822 ms; the 80 % bound is 0.787 and 0.880 ms at those ceilings, 0.75 ms at 44.5 GB/s); G=8 and G=32 at 88–101 %; chunk at 0.87 × MXFP4's rows/s (41,800 against 48,135; per rep 1.19 and 0.67, MXFP4's rep 1 chunk hit by noise).
- **DRAM-bound up to R=16**, like MXFP4: the BFP8_b records are twice as large (3,342,336 B against 1,671,168 B), so decode, G and R ≤ 16 take about twice MXFP4's time. From R=32 on both are compute-bound: BFP8_b ≈ 41,000–43,000 rows/s at R ≥ 128 on 2-15, MXFP4 ≈ 69,000 (both kernels run the same `vdpbf16ps` per weight; BFP8_b's decode takes more ops per weight). The 2-15,18-31 rows of MXFP4 at R ≥ 128 had one slow rep (34.3 and 59.2 ms against 18.0 and 34.9).
- **Noise:** 2-15,18-31's decode had one slow rep (2.044 ms, 0.917 the other); an earlier run at load 21–29 (start 21.25, io 5.66; `bench-run-loaded.log`) gave the same verdict (decode 0.713 / 0.648 ms at 98 / 93 %, G 92–104 %, chunk 0.54 and 0.81 × MXFP4's). Every case has one y hash across core sets and repetitions in both runs.

### Engram readers on the service CPU (`005-SSD-STREAMING/HOST-TIER/READER`)

`engram.cpus` defaults to the service CPUs (`"1"` here, `docs/architecture.md` § 2 decision 17), where the reader's pools also run, instead of the pool's SMT siblings (`"18-31"`). 2026-11-20, ttiom `5633b51` (the engine as committed; uncommitted test edits only), `ttiom-eval speed` (8,192-token prompt, 1 Session, through `scripts/device-run --device --ram`), a file-scoped `POSIX_FADV_DONTNEED` on `engram.gguf` before each run (prefill `engram_ms` 590–784 ms: the rows came from the SSD), order A B B A; A `--set engram.cpus=18-31`, B the default. Reports `$TTIOM_DATA_DIR/eval/reader-abba-20261120-{A,B}{1..4}`.

| round | run | prefill tok/s | decode tok/s | decode `cold_ms` / step | decode p90 ms |
|---|---|---|---|---|---|
| 1 | A1, A2 | 127.7, 127.1 | 9.98, 9.84 | 37.5, 39.6 | 109.4, 114.1 |
| 1 | B1, B2 | 124.7, 120.6 | 9.87, 9.09 | 49.6, 56.9 | 111.9, 179.1 |
| 2 | A3, A4 | 127.3, 127.8 | 10.02, 9.98 | 37.5, 37.5 | 108.7, 108.8 |
| 2 | B3, B4 | 127.6, 127.6 | 9.90, 9.92 | 38.9, 38.2 | 109.1, 109.3 |

- **Round 1 was noisy**: other Workers' jobs ran beside B1 and B2 (1-min load 13.7–17.8 at their starts and ends, the engine's own 16 spinning workers included; io full avg60 3.2–6.4), and B's decode `cold_ms` rose by 12–19 ms per step, which Engram's reads cannot explain (`engram_ms` 0.13–0.15 ms per step); B/A 0.963 prefill, 0.957 decode.
- **Round 2** (load 11.1–14.0, io full avg60 3.2–5.9, the gate's re-run): B/A 1.000 prefill (127.60 / 127.55), 0.991 decode (9.91 / 10.00), each ≥ 0.98, so the default stays the service CPUs. B's decode `cold_ms` is 1.0 ms per step higher (38.5 vs 37.5): CPU 17, a pool worker, is CPU 1's sibling, where Engram's 4 decode readers now wake.

### Promotions through the reader (`005-SSD-STREAMING/HOST-TIER/PROMOTION-READS`)

CACHE's Promotions read through the reader in 4,177,920 B parts (`reader.part_kib` 4096), 4 in flight on one thread, instead of 1 MiB reads on a reader-and-writer lane (`cache.staging_mib` 1). 2026-11-20, A = main at `90ed184` (built in a scratch worktree), B = the branch's engine at `93f8e68`; `ttiom-eval speed --timeout 1350 --set placement.trace=…` (8,192-token prompt, 1 Session, through `scripts/device-run --device --ram`), a file-scoped `POSIX_FADV_DONTNEED` on `engram.gguf` before each run, order A B B A twice. Promotion rates from the traces' Result records of decode ticks (status 0, `004-IQUANTS/FINAL-BENCH`'s method): medians of bytes ÷ `read_ms` and bytes ÷ `upload_ms`; Promotions completed per s of decode.

| round | run | load / io full avg60 at start | prefill tok/s | decode tok/s | decode `engram_ms` / step | read GB/s | upload GB/s | done / s | initial load s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A1, A2 | 5.8 / 2.2, 18.6 / 2.9 | 63.0, 128.7 | 9.56, 9.92 | 0.12, 0.12 | 1.00, 1.01 | 0.97, 0.98 | 31.8, 34.8 | 20.6, 12.7 |
| 1 | B1, B2 | 17.8 / 14.6, 15.9 / 2.5 | 127.3, 120.7 | 9.89, 7.42 | 1.24, 0.69 | 1.21, 1.16 | 1.08, 1.09 | 34.4, 25.3 | 12.5, 11.8 |
| 2 | A3, A4 | 9.4 / 6.9, 16.0 / 3.6 | 128.7, 118.2 | 9.88, 9.89 | 0.12, 0.15 | 1.00, 1.00 | 0.99, 0.97 | 35.6, 34.9 | 12.6, 12.7 |
| 2 | B3, B4 | 12.0 / 6.0, 13.7 / 5.7 | 128.5, 122.3 | 9.87, 9.87 | 1.31, 1.03 | 1.19, 1.19 | 1.07, 1.05 | 35.5, 35.8 | 11.7, 11.6 |

- **Round 1 was noisy**: other Workers' builds and tests ran beside it (load 15–19). A1's prefill Cold Experts took 107 s instead of ≈ 43 s, and B2's decode `cold_ms` 65.6 ms per step instead of ≈ 38–42: CPU contention, not reads. B's `engram_ms` was higher than A's here too, the fallback's literal condition, but the fallback was not run: B2's loss is in `cold_ms`, not in `engram_ms`, so round 1 was re-run instead.
- **Round 2** (the gate's re-run; load 9–16, io full avg60 3.6–6.9, so not quiet by this document's definition: above the io threshold at 3 of 4 starts, and A4 at load 15.96; its pairs are tight, A 9.88 / 9.89 and B 9.87 / 9.87 decode tok/s): B/A 1.016 prefill (125.4 / 123.5), 0.998 decode (9.87 / 9.885), 1.19 Promotion read rate (1.19 / 1.00 GB/s), 1.08 upload rate (1.06 / 0.98 GB/s), 1.01 Promotions per s of decode (35.6 / 35.3): each ≥ 0.98, so `reader.part_kib` keeps its 4096 default.
- **Engram waits**: B's decode `engram_ms` is ≈ 1 ms per step (0.69–1.31) against A's 0.12–0.15: a cold Engram row now queues behind up to 32 requests of 128 KiB instead of 8. Decode tok/s did not move, so the fallback (`reader.part_kib` 1020, today's 1,044,480 B part) was not needed.
- Every run: `cache_loaded` with 0 failed, `promotion_failures` 0; B's initial load is ≈ 8% shorter (11.6–12.5 s vs 12.6–12.7 s, A1's 20.6 s under load aside).

### Reader calibration (`005-SSD-STREAMING/HOST-TIER/READER-CALIBRATION`)

`ttiom --calibrate-reader --model-dir "$TTIOM_MODEL_DIR"` (`docs/engine.md` § Reader calibration) on `/v/data1`'s 660p (nvme0n1, INTEL SSDPEKNW020T8), the Model Directory's only drive, over `coded-pack.gguf`; 2026-11-20, ttiom `d3d2ca6`, under `scripts/device-run --device --ram`, 5 s per point, 76 s in all. Before: load 5.06, io full avg60 0.14, nvme0n1 read nothing in the 5 s before; after: load 7.59, io full avg60 39.5, the sweep's own reads (nvme0n1 read 95.1 GB during the run, the sweep's points account for 93.8 GB of kept reads plus the dropped last ones, so nothing else read it). GB/s, p50/p99 ms:

| size | QD 1 | QD 2 | QD 4 | QD 8 | QD 16 |
|---|---|---|---|---|---|
| 18,800,640 B | **1.28** (14.6/21.5) | 1.37 (27.4/37.0) | 1.36 (54.7/76.1) | 1.34 (106.8/191.8) | 1.27 (210.9/468.1) |
| 9,125,888 B | 1.11 (8.3/10.9) | 1.21 (15.0/22.8) | 1.25 (29.1/43.6) | 1.23 (58.9/83.4) | 1.19 (118.1/216.7) |
| 11,337,728 B | 1.18 (9.5/14.2) | 1.24 (18.3/25.5) | 1.30 (34.8/47.4) | 1.23 (72.7/106.1) | 1.20 (141.3/331.0) |

- **Choice:** depth 1 (1.28 GB/s ≥ 90 % of the 1.37 GB/s peak at QD 2), rate 1,278,443,520 B/s; latencies 8.28, 9.48 and 14.60 ms at 9,125,888, 11,337,728 and 18,800,640 B. The Engram drive's cap keeps depth 1.
- **Against research** (`ssd-throughput.md`, 8 s points, nvme0n1): 1.28 vs 1.31 GB/s at QD 1 (−2.4 %), 1.37 vs 1.34 at QD 2; inside the 1.31–1.34 GB/s band's 15 %. QD 1 p50 14.6 vs 14.3 ms.
- The file stays in `$TTIOM_MODEL_DIR`: every later engine run on this machine starts with these values. The next `build/ttiom` start on it (device job, EOF after `ready`, exit 0) gave no `reader_uncalibrated` and the `reader` diag's depth 1.

## Segment profiles (`segment_profile`)

`segment_profile` (`test/perf/segment_profile.cpp`) runs the decode Traced Segments (A_L, B_L, H; `docs/architecture.md` § 6) of the Model Directory's 40-layer stack at `Config{}` (or the `--sessions`/`--context` below), real weights and the real Engram hook, and, in mode `prefill`, eager prefill chunks, under tt-metal's device profiler, and writes a run directory. `python -m ttiom.perf.segment_report` turns it into one row per op and per segment. The runner records what the profiler measures; all the arithmetic is the summarizer's.

- **The Model** is the manifest's of `--model-dir DIR` (default `$TTIOM_MODEL_DIR`). The runner's Model-specific parts are a `ProfileTarget` (`test/perf/profile_target.hpp`) in each Model's test support, picked by a two-entry table keyed by the manifest; `config.json` records `model`.
  - **DeepSeek** (`test/models/deepseek/support/profile_target.cpp`): the model benchmarks' stack (`ModelStack`), a zero MoE hook (no Routed Experts), the real Engram hook or `--engram zero`, `l1-inject`'s prompt ids; kinds below; default selection `layers=0,2,20`. Its options, defaults and output are those before Qwen's target.
  - **Qwen** (`test/models/qwen4/support/profile_target.cpp`): `FullStack` at the registry defaults (`qwen4.fp32`, `qwen4.kv_format`), the real Engram, and the MoE kit's MXFP4 `MoeStep` with **every Routed Expert Hot** (uniform Usage Profile, written into the run directory, Expert Cache budget `auto`, as `qwen4_moe_all_hot`): the runner fails when an (layer, expert) has no slot after the initial load, or when the run made a Cold pick; `config.json` `moe` records the routed, Hot, Host and Offline picks of the run, the largest S_l and the initial load. Prompt ids: `data/teacher/qwen4.ids.json`'s five segments, cyclically. Kinds `gdn` and `qsa` (`layer_types`), `+engram` on layer 1, `head` for H; default selection `layers=0,1,3` (GDN, GDN + Engram, QSA) with H. `--engram zero` is refused.

### Preparing a run

- A build configured from the `default` preset (`grep CMAKE_BUILD_TYPE build/CMakeCache.txt` shows `RelWithDebInfo`; any other build type makes the runner exit 2 before it opens the device), against the installed RelWithDebInfo tt-metal packages (Tracy and the device profiler are compiled in; `dpkg-query -W tt-metalium`).
- The Tracy tools are in `$TRACY_BIN_DIR` (machine.env: `$TT_METAL_SRC/build_RelWithDebInfo/tools/profiler/bin`); the summarizer needs it for runs with `--tracy`.
- A quiet machine, no other device job (both locks: the ctest entry takes them).
- `cmake --build build --target test_segment_profile`, then `set -a; . .cswd/machine.env; set +a` and (Qwen: the entry `segment_profile_qwen4`, which passes `--model-dir "$TTIOM_QWEN4_MODEL_DIR" --mode all`):

```sh
# profiled, the default selection (the ctest entry passes --tracy)
scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^segment_profile$' -V
# the same with the profiler off: wall times only, the baseline of the profiler's overhead
TTIOM_SEGMENT_PROFILE_ARGS='--profiler off' scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^segment_profile$' -V
# the summarizer, on the profiled run directory with the profiler-off one as baseline
uv run --project python python -m ttiom.perf.segment_report <profiled dir> --baseline <off dir> [--top 30]
```

Other options go in `TTIOM_SEGMENT_PROFILE_ARGS` (split on spaces, after the entry's own), so every run passes through the ctest entry and its failure on tt-metal's dropped-marker warning. Each run ends with `segment_profile: <dir> (<n> profiled programs)`. The run directories stay until removed by hand (`rm -r $TTIOM_TMP_DIR/segment-profile/<stamp>`); `scripts/clean-tmp` does not know them.

### Options

- `--mode replay|step|both|prefill|all` (default `both`: the steps first, then the replays; `all`: `both`, then `prefill`).
  - `step`: `--steps N` (8) whole Decode steps through `LayerStack::run`, a read of the profiler after each.
  - `replay`: after one more Decode step, each selected segment replayed alone `--replays N` (5) times, each replay timed on the host clock around `execute_trace` + `Finish` (as `dense_stack_full`'s bandwidth case), then one read.
- `--warmup N` (3): Decode steps before the measured ones, each followed by a read. Decode runs at R = 32 on the target's prompt ids (cyclically; see the Models above) from `--position`, so positions P .. P + warmup + steps.
  - `prefill`: after `--position`, `--chunks N` (1) eager chunks of `chunk_tokens` (2,048) rows through `LayerStack::run` (`Logits::None`; no Prefill Sweep), each followed by its `Finish` and one read of the profiler, none inside the chunk. When no full chunk has run since open (P < 2,048 by prefill, or a jump), one unmeasured `warmup` chunk runs at P first and the Session starts over at P, so a measured chunk compiles nothing. In mode `all` the Session also starts over at P after the decode.
- `--position P` (0): the Session's first P tokens are prefilled first (`--position-fill prefill`, the default), in chunks of `chunk_tokens` (a tail of ≤ 32 rows is one short-prompt part, § 8.2.5 rule 5), `Logits::None`; at P = 0 the context is short. The fill is never recorded, and how it runs depends on the target:
  - **Handed over** (a profiled run whose target can save and load a Session: Qwen). The runner first runs itself with `--profiler off --out <dir>/fill` (the fill process; an internal variable marks it, no option), which opens the stack, fills to P, saves the Session at P into `<dir>/fill/state.bin` (`ProfileTarget::save`; Qwen: `read_rows` [0, P) and `read_point` at P in its KvPolicy layout, P in whole 32-row groups) and exits; then the profiled process opens the stack and, wherever it would fill, loads that Session (`ProfileTarget::load`; Qwen in the engine's restore order: reset, `write_rows`, `restore` with the point, the Engram `seed` with the ids before P). The two processes run one after the other under the same device lock. No fill program reaches the profiler, so there are no fill phases and no fill rows or Tracy zones; the fill runs at profiler-off speed. The state file (1,490,844,672 B at 126,976; 250,002,432 B at 16,384) is removed after the run; `config.json`'s `fill` records it. A measured chunk after a load runs the same programs as after an in-process fill (8,878 at 16,384, 2026-12-12).
  - **In this process** (`--profiler off`, the fill process itself, and targets that cannot hand over: DeepSeek): each chunk a `warmup` phase. Under the profiler the fill is drained once after each chunk's `Finish` (`ReadMeshDeviceProfilerResults` without op names and without a recount; none inside the chunk), ttnn's op messages are off (`TTNN_OP_PROFILER` overwritten with `0` and `op_profiler_is_enabled` reset), and the report is moved aside while the fill drains and put back after the last drain, so its rows are dropped. It still costs what tt-metal does at every read: every drained marker is processed and opens a Tracy zone of its own (`DeviceProfiler::readDeviceMarkerData`), ≈ 15 s and ≈ 1.1 GB of `tracy-capture` memory per Qwen chunk, which is why Qwen hands its Session over.
  - Their cost is in § Recorded runs › Qwen.
- `--position-fill jump` (Qwen only) computes nothing below P: the Session is reset, restored at P with a zero point (GDN states, conv rows, the Engram conv history and the QSA index-key tails all zeros) and its Engram hash history seeded with the ids before P; the QSA rows below P keep whatever the device memory holds. So the values are not real, and data-dependent ops (`topk`, `qsa_index_list`, the attention's index lists) may time differently from a real prompt of that length. `config.json` records `position_fill`. A deep position with real values: `--mode prefill --position 126976` (62 fill chunks, handed over; the default `--context` is 131,072); a jump: `--mode prefill --position 126976 --position-fill jump`.
- `--sessions N` (1), `--context C` (`Config{}`'s 131,072), `--slot s` (0, below N): the stack's `Config::sessions` and `context_length`, and the Session slot that decodes alone, through the per-row step fields when N > 1 (v1's `start_pos` at N = 1). `--engram real|zero` (real): zero is `ZeroEngramHook`, DeepSeek only, and required there at N > 1 (DeepSeek's real hook takes no per-row steps; Qwen refuses `--engram zero` and runs N > 1 with the real Engram). Bad values (s ≥ N, P + the Decode positions over C) exit 2. A lone Session at `sessions` = 32: `--sessions 32 --context 16384 --slot 31 --position 6032 --engram zero`.
- `--segments`: `A_3,B_3,H`, `A_*`, `B_*`, `layers=0,2,20` (A_L and B_L of those layers, then H), or `all` (the 81). Default: the target's selection (DeepSeek `layers=0,2,20`: one layer per compress ratio, window, ratio 2, ratio 1; Qwen `layers=0,1,3`: GDN, GDN + Engram, QSA). The step mode always runs and reports every segment; the selection picks the replayed ones.
- `--profiler on|off` (on). Off unsets every profiler variable below and ignores `--tracy`.
- `--tracy`: runs `$TRACY_BIN_DIR/tracy-capture -o <dir>/run.tracy -f -p $TRACY_PORT` beside the runner; it ends after the runner exits. `TRACY_PORT` and `TRACY_SYMBOL_OFFLINE_RESOLVE=1` must be in the environment at start: the ctest entry sets them (port 8786).
- `--out DIR` (default `$TTIOM_TMP_DIR/segment-profile/<YYYYmmdd-HHMMSS>`), `--program-support N` (20000: `TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT`, the programs a core can record between two reads; one Decode step was 13,143 programs before DECODE-OPS and is 5,412 since (2026-11-12); a Qwen step is 14,128 and a Qwen prefill chunk 13,120 (2026-12-11), ≈ 8.9k since PREFILL-MOE-COMBINE (8,878–8,944, 2026-12-12), so the default holds one chunk; a new value recompiles the kernels once).
- `--list` prints the selection with each layer's kind and exits without opening the device (it reads the Model Directory's manifest and Device Pack header).

The profiled run sets `TT_METAL_DEVICE_PROFILER`, `TT_METAL_PROFILER_TRACE_TRACKING`, `TT_METAL_PROFILER_CPP_POST_PROCESS`, `TT_METAL_PROFILER_MID_RUN_DUMP` (without it a read only collects and nothing is reported until the device closes), `TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT`, `TT_METAL_PROFILER_DIR=<dir>/profiler`, `TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY`, `TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES` (`profile_log_device.csv`, every marker of every core, would be 22.7 GB), `TTNN_OP_PROFILER` (op names, and op attributes under Tracy) and `TT_METAL_PROFILER_NO_CACHE_OP_INFO` (one full op message per call, so each call's attributes are its own; a cached message names only the op's hash, which leaves the shapes out, and some ops share a hash between the chunk's 2,048 rows and the decode's 32). tt-metal reads `TT_METAL_PROFILER_DIR` in static initializers, so the runner sets them and runs itself again. Open's eager warm-ups would overflow the buffers too: the runner's MoE hook (a forwarding decorator over the target's hook) reads the profiler after every second eager B_L during open and the prefill warm-up chunk (never inside a capture; a replay calls no hook), not during an in-process fill (above).

A measured prefill chunk's programs are attributed by their runtime ids. The runner notes ttnn's next device operation id right before its `LayerStack::run` call and its MoE hook at each `route(L)`, `cold(L)` and `end` call, which bracket the segments: A_0 = [run, route(0)) (the step's head with it: a Session restarted at position 0 is reset inside `run`, 61 `row_write` programs on Qwen), B_L = [route(L), cold(L)), A_{L+1} = [cold(L), route(L+1)), H = [cold(39), end); readbacks and table writes are no programs, so each program falls in one range; the chunk shape's scores copy before the L1 readback (`docs/architecture.md` § 3.2 step 2) is enqueued before `route(L)`, so it is A_L's last program (stage empty). It also opens the Tracy zones `ttiom.hook.<run|begin|route|cold|end>` (text `chunk:<c> layer:<L>`) around those calls (`run`: an empty zone just before `run`), and the Runtime's `perf::Breakdown` (with `layer_events`) is set on the stack around each measured chunk (`dense::testing::set_breakdown`); Qwen's `MoeStep` times into the same Breakdown throughout, as the engine's. All of this is in `test/`: no hook or zone outside `test/`, `python/` and `docs/` was added for it.

### The run directory

- `config.json`: `ttiom_commit` (`-dirty` with uncommitted changes), `tt_metal_version` (the package), `build_type`, `model` and `model_dir`, the options and `args` (`sessions`, `context_length`, `slot`, `position`, `position_fill`, `chunks`, `engram` among them), `env` (the variables set), `load_start` and `load_end` (1-minute load, io full avg60), `decode_positions` ([first, last]; decoding modes), `fill` (null when no prefill fill ran: P = 0 or a jump; `recorded` false otherwise). Handed over: `process` `child`, `chunks`, `wall_ms` and `chunk_wall_ms` (the fill process's chunk walls, profiler off), `open_ms` (its open), `save_ms`, `state_bytes`, `load_ms` (Σ of the loads), `loads` (one per fill call: two in mode `prefill`, since a load runs no chunk, so the warm-up chunk runs at P and the Session is loaded again; three in mode `all`). In this process: `process` `same`, `chunks`, `wall_ms`, `drain_ms`, summed over the run's fills (two in mode `all`). Top-level fields of their own: `moe` (Qwen: see above; DeepSeek null), `tracy_capture_pid`.
- `segments.json`: `segments`, all 81 in step order: `name`, `class` (A, B, H), `layer` (H: 40), `layer_kind`, `trace_id` (its `MeshTraceId`), `selected`. `variants`, B_L's variant captures (Qwen's compact Hot Experts; empty for DeepSeek): `name` (`B_3v1`), `segment` (its B_L), `variant`, `trace_id`; the summarizer reports each as a segment of its own after its B_L, and counts one capture of B_L, the one replayed, in the whole step. `phases`, one per profiler read in order: `name`, `mode` (`warmup` for open, the prefill chunks, the warm-up steps and the step before the replays; `step`; `replay`; `prefill`, a measured chunk), `rows` ([first, end) data rows of the report this read appended), `sessions` (the read's `[trace id, replay session]` pairs, from `GetLatestProgramsPerfData()`), `untraced` (its programs outside any trace), `wall_ms` (a step's or chunk's wall around `run` + `Finish`; a replay phase's list of replay walls), `step`, `position`, `segment`, `variant` (a replay phase's: the B_L variant the base step's `route` chose, whose capture it replays; docs/architecture.md § 6.1). An in-process fill's chunk is a `warmup` phase (`prefill chunk <k>`) with empty `rows` ([r, r]; null with the profiler off), `sessions` [] and `untraced` 0, its `position`, `wall_ms` (run + `Finish` + drain) and `drain_ms`; a handed-over fill has no phases. A `prefill` phase adds `chunk`, `tokens`, `ops` (per segment the [first, end) report ids, the runtime ids encoded with the device id as `GLOBAL CALL COUNT` is: id × 1024 on device 0), `programs`, `breakdown` (the Breakdown's component totals over the chunk, `dispatch_ms`, `device_a_ms`, `sync_ms`, `routing_ms` among them, with `writes` and `readbacks`) and `layer_events` (per Event, its ms after each layer's L1 readback returned).
- `profiler/.logs/cpp_device_perf_report.csv`: tt-metal's per-program report, appended at every read: `GLOBAL CALL COUNT` (the program's runtime id, given at capture), `METAL TRACE ID`, `METAL TRACE REPLAY SESSION ID`, `OP NAME`, `CORE COUNT`, `DEVICE KERNEL DURATION [ns]` and its start and end cycles, `OP TO OP LATENCY [ns]` (tt-metal's columns: `tt_metal/impl/profiler/profiler_analysis.cpp`).
- With `--tracy`: `run.tracy` (~160 MB for the default selection), and, written by the summarizer's first run, `tracy_ops_data.csv` (`tracy-csvexport -m -s ";"`: the `TT_DNN_DEVICE_OP` messages, as tt-metal's `process_ops_logs.py` reads them; ~69 MB, one full message per call) and `host_zones.csv` (`tracy-csvexport -u`: every host zone with `name`, `zone_text`, `ns_since_start`, `exec_time_ns`, `thread`, except the device profiler's own, which are 99 % of them and run only inside the runner's reads).
- `fill/` (handed over): the fill process's `fill.json` (its walls, `save_ms`, `state_bytes`, `load_start`, `load_end`), its `config.json` and the target's own files; `state.bin` only while the run lasts.
- Written by the summarizer: `ops.csv`, `segments.csv`.

### The tables

Every program of a measured phase is attributed exactly: its trace id names the segment, its (trace, session) pair must be one of the phase's, and `idx` is its order by `GLOBAL CALL COUNT` within its session; a prefill chunk's eager program goes to the segment whose `ops` range holds its `GLOBAL CALL COUNT`, `idx` its order there. A program that matches nothing makes the summarizer exit 1, naming it. The warm-up phases are not reported.

`ops.csv`, one row per (mode, segment, idx), the median over the steps or the replays (prefill: per chunk):

| column | meaning |
|---|---|
| `mode` | `step`, `replay` or `prefill` |
| `segment`, `layer`, `layer_kind` | e.g. `A_20`, 20, `ratio1+kv_src+idx_src`: DeepSeek `window` / `ratio1` / `ratio2` from `compress_ratio`, `+kv_src` (owns a compressed KV), `+idx_src` (computes the top-k), `+engram`; Qwen `gdn` / `qsa` from `layer_types`, `+engram`; `head` for H |
| `idx`, `op`, `stage` | position in the segment; tt-metal's op type; the ttiom stage (below) |
| `cores`, `attrs` | core count; the inputs' and outputs' shapes (padded W×Z×Y×X), dtypes, layouts and memory, and the attributes naming a fidelity, a compute-kernel config, a memory config or a dtype (`--tracy` only), each from the call's own op message. A run directory written without `TT_METAL_PROFILER_NO_CACHE_OP_INFO` shows `cached: shapes of call <n>` for a call whose program cache hit: its message names only the op hash, and call `n` is the first with that hash's full message (its shapes may differ) |
| `device_us` | device kernel duration |
| `gap_us` | device idle time before the op (below); empty for a replay's first op and for the first program of a read |
| `share` | (`device_us` + `gap_us`) over the step's total (step mode), the segment's (replay mode) or the chunk's (prefill) |
| `chunk` | prefill: the measured chunk (0 ..); empty otherwise |
| `host_us` | prefill (`--tracy`): the host dispatch time, from the end of the previous op's `TT_DNN_DEVICE_OP` zone in the segment (for `idx` 0 the end of the segment's opening `ttiom.hook.*` zone: run, route(L) or cold(L − 1)) to the start of this op's. tt-metal opens that zone after `EnqueueMeshWorkload` returns and only serializes the profiler's op message in it, so `host_us` is the op's whole host path (the ttnn wrapper, allocation, program-cache lookup, runtime args, the enqueue, back-pressure from a full queue) without the profiler's own cost (Σ of the zones: `profiler_us`). For `idx` 0 it also holds the host work before the segment (A_1: the Engram upload) |

`segments.csv`, one row per (mode, segment, chunk): `ops`, `device_us` (Σ), `gap_us` (Σ of the gaps inside the segment), `gap_before_us` (step and prefill: the gap before its first op), `wall_us` and `wall_best_us` (replay mode: median and best of the replay walls), `host_us` (replay mode: `wall_us` − `device_us` − `gap_us`, the host overhead below; prefill: Σ of its ops' `host_us`), `base_wall_us` and `base_wall_best_us` (the same from `--baseline`), `share` (of the step, of the replayed segments' total, or of the chunk), `chunk`.

Per measured prefill chunk the printout adds its wall (and the baseline's), Σ device, Σ gap (the gaps before segments included) and Σ `host_us` per layer kind (`<class> <kind>`) and per stage, the host phases per layer kind (means over its layers: the staging readback from A_L's last op zone to `ttiom.hook.route`, less `pick_rows` from `layer_events`' `picks`; the `route` hook, i.e. the Hot/Cold split, `prefill_passes` and the pass-table writes; the `cold` hook), the chunk's Breakdown, and the **Breakdown check**: `dispatch_ms` against Σ `host_us` + Σ `profiler_us` (the Runtime's dispatch scope holds the profiler's serialization), and the wall − `sync_ms` against the device span Σ device + Σ gap, each `within` or `NOT within` 10 %.

For the decode modes the printout adds the replay host overhead (median, range) and the wall check (below), the totals per class (A, B, H) and mode, the whole step from the replays (Σ over the 81 segments: measured with `--segments all`, else each missing segment scaled from the measured ones of its class and layer kind, then of its class, marked so), the step mode's whole step and the step walls, the baseline's step walls. Printed tables are sorted by share and cut at `--top`.

### Hot Expert passes (`moe_passes`)

`uv run --project python python -m ttiom.perf.moe_passes <profiled dir> [--chunk N] [--k K] [--rows R]` reads a profiled prefill run's `ops.csv` (after `segment_report`) and `config.json` and prints, per measured chunk, the `moe_hot` stage's grouped passes (`devexp::prefill_passes`, `docs/architecture.md` § 5.2): the `mxfp4_matmul` calls and Σ device ms per `[n, Mg]` (the first input's shape; three calls a pass), passes per layer, padded rows (Σ n · Mg a pass) against valid rows (k × chunk rows × layers, k by `config.json`'s `model`, Qwen 8: the Qwen target is all-Hot), and the other `moe_hot` ops by family with calls and Σ device ms (BinaryNg split into the FFN multiplies and the k-plane adds `[1, 1, R, ·]`; a Unary over `[1, 1, k · R, ·]` is the combine buffer's zero fill); then the distinct `[n, Mg]` over all chunks, the programs a prompt compiles. A call without shapes (a cached op message) is counted apart.

### Reading the numbers

- **A gap** is tt-metal's op-to-op latency: from the end of the previous program's kernels to the start of this one's, on the device's clock. Inside a segment it is dispatch between two traced programs (≈ 0.5 µs). Before a segment's first op in step mode it is the host gap: whatever the host did between the two replays, i.e. the L1 (staging) readback after A_L and the router's pick before B_L (≈ 50 µs), the P-table, E0 and Engram writes at the step's start, the replay calls; before A_{L+1} ≈ 7 µs. `host_zones.csv` shows those host calls (`execute_trace`, `FDMeshCommandQueue::finish`, `EnqueueProgram`, ...) on the main thread. The gap before A_0 of a step is not available (tt-metal computes the latency per read, and A_0 starts each step's read).
- **Σ device + Σ gap vs. the wall** (replay mode): the wall also holds a fixed host overhead, `host_us`: `execute_trace`'s enqueue of the trace, the dispatch's start of its first program (the first op's gap, which the segment's Σ gap leaves out) and the `Finish` round trip after its last, ≈ 33 µs whatever the segment (32.5–48.4 µs, median 34.1, in the recorded run). It is under 1 % of A_L and H but ≈ 10 % of B_L (0.28 of 0.32 ms), so the summarizer checks Σ device + Σ gap against the wall within 10 % or 50 µs, whichever is larger, prints the segments outside it, and reports the overhead on its own line.
- **The profiler's overhead**: compare `wall_us` with `base_wall_us`. Recorded below: +3–4 % on A_L, +1 % on H and B_L, +4 % on a whole step; device durations themselves come from the profiled run only.
- **`stage`** comes from Tracy zones `ttiom.stage.<name>` around each stage call in `Runtime::segment` (`src/dense/layer_stack.cpp`: `embed`, `engram`, `moe_combine`, `ffn_add`, `ffn_hc_post`, `hc_attn`, `attention`, `hc_ffn`, `router`, `shared_expert`, `moe_hot`, `head`). Those calls run only eagerly and at capture, never on a replay, so no traced op sequence and no replay changes. A replayed program's `GLOBAL CALL COUNT` is the runtime id it got at capture, the id in the `TT_DNN_DEVICE_OP` zone tt-metal opens around that capture-time op (`zone_text` `id:<n>`); the stage is the innermost `ttiom.stage` zone enclosing that zone on the same thread. Without `--tracy` `stage` and `attrs` are empty.
- The step mode runs every segment; its shares are of the whole step. The replay mode's shares are within the segment, so they rank the ops of one segment.
- **A prefill chunk's gaps** are the device's idle time between eager programs: where the host enqueues slower than the device runs, the gap before an op is roughly its `host_us` less the device time still queued ahead of it. Σ device + Σ gap is the chunk's device span; with the wall − `sync_ms` it should agree within 10 % (the Breakdown check), the rest being the T readback and the chunk's final `Finish`. A gap before A_L or B_L is the host phase between segments (the staging readback and `pick_rows`; the `route` hook).
- A DeepSeek step (zero MoE hook) has no Cold Experts and no Hot slot work; its B_L is the Shared Expert alone. Qwen's B_L holds the Shared Expert and the Hot Experts (`mxfp4_matmul` and the slot sum).

### Recorded runs

2026-11-09, this Issue's runner (`config.json`: `103bb32…-dirty`), tt-metal packages `0.81.0~dev20261013+1139.9d0df20ca0` RelWithDebInfo, default selection; profiled: 247 s, load 0.4–2.7, io full avg60 0.0–1.0 (`$TTIOM_TMP_DIR/segment-profile/20261109-070056`); profiler off: 20 s, load 0.8–0.9 (`20261109-071158`). Every program attributed; every segment within max(10 %, 50 µs) of its wall; µs:

| segment | kind | ops | Σ device | Σ gap | wall (profiled, median) | Σ / wall | `host_us` | wall off, best of 5 | recorded (Debug packages) |
|---|---|---|---|---|---|---|---|---|---|
| A_0 | window | 235 | 4391.6 | 173.0 | 4597.4 | 99.3 % | 32.8 | 4456.0 | A_L median 5090 |
| A_2 | ratio2+kv_src+idx_src | 407 | 6190.8 | 323.1 | 6562.2 | 99.3 % | 48.4 | 6308.1 | A_L median 5090 |
| A_20 | ratio1+kv_src+idx_src | 417 | 7860.3 | 314.7 | 8209.9 | 99.6 % | 35.0 | 7964.6 | A_L median 5090 |
| B_0 | window | 5 | 282.3 | 2.2 | 317.0 | 89.7 % | 32.5 | 314.5 | 320 |
| B_2 | ratio2+kv_src+idx_src | 5 | 282.1 | 2.2 | 318.5 | 89.3 % | 34.3 | 314.3 | 320 |
| B_20 | ratio1+kv_src+idx_src | 5 | 282.3 | 2.2 | 318.2 | 89.4 % | 33.7 | 314.3 | 320 |
| H | head | 115 | 5910.1 | 99.0 | 6043.1 | 99.4 % | 34.1 | 5970.9 | 5980 |

- Step mode: Σ device + Σ gaps 247.5 ms per step (device: A 217.5, B 11.3, H 5.9 ms; gaps: 10.8 ms between A_L's ops, 2.0 ms in B, ≈ 50 µs of them before each B_L, ≈ 7 µs before each A_L) against a step wall of 249.6 ms (median; 239.7 ms with the profiler off). The whole step scaled from the replays, 274.2 ms, overstates it: no selected segment has the plain `ratio1`/`ratio2` kinds, so those A_L get the class mean (6.4 ms), while step mode measures them at ≈ 5.0 ms.
- The largest ops: H's head matmul 3.36 ms (56 % of H) and its argmax 1.49 ms; the indexer score 1.0 ms in each ratio-1 index source and 0.51 ms in each ratio-2 one; the Engram matmul 0.77 ms in A_1 and A_14; the Shared Expert's two 94 µs matmuls (66 % of B_L).
- `--segments all`, profiled (2026-11-10, ttiom `b59b597`, load 0.8–2.8, io full avg60 0.0, `20261110-162708`): **242 s, 500 MB** written by the runner (`run.tracy` 438 MB; the summarizer adds 42 MB), so it fits one job and the 4 GiB budget; 261,562 programs, every one attributed, all 81 within max(10 %, 50 µs) of their walls (host overhead median 34.0 µs, 30.9–58.5). Best replay walls, profiled: A_L median 5.28 ms (4.59–8.38; Σ device + Σ gap over the 40: 228.0 ms), B_L 0.317 ms (0.316–0.318; Σ 11.4 ms), H 6.03 ms. The whole step from the replays, all measured: 245.4 ms, against 248.3 ms of device + gaps in step mode and a step wall of 250.2 ms.
- `--segments all` after every DECODE-OPS leaf (2026-11-12, ttiom `86618d1`, tt-metal `21dfb03a74`, `002-ENGINE/PERF/DECODE-OPS/MEASURE`): profiler off 15.8 s, load 1.8, io full avg60 1.7 (`20261112-143238`); profiled 119 s, 289 MB, load 1.2–1.4, io full avg60 4.0–1.0 (`20261112-143320`), 103,174 programs, every one attributed, all 81 within max(10 %, 50 µs) of their walls (host overhead median 28.6 µs). Σ of the 81 best replay walls, profiler off: **73.2 ms** per Decode step (A 62.03, B 7.74, H 3.43), against 240.4 ms before DECODE-OPS; plain A_L 1.40 ms (ratio1 1.397, ratio2 1.399; 1.38–3.66 over the 40, the Engram layers 1 and 14 the largest), B_L 0.194 ms (0.190–0.195), H 3.43 ms. Profiled: the whole step from the replays 74.2 ms (all measured), step mode device + gaps 75.8 ms, step wall 76.0 ms (73.6 ms off, so the profiler adds 3.3 %); 5,412 programs per step. These figures replace the 245–250 ms above as today's; the bullets above stay as the record before DECODE-OPS.
- A lone Session at `sessions` = 32, 16K (2026-11-15, ttiom `66bb3a4`, tt-metal `1142.cf8eb37690`, `002-ENGINE/BATCH/ONE-SESSION-SLOW-AT-SESSIONS-32`; `--profiler off --segments all --engram zero --context 16384 --position 6032`, load 0.8–9.5, io full avg60 at start < 5): Σ replay walls 60.77 ms at `--sessions 1`, and at `--sessions 32` 60.95 / 73.35 / 84.98 ms at slots 0 / 16 / 31 (step walls 60.19; 60.25 / 72.73 / 84.36 ms). Each slot below the Session adds 0.775 ms, all in the indexer score of the 8 index sources (ratio 1 3.79 ms, ratio 2 1.91 ms each at slot 31, profiled): the scorer scored from column 0 of the TILE copy. Since it starts at the lowest active region (`kv_start1/2`, `002-ENGINE/BATCH/INDEXER-KV-START`; 2026-11-15, ttiom `0a0ca9c`, tt-metal `1143.670c211f1e`, the same options, load 0.4–1.0, io full avg60 < 5 at each start): Σ replay walls 60.78 / 60.78 ms at slots 0 / 31 (step walls 60.16 / 60.18 ms), each of the 8 index-source A_L within 0.01 ms of slot 0's. At slot 0, `sessions` = 32 costs +0.18 ms Σ replay against 1. Position 6,032 against 0–12 adds ≈ 0.08 ms to each compressed A_L (full index lists).
- The recorded Debug-package figures are medians over all 40 layers (`002-ENGINE/PERF/research/perf-baseline-facts.md`); the A_L of this selection range from 4.46 to 7.96 ms with the profiler off.

#### Qwen (`007-QWEN4-35B/QWEN-PERF/TOOLS`)

2026-12-11, the runner of ttiom `d80092e6` (taken at its pre-rebase twin `d54b0d4`, on no branch: the same `test/perf`, `python/*/perf` and `profile_target` files on the base `19a5977f`, without REPRO's and EVAL's changes), tt-metal packages `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, `segment_profile_qwen4` (default selection, `--mode all`, every Routed Expert Hot: 10,240 experts, largest S_l 256, 1,314,560 routed picks over the run, all Hot, 0 Host and Offline). Profiled (`20261211-142647`): 230 s test, load 1.7–3.1, io full avg60 10.5 at start (another job's writes) – 0.9; 221,119 programs, every one attributed; runner max RSS 22.8 GB; 458 MB written (`run.tracy` 391 MB), the summarizer (54 s, 8.7 GB RSS) adds 306 MB (`tracy_ops_data.csv` 265 MB). Profiler off (`20261211-142550`): 37 s test (the kernel and page caches warm), load 3.0–2.1, io 2.9–15.1, max RSS 10.2 GB, 110 KB written. µs:

| segment | kind | ops | Σ device | Σ gap | wall (profiled, median) | Σ / wall | `host_us` | wall off, best of 5 |
|---|---|---|---|---|---|---|---|---|
| A_0 | gdn | 54 | 815.2 | 36.0 | 882.3 | 96.5 % | 31.0 | 851.5 |
| A_1 | gdn+engram | 95 | 1242.6 | 56.8 | 1331.5 | 97.6 % | 32.1 | 1286.8 |
| A_3 | qsa | 157 | 1159.1 | 113.4 | 1305.5 | 97.5 % | 33.0 | 1248.5 |
| B_0 | gdn | 271 | 1762.8 | 131.5 | 1931.1 | 98.1 % | 36.7 | 1917.6 |
| B_1 | gdn+engram | 271 | 1760.3 | 132.1 | 1936.3 | 97.7 % | 44.0 | 1911.3 |
| B_3 | qsa | 271 | 1758.8 | 133.4 | 1933.4 | 97.9 % | 41.1 | 1912.9 |
| H | head | 29 | 2688.6 | 15.7 | 2742.4 | 98.6 % | 38.1 | 2725.4 |

- Decode, step mode: step wall 129.2 ms median profiled, **126.5 ms off** (ASSEMBLY's engine run 1′: 126.8 ms per step); device + gaps 128.4 ms per step: A 37.2 + 2.6 ms, B 70.5 + 15.4 ms (≈ 0.39 ms before each B_L: the staging readback, routing and the Hot pick tables), H 2.7 ms. Each B_L is the Shared Expert (7 ops) and the Hot Experts in scan mode over all 256 slots: 3 `mxfp4_matmul`, typecasts and multiplies, and 257 `ttnn::add` of the slot sum (258 `BinaryNg` ops in all).
- Prefill, one chunk at P = 0 (after an unmeasured warm-up chunk): **6.39 s profiled, 6.33 s off** (run 1′'s 24.8 s for 4 chunks: 6.2 s each; +2 %), 13,120 programs. Device 2.05 s, gaps 4.34 s: the device idles two thirds of the chunk. Per layer kind (µs, the 40 layers): B gdn device 1,033,845, gap 3,136,006, `host_us` 2,629,046; B qsa 358,668 / 1,084,504 / 919,642; A gdn 318,267 / 5,840 / 63,741; A qsa 272,811 / 1,380 / 48,221. By stage, `moe_hot` (the grouped Hot passes) holds 1.41 s of device, 3.92 s of gaps and 3.63 s of host dispatch: the host enqueues B_L's ≈ 270 eager programs slower than the device runs them. Host phases per layer: the staging readback 41–52 ms (the wait for A_L), `pick_rows` 2.1–2.4 ms, the `route` hook 5.7–6.0 ms (split, `prefill_passes`, the pass-table writes), `cold` 0.02 ms. Breakdown check: `dispatch_ms` 4,250.8 ms against Σ `host_us` + Σ `profiler_us` 4,255.4 ms (within 0.1 %); wall − `sync_ms` 6,158.6 ms against device + gaps 6,388.7 ms (3.6 %, within 10 %).
- **The host phases between A_L and B_L after `QWEN-PERF/FIXES/ROUTE-OVERLAP`** (2026-12-13, chunk 0 at P = 0, 4 chunks profiled, A = main a46c7453 `20261213-051529`, B = the leaf `20261213-055012`; that Issue's `runs-log.md`): per GDN layer `pick_rows` 2,512 → 1,542 µs, the `route` hook 3,107 → 547 µs, the L1 transfer 1.51 → 0.31 ms (`perf.sync_segments`); Σ gap before `shared_expert` 306.5 → 112.0 ms a chunk; profiler-off chunk wall 1,739 → 1,578 ms. What is left before B_L (≈ 2.8 ms a layer) is mostly `pick_rows`.
- Deep position (`--mode prefill --position 126976 --position-fill jump`, `20261211-143545`, load 4.7–10.4, io 1.7–4.9): 93 s test, 145 MB (the summarizer, 20 s, adds 246 MB), max RSS 18.3 GB. The measured chunk at 126,976: **3.20 s profiled**, 7,508 programs, every one attributed; the QSA layers' A_L hold 674 ms of device time (`qsa` stage 602 ms, 3× P = 0's 201 ms), but B_L only 0.61 s (P = 0: 1.43 s) and 4,445 fewer programs: the zero state routes the chunk's rows to fewer experts, so fewer grouped passes. A jump measures the attention's growth with position; the MoE side of a deep chunk needs a real prefill to P (below).
- **The real fill** (`007-QWEN4-35B/QWEN-PERF/FIXES/SEGMENT-PROFILE-DEEP`, 2026-12-12, its runner as merged (ae450cd8) against main's at its base `636b8e4f` (with PREFILL-MOE-COMBINE and DECODE-MOE-COMPACT; main's per-read split from main's code with host clocks only, a diagnostic commit on the Issue branch, not merged), tt-metal packages `1143.670c211f1e`; runs and commands in that Issue's `runs-log.md`):
  - *Why a profiled fill could not reach 126,976 in one process.* Main's runner at `--mode prefill --position 16384`: fill chunks **22.6 s** each profiled (19.6–26.8 s; load 20 at start, io full avg60 1.1–9.3) against **2.09 s** with the profiler off (load 2.8, io 1.4–12), so 20.5 s of overhead per chunk. The same code with host clocks (17.3 s of overhead per chunk; load 8.7–2.8) splits it: the hook's 20 in-chunk reads 17.39 s (the read calls 17.14 s, including the `finish` each waits on; the op-name map copies 0.25 s, growing 132 → 368 ms over 8 chunks as the map grows); after the chunk, the read 130 ms, its map copy 12.5 ms and the report recount 6.4 ms; the op messages and the profiler's device cost (the rest) ≈ 0. With one drain per chunk instead, no op names, no recount and the op messages off, a fill to 126,976 still took **15.0 s per chunk** (43 chunks, ≈ 8.8k programs per drain) and `tracy-capture` reached 47 GB (≈ 1.1 GB per chunk) and was OOM-killed at 64G: every drained marker is processed and opens a Tracy zone (`DeviceProfiler::readDeviceMarkerData`), whether its row is kept or not.
  - *Handed over* (`--position 16384`, load 2.1–2.4, io 12): the fill process's chunks 2.09 s (2,093.7 ms mean against 2,091.9 ms off in this process), save 163 ms, two loads 275 ms: **57 ms of overhead per fill chunk**. Test 124 s; 137 MB written (411 MB after the summarizer). The measured chunk's 8,878 programs and 1.99 s wall equal the in-process fill's (2.0 s).
  - *Deep run*, `TTIOM_SEGMENT_PROFILE_ARGS='--mode prefill --position 126976'` through `segment_profile_qwen4` (load 1.1–2.2, io 0.0–9.4): **243 s test**, max RSS 19.6 GB, no dropped markers. Fill process: open 21.5 s, 62 chunks in 132.9 s (1.98 → 2.34 s per chunk with depth), save 0.95 s, a state file of 1,490,844,672 B (removed by the run); profiled process: two loads 1.46 s. **136.9 MB** written (`run.tracy` 126.8 MB), **411.2 MB** after the summarizer (21 s, 3.2 GB RSS). The measured chunk at 126,976 on the real state: **2.26 s profiled, 8,944 programs**, every one attributed (the jump's zero state: 3.20 s and 7,508 programs before PREFILL-MOE-COMBINE). Interpreting its terms is REMEASURE's.
  - `--mode all` (P = 0) after the change: 137 s test, 96,767 programs, 538 MB after the summarizer; phases, keys and `rows` equal main's, `config.json` differs only by `fill` (null). DeepSeek's default run (60 s, 50,819 programs): `segments`, phase names and keys equal main's, `fill` null.
- DeepSeek's default run after the Qwen target (ttiom `d80092e6`'s runner at `d54b0d4`, as above, `20261211-143432`, 60 s test, load 2.2–2.4, io 2.4–2.2, 98 MB + the summarizer's 62 MB): `segments.json`'s `segments` and every phase's name and keys equal the run of 2026-12-10 before it (`20261210-000223`, `5ff2c78`); `config.json` adds `model`, `model_dir`, `chunks`, `position_fill` and `moe` (null). All 7 replayed segments within max(10 %, 50 µs) of their walls; step wall 62.3 ms.


## Op microbenchmarks (`opbench`)

`opbench` (`test/perf/opbench.cpp`) times alternative configurations of one TTNN or ttiom op at the decode segments' shapes (R = 32), without the device profiler and without a model: a before/after of one op in under a minute, where `segment_profile` needs a whole profiled run.

- **How it times.** Each bench builds its tensors (random inputs; weights and outputs zeros: a matmul's time does not depend on the values; `mxfp4_matmul/*` use real Coded Form pages, so their checks mean something), runs the call eagerly twice (compile, validate), captures `reps` calls in one trace and replays it 6 times, timing each replay on the host clock around `execute_trace` + `Finish`. The first replay is dropped; the median and the best of the other 5, ÷ reps, are the time per call. So a call's time includes the in-trace dispatch gap before it, as an op's share of a segment does; the one fixed overhead per replay (≈ 33 µs, § Segment profiles' `host_us`) is spread over the reps. The device is opened as the engine opens it (`dense::open_device(DeviceConfig{})`: its L1 layout, 160 MiB trace region, 2 CQs).
- **Build and run.** `cmake --build build --target opbench`, then on a quiet machine, `set -a; . .cswd/machine.env; set +a` and:

```sh
build/test/perf/opbench --list                  # every bench: name, reps, weight bytes; never opens the device
build/test/perf/opbench --list 'hc_mixes/*'     # a selection
scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^opbench$' -V                 # all
TTIOM_OPBENCH_ARGS='w1/* wo_a/*' scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^opbench$' -V
```

  The ctest entry (`model` label, both locks, opt-in) passes `TTIOM_OPBENCH_ARGS` (split on spaces). Arguments: `fnmatch` globs on the names (none: all; one that matches nothing exits 2), `--list`, `--reps N` (every selected bench's reps), `--help`.
- **Names** are `<family>/<variant>`. `today` is the engine's call as it is (the stage's `ttnn::linear` arguments, with the source line in a comment; `hc/*` call `deepseek::hc::pre`, `post`, `rms_scale` and `mixes` themselves, so they follow the code (the ops `hc_pre`, `hc_post` and `hc_mixes` + `split_sinkhorn`)). Weight matmuls (`wq_a`, `wkv`, `router`, `w1`, `w2`, `wq_b`, `wo_b`, `wo_a_group`, and `compressor_*`, `indexer_weights_proj`, `engram_wkv`, and the measure-only `indexer_wq_b`, `indexer_wk`): `ds-w1-reshard`, `ds-w2-reshard` are the engine's DRAM-sharded call (`ds::plan` and `ds::Linear`, `src/dense/dram_sharded.hpp`: the weight width-sharded over the DRAM banks, N padded to a multiple of banks × readers tiles, 1 or 2 readers per bank, x resharded to L1 per call, the L1 output copied back to an interleaved DRAM tensor); `head/ds-<n>chunks-*` and `engram_wkv/ds-w2-<n>chunks` cut N into n such weights, x resharded once; `head/ds-8chunks-view` writes the chunks into page views of one padded logits tensor and untilizes its vocabulary's pages, as `head.cpp` does. `wo_a/batched-ds-bw4-reshard` is `ds::BatchedLinear`. `prefill-today`, `prefill-direct`, `prefill-unshard` run a table weight at a prefill chunk's 2,048 rows (`--list` shows the rows): today's interleaved call, today's call on the sharded weight (ttnn choosing the program config), and `ds::Linear`'s path at R > 32 (an interleaved copy of the weight per call; `engram_wkv/prefill-unshard-2chunks` of each of its 2 chunks). `hc_post/*` are `ttiom::ops::hc_post` on `hc/post`'s operands (`op`; `-fp32x` an fp32 x; `-l1mix` the mixes in L1), checked by differing values against the TTNN composite it replaced, `test/ops/hc_reference`'s `post`; `hc_pre/*` likewise `ttiom::ops::hc_pre` on `hc/pre`'s operands (`op`; `-l1mix` the mix in L1) against `hc_reference::pre`; `hc_column/*` time `hc_reference::column`, the composites' column slice. `attn_glue/*` keep the attention stage's head layouts and RoPE as they were before ATTN-GLUE as `today` (local copies: `nlp_create_qkv_heads`, `concatenate_heads`, the 6-program rope): `split-q`, `split-iq`, `concat-groups`, `concat-oa` against their page views (`-view`: no device work, only the check), and `rope-<q|o|kv|iq|ik|prefill-q>-today` against `-inplace` (`dense::rope`) and `-inplace-transient` (its slice without an output), plus `rope-iq-full128` (one rotation over all 128 dims, cos = 1 and sin = 0 on the first 64). `hc_mixes/op-r32`, `op-r2048` run `ttiom::ops::hc_mixes` at the grid's default chunk count, `op-r32-c<C>` at C chunks, against `composite-r32`, `composite-r2048`: `hc_reference::mix_projection`, the composite hc_mixes replaced (split, the three products, two adds and × `hc::rms_scale`: the projection before Sinkhorn). `block_norm/op-r32`, `op-r2048` run `ttiom::ops::block_norm` at W = 5120 at the default chunk count (`op-r32-c<C>` at C chunks, `op-r32-l1in` with in in L1), checked by differing values against `today-r32`, `today-r2048`: `deepseek::block_norm`, the composite it replaces; `w<W>-*` likewise at the attention norms' widths W = 128, 512, 1280 (`w<W>-op-r32` the default C, `w<W>-op-r32-c<C>` and, at 512 and 1280, `w<W>-op-r2048-c<C>` at each divisor C of Wt up to 40); `g<G>-w<W>-<bf16|fp32>-r<R>` run it with groups of G and a zero-centred weight at the default C (`-c<C>`: C chunks per group, each divisor of G / 32 up to 64), not checked (no other implementation; `dense_op_block_norm_long` checks them). `index_candidates/maxima-v1-L<L>`, `mask-v1-L<L>` run `ttiom::ops::candidate_block_maxima` and `mask_candidate_blocks` at R = 32, T = 131,104, `valid_len` = L; `maxima-ranges-L<L>`, `mask-ranges-L<L>` their range forms at T = 32 L + 32, row i at start i L with length L, W = L (L 4,096 and 16,384: 32 Sessions × 4K and 16K). `index_list/op-r32`, `op-r32-nopicks`, `op-r2048` run `ttiom::ops::index_list` at the default chunk count (`op-r32-c<C>` at C column chunks) on real step tables (start 3,001, layer 20's bases) and synthetic picks, checked by differing values against `today-*`: a local copy of the five programs `attn::build_index_list` ran before INDEX-LIST-OPS (two adds, two `slice_write`s, the gather) on a preallocated source. `qsa_index_list/r32-full`, `r32-half`, `r2048-full`, `r2048-half` run `ttiom::ops::qsa_index_list` at K = 512 and the default chunk count (`r32-full-c<C>` at C column chunks): full rows hold 512 distinct random block ids, half rows 256 and then `skip_row` lanes, every row tc = 3; checked by differing values against the host reference of the formula (`test/ops/qsa_index_list_reference`). `tile_row_read/row1`, `rows<n>` (n 2, 3, 4, 8, 32) run `ttiom::ops::read_tile_rows` on Qwen's fp32 TILE logits [32, 248,320] (H's head row into [1, vocab]; rows [0, n) into [n, vocab]: row by row below 3 rows, else the dense path), checked by differing values against `untilize` + `write_rows`, beside `untilize-copy` and `untilize-write_rows`, today's chain at Qwen's vocabulary. `sinkhorn/op-r32` (mixes and outputs in L1), `op-r2048` (DRAM) run `ttiom::ops::split_sinkhorn` at the default cores per tile, `s<S>-r32` at S cores per tile, checked by differing values against S = 1. `sdpa_glue/q-untilize-today` and `o-tilize-today` are attention's q untilize before `sparse_sdpa` and o tilize after it ([1,64,32,512] bf16 DRAM, 64 cores), beside `-bound-w32768` and `-bound-w128` (the same 2 MiB in shapes ttnn spreads over all 110 cores: what a 110-core split could at best save; not q's or o's layout), `o-tilize-l1` (o into L1); `o-chain-today` and `o-chain-l1` run o's tilize and its readers as the stage at R = 32 (inverse RoPE, the FP8 rounding in place, wo_a's `ds::BatchedLinear` on the group view, a random weight) with o in DRAM or L1, checked by differing values of wo_a's output. `round_fp8/<tag>-op`, `round_fp4_32/<tag>-op` (E8M0_per32) and `round_fp4_16/<tag>-op` (E4M3_per16) run ttiom's rounding ops at each shape the Decode step calls them with, each beside `<tag>-typecast-bound`, a bf16 → fp32 `ttnn::typecast` of the same tensor; their bits are `rounding_device`'s, not checked here. `mxfp4_matmul/<gate|up|down>-scan-n<n>` run `ttiom::ops::mxfp4_matmul` in scan mode at 32 rows on n of S_l = 20 slots (n 1, 2, 8, 20; active slots i · 20 / n, the MXFP4-MATMUL prototype's), shared x and bf16 out for gate and up, per-slot h and fp32 out for down (as `HotExpertFfn`), and `<m>-grouped-mg<Mg>-g<n>` in grouped mode, n groups (1, 8) of Mg rows (32, 64, 128) on slots i · 20 / n; the weights are `make_coded_pages`' pages (the devexp testkit), and each is checked by rel L2 against an fp64 host matmul on `decode_coded`'s weights, with the op tests' bounds (4e-3 bf16 out, 1e-3 fp32 out). `mxfp4_matmul/bl-slotlist-n<n>` (n 1, 2, 8) is one layer's gate, up and down scan calls in one trace (time per layer); before each replay the shared mask is rewritten on CQ0, untimed, to another set of n slots, and the last replay's outputs are checked by differing values against eager calls on that mask. Their GB/s is the active slots' Coded Form read rate. `bfp8_slot_matmul/<gate|down>-scan-n<n>` (n 1, 8, 64 of S = 64 slots) and `<m>-grouped-mg<Mg>-g<n>` (Mg 32, 64, 128; 1 and 8 groups) run `ttiom::ops::bfp8_slot_matmul` at Qwen's expert dims (gate `[512, 2048]`, up being gate's shape, down `[2048, 512]`) on `make_bfp8_pages`' pages, slots i · 64 / n, random bf16 x, each followed by its twin `bfp8_slot_matmul/mx-<case>`: `mxfp4_matmul` at the same dims, picks and seeds on `make_coded_pages`' pages (x rounded to FP8, as its Hot path's); both checked as `mxfp4_matmul/*`, GB/s the active pages' read rate. `qsa_attention/<case>-<bfp8|bf16>` run `ttiom::ops::qsa_attention` on K/V `[1, 2, 131,072, 256]` (seeded bf16-exact values stored as BFP8_b or bf16), bf16 q (`-fp32q`: fp32 q and out), lists by `qsa_list` at L = 2,052: `decode-1` (R = 32, row 0 n = 2,051 picked over all 131,072 rows, 31 padded rows), `decode-32` (row r n = 2,051 in region r of 4,096 rows), `pad-32` (all rows padded), `prefill-2048` (an 8k prompt's last chunk, `causal_lists` at positions 6,144 … 8,191: n 2,048 … 2,051); the bounding-term variants (BFP8_b, bf16 q) `decode-1-bfp8-p<P>` (P 32, 64, 96, 128, 160, 192, 256), `prefill-2048-bfp8-p<P>` (P 64, 128, 256), `decode-1-bfp8-f<F>` (combine fan-in F 2, 3, 4, 8, 16), all through `detail::qsa_attention`, `decode-1-bfp8-n128` (one row of n = 128: one piece), and `prefill-2048-bfp8-stage<s>` with at most s slots of the K/V stage (0: every entry from DRAM; 1: 3,520 rows staged, the rest of the window from DRAM). Each is checked by the worst sampled row's rel L2 (every row at R = 32, every 64th of prefill's) against `qsa_reference` on q as uploaded and the row's K/V rows as read back, a NaN row or a padded row not all +0 counting as +inf, bound 4e-3 (bf16 q) or 1e-3 (fp32 q); GB/s is the K/V bytes the valid entries name (272 B a row in BFP8_b, 512 B in bf16; 2 heads, K and V), the gather's rate. `gdn_step/d1`, `w16`, `p32`, `s32`, `mix` run `ttiom::ops::gdn_step` at Qwen's dims (H_k 16, H_v 32, N 32 sets; qkv, conv_w and out bf16, g and β fp32, every tensor in DRAM) on one fixed part table each: one row of set 0; 16 rows; 32 rows; 32 Sessions of one row (set i at row i); sets 0-7 one row each, set 8 rows 8-23, set 9 rows 24-31; random inputs, every set's state and history random; checked by rel L2 of `out` against `gdn_reference` (fp64, `test/ops/gdn_reference`) from the same start, bound 4e-3.
- **Reading the lines.** `<name>  <median> us/call (best <best>)  <GB/s>`; GB/s is the model weight's bytes (unpadded) over the median, so a padded DRAM-sharded weight (the router's N 384 → 512) shows less than it reads, and `-reshard` lines count only the weight; `gdn_step/s32`'s GB/s is its state's read + write (32 sets × 2 MiB × 2; 1 GB/s = 1,000 bytes per µs). `FAILED eager: <reason>`: the op rejected the config (usually its L1 circular buffers do not fit, `dataflow_buffer.cpp`, or `ds::plan` refused it); `FAILED trace: <reason>`: the capture or a replay threw, the trace is ended and released where tt-metal still can; the run goes on either way. A check line names its reference (`vs today`, or e.g. `vs fp64 host`, `vs eager`) and, where the bench sets a pass bound, ends `(bound <b>: ok)` or `(bound <b>: FAIL)`. `check rel L2 vs today: <x>`: a variant computing the same thing as today's, on the same inputs: ≈ 1e-7 is fp32 summation-order noise, ≈ 1 a wrong view or layout. `check max abs vs today: <x>`: the largest absolute difference on the host; 0 is bitwise equal (the layout-only variants). `check differing values vs today: <n>`: the count of values whose bits differ (`max_abs` hides the sign of a zero); 0 is bitwise equal. The `start`/`end` lines give the load and io pressure: a run with load ≥ 16 or io ≥ 5 is not a valid record.
- **Relation to `segment_profile`.** opbench's time of an op ≈ its `device_us` + `gap_us` in the profile: today's `wo_a` 449.8 µs against 447.6 + 0.5, `round_fp8` [64,32,512] 205.9 against 202.5 + 0.6, argmax 1492.7 against 1486 + 0.5 (within ≈ 2 %). Compare a family's `today` with the profile's row first: if they differ, the bench does not reproduce the stage (shape, dtype, memory), and its variants mean nothing for it.
- **Adding a bench.** One entry `{name, reps, weight bytes, make}`, where `make(MeshDevice&)` builds the tensors and returns a `Case{run, check, max_abs, differing, before_replay, against, bound}` (`check`, `max_abs` and `differing` optional: the variant's relative L2, largest absolute difference and count of differing values against today's, or against what `against` names; `bound`: the pass bound printed with each check; `before_replay(r)`: run before replay r, untimed, e.g. to rewrite an input the trace reads; no `run`: nothing to time, only the checks). A family is one `add_<family>(Table&)` function and one line in `benches()`. Let `today` call the engine's own code where it is reachable. `page_view` gives a DRAM- or L1-interleaved buffer another logical shape over the same pages (e.g. [1,1,32,20480] as [1,20,32,1024]), in TILE or ROW_MAJOR (`dense::page_view`).

### Recorded run

2026-11-11, ttiom (the branch squashed into `005162b`), tt-metal `0.81.0~dev20261013+1139.9d0df20ca0` RelWithDebInfo, all 75 benches in 21 s, load 0.22 → 1.45, io full avg60 0.04 → 0.02. µs per call (median); in brackets DEVICE-PROFILE's prototype runs (2026-11-10, ttiom `0a3ce705c4`, a 512 MiB trace region; `002-ENGINE/PERF/DEVICE-PROFILE` findings § Method).

| family (K × N) | today | ds-w1 | ds-w1-reshard | ds-w2 | ds-w2-reshard |
|---|---|---|---|---|---|
| `wq_a` 5120 × 1280 | 77.6 (77.5) | 31.7 (31.7) | 32.8 (32.9) | 38.2 (38.3) | 39.5 (39.6) |
| `wkv` 5120 × 512 | 71.1 (71.0) | 29.7 (29.8) | 30.8 (30.8) | 22.4 (22.3) | 23.5 (23.5) |
| `router` 5120 × 384, fp32 out, HiFi4 | 71.4 (71.3) | 30.3 (30.3) | 31.5 (31.6) | 23.0 (22.9) | 24.2 (24.2) |
| `w1` (= `w3`) 5120 × 2304 | **95.9 (96.1)** | 53.0 (52.9) | **54.4 (54.4)** | 58.8 (58.8) | 60.2 (60.4) |
| `w2` 2304 × 5120 | 61.2 (61.2) | 84.3 (84.1) | 86.4 (86.2) | 53.0 (53.1) | 55.1 (55.4) |
| `wq_b` 1280 × 32768 | 222.7 (222.7) | FAILED (FAILED) | FAILED (FAILED) | 186.0 (191.5) | 194.0 (198.8) |
| `wo_b` 8192 × 5120 | 205.6 (206.9) | 174.1 (175.4) | 176.3 (177.4) | 175.4 (176.4) | 177.4 (178.8) |
| `wo_a_group` 4096 × 1024 | 59.0 (59.1) | 29.1 (29.1) | 30.4 (30.4) | 24.7 (24.7) | 25.9 (26.0) |

| bench | µs | prototype | bench | µs | prototype |
|---|---|---|---|---|---|
| `wo_a/today` | 449.8 | 451.4 | `hc_column/unaligned` | 17.5 | 17.7 |
| `wo_a/batched-ds-bw4-reshard` | 165.1 | 165.1 | `hc_column/today` | 2.2 | 2.2 |
| `wo_a/eight-separate` | 463.1 | 465.5 | `hc_column/multiply` | 16.1 | 16.2 |
| `head/today` | 3376.4 | 3369.9 | `hc_column/addcmul` | 17.3 | 17.5 |
| `head/ds-8chunks-w2-reshard` | 2991.2 | 2992.2 | `hc/pre` | 131.5 | — |
| `head/ds-10chunks-w2-reshard` | 3052.2 | 3061.9 | `hc/post` | 658.9 | — |
| `hc_mixes/today-3mm-2add` | 462.5 | 461.6 | `hc/rms_scale` | 174.7 | — |
| `hc_mixes/one-matmul` | 153.2 | 155.5 | `hc/mixes` | 716.8 | — |
| `hc_mixes/ksplit-S10` (rel L2 3.6e-7) | 540.1 | 539.6 | `head_tail/untilize-copy` | 215.5 | 215.0 |
| `hc_mixes/ksplit-S20` (3.5e-7) | 566.9 | 567.1 | `head_tail/untilize` | 101.8 | 101.9 |
| `hc_mixes/ksplit-S40` (3.6e-7) | 620.4 | 620.2 | `argmax/today-32rows` | 1492.7 | 1492.6 |
| `hc_mixes/stacked` (5.3e-7) | 434.9 | 454.7 | `argmax/one-row` | 49.7 | 45.8 |
| `hc_mixes/stacked-matmul` | 428.3 | 446.6 | `argmax/slice-row0` | 66.8 | 66.6 |
| `rms/today` | 164.7 | 164.4 | `round_fp8/al-op` [1,64,32,512] | 205.9 | 205.6 |
| `rms/ksplit-S20` (1.0e-7) | 56.1 | 56.1 | `round_fp8/al-typecast-bound` | 20.8 | 20.7 |
| `rms/ksplit-S40` (1.0e-7) | 55.4 | 55.4 | `round_fp8/x-op` [32,5120] | 51.6 | 51.5 |
| `sum5120/today` | 45.0 | 45.0 | `round_fp8/x-typecast-bound` | 7.9 | 7.9 |
| `sum5120/ksplit-S5` (6.3e-8) | 35.4 | 35.4 | | | |

- Every bench is within 3 % of the prototype but two kinds, which differ from it in their inputs: `hc_mixes/stacked*` are 4 % faster (the prototype stacked 32-wide halves; these stack the engine's 24 mixes, each half in its own 32 columns), and `argmax/one-row` is 8 % slower (random input here, zeros in the prototype: the likely cause, not isolated).
- Not in the table, measured by the prototype and left out as rejected or superseded: the HC K-split by `ttnn::reshape` (not a page view of the same pages: rel L2 1.4); `wo_a` with `MatmulMultiCoreReuseProgramConfig` (`N == per_core_N` fatal for every per_core_N/in0_block_w tried); the batched DRAM-sharded `wo_a` with in0_block_w 8 or 16 and the head's chunks with 1 reader per bank (L1 circular buffers do not fit); the head unchunked DRAM-sharded (its output does not fit L1: `bank_manager.cpp`) or on 40/80 in0 cores (circular buffers); argmax with the secondary data-movement core (not supported with the split); argmax of 8 rows 386 µs (linear in rows) and a TILE max-reduce without index 732.6 µs.

### DRAM-sharded weights (`002-ENGINE/PERF/DECODE-OPS/DRAM-SHARDED`)

2026-11-11, ttiom (the branch squashed into `88f3ea4`), 71 benches, load 8.8 → 7.6, io full avg60 4.5 → 3.7 (above the quiet threshold of 5 only at the start; every `today` within 1 % of the recorded run above). µs per call (median). Decode (R = 32), through `ds::Linear` with the output copied back; prefill (2,048 rows, reps 2). **Bold**: what `src/dense/dram_sharded.cpp` runs (its readers per bank; every prefill call unshards).

| family (K × N) | today | ds-w1-reshard | ds-w2-reshard | prefill-today | prefill-direct | prefill-unshard |
|---|---|---|---|---|---|---|
| `wq_a` 5120 × 1280 | 77.5 | **33.0** | 39.6 | 295.4 | 277.9 | **363.5** |
| `wkv` 5120 × 512 | 70.9 | 30.8 | **23.5** | 240.7 | 268.1 | **261.9** |
| `router` 5120 × 384 (→ 512) | 71.2 | 31.5 | **24.2** | 255.1 | 575.4 | **279.3** |
| `w1` (= `w3`) 5120 × 2304 | 95.7 | **54.4** | 60.2 | 590.3 | 295.0 | **716.7** |
| `w2` 2304 × 5120 | 61.3 | 86.3 | **55.0** | 428.6 | FAILED | **551.3** |
| `wq_b` 1280 × 32768 | 222.6 | FAILED (`ds::plan`) | **193.8** | 1739.4 | FAILED | **2211.6** |
| `wo_b` 8192 × 5120 | 205.5 | **176.3** | 177.5 | 1280.4 | FAILED | **1728.0** |
| `wo_a` [8, 4096, 1024], batched | 451.7 | — | **165.3** (`batched-ds-bw4-reshard`) | 1637.4 | 1856.0 | **1989.2** |
| `compressor_wkv` 5120 × 512, fp32 out † | 71.3 | 31.5 | **24.1** | 260.7 | 574.6 | **283.1** |
| `compressor_wgate` 5120 × 512, fp32 out † | 71.2 | 31.4 | **24.1** | 260.8 | 574.8 | **283.9** |
| `indexer_weights_proj` 5120 × 32 (→ 512) † | 40.2 | 30.7 | **23.9** | 135.0 | 564.0 | **274.4** |
| `engram_wkv` 6144 × 25600, 2 chunks ‡ | 784.7 | — | **672.7** (`ds-w2-2chunks`) | 4316.4 | — | **9650.5** (`prefill-unshard-2chunks`) |
| `head` 5120 × 129280, 8 chunks | 3375.1 | — | 2993.6; **3093.7** with the views and the untilize (`ds-8chunks-view`) | — | — | — |

- `prefill-direct` FAILED: ttnn's own program config for a DRAM width-sharded in1 falls back to `MatmulMultiCoreProgramConfig`, which requires an interleaved in1 (`matmul_device_operation.cpp:1632`). Where it ran at 2,048 rows it still failed at other chunk sizes (at `moe_repro_full`'s 256-row chunk a `wq_a`, `w1` or `w3` call failed: ttnn picked a factory whose in1 dataflow buffer must be L1), so every R > 32 call unshards: ≈ 1.8 ms per layer more than today, ≈ 70 ms per 2,048-row chunk (≈ 0.25 % of a chunk). Captured as `002-ENGINE/PERF/DECODE-OPS/TTMETAL-MATMUL-SHARDED-IN1-AUTO`.
- † Joined the table later (`002-ENGINE/PERF-EXTRAS/COMPRESSOR-INDEXER-DRAM-SHARDED`, below): 2026-11-13, ttiom (the branch squashed into `5b0b6d8`; the opbench rows from a later state of it), 18 benches, load 2.5, io full avg60 0.05. Calls per Decode step: `compressor_wkv` 4 (3 fp32 at ratio 2 beside `wgate`, x resharded once for the two; 1 bf16 at layer 20), `compressor_wgate` 3, `indexer_weights_proj` 8.
- ‡ Joined the table later (`002-ENGINE/PERF-EXTRAS/ENGRAM-WKV-DRAM-SHARDED`, below): 2026-11-13, ttiom (the branch squashed into `9fe2595`), 6 benches, load 9.8, io full avg60 1.0. 2 calls per Decode step (layers 1 and 14) and 2 per prefill chunk; one chunk overflows the circular buffers (`ds-w2-1chunks` FAILED in `ds::plan`), 4 chunks 697.4. Uploaded by Engram's hook (`Context::upload_sharded`).
- Measured only (decode, today → ds-w2-reshard, calls per step): `indexer_wq_b` 28.8 → 28.6 (8), `indexer_wk` 8.7 → 8.7 (4). Neither saves 0.5 ms per step.

### Qwen dense (`007-QWEN4-35B/QWEN-PERF/FIXES/DENSE-DS-CONFIGS`)

The `qwen_*` families: Qwen's dense weight matmuls at the default Device Pack's weight dtypes (BF16 or BFP8_b) and the stages' x, out and fidelity under the default `qwen4.fp32` (`today`: the stage's `ttnn::matmul` on the interleaved weight; `ds-w<r>-reshard`: `ds::Linear` with in0 planned at x's dtype; `prefill-today`, `prefill-unshard-w<r>` at 2,048 rows). `qwen_se_gate_up` is gate_proj and up_proj in one call (x resharded once). `qwen_head/ds-<c>chunks-w<r>` is `lm_head` [2,048, 248,320] BFP8_b, fp32 out, as `head.cpp` runs it: each chunk's output copied back into its page view of one logits tensor (`today` = 5 chunks, 2 readers). `-bw<n>` variants override `ds::plan`'s `in0_block_w` (measure-only).

2026-12-12, ttiom `d9435e8d`, 74 benches in 50 s, load 13.3 → 12.1, io full avg60 17.5 → 17.8 (io above the quiet threshold: another job's reads; every `today` within 1 % of PROFILE's job 2). µs per call (median); calls per Decode step and per prefill chunk; **bold**: the table's readers.

| family (K × N, weight; x → out; fidelity) | calls | today | ds-w1-reshard | ds-w2-reshard | prefill-today | prefill-unshard (table's) |
|---|---|---|---|---|---|---|
| `qwen_gr_down` 8192 × 384 (→ 512) BF16; fp32 → fp32; HiFi4 | 80 | 122.4 | **43.6** | 66.6 | 671.8 | 718.5 |
| `qwen_gr_final` 8192 × 256 BF16; fp32 → fp32; HiFi4 | 1 | 109.4 | **44.0** | 66.6 (pads 8 → 16 tiles) | 622.4 | 650.4 |
| `qwen_gdn_out` 4096 × 2048 BF16; bf16 → fp32; HiFi4 | 30 | 74.9 | 68.7 | **44.1** | 398.9 | 485.0 |
| `qwen_gdn_z` 2048 × 4096 BFP8_b; bf16 → bf16; HiFi4 | 30 | 40.5 | 69.2 | **34.5** | 377.0 | 417.9 |
| `qwen_qsa_o` 4096 × 2048 BF16; fp32 → fp32; HiFi4 | 10 | 80.8 | 69.3 | **52.7** | 460.7 | 545.9 |
| `qwen_qsa_k` 2048 × 512 BFP8_b; fp32 → fp32; HiFi4 | 10 | 33.2 | 30.4 | **16.7** | 176.6 | 180.9 |
| `qwen_qsa_v` 2048 × 512 BFP8_b; fp32 → bf16; HiFi4 | 10 | 33.4 | 30.0 | **16.6** | 164.3 | 171.5 |
| `qwen_qsa_index_qk` 2048 × 640 (→ 1024) BFP8_b; fp32 → fp32; HiFi4 | 10 | 33.4 | 30.7 (→ 768) | **18.6** | 177.5 | 215.6 |
| `qwen_se_gate_up` 2 × 2048 × 512 BFP8_b; bf16 → bf16; HiFi2 | 40 | 58.9 | 53.2 | **24.8** | 208.7 | 224.0 |
| `qwen_se_down` 512 × 2048 BFP8_b; bf16 → bf16; HiFi2 | 40 | 12.6 | 17.4 | **10.4** | 84.9 | 90.8 |

- fp32 x runs in tt-metal's DRAM-sharded program (GR, k, v, the indexer, `o`); its in0 buffer is counted at 4,096-B tiles.
- `lm_head`: 5, 6 and 7 chunks at 2 readers all take 1,945–1,963 µs (≈ 277 GB/s, the copy-back included); 4 chunks at 2 readers is refused by tt-metal's circular buffers (`ds::plan` let it through), every 1-reader config by `ds::plan`. `in0_block_w` 1 is 1,946.0 µs, 4 and 8 refused. Nothing to gain from chunks, readers or `in0_block_w`: the head keeps 5 chunks at 2 readers.
- GR down at `in0_block_w` 16 (the plan's 8): 38.4 µs against 43.6, ≈ 0.4 ms per step; 4: 63.2. It needs a per-Entry `in0_block_w` in the shared helper, so DeepSeek's A-B; not taken here.
- Prefill: the kept weights' unshard copies cost Σ (prefill-unshard − prefill-today) × calls ≈ 9.8 ms per 2,048-row chunk (GR down 3.7, `out_proj` 2.6, `in_proj_z` 1.2, `o` 0.9, SE gate/up 0.6, the indexer 0.4, SE down 0.2, the rest < 0.1). Measured (`segment_profile_qwen4 --mode prefill`, profiler off, the P = 0 chunk): 2,078.7 ms on main f47d01b4, 2,097.5 ms with the table, +18.8 ms (0.9 %), under the 1 % rule; `ttiom-eval speed` prefill 982.0 → 977.1 tok/s.
- In place (`segment_profile_qwen4 --segments all`, step mode, device + gap per call, reshard and copy-back included; main f47d01b4 → the leaf): GR down 121.2 → 43.9 µs (80 calls), final mix 107.1 → 42.9, `out_proj` 73.9 → 43.7, `in_proj_z` 39.4 → 34.4, `o` 81.5 → 52.7, `k` 32.0 → 17.2, `v` 32.2 → 17.1, `index_qk_proj` 32.9 → 19.2, SE gate + up 58.0 → 29.0 per layer, SE down 11.6 → 11.1; 17.77 → 8.56 ms per step. Step wall (profiler off) 60.95 → 51.12 ms; `ttiom-eval speed` decode 16.22 → 19.30 tok/s.
- Accuracy (user decision, 2026-12-12): the fp32 summation order is the only numeric change. Teacher-set `default` KL is 0.10760 against main's 0.10142, above the +0.002 bound. Multi-turn drift's mean KL is 0.006984 against the 0.00693 bound, with every depth within its own bound. Both misses were accepted. The Teacher-set KL reference for later leaves **stays 0.10142** (main at f47d01b4), not 0.10760, so that small rises cannot add up unnoticed. `o` at 52.7 µs (bound 50) was accepted as kept.

### TILE row read (`007-QWEN4-35B/QWEN-PERF/FIXES/OP-TILE-ROW-READ`)

`tile_row_read/*`: `ttiom::ops::read_tile_rows` on Qwen's fp32 TILE logits [32, 248,320] (`row1`: H's head row into [1, vocab]; `rows<n>`: rows [0, n) into [n, vocab]), each checked by differing values against `untilize` + `write_rows` (bound 0), beside today's chain at the same vocabulary (`untilize-copy`: `ttnn::copy(ttnn::untilize(..), rm)`; `untilize-write_rows`: one row by `write_rows` from the untilize's transient, which allocates 31.8 MB) and `head_tail/*` (DeepSeek's 129,280). The op reads a src tile row with fewer than `tile_row_read_dense_rows` (3) written rows row by row (each row's two 64-B face-row pieces per tile from DRAM), and one with 3 or more in whole tiles, rearranged in L1 (the dense path); the choice is made on the device from the table.

2026-12-12, ttiom `1134fe02`, tt-metal e2c005851b (after the 17:19 reinstall; every row of this table from one run), `tile_row_read/* head_tail/*` (10 benches), load 4.3 → 4.3, io full avg60 26.3 → 24.6 (io above the quiet threshold: other jobs' disk reads; the earlier runs below at io 0.2–24 agree within 3 %). µs per call (median).

| bench | path | µs | differing |
|---|---|---|---|
| **`tile_row_read/row1`** | row by row | **45.9** | 0 |
| `tile_row_read/rows2` | row by row | 83.7 | 0 |
| `tile_row_read/rows3` / `rows4` / `rows8` | dense | 104.4 / 112.5 / 117.2 | 0 |
| **`tile_row_read/rows32`** | dense | **274.2** | 0 |
| `tile_row_read/untilize-copy` | — | 419.8 | — |
| `tile_row_read/untilize-write_rows` | — | 223.6 | — |
| `head_tail/untilize-copy` / `head_tail/untilize` (129,280) | — | 215.4 / 101.8 | — |

- **Verdicts.** One row: 45.9 µs ≤ 50 (the bound the user set after the 20-µs one proved out of reach, below); against today's chain to the head row (untilize + copy + `write_rows`, ≈ 450 µs at this vocabulary) it saves ≈ 0.4 ms a step. 32 rows: 274.2 µs ≤ `untilize-copy`'s 419.8.
- **The threshold.** Row by row costs ≈ 38 µs a row (2: 83.7, 3: 122.2, 4: 160.2, 8: 274.4 with the dense path off); dense ≈ 97 µs for 2 rows and then ≈ 5.5 µs a row. They cross between 2 and 3 rows, so K = 3.
- **The one-row floor** (measure-only kernel switches, not kept, same build): the reads alone (no write) 31.7 µs; the write alone (no read) 23.0 µs. A ROW_MAJOR row is one interleaved page, so the 993,280-B dst row sits in one DRAM bank, and 110 cores writing their 9 KB slices into it are bound by that bank. The reads are 15,520 64-B requests over the 8 banks, bound by the banks' request rate, not by the issuing cores: the time is the same on 33, 66 or 110 cores. Chunked read/write overlap gave 45.4–45.7 µs, a stateful per-bank read issue no gain, and a write on the second NoC from the reader RISC hung the device.
- **The dense path's assembly.** Local L1 → L1 NoC reads of the 64-B pieces: 274 µs for 32 rows (a stateful issue of them 268.5, not kept); RISC word copies instead: 774 µs. Before the dense path, 32 rows read row by row cost 1,048–1,072 µs.
- **In place** (`HEAD-ROW-READ`, `segment_profile_qwen4 --mode step --segments all`, profiled, decode, d9d525ca → the leaf, 2026-12-13, load 0.8–2.8): the head chain after `lm_head` 532.1 µs (untilize 188.1, copy 228.7, `write_rows` 33.4, argmax 81.9) → 127.1 µs (`read_tile_rows` of the head row 43.2, argmax 83.8); segment H 2,623.5 → 2,219.0 µs; step wall (profiler off) 43.881 → 43.487 ms. `ttiom-eval speed` decode p50 44.585 → 44.165 ms (22.43 → 22.64 tok/s).
- Earlier record, tt-metal 670c211f1e (before the 17:19 reinstall), ttiom `05505029`, row by row only: `row1` 48.7, `rows32` 1,072.2, `untilize-copy` 432.7, `untilize-write_rows` 231.8, `head_tail/untilize-copy` 221.0, `head_tail/untilize` 106.9 µs (load 11.1, io 0.16).

### Attention glue (`002-ENGINE/PERF/DECODE-OPS/ATTN-GLUE`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-12, ttiom (the branch squashed into `efb93fb`), `attn_glue/*` (26 benches), load 2.0 → 1.9, io full avg60 0.8 → 0.7. µs per call (median); every variant's `check max abs vs today` is 0. **Bold**: what the stage runs.

| bench | today | variant |
|---|---|---|
| `split-q` [1,1,32,32768] → [1,64,32,512] | 13.6 | **view** (no device work) |
| `split-iq` [1,1,32,4096] → [1,32,32,128] | 4.5 | **view** |
| `concat-groups` [1,64,32,512] → [1,8,32,4096] | 14.9 | **view** |
| `concat-oa` [1,8,32,1024] → [1,1,32,8192] | 13.0 | **view** |
| `rope-q` [1,64,32,512] (`rope-o`: the same with the inverse matrix) | 59.8 (59.7) | inplace 23.5 (23.5); **inplace-transient 20.2** (20.2) |
| `rope-kv` [1,1,32,512] | 17.0 | 14.2; **13.0** |
| `rope-iq` [1,32,32,128] | 29.3 | 20.6; **16.3**; full128 10.6 |
| `rope-ik` [1,1,32,128] | 14.5 | 14.2; **13.0** |
| `rope-prefill-q` [1,64,2048,512] | 2347.7 | **616.7** |

- `inplace` is 4 programs, not 3: `ttnn::slice` into a preallocated output runs a slice and then a copy (`finalize_into_preallocated`, 4.2 + 2.2 µs at q). Without the output (`inplace-transient`, the stage's path at R = 32 since `002-ENGINE/PERF-EXTRAS/ROPE-SLICE-TRANSIENT`, below) it is 3; `full128` saves ≈ 0.08 ms (`002-ENGINE/PERF-EXTRAS/INDEXER-ROPE-FULL128`).
- `segment_profile --profiler off --segments all`, Σ of the 81 best replay walls: 180.262 ms before (the stage as on main) → 175.395 ms after (both on the branch squashed into `efb93fb`): −4.87 ms per Decode step. A_3's attention stage: 70 → 61 programs, 1326.8 → 1209.5 µs of device time + gaps (profiled, `layers=0,2,3,20`).
- `ttiom-eval speed`: decode 4.23 → 4.29 tok/s, `device_a_ms` 176.304 → 173.177 per step (DRAM-SHARDED's run `20261111-230118-speed` → `20261112-013553-speed`); prefill 71.5 → 62.6 tok/s with prefill `device_a_ms` 15,677 → 15,097 ms, the drop all in `cold_ms` (86.9 → 103.3 s, the Cold Experts on the CPU).

### hc_pre (`002-ENGINE/PERF/DECODE-OPS/OP-HC-PRE`)

2026-11-12, ttiom (the branch squashed into `d027423`), load 1.3, io full avg60 1.9. µs per call (median), R = 32, every `hc_pre` line 0 values differing from `hc::pre`.

| bench | µs |
|---|---|
| `hc/pre` (today: 4 stream and 4 column slices, a multiply, 3 addcmuls) | 86.6 |
| `hc_pre/op` (mix in DRAM) | **17.0** |
| `hc_pre/op-l1mix` (mix in L1) | **13.4** |

- hc_post's design on 4 streams (2.6 MB in, 0.65 MB out: ≈ 190 GB/s at 17 µs). At least 3 output tiles a core, so 54 cores at R = 32 and the whole grid from R = 96: with all 110 cores 20.3 / 15.1 µs (DRAM / L1 mix). Unlike hc_post's cap, this is faster with the mix in either place; the curve over 32–110 cores is not monotonic (`src/ops/hc_pre/hc_pre.cpp`).
- Measured and dropped: streams CB depth 12 or 16 and out CB depth 2 or 8 (< 0.1 µs); depth 4 (one unit) +0.8 µs.

### hc_post (`002-ENGINE/PERF/DECODE-OPS/OP-HC-POST`)

2026-11-12, ttiom (the branch squashed into `51b497c`), load 2.5, io full avg60 0.4. µs per call (median), R = 32, every `hc_post` line 0 values differing from `hc::post`.

| bench | µs | bench | µs |
|---|---|---|---|
| `hc/post` (today: 4 multiplies, 16 addcmuls, slices, concat, copy) | 389.6 | `hc_post/op-fp32x` | 53.9 |
| `hc_post/op` (x bf16, mixes in DRAM) | **52.7** | `hc_post/op-l1mix` (mixes in L1) | **39.1** |

- Above the 30 µs aimed at (≈ 106 GB/s of the 5.5 MB of streams): every core reads every mix tile of its tile rows, at R = 32 all 110 cores the same 20 tiles (faces 0 and 2 only, 4.4 MB in all from 20 pages), and turns them into the composite's broadcast columns on the SFPU (≈ 8 µs; ≈ 5 µs since the line below). A timing floor without the broadcast (wrong values) was 43.0 µs with DRAM mixes and 31.4 µs with L1 mixes. Where `split_sinkhorn` writes the mixes (L1 saves ≈ 14 µs a call) is HC-FUSED's; reading them once per core group and multicasting is `002-ENGINE/PERF-EXTRAS/HC-POST-MIX-MCAST`.
- 2026-11-13, `002-ENGINE/HC-POST-SFPU-BROADCAST`, ttiom `985eb1cb7a` + the change, load 18.5–20.8, io full avg60 ≤ 1.7 (device-bound benches): the row's 20 broadcast columns made at its first unit, 4 tiles per DST round, in place (no fill, no data loads). `hc_post/op` 52.9 → **49.7**, `op-fp32x` 53.9 → 51.3, `op-l1mix` 39.2 → **36.1** µs, 0 differing; ≈ 80 calls a decode step, so ≈ 0.25 ms per step. Measured and dropped: the same broadcast per output group as it is first needed, 4 + 1 tiles per group (50.7 / 51.6 / 36.5).
- Measured and dropped (same jobs, 0 differing): the broadcast by the reader's word stores (126.7 µs), whole mix tiles read (67.0 µs with the SFPU broadcast), copy and SFPU inits only on a change (−0.7 to −1.1 µs), a core cap of 48–80 (−3 to −5 µs with DRAM mixes, +3 to +17 µs with L1 mixes, not monotonic).

### HC mixes op (`002-ENGINE/PERF/DECODE-OPS/OP-HC-MIXES`)

2026-11-12, ttiom (the branch squashed into `24ed5e2`), `hc_mixes/op-r*` and `hc_mixes/composite-r*` (8 benches), load 1.9 → 1.9, io full avg60 0.3 → 0.3. µs per call (median); `check` is the op's rel L2 to the composite on the same random inputs.

| bench | µs | check |
|---|---|---|
| `composite-r32` | 576.7 | |
| **`op-r32`** (C = 40, 40 cores) | **48.1** | 5.8e-6 |
| `op-r32-c20` / `-c32` / `-c40` / `-c80` | 57.6 / 48.3 / 48.0 / 61.0 | 8.7e-6 / 6.5e-6 / 5.8e-6 / 3.8e-6 |
| `composite-r2048` | 5345.0 | |
| **`op-r2048`** (2,560 units on 110 cores) | **1006.7** | 5.6e-6 |

2026-11-13, ttiom on the branch squashed into `26c2f53` (`002-ENGINE/PERF-EXTRAS/HC-MIXES-TREE`: row tile t's Σ x² slots reduced on core T + t when 2T ≤ the cores, the scale sent to the projection reducer, output bitwise unchanged), `hc_mixes/op-*`, load 2.3 → 2.3, io full avg60 3.8 → 3.6:

| bench | µs | check |
|---|---|---|
| **`op-r32`** (C = 40, 40 cores, split) | **39.8** (48.1) | 5.8e-6 |
| `op-r32-c20` / `-c32` / `-c40` / `-c80` | 53.7 / 41.0 / 39.6 / 43.5 | 8.7e-6 / 6.5e-6 / 5.8e-6 / 3.8e-6 |
| `op-r2048` (flat: 2T > 110) | 1008.1 (1006.7) | 5.6e-6 |

- The device profiler before this change (2026-11-13, ttiom `55c59a5`, `opbench --reps 1` under `TT_METAL_DEVICE_PROFILER=1`, R = 32, C = 40): every core starts within 0.1 µs, the workers end at 23–27 µs, the last partial lands on the reducer at 27.4 µs and its compute ends at 46.2 µs, ≈ 0.24 µs per fp32 slot copied and added on the SFPU (C = 80: 160 slots from 22.5 to 58.8 µs). Splitting the 80 slots over two cores that add in parallel saves 8.3 µs per call, ≈ 0.66 ms per Decode step (80 calls). The two reducers overlap only because the scale has its own semaphore: with one, the projection reducer's reader handed over no slot before the scale landed, and the call stayed at 48.4 µs. A G-group tree (≈ 8 + 5 serial adds) would change every row's summation order; it was not built.
- Before the reader pushed x in groups of 4 tiles and read fn after x, the chunk's 128 KB arrived before compute started: 63.0 µs at C = 40.
- At R = 2,048 each unit reads its fn chunk again: 168 MB of fn reads beside the 168 MB of x, so the call is bound by DRAM. A chunk-major deal that reuses a core's fn chunk would roughly halve it (`002-ENGINE/PERF-EXTRAS/HC-MIXES-FN-REUSE`).
- Accuracy on golden s2, layer 1, R = 32 (`dense_op_hc_mixes_long`): rel L2 to a host fp64 reference of the exact fp32 formula 7.09e-5 (`hc_attn_fn` on `in`) and 6.77e-5 (`hc_ffn_fn` on `attn.stream`), against the composite's 7.13e-5 and 6.79e-5.

### Rounding (`002-ENGINE/PERF/DECODE-OPS/OP-ROUNDING`)

2026-11-12, ttiom (the branch squashed into `4299ef7`), load 2.8, io full avg60 2.0. µs per call (median), R = 32. Before: the RISC-loop kernels (ttiom `24ed5e2`, the same job as the first after-run; load 1.8, io 7.3, every line within 0.3 µs of the recorded run above).

| bench | shape (call site) | before | after | typecast |
|---|---|---|---|---|
| `round_fp8/al` | [1,64,32,512] (o before `wo_a`) | 205.6 | **26.6** | 20.7 |
| `round_fp8/oa` | [32,8192] (o_a before `wo_b`) | 70.6 | **10.0** | 9.7 |
| `round_fp8/engram` | [32,6144] | 51.8 | **8.1** | 10.0 |
| `round_fp8/x` | [32,5120] (attention, router) | 51.5 | **7.8** | 7.9 |
| `round_fp8/h` | [32,2304] (Shared Expert) | 33.0 | **6.0** | 5.9 |
| `round_fp8/qa` | [32,1280] | 31.8 | **5.0** | 3.7 |
| `round_fp4_32/iq` | [1,32,32,128] (indexer q) | 51.2 | **7.5** | 9.5 |
| `round_fp4_32/ik` | [32,128] (indexer k) | 31.5 | **4.7** | 2.3 |
| `round_fp4_16/kv` | [32,512] (compressor) | 32.6 | **5.9** | 3.7 |

- Before, the reader's three 1,024-element loops (widening, block amax, its broadcast) and the writer's narrowing loop took ≈ 21 µs a tile on the RISCs. Now a tile is one NoC read, an integer tile copy, the SFPU (widening, the amax butterfly, the rounding) and one NoC write: 1.3× the typecast at [1,64,32,512] (≈ 9.3 tiles a core, ≈ 2.4 µs a tile), within 0.3 µs of it or below from [32,5120] to [32,8192] and at [1,32,32,128], and 1.3–2.4 µs above it at the small shapes (≤ 40 tiles, one or two tiles a core), where a call's fixed cost dominates.
- `segment_profile --segments all`, profiled (2026-11-12, ttiom on the branch squashed into `4299ef7`, load 2.8–3.7, io full avg60 2.0–0.1, `20261112-062748`): Σ of the Rounding op's device time **2.22 ms per Decode step** (258 calls, step mode), against 18.08 ms in DEVICE-PROFILE's job 1. Per segment (replay, device + gap): plain A_L (A_3) 405.1 → 51.5 µs of Rounding (its 5 calls 6.3, 4.0, 23.8, 8.5, 6.4 µs device), B_L (B_3) 31.4 → 4.5 µs. The whole step from the replays 164.4 ms, step wall 167.2 ms (median), profiled, with every DECODE-OPS change merged so far.

### HC on its ops (`002-ENGINE/PERF/DECODE-OPS/HC-FUSED`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-12, `segment_profile` and `ttiom-eval speed`: `hc::pre`, `hc::post` and `hc::mixes` on `hc_pre`, `hc_post` and `hc_mixes` + `split_sinkhorn`, the R = 32 mixes in L1. Before: ATTN-GLUE's runs (on its branch, squashed into `efb93fb`; the same engine source). After: this change on the same base, before OP-ROUNDING's merge (ttiom on the branch squashed into `493194f`, load 0.2–3.5, io full avg60 ≤ 3.3). µs of device time + gap per segment replay (profiled, `layers=0,2,3,20`).

| | before | after |
|---|---|---|
| A_3 `hc_attn` / `hc_ffn` / `ffn_hc_post` | 795.8 / 1201.4 / 405.9 (45 / 91 / 46 programs) | **182.0 / 219.0 / 37.6** (16 / 17 / 1) |
| A_3 HC Σ | 2403.0 | **438.6** |
| step mode, HC stages over the step | 95,999 | **17,555** (+ ≈ 0.1 ms of H's final `hc_pre` and norm) |
| profiler off, Σ of the 81 best replay walls (ms) | 175.395 | **100.600** (−74.8) |
| `ttiom-eval speed` decode tok/s, `device_a_ms` | 4.29, 173.177 | **6.28, 97.534** |
| prefill tok/s | 62.6 | 81.5 |

- Left in A_3's HC (per layer): `hc_mixes` 2 × 47.3, `split_sinkhorn` 2 × 36.5 (then 1 core; 9 cores and ≈ 11 µs since `002-ENGINE/PERF-EXTRAS/SINKHORN-MULTICORE`), `hc_post` 2 × 37.5, `hc_pre` 2 × 12.2, and the two block norms, 13 programs and ≈ 88 µs each, the largest term (≈ 7 ms per step; `002-ENGINE/PERF-EXTRAS/HC-BLOCK-NORM`).

### mxfp4_matmul (`004-IQUANTS/OP-MXFP4-MATMUL/BENCH`)

2026-11-17, ttiom `e83dd97369`, tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo; the family (33 benches) in 11.9 s wall, then the prototype's `mm bench … 20 decode` (MXFP4-MATMUL's `experiments/`, rebuilt from `fa02706` in `/v/data2/tmp/iquants-op-mxfp4-matmul/`, pages from `pack_slots.py bench`), then the slot-list benches again, in one `device-run` session; load 1.94 → 1.62, io full avg60 3.37 → 2.20. µs per call (median), GB/s of Coded Form pages; every check within its bound (rel L2 ≈ 5.0e-4 bf16 out, ≈ 7.2e-5 fp32 out).

| scan, n of 20 | gate | up | down |
|---|---|---|---|
| 1 | 50.4 (124 GB/s) | 50.4 | 58.4 (107) |
| 2 | 77.3 (162) | 77.1 | 88.5 (142) |
| 8 | 196.7 (255) | 196.5 | 261.4 (192) |
| 20 | 433.6 (289) | 432.8 | 610.5 (205) |

| grouped, Mg × groups | gate | up | down |
|---|---|---|---|
| 32 × 1 / 32 × 8 | 50.2 / 300.1 | 50.3 / 299.6 | 49.9 / 248.8 |
| 64 × 1 / 64 × 8 | 57.8 / 402.6 | 57.8 / 401.6 | 50.5 / 309.6 |
| 128 × 1 / 128 × 8 | 84.7 / 608.3 | 84.8 / 607.9 | 61.9 / 405.4 |

Slot list: one layer's three scan calls with the device mask, rewritten before every replay (0 values differing from eager), against the prototype's A pick (gate + up + down, the active list fixed in the program) in the same session:

| n of 20 | `bl-slotlist-n<n>` (first / second run) | prototype A pick (L0 experts) | difference (bound +30) |
|---|---|---|---|
| 1 | 147.0 / 146.5 | 150.7 | −4.2 |
| 2 | 236.1 / 236.5 | 219.2 | +17.3 |
| 8 | 648.4 / 648.3 | 650.6 | −2.3 |

- Every n is within the 30 µs bound. The separate calls sum to 159.2, 242.9, 654.6 µs (n 1, 2, 8; one trace of the three is faster at n = 1). Against the prototype's per-matrix times (gate / up / down 50.3 / 50.3 / 50.0, 74.9 / 74.9 / 69.4, 197.9 / 200.3 / 252.3, 443.7 / 443.8 / 618.5), gate and up are level and down is slower at n 1 and 2 (58.4, 88.5), level at 8 and 20 (261.4, 610.5); the cause is not isolated (no tuning here).
- The whole table (281 benches, the family included) in 25.2 s right after, in the same session.

#### One core range for the program (`007-QWEN4-35B/OP-LAUNCH-CORE-RANGES`)

The program's CBs, semaphores and kernels had a `CoreRangeSet` of 110 one-core ranges, so tt-metal sent every core's config as its own unicast on every launch and trace replay; now they have the whole grid as one `CoreRange` (as `gdn_step` since `007-QWEN4-35B/OP-GDN-STEP-SPEED`), the per-core runtime args unchanged. 2026-12-07, before: ttiom `d2dfe253e8` (the base), after: this change on that base (opbench reported `a9a391ef8b`, a branch commit before rebase), one `device-run` session each, ≈ 8 min apart, tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, `mxfp4_matmul/* bfp8_slot_matmul/*` (69 benches, warm kernel cache); before load 10.45 → 12.81, io full avg60 0.00 → 0.00; after load 2.09 → 4.30, io full avg60 3.94 → 3.23 (a first after run that ended at load 36.5 gave the same numbers within 0.6 µs but is not the record). µs per call (median); every check within its bound, the same as before.

| scan, n of 20 | gate | up | down |
|---|---|---|---|
| 1 | 50.5 → 45.1 | 50.4 → 45.2 | 58.4 → 56.1 |
| 2 | 77.2 → 74.8 | 77.1 → 74.8 | 88.5 → 86.3 |
| 8 | 196.5 → 194.5 | 196.5 → 194.3 | 261.3 → 259.1 |
| 20 | 434.0 → 431.7 | 432.7 → 431.6 | 610.4 → 606.9 |

| grouped, Mg × groups | gate | up | down |
|---|---|---|---|
| 32 × 1 | 50.3 → 41.9 | 50.2 → 41.9 | 49.9 → 37.0 |
| 32 × 8 | 300.1 → 297.4 | 299.7 → 297.4 | 247.9 → 246.7 |
| 64 × 1 | 57.9 → 55.4 | 57.8 → 55.5 | 50.4 → 46.3 |
| 64 × 8 | 402.8 → 399.5 | 401.7 → 399.5 | 311.0 → 307.5 |
| 128 × 1 | 84.8 → 82.7 | 85.0 → 82.7 | 61.9 → 59.7 |
| 128 × 8 | 607.5 → 606.5 | 606.9 → 606.0 | 404.4 → 403.3 |

| slot list, n of 20 | `bl-slotlist-n<n>` |
|---|---|
| 1 | 146.5 → 143.8 |
| 2 | 236.2 → 233.6 |
| 8 | 647.5 → 646.1 |

- Every case is faster: ≈ 1–3.5 µs a call where the kernels run long, and 4–13 µs at the short calls (n = 1: 45.1, 45.2, 56.1; grouped Mg 32 × 1: 41.9, 41.9, 37.0). In a trace a launch's dispatch overlaps the call before it, so the ≈ 40 µs saved shows only where it bounded the call; at these shapes the kernels' own time (≈ 37–45 µs) mostly did.

#### Grouped mode with a shared x and the padding index (`007-QWEN4-35B/QWEN-PERF/FIXES/OP-MXFP4-MATMUL-COMPACT`)

2026-12-12, tt-metal packages 670c211f1e, one quiet device job each (load 6.3 → 2.9 and 2.9 → 1.4, io full avg60 3.2 → 0.04): `TTIOM_OPBENCH_ARGS='mxfp4_matmul/*'`, main e6c630b1 then the leaf; the padding rows from a second leaf job (load 1.3 → 4.7). µs per call, median of 5 replays of 20 calls; GB/s the pages of the distinct slots read. Every grouped bench below equals the scan output of the same x rows and slots bitwise (its check is +inf otherwise) and is within the op tests' rel L2 bound against the fp64 host matmul. DeepSeek's main-side families (`<m>-scan-n*`, `<m>-grouped-mg*`, `bl-slotlist-*`) are unchanged within 1 µs on the leaf (largest: down-grouped-mg128-g1 59.5 → 60.5).

Qwen's decode shapes, S = 64 (`qwen-<m>-…`), groups on slots i · 64 / G:

| G | gate grouped, x copied (main's compact path) | gate grouped, shared x (the leaf's) | gate scan, n = G | down grouped (per-group h) | down scan, per-slot h |
|---|---|---|---|---|---|
| 8 | 114.0 (39 GB/s) | **43.3** (103 GB/s) | 45.1 | 54.2 | 70.6 |
| 16 | 222.7 | 56.3 | 58.0 | 104.4 | 119.3 |
| 32 | 441.0 | 81.3 | 82.9 | 205.6 | 216.1 |
| 64 | 875.8 | 141.4 (252 GB/s) | 142.3 | 408.6 | 407.6 |

- Copied x costs ≈ 13.7 µs a group, one multicast handshake per group; shared x is the scan's cost, slightly below it (no mask compaction of 64 entries).
- Down keeps per-group h (52 µs in the compact path's profile, ≈ 85 GB/s); its speed is OP-MXFP4-MATMUL-SPEED's.

The padding index (DeepSeek's one Session picks k = 6 slots, so the compact path pads 2 of its 8 groups):

| bench | 6 distinct + 2 repeats | 6 + 2 padding groups | 6 groups |
|---|---|---|---|
| DeepSeek gate, shared x | 192.3 | **162.6** | 162.0 |
| DeepSeek up, shared x | 192.1 | 162.6 | 161.8 |
| DeepSeek down, per-group h | (8 distinct, `grouped-mg32-g8`: 246) | 188.2 | 185.3 |
| DeepSeek gate, x copied (main's compact path) | 297.4 | | |
| Qwen gate, shared x | 43.4 | 32.1 | 32.0 |

- A padding group costs nothing: the 30 µs a gate or up call it saves at DeepSeek's shape is over the plan's 5 µs bar, so the leaf keeps it (`kMxfp4Pad`, `docs/architecture.md` § 5.4). Qwen's one Session always fills its 8 groups.
- At DeepSeek's shapes the compact path's gate and up go 297 → 163 µs and its down ≈ 246 → 188 µs, ≈ 0.33 ms a layer.

### bfp8_slot_matmul (`007-QWEN4-35B/OP-BFP8-SLOT-MATMUL`)

2026-12-05, ttiom `ca436908` (the Issue branch's opbench commit), tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo; `bfp8_slot_matmul/*` (36 benches) in 4.1 s, warm kernel cache; load 5.97 → 5.97, io full avg60 4.36 → 4.08. µs per call (median), GB/s of the active slots' pages (BFP8_b: N·K / 1024 pages, MXFP4: N·K / 2048, 1,088 B each), and the ratio of the two page rates. Every check within its bound: rel L2 ≈ 9.5e-4 bf16 out, ≈ 2.5e-4 fp32 out (bfp8; random bf16 x), ≈ 5.0e-4 and 7.1e-5 (mx twins; FP8 x).

| case | bfp8 µs | bfp8 GB/s | mx µs | mx GB/s | GB/s ratio |
|---|---|---|---|---|---|
| `gate-scan-n1` | 50.0 | 22.3 | 49.0 | 11.4 | 1.96 |
| `gate-scan-n8` | 50.9 | 175.2 | 50.4 | 88.5 | 1.98 |
| `gate-scan-n64` | 210.4 | 338.9 | 144.5 | 246.7 | 1.37 |
| `gate-grouped-mg32-g1` | 51.1 | 21.8 | 48.9 | 11.4 | 1.91 |
| `gate-grouped-mg32-g8` | 96.8 | 92.1 | 116.4 | 38.3 | 2.40 |
| `gate-grouped-mg64-g1` | 51.2 | 21.7 | 49.2 | 11.3 | 1.92 |
| `gate-grouped-mg64-g8` | 132.1 | 67.5 | 151.0 | 29.5 | 2.29 |
| `gate-grouped-mg128-g1` | 50.4 | 22.1 | 49.8 | 11.2 | 1.97 |
| `gate-grouped-mg128-g8` | 208.7 | 42.7 | 227.8 | 19.6 | 2.18 |
| `down-scan-n1` | 65.5 | 17.0 | 65.2 | 8.5 | 2.00 |
| `down-scan-n8` | 76.8 | 116.1 | 73.0 | 61.0 | 1.90 |
| `down-scan-n64` | 407.6 | 174.9 | 410.6 | 86.8 | 2.01 |
| `down-grouped-mg32-g1` | 48.5 | 23.0 | 48.4 | 11.5 | 2.00 |
| `down-grouped-mg32-g8` | 56.6 | 157.5 | 56.4 | 79.0 | 1.99 |
| `down-grouped-mg64-g1` | 48.6 | 22.9 | 48.6 | 11.5 | 1.99 |
| `down-grouped-mg64-g8` | 72.2 | 123.5 | 67.8 | 65.7 | 1.88 |
| `down-grouped-mg128-g1` | 48.9 | 22.8 | 48.8 | 11.4 | 2.00 |
| `down-grouped-mg128-g8` | 88.9 | 100.3 | 91.9 | 48.5 | 2.07 |

- Every decode (scan) case reads its pages at ≥ 1.37 × `mxfp4_matmul`'s rate (the 0.8 × floor of the Spec): at n 1 and 8 both ops take about the same time per call, a fixed ≈ 50 µs (gate) or 65–77 µs (down) for twice the bytes (the gate's ≈ 50 µs was the launch: 19–45 µs since § One core range below); only gate at n = 64 takes longer than its twin (210 vs 145 µs; gate has 16 output tile columns, down 64, over 110 cores). No tuning here.

#### One core range for the program (`007-QWEN4-35B/OP-LAUNCH-CORE-RANGES`)

The same change as § mxfp4_matmul's record of this Issue, in `bfp8_slot_matmul`'s factory. 2026-12-07, before: ttiom `d2dfe253e8` (the base), after: this change on that base (opbench reported `a9a391ef8b`, a branch commit before rebase), one `device-run` session each, ≈ 8 min apart, tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, `mxfp4_matmul/* bfp8_slot_matmul/*` (69 benches, warm kernel cache); before load 10.45 → 12.81, io full avg60 0.00 → 0.00; after load 2.09 → 4.30, io full avg60 3.94 → 3.23 (a first after run that ended at load 36.5 gave the same numbers within 0.6 µs but is not the record). µs per call (median); every check within its bound, the same as before.

| case | bfp8 µs | mx µs |
|---|---|---|
| `gate-scan-n1` | 49.8 → 19.0 | 49.0 → 20.6 |
| `gate-scan-n8` | 50.9 → 39.5 | 50.4 → 45.1 |
| `gate-scan-n64` | 210.7 → 208.2 | 144.9 → 143.0 |
| `gate-grouped-mg32-g1` | 50.9 → 17.5 | 48.8 → 18.7 |
| `gate-grouped-mg32-g8` | 96.9 → 94.7 | 116.4 → 113.9 |
| `gate-grouped-mg64-g1` | 51.1 → 24.7 | 49.1 → 24.4 |
| `gate-grouped-mg64-g8` | 132.1 → 129.7 | 150.8 → 148.4 |
| `gate-grouped-mg128-g1` | 50.2 → 35.1 | 49.8 → 34.8 |
| `gate-grouped-mg128-g8` | 208.7 → 206.3 | 227.8 → 225.2 |
| `down-scan-n1` | 65.8 → 63.3 | 65.3 → 62.9 |
| `down-scan-n8` | 76.9 → 74.5 | 73.0 → 70.7 |
| `down-scan-n64` | 407.0 → 404.7 | 411.1 → 408.9 |
| `down-grouped-mg32-g1` | 48.5 → 10.7 | 48.4 → 9.8 |
| `down-grouped-mg32-g8` | 56.6 → 54.2 | 56.4 → 54.1 |
| `down-grouped-mg64-g1` | 48.6 → 13.6 | 48.5 → 12.4 |
| `down-grouped-mg64-g8` | 72.2 → 69.8 | 67.9 → 65.5 |
| `down-grouped-mg128-g1` | 48.9 → 19.5 | 48.7 → 17.3 |
| `down-grouped-mg128-g8` | 88.6 → 86.7 | 92.0 → 89.5 |

- The fixed ≈ 50 µs a call was the launch: the short calls now take 10–35 µs (down grouped Mg 32 × 1: 48.5 → 10.7; gate scan n = 1: 49.8 → 19.0) and gate scan n = 8 39.5 (bfp8) / 45.1 (mx). Calls whose kernels run longer than the launch gain ≈ 2–2.5 µs (the dispatch overlaps the call before it in a trace). Down at scan n 1 and 8 (63.3, 74.5) is kernel-bound, not launch-bound.

### The indexer over the valid rows (`002-ENGINE/PERF/DECODE-OPS/INDEXER-LENGTH`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-12, `segment_profile --segments all` (profiled) and `ttiom-eval speed`: `indexer_score_dsa` takes the step tables as `kv_len_tensor` and `row_kv_len_tensor` (tt-metal `ttiom/main` 21dfb03a74), so it scores only ceil32(valid_len) columns and masks each row itself; the `ge`/`where` causal mask and the scores' tilize are gone at 2, 8, 14 and 24–36 (layer 20 keeps its mask for the block maxima). Before: the merge base `7591abb` (P1 `20261112-103709`, load 6.3–2.9, io full avg60 2.8–0.8, built clean before this change's edits, so `config.json` says `-dirty`; speed `20261112-103346-speed`). After: the branch squashed into `f4261bd` (P2 `20261112-105815`, load 3.0–3.5, io full avg60 ≤ 0.3; speed `20261112-110120-speed`, the engine binary stamped `4176995`, the same `src/`). µs per segment replay, device + gap, at positions 0–11.

| | before | after |
|---|---|---|
| Σ `IndexerScoreDeviceOperation` over the 8 index sources (ms) | 6.509 | **0.352** (44 µs each) |
| `BinaryNg` of width ≥ 65,536 at 2/8/14, 24–36 | 2 per layer, 3 at 24–36 | **0**; 24–36 keep the candidate `add` (57 µs) |
| A_L best replay wall, profiled (ms): ratio-2 index source / + Engram / ratio-1 index source / ratio-1 KV + index source | 2.606 / 4.407 / 3.503 / 4.282 | **2.011 / 3.812 / 2.410 / 3.323** |
| whole step from the replays, profiled (ms) | 85.869 | **78.730** (−7.1) |
| `ttiom-eval speed` decode tok/s, `device_a_ms` (8K context) | 7.04, 80.439 | **7.28, 73.645** (−6.79) |
| prefill tok/s (prefill `device_a_ms`, `cold_ms`) | 76.6 (8,872, 86,632) | 58.1 (6,694, 123,704) |

- The prefill drop is all in `cold_ms` (the Cold Experts on the CPU); its device time fell by 2.2 s.
- DEVICE-PROFILE's A_L medians of these kinds (6.31, 7.18, 7.98, 8.09 ms, profiler off, `002-ENGINE/PERF/DEVICE-PROFILE/findings.md`) predate the HC, Rounding and attention-glue changes; the rows above are this run's.
- Left at capacity: the candidate chain, ≈ 1,485 µs at layer 20 (ops 108–152: the mask, block maxima, top-2,048 and the row-major copy) and ≈ 793 µs at each of 24–36 (tilize, `scatter` 231, `embedding` 269, transposes, `add`, untilize), ≈ 4.66 ms per step at any context; the next record replaces it.
- `ttiom-eval repro` identical (`20261112-110530-repro`); `quality` mean KL 0.0894, top-1 88.89 % (`20261112-110902-quality`; main's last two: 0.0889 / 88.89 %, 0.0881 / 88.31 %).

### The candidate chain on two ttiom ops (`002-ENGINE/PERF/DECODE-OPS/OP-INDEX-CANDIDATES`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-12, `segment_profile --segments all` (profiled) and `ttiom-eval speed`: layer 20's candidate blocks and the candidate mask of 24–36 run on `ttiom::ops::candidate_block_maxima` and `mask_candidate_blocks` (`src/ops/index_candidates/`), dataflow kernels on the scorer's row-major output that read only the columns below ceil32(valid_len). Before: INDEXER-LENGTH's P2 (`20261112-105815`) and its Verifier's speed run (`20261112-114050-speed`), both on its branch, squashed into this change's merge base `f4261bd`, whose `src/` equals the Verifier's run's. After: the branch squashed into `86618d1` (P `20261112-124305`, load 2.1–1.4, io full avg60 ≤ 0.3; speed `20261112-124627-speed`). µs per segment replay, device + gap, at positions 0–11.

| | before | after |
|---|---|---|
| A_20's chain (block maxima, top-2,048, its slice write) | 1,485.5 (ops 108–152) | **70.7** (`BlockMaxima` 20.3, `topk_large_indices` 47.5, slice write 2.9) |
| A_24/28/32/36's chain each (tilize … candidate mask … untilize) | 792.7–796.9 (ops 72–85) | **21.8–21.9** (`MaskBlocks`) |
| Σ per step | 4,666.9 | **158.1** (−4.51 ms) |
| A_20 / A_24 best replay wall, profiled (ms) | 3.323 / 2.412 | **1.908 / 1.638** |
| whole step from the replays, profiled (ms) | 78.730 | **74.228** |
| `ttiom-eval speed` decode tok/s, `device_a_ms` (8K context) | 7.41, 73.659 | **7.52, 69.310** (−4.35) |
| prefill tok/s | 73.7 | 72.8 |

- The top-2,048 still searches all 16,416 blocks (47 µs): `topk_large_indices` orders tied maxima by the width it searches, so a valid length would change the candidates' order (`.cswd/issues/002-ENGINE/PERF/DECODE-OPS/OP-INDEX-CANDIDATES/plan.md` § Implementation feedback (Round 1): at T = 131,104 with tied maxima, the ids came out of order from valid_len 31 on). The maxima op writes −inf blocks up to that width (2 bytes a block); its reads and the mask's scale with the prefix.
- `ttiom-eval repro` identical (`20261112-125001-repro`); `quality` mean KL 0.0889, top-1 88.61 % (`20261112-125336-quality`; within main's recent 88.17–88.89 %).
- **Range forms** (`002-ENGINE/BATCH/ROWS/OP-INDEX-CANDIDATES-ROW-RANGE`, 2026-11-14, opbench `index_candidates/*`, load 2.1 → 1.9, io full avg60 3.7 → 3.5): the forms taking a per-row `[start, length)` table and the region width W, for 32 Sessions' rows over one scorer output. µs per call (median), R = 32; v1 at T = 131,104 and `valid_len` = L, the range forms at T = 32 L + 32 with row i at start i L, length L, W = L; merge base `72a2ca6` with the benches added.

  | L | maxima v1: merge base / tip | maxima ranges | mask v1: merge base / tip | mask ranges |
  |---|---|---|---|---|
  | 4,096 | 48.8 / 48.8 | **35.1** (0.72 ×) | 52.8 / 52.8 | **51.6** (0.98 ×) |
  | 16,384 | 104.3 / 106.1 | **99.2** (0.94 ×) | 121.3 / 121.1 | **126.0** (1.04 ×) |

  The range maxima write W / 8 blocks a row where v1 writes all 16,416; the reads are the same bytes at other offsets, and each unit reads its 8-byte table row first.

### block_norm (`002-ENGINE/PERF-EXTRAS/OP-BLOCK-NORM`)

2026-11-13, ttiom (the branch squashed into `31a5142`), `block_norm/*` (10 benches), load 2.1 → 1.9, io full avg60 0.1 → 0.1. µs per call (median); `differing` counts the bf16 values whose bits differ from the composite's on the same random inputs.

| bench | µs | differing |
|---|---|---|
| `today-r32` | 78.7 | |
| **`op-r32`** (C = 32, 32 cores) | **24.4** | 1 |
| `op-r32-c10` / `-c16` / `-c20` / `-c32` / `-c40` | 32.9 / 25.0 / 26.3 / 24.4 / 28.3 | 0 / 0 / 0 / 1 / 1 |
| `op-r32-l1in` | 23.9 | 1 |
| `today-r2048` | 1381.9 | |
| **`op-r2048`** (2,048 units on 110 cores) | **321.5** | 74 |

- The sweep fits ≈ 14 µs fixed (the launch, two NoC hops and the reducer's rsqrt) + ≈ 0.8 µs per W tile of a unit + ≈ 0.27 µs per reducer slot, so the default C moved from 20 (26.3 µs, the first run) to 32; around it the curve is flat, and the fixed part bounds the call.
- Accuracy on golden s2, layer 1, R = 32, W = 5120, `layers.1.attn_norm.weight` (`dense_op_block_norm_long`): every value equals bf16 to nearest even of a host fp64 evaluation, 0 at a rounding boundary; 0 values differ from `deepseek::block_norm`. A host reference on x read at TF32 misses 5,667 of the 163,840 values.

### HC's block norms on block_norm (`002-ENGINE/PERF-EXTRAS/HC-BLOCK-NORM`)

2026-11-13, `segment_profile --segments all`: `attn_norm`, `ffn_norm` and the final norm on `ttiom::ops::block_norm` instead of the 13-program composite `deepseek::block_norm`. Before: the base `31a5142` (profiler off `20261113-015249`, load 5.3–4.3, io full avg60 0.4–3.4). After: the branch squashed into `28fb6f9` (profiler off `20261113-015316`, load 6.4–5.4, io full avg60 2.8–4.8; profiled `20261113-015345`, load 4.2, io full avg60 3.8), run back to back. µs of device time + gap per segment replay.

| | before | after |
|---|---|---|
| A_3 block norms (`hc_attn` + `hc_ffn`) | ≈ 176 (2 × 13 programs; MEASURE's `20261112-143320`) | **46.5** (2 × 22.7 + gaps) |
| A_3 HC Σ (`hc_attn` / `hc_ffn` / `ffn_hc_post`) | 438.6 | **316.1** (119.3 / 158.9 / 37.8) |
| step mode, the 81 block norms over the step | ≈ 6.6 ms + H's | **1.89 ms** |
| profiler off, Σ of the 81 best replay walls (ms) | 73.190 | **68.832** (−4.36; A 62.03 → 57.74, H 3.43 → 3.37) |
| profiler off, step wall (median, ms) | 73.06 | **68.48** |

- The op runs at 22.7 µs in the step against 24.4 µs in `opbench` (`block_norm/op-r32`); the gap before it is ≈ 0.55 µs. `ttiom-eval repro` identical (`20261113-015619-repro`).

### The attention norms on block_norm (`002-ENGINE/PERF-EXTRAS/ATTN-NORM-OPS`)

2026-11-13, `segment_profile --segments all`: q_norm, kv_norm, the compressor's and the indexer's norms on `ttiom::ops::block_norm` (after their bf16 → fp32 `typecast`) instead of the 8-program composite `deepseek::block_norm`. Before: the base `28fb6f9` (profiler off `20261113-024420`, load 3.9–3.3, io full avg60 0.4–3.1). After: the branch squashed into `61925f7` (profiler off `20261113-024455`, load 2.4–2.1, io full avg60 2.2–4.8; profiled `20261113-024540`, load 1.3–1.9, io full avg60 2.8–1.5), run back to back. µs of device time + gap.

| | before | after |
|---|---|---|
| A_3 q_norm (W = 1280, C = 8) | 47.7 (8 programs; HC-BLOCK-NORM's verifier `20261113-021037`) | **14.6** |
| A_3 kv_norm (W = 512, C = 2) | 40.5 | **17.6** |
| step mode, the 88 attention norms (40 × 1280, 44 × 512, 4 × 128) | 3.84 ms | **1.40 ms** (14.6 / 17.6 / 11.8 µs each) |
| `ReduceDeviceOperation` in stage `attention`, per step | 88 | **0** |
| profiler off, Σ of the 81 best replay walls (ms) | 68.852 | **66.762** (−2.09; A 57.75 → 55.66) |
| profiler off, step wall (median, ms) | 68.49 | **66.42** |

- W = 512 at C = 2 (8 tiles a unit) is slower than W = 1280 at C = 8 (5 tiles). The op's output equals the composite's bitwise at W = 128, 512 and 1280 (`dense_op_block_norm_long`), and the golden ATTN, COMPRESS and INDEXER cases print the same metrics as before. `ttiom-eval repro` identical (`20261113-024747-repro`).

### block_norm per width (`002-ENGINE/PERF-EXTRAS/BLOCK-NORM-SPLIT-PER-WIDTH`)

2026-11-13, tt-metal 0.81.0~dev20261013+1141.a80ac370e1, `block_norm/*` (47 benches, ttiom on the branch squashed into `985eb1c`, the op at the old C), load 1.0 → 1.1, io full avg60 7.7 → 6.5. The default C now comes from `kBlockNormChunksByWidth` (`src/ops/block_norm/partition.hpp`), the largest-divisor rule its fallback. µs per call (median), R = 32; `differing` against `deepseek::block_norm` on random inputs.

| W | Wt | C old → new | µs old → new | differing | R = 2048 µs, old C → new C |
|---|---|---|---|---|---|
| 128 | 4 | 1 → **4** | 11.6 → **7.6** | 0 → 0 | not run |
| 512 | 16 | 2 → **8** | 17.5 → **11.4** | 0 → 0 | 44.4 → 47.4 |
| 1280 | 40 | 8 (kept; next best C = 20 at 16.0) | 15.0 | 2 | 88.7 |
| 5120 | 160 | 32 (kept) | 24.3 | 1 | 320.7 |

- The new C changes the fp32 order of the statistic. On golden s2 rows both widths still equal the composite bitwise and fp64 (`dense_op_block_norm_long`); on 1,984 golden c1 rows W = 512 at C = 8 and at C = 2 both round as fp64 does but for rounding-boundary ties (12 and 18 ties; 8 values differ between them, all ties). Of the golden ATTN, COMPRESS and INDEXER cases' 156 metric lines one moved: `c1 L20 indexer.score` rel_l2 1.403e-02 → 1.402e-02.
- `segment_profile --profiler off --segments all`, back to back on the same packages: Σ of the 81 best replay walls 60.334 ms at the base `83772b5` (`20261113-151230`, load 5.5–4.6, io full avg60 0.3–3.4) → **60.041 ms** (−0.29; A 49.23 → 48.94) on the branch squashed into `985eb1c` (`20261113-151245`, load 4.6–3.7, io full avg60 3.4–5.4); step wall median 59.88 → 59.60 ms.

### block_norm groups (`007-QWEN4-35B/OP-BLOCK-NORM-GROUPS`)

2026-12-05, ttiom `464cff0` plus this Issue's change (branch commit `d2c71f8`, squashed at its merge), tt-metal 0.81.0~dev20261013+1143.670c211f1e, `block_norm/g*` and `block_norm/op-r32`, one device job with the base `464cff0` built in a scratch worktree, load 2.6 → 2.6, io full avg60 3.8 → 3.6. µs per call (median), zero-centred weight, R = 32 unless named. The sweep chose `kBlockNormChunksByWidth`'s new entries G / 32 = 64 → C = 16 and 8 → C = 4 (without them: the fallback's 8 and 1).

| (W, G) | C per group (sweep, bf16) | default C | bf16 out | fp32 out | bound |
|---|---|---|---|---|---|
| (8192, 2048) | 1 / 2 / 4 / 8 / 16 / 32 / 64: 97.7 / 54.0 / 33.0 / 25.1 / **23.7** / 27.6 / 40.9 | 16 (64 cores) | **23.7** | 24.7 | ≤ 25 |
| (4096, 256) | 1 / 2 / 4 / 8: 19.8 / 15.4 / **12.4** / 14.3 | 4 (64 cores) | **12.4** | 12.4 | ≤ 20 |
| (512, 128) | 1 / 2 / 4: 12.7 / 9.9 / **8.9** | 4 (16 cores) | **8.8** | 8.6 | ≤ 15 |
| (8192, 2048), R = 2,048 | | 16 (256 pairs in launches of 110, 110, 36) | 524.2 | | |

- `block_norm/op-r32` (W = 5120, DeepSeek's): 24.5 µs, against 24.4 µs on the base before and after it in the same job; DeepSeek's widths 128 / 512 / 1280 7.7 / 11.5 / 15.1 against 7.7 / 11.4 / 15.0.
- The cost model of § block_norm per width holds per group: (8192, 2048) at C = 16 is 4 pairs × 16 units of 4 tiles on 64 cores, as W = 5120's 32 units of 5. An fp32 out costs about as much as bf16 (no typecast, twice the out bytes).

### index_list (`002-ENGINE/PERF-EXTRAS/OP-INDEX-LIST`)

2026-11-13, ttiom (the branch squashed into `048cb73`), `index_list/*` (10 benches), load 0.4 → 0.4, io full avg60 0.2 → 0.2. µs per call (median); `differing` counts the list entries whose bits differ from today's composite on the same inputs.

| bench | µs | differing |
|---|---|---|
| `today-r32` / `today-r32-nopicks` | 26.1 / 19.2 | |
| **`op-r32`** (C = 3, 96 cores) / `op-r32-nopicks` | **6.9** / 6.9 | 0 / 0 |
| `op-r32-c1` / `-c2` / `-c3` / `-c4` | 12.7 / 8.3 / 6.9 / 8.9 | 0 |
| `today-r2048` | 267.9 | |
| **`op-r2048`** (C = 1, 2,048 rows on 110 cores) | **194.6** | 0 |

- The sweep fits ≈ 4 µs fixed (the launch and one round of NoC reads and a write) + ≈ 13 ns per entry a core forms on its RISC-V (≈ 2.8 µs at C = 3); C = 4 has 128 units on 110 cores, so some cores run two. With volatile L1 loads (the first run, on the branch squashed into `048cb73`) the entry took ≈ 17 ns: 7.2 µs at R = 32, 224.5 at 2,048. The loop bounds R = 32 above the 4 µs target; splitting it over the second data-movement RISC would leave ≈ 5 µs, so it was not added.

### qsa_index_list (`007-QWEN4-35B/OP-QSA-INDEX-LIST`)

2026-12-05, ttiom `c41e272`, `qsa_index_list/*` (8 benches, warm kernel cache), load 2.5 → 2.5, io full avg60 2.5 → 2.5. µs per call (median); `differing` counts the list entries whose bits differ from the host reference.

| bench | µs | differing |
|---|---|---|
| **`r32-full`** (C = 3, 96 cores) / `r32-half` | **10.1** / 8.0 | 0 / 0 |
| `r32-full-c1` / `-c2` / `-c3` / `-c4` | 15.5 / 11.3 / 10.0 / 14.7 | 0 |
| `r2048-full` / `r2048-half` (C = 1, 2,048 rows on 110 cores) | 238.7 / 172.5 | 0 / 0 |

- Bound by the entries a core forms on its RISC-V: ≈ 4 µs fixed (as `index_list`) + ≈ 5.6 ns per entry (C = 1: 2,052 entries and the scan of 512 picks in 11.5 µs; C = 3: 684 entries and a scan of up to 512 in ≈ 6 µs). R = 2,048 forms 19 rows of 2,052 entries per core: ≈ 6 ns an entry, half rows ≈ 4.4. C = 4 has 128 units on 110 cores, so some cores run two. The default's cap (`kQsaIndexListMaxChunks`) is 3, the best C measured; no C = 4 with one unit per core (R ≤ 27) was measured.

### qsa_attention (`007-QWEN4-35B/OP-QSA-ATTENTION`)

2026-12-05, ttiom `bda90957d7`, tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo; `qsa_attention/*` (19 benches) in 38 s, load 3.1 → 2.2, io full avg60 0.17 → 0.13. µs per call (median), GB/s of the K/V rows named, worst sampled row's rel L2 (every check within its bound). Split: P = 128 entries a piece (`kQsaPieceEntries`), a row's ⌈n / P⌉ pieces per KV head on consecutive cores of C = 110, the (row, KV head)'s merge on core (2r + g) mod C folding the pieces in order (`partition.hpp`).

| case | BFP8_b K/V | GB/s | rel L2 | bf16 K/V | GB/s | rel L2 |
|---|---|---|---|---|---|---|
| **`decode-1`** (bound ≤ 60 µs, stop 100) | **448.7** | 5.0 | 2.4e-3 | 410.2 | 10.2 | 2.4e-3 |
| `decode-1-bfp8-fp32q` | 484.1 | 4.6 | 3.5e-4 | | | |
| `decode-32` | 3,800 | 18.8 | 2.5e-3 | 2,998 | 44.8 | 2.5e-3 |
| `pad-32` | 88.0 | | 0 | 88.1 | | 0 |
| **`prefill-2048`** (bound ≤ 15 ms, stop 25) | **183,557** | 24.9 | 2.5e-3 | 148,731 | 57.8 | 2.4e-3 |

| P | 64 | 128 | 256 | 512 | 2,080 |
|---|---|---|---|---|---|
| `decode-1-bfp8-p<P>` µs | 597.4 | 448.3 | 453.7 | 632.5 | 1,836.9 |
| `prefill-2048-bfp8-p<P>` ms | 341.0 | 184.2 | 170.1 | 174.8 | |

`decode-1-bfp8-n128`: 241.0 µs.

- **Both bounds are missed past their stop lines** (decode-1 4.5 × the 100 µs stop line, prefill-2048 7.3 × 25 ms): captured as `007-QWEN4-35B/OP-QSA-ATTENTION-SPEED`, with these numbers; no bound was changed.
- **P stays 128:** 128 is the fastest on decode-1, 256 on prefill-2048 (−7.7 %), so no one value is faster on both.
- **What bounds decode-1 (448.7 µs).** From the variants and one device-profiler run of `decode-1-bfp8`, `pad-32-bfp8`, `decode-1-bf16` and `decode-1-bfp8-n128` (`--reps 1`, tt-metal's per-RISC kernel zones, eager calls; device times): **merge ≈ 200 µs**, piece ≈ 160 µs, fixed ≈ 80 µs, dispatch ≈ 4 µs. Every core's kernel runs ≈ 79 µs even in `pad-32` (no unit: its ≈ 10 slots' list reads and setup), so the host's 88 µs for `pad-32` is that fixed cost plus launch. The 32 piece cores end at 217–244 µs, so one 128-entry piece (q, K and V gather and the flash compute) takes ≈ 140–165 µs after the fixed part; the two merge cores end at 442–445 µs, ≈ 200 µs after the last piece, folding 17 partials one after another (≈ 12 µs a partial); with one piece (`n128`) the merge cores end at 237 µs. Gather against compute inside a piece is not separable with the default zones (every RISC runs to the same end), but bf16 K/V's pieces end ≈ 40 µs earlier (182–199 µs) for twice the bytes: the gather is bound by its read count (BFP8_b: two mantissa reads and one exponent read per tile and run of 4, plus RISC exponent copies; bf16 two reads), not by DRAM bandwidth (5 GB/s). `p2080` (all 2,051 entries on one core per head): (1,837 − 88) / 2,051 ≈ 0.85 µs an entry serially.
- **What bounds prefill-2048 (183.6 ms): the gather under all 110 cores.** 68,608 units (2,048 rows × 2 heads × 16 or 17 pieces) on 110 cores, ≈ 624 a core: ≈ 280 µs a unit after the merges, ≈ 1.8 × decode-1's lone piece, while the merges (37 a core, ≈ 200 µs each) are ≈ 7.5 ms. Compute is core-local, so the slowdown per unit with every core busy is the gather's shared NoC and DRAM request rate (24.9 GB/s in 64-B reads); bf16 K/V, with fewer reads per entry and twice the bytes, is 19 % faster.

### qsa_attention decode speed (`007-QWEN4-35B/OP-QSA-ATTENTION-SPEED/DECODE`)

2026-12-06, ttiom (the branch squashed into `df5ab8b`), tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo; `qsa_attention/*` (29 benches) in 41 s, load 5.8 → 6.0, io full avg60 0.00. µs per call (median, traced, 20 reps), worst sampled row's rel L2 (every check `ok`). Split (`partition.hpp`): P = 128 (`kQsaPieceEntries`), combine tree of fan-in F = 3 (`kQsaCombineFanIn`) whose shape is a function of n alone; units (row, KV head, level-u node) dealt by slot s = r·2U + 2i + g to core s mod 110 (u = 0 at decode: decode-1's 17 pieces per head on 34 consecutive cores; u = the root's level at prefill-2048: no cross-core combine); a combine node runs on its first unit's core and pulls the other children's published records. Pieces compute the max of all their scores first (no running rescale). One core folding consecutive pieces is the same fold sequence as the cross-core tree (host partition case, long bits case R = 32 vs 2,048).

| case | BFP8_b K/V | rel L2 | bf16 K/V | rel L2 | before (`OP-QSA-ATTENTION`) |
|---|---|---|---|---|---|
| **`decode-1`** (bound ≤ 60 µs, stop 100) | **94.3** | 2.4e-3 | 86.9 | 2.4e-3 | 448.7 / 410.2 |
| `decode-1-bfp8-fp32q` | 91.3 | 3.4e-4 | | | 484.1 |
| `decode-32` | 1,267 | 2.5e-3 | 1,044 | 2.5e-3 | 3,800 / 2,998 |
| `pad-32` | 50.0 | 0 | 50.0 | 0 | 88.0 / 88.1 |
| **`prefill-2048`** (≤ 183.6 ms here) | **70,842** | 2.4e-3 | 57,699 | 2.4e-3 | 183,557 / 148,731 |

| P | 32 | 64 | 96 | 128 | 160 | 192 | 256 |
|---|---|---|---|---|---|---|---|
| `decode-1-bfp8-p<P>` µs | 145.0 | 120.7 | 113.5 | **94.3** | 97.7 | 127.1 | 124.0 |
| `prefill-2048-bfp8-p<P>` ms | | 71.8 | | 70.9 | | | 70.9 |

| F | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| `decode-1-bfp8-f<F>` µs | 99.2 | **94.0** | 101.2 | 107.5 | 134.1 |

`decode-1-bfp8-n128` (one piece): 61.6 µs.

- **decode-1 passes in the 60–100 µs band (94.3 µs); its bounding term is the combine after the gather-bound pieces.** Profiled split (`TT_METAL_DEVICE_PROFILER`, `--reps 1`, eager, on the batched-poll build of the next item, device span 90.2 µs; zones inflate it): list window 1.0–3.7 µs; q gather 3.9–15.7 µs (BRISC, 8 µs mean); pieces 3.7 → 56 µs (K gather on NCRISC 9.1 µs mean per chunk, V gather on BRISC 9.5 µs, S phase 27–36 µs, p · V and partial 10–16 µs), i.e. **≈ 52 µs of gather-bound piece**; the combine 48 → 82 µs: 17 partials per head in 3 levels (F = 3), a node ≈ 9.5 µs on the TRISCs, of which the folds (≈ 3.35 µs each on TRISC0, 1 or 2 a node) are most, the poll 1.3 µs mean (most of it waiting for a child still computing; 7.6 µs max) and the 16 KiB pull 0.50 µs; **≈ 26 µs**; out write 76–86 µs, **≈ 10 µs** (2 tiles per head through stage copies). n128 (one piece, no combine) is 61.6 µs: the floor of one gather-bound piece plus the fixed cost.
- **The combine's hand-off levers (measured on decode-1 and pad-32, the same quiet session, two alternating rounds of three builds):** the kernels before them (`ff32e3fc`) 95.0 / 94.6 µs (pad-32 50.1 / 50.1); the unit-start probes of a row in one batched read instead of a serial 4-B list read and barrier per probe (root, finish and each child of every node) 94.1 / 94.0 µs, kept; that plus polling all of a node's pending children in one batch of reads (one barrier a round, not one per child) 94.6 / 94.6 µs, slower, dropped; pad-32 unchanged (49.9–50.1) in all. **A push hand-off was not built:** the profile bounds its gain at the poll's detection after the child's publication (one L1 round trip, < 1 µs) plus the 0.5 µs pull per level, ≈ 4 µs over 3 levels at most, while the fold (≈ 3.35 µs per child) and the children's own pieces dominate the combine; and push needs per-child landing flags in the parent's L1 that are fresh at every launch, which tt-metal resets only for its 16 semaphores (other ops' bytes stay in CB space between launches), so it needs a ready hand-shake per parent that costs the round trip it saves.
- **pad-32 (50.0 µs) is launch-bound:** the device span of a traced call's kernels is 12.0 µs: firmware to kernel start 0.6–0.9 µs, the list window 0.9–3.5 µs (2.0 µs mean, NCRISC), then until 11.5 µs role 1's setup and the +0 out rows of the 64 (row, KV head)s (BRISC kernels 8.9 µs mean, no unit, no node); the rest of the 50 µs is the dispatch of a 110-core program with its runtime arguments and CB configuration (the earlier record's ≈ 79 µs fixed cost per core is now ≈ 11 µs); since § Merged core ranges for the program (`007-QWEN4-35B/QSA-ATTENTION-CORE-RANGES`) pad-32 is 13.0 µs.
- **decode-32 and prefill-2048** are bound by the gather under all 110 cores (the shared DRAM read count); prefill-2048 is 2.6 × faster than before from the one-read gather and no cross-core combine.
- **P stays 128, F becomes 3:** both the fastest on decode-1; prefill-2048 is within 1.3 % across P.
- Changes that did not help (kept out): state-based q/out NoC calls (same speed as the generic ones), separate 64 + 320 B reads of BFP8_b faces 2–3 (+3 µs against one whole-tile read), a fold without copy reinit (within noise).

### qsa_attention prefill speed (`007-QWEN4-35B/OP-QSA-ATTENTION-SPEED/PREFILL`)

2026-12-06, ttiom `5dac0f37` (Round 2: the scan in parts, the L1-tensor budget, role 1's single gate; its kernels are those benched), tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo; `qsa_attention/*` (27 benches) in 44 s, load 8.3 → 81 (other jobs from mid-run), io full avg60 0.21 → 0.10; the three `prefill-2048-bfp8` staging cases again at load 7.2 → 6.7 (stage1's median was 67.2 ms, best 48.6, in the loaded run). µs per call (median, traced; 20 reps, prefill 1), worst sampled row's rel L2 (every check `ok`). Split unchanged from the DECODE record (P = 128, F = 3, slot s = r·2U + 2i + g on core s mod 110, u = the root's level at prefill). New: (1) a piece's SFPU work (scale, max subtract, exp, bf16 cast) on q rows 0..7 only (`VectorMode::R`, 4 iterations), the record ops on full columns; (2) **K/V staging** at u > 0 (`QsaStage`, `partition.hpp`): every call first finds the window of K/V rows its lists name on the device (a sampled scan of every 4th entry plus the tail, split over both RISCs of every core, reduced on core 0), loads it into the 110 cores' L1 as native pages (BFP8_b: 1,088 B pages plus a 64-B exponent block per 4 rows; up to 768 KiB a core of the L1 below the lowest L1 buffer at the call (since Round 3; Round 2 subtracted q, list and out's L1 from the shapes); prefill-2048 at S = 131,072 with no other L1 buffer: 21 slots (the 768-KiB cap), 73,920 rows a plane, the whole 8,192-row window [0, 8,192)), and the gather reads a staged entry L1 to L1 with fixed-state NoC reads, any other (a window over the capacity: its first rows; an entry the samples missed) from DRAM, bitwise the same bytes; (3) role 1 decoupled from the reader: V jobs (cb_vjob) run a chunk at a time whenever the front task's input is not there yet, a local node's inputs reach compute through role 1 (kInput), and cb_task / cb_ctrl are 32 pages deep, so the reader's K gather runs ahead.

| case | BFP8_b K/V | rel L2 | bf16 K/V | rel L2 | DECODE record | before the Epic |
|---|---|---|---|---|---|---|
| **`prefill-2048`** (bound ≤ 15 ms) | **13,752** | 2.4e-3 | 10,739 | 2.4e-3 | 70,842 / 57,699 | 183,557 / 148,731 |
| `decode-1` (≤ DECODE's 94.3) | 88.5 | 2.4e-3 | 80.0 | 2.4e-3 | 94.3 / 86.9 | 448.7 / 410.2 |
| `decode-1-bfp8-fp32q` | 88.1 | 3.4e-4 | | | 91.3 | 484.1 |
| `decode-32` | 1,254 | 2.5e-3 | 1,050 | 2.5e-3 | 1,267 / 1,044 | 3,800 / 2,998 |
| `pad-32` | 50.1 | 0 | 50.2 | 0 | 50.0 / 50.0 | 88.0 / 88.1 |

| P | 32 | 64 | 96 | 128 | 160 | 192 | 256 |
|---|---|---|---|---|---|---|---|
| `decode-1-bfp8-p<P>` µs | 132.8 | 116.8 | 111.4 | **88.4** | 92.6 | 123.4 | 116.6 |
| `prefill-2048-bfp8-p<P>` ms | | 16.36 | | 13.75 | | | 13.61 |

| F | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| `decode-1-bfp8-f<F>` µs | 91.4 | **88.3** | 94.9 | 101.1 | 127.3 |

`decode-1-bfp8-n128` (one piece): 57.4 µs. Staging: `prefill-2048-bfp8-stage0` (every entry from DRAM) **68.53 ms**; `-stage1` (one slot: the last 3,520 of the window's 8,192 rows staged, the first 4,672 from the DRAM fallback) **48.42 ms**; full stage 13.76 ms.

- **prefill-2048-bfp8 passes (13.8 ms ≤ 15 ms).** The steps: 70.8 ms (DECODE) → compute on rows 0..7 (alone not visible: gather-bound) → staging 24 ms with role 1 still waiting on the reader → V jobs by readiness 19.7 ms → cb_task / cb_ctrl 32 deep 14.4 ms → the window scan on both RISCs of every core (prefix 240 → 119 µs) 14.1 ms → Round 2's kernels (the changes above) 13.8 ms (the profiled split below is Round 1's).
- **The split** (profiler, `--reps 1`, 14.2 ms under it; per core, 110 cores, 16 units, 208 pieces): P / deal as in the DECODE record; **staging prefix 119 µs** (scan, window to every core, load, barrier; both RISCs); **gather** K on NCRISC 968 chunks × 5.0 µs = 4.9 ms, V on BRISC 968 × 5.0 µs = 4.8 ms, q 16 × 15.7 µs; **compute** pieces 208 × 15.4 µs = 3.2 ms (much of it waiting for K / V), nodes 192 × 8.8 µs and folds 184 × 9.0 µs on TRISC1 = 3.4 ms; out write 16 × 4.5 µs; **fallback** 0 at prefill-2048 (its window fits), 48.4 ms when it serves 57 % of the window (stage1), 68.5 ms when it serves all (stage0).
- **The bound per case.** prefill-2048: the per-core piece pipeline: each of the three RISC groups is busy 5–7 ms, but a piece's K gather → S → V gather → p · V hand-off serializes them, about 2 × the busiest; the gather itself is bound by the NoC read count (17 reads a staged item: 16 face rows and the exponent block), not by bytes. bf16 prefill (10.8 ms) has no exponent work. decode-1 and decode-32: the DRAM gather and the combine as in the DECODE record (staging is off at u = 0); decode-1 gained 6 µs from the rows-0..7 compute. pad-32: launch-bound as before.
- Not done (compute is not the bound): S's second pack, hoisting the fold's L-op inits, the chain accumulators in compute CBs. Not tried: multicasting the window and the go signal (the prefix is 0.8 % of the call), the lists in L1.
- The watcher (`scripts/fullcheck watcher`): the qsa_attention device suite and the staged long cases pass with no `Watcher detected`; the staged gather's `#pragma GCC unroll 8` is off under `WATCHER_ENABLED` (with it the program is 1,168 B over the 70,656-B kernel config buffer; without the unroll prefill is 15.2 ms). `op_gdn_step_device` (80 B over, not this Issue's kernels) and `host_engine_cache_ssd` (the disk's free bytes) fail in the same run, independent of this change.

#### Merged core ranges for the program (`007-QWEN4-35B/QSA-ATTENTION-CORE-RANGES`)

The program's CBs, semaphores and kernels had a `CoreRangeSet` of one-core ranges (one a core of its `min(grid, slots)` cores); now `num_cores_to_corerangeset(cores, grid, column-major)`: the full columns plus one partial column, one `CoreRange` on the whole grid, as in § mxfp4_matmul's record of `007-QWEN4-35B/OP-LAUNCH-CORE-RANGES`; runtime args, core numbering and the `xy` table unchanged. 2026-12-07, before: ttiom `a1b327a122` (the base), after: this change on that base (opbench reported `474210ae23`, a branch commit before rebase), one `device-run` session each, ≈ 6 min apart, tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, `qsa_attention/*` (27 benches, warm kernel cache) in 35.9 / 37.0 s; before load 4.74 → 3.30, io full avg60 3.51 → 1.99; after load 11.08 → 6.73, io full avg60 0.48 → 0.26. µs per call (median, traced); every check `ok`, the same rel L2 as before.

| case | BFP8_b K/V | bf16 K/V |
|---|---|---|
| **`pad-32`** | **50.1 → 13.0** | **50.2 → 12.9** |
| **`decode-1`** | **88.6 → 86.1** | **80.1 → 77.6** |
| `decode-1-bfp8-fp32q` | 88.6 → 85.7 | |
| `decode-1-bfp8-n128` | 56.8 → 54.5 | |
| `decode-32` | 1,256.5 → 1,254.8 | 1,049.9 → 1,047.4 |
| `prefill-2048` | 13,754 → 13,688 | 10,742 → 10,694 |
| `prefill-2048-bfp8-stage0` / `-stage1` | 68,504 → 68,463 / 48,453 → 48,394 | |

| P | 32 | 64 | 96 | 128 | 160 | 192 | 256 |
|---|---|---|---|---|---|---|---|
| `decode-1-bfp8-p<P>` µs | 133.0 → 130.8 | 117.3 → 114.6 | 111.7 → 109.0 | 88.3 → 86.4 | 92.9 → 90.3 | 123.2 → 121.0 | 116.3 → 113.2 |
| `prefill-2048-bfp8-p<P>` ms | | 16.32 → 16.29 | | 13.73 → 13.70 | | | 13.55 → 13.51 |

| F | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| `decode-1-bfp8-f<F>` µs | 91.3 → 88.8 | 89.9 → 86.3 | 95.2 → 92.5 | 101.8 → 99.1 | 127.5 → 124.9 |

- **pad-32 is now kernel-bound (13.0 µs):** the 110-core dispatch was ≈ 37 µs of its 50 µs; what is left is about the traced kernels' device span of the DECODE record (12.0 µs: list window, role 1's setup and the +0 out rows).
- **decode-1 gains only ≈ 2.5 µs (88.6 → 86.1 bfp8):** its kernels run longer than the launch, so in a trace the dispatch already overlapped the call before it; its bound stays the gather-bound pieces and the combine of the DECODE record. Every other case is faster: 1.7–3.6 µs a call at decode, 0.06–0.5 % at prefill; none slower.

### gdn_step (`007-QWEN4-35B/OP-GDN-STEP/BENCH`)

2026-12-05, ttiom `9a2f3db1e3` (the kernels of `007-QWEN4-35B/OP-GDN-STEP-SPEED`), tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, `gdn_step/*` (5 benches, warm kernel cache) in 2.7 s, load 1.24 → 1.22, io full avg60 0.03 → 0.03. µs per call (median of 100 timed calls, `reps` 20); check: rel L2 of the bf16 `out` against `gdn_reference` (bound 4e-3).

| bench | median | best | check | bound (`007-QWEN4-35B/OP-GDN-STEP` § Speed) |
|---|---|---|---|---|
| `d1` (1 row of set 0) | **36.7** | 36.6 | 1.67e-3 | ≤ 40: met |
| `w16` (16 rows) | 281.7 | 281.6 | 1.66e-3 | |
| `p32` (32 rows) | 552.5 | 552.3 | 1.66e-3 | |
| `s32` (32 sets × 1 row) | **464.2** | 463.8 | 1.67e-3 | ≤ 600: met |
| `mix` (10 parts) | 342.9 | 342.8 | 1.67e-3 | |

- `s32` moves its state (134,217,728 bytes read + written) at 289.1 GB/s, 289,100 bytes per µs: ≈ 72 % of DRAM's ≈ 400 GB/s (≈ 330 µs), so the state traffic is now most of its time.
- Before the SPEED kernels (`DEVICE`'s, same run, load 3.5): `d1` 262.3, `w16` 1,331.4, `p32` 2,532.1, `s32` 1,308.5 (102.6 GB/s), `mix` 1,722.1 µs.

### The index list on index_list (`002-ENGINE/PERF-EXTRAS/INDEX-LIST-OPS`)

2026-11-13, `segment_profile --segments all`: `attn::build_index_list` as one `ttiom::ops::index_list` call instead of the five programs (two u32 adds, two `slice_write`s into the source `[R, 672]`, the gather). Before: the base `048cb73` (profiler off `20261113-052549`, load 3.6–3.1, io full avg60 0.4–4.1). After: the branch squashed into `234214e` (profiler off `20261113-052649`, load 3.3–2.8, io full avg60 1.9–5.3; profiled `20261113-052747`, load 1.4–3.4, io full avg60 2.6–1.7), run back to back.

| | before | after |
|---|---|---|
| step mode, the index-list programs per step (device + gaps, µs) | 196 programs, 1091.8 (premise, `20261113-024540`) | **40** `index_list`, **173.9** (3.83 µs median device each) |
| profiler off, Σ of the 81 best replay walls (ms) | 64.868 | **64.142** (−0.73; A 53.78 → 53.04, every A_L −13 to −30 µs) |
| profiler off, step wall (median, ms) | 64.50 | **63.80** |

- The replays gain ≈ 18 µs per layer against ≈ 23 µs of device + gaps in step mode. The list is bitwise the composite's (golden ATTN, COMPRESS, INDEXER cases, `dense_*_full`, `dense_full_c1`); `ttiom-eval repro` identical (`20261113-053005-repro`).

### The Engram add in blocks (`002-ENGINE/PERF-EXTRAS/ENGRAM-OPS`)

2026-11-13, `segment_profile --segments layers=1,14` (profiled): `EngramStage::add` in 32-row blocks on page views of the 4 streams (one reduce over 12 tile rows, no slices or concats) instead of per-stream slices and 12 one-core sums. Before: the base `5b0b6d8` (`20261113-040358`, load 4.4–3.8, io full avg60 0.1–1.8). After: `0077387` (`20261113-041127`, load 1.3–2.0, io full avg60 0.5–1.8). Replay, µs.

| | before | after |
|---|---|---|
| A_1 best wall (programs) | 3081.5 (192) | **2306.9** (92) |
| A_14 best wall (programs) | 3466.1 (261) | **2693.8** (161) |
| stage `engram`, device + gap (programs) | 1798.0 (123; `wkv` 777.8, the 12 sums 447.3) | **1027.2** (23; `wkv` 774.9, the one sum 54.0 on 12 cores) |
| step mode, whole step device + gaps (ms) | 67.78 | **66.24** |

- The rest of the Engram stage is the gate chain and the products (10 binary, 6 unary, ≈ 130 µs), the `addcmul` (27.2) and the one fp32 typecast of the block's kv (16.4). `ttiom-eval repro` identical (`20261113-041450-repro`).

### Compressor and indexer DRAM-sharded (`002-ENGINE/PERF-EXTRAS/COMPRESSOR-INDEXER-DRAM-SHARDED`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-13, `segment_profile --segments all --profiler off`: the compressor's `wkv` and `wgate` and the indexer's `weights_proj` through `ds::Linear` (2 readers per bank; opbench rows † above). Before: the base `61925f7` (`20261113-032718`, load 8.5–6.5, io full avg60 0.4–2.3). After: the branch squashed into `5b0b6d8` (`20261113-032734`, load 6.5–5.3, io full avg60 2.3–4.6), run back to back. Best replay walls, µs.

| | before | after |
|---|---|---|
| A_2, A_8, A_14 (wkv + wgate + weights_proj) | 1710.0, 1707.7, 3452.8 | **1597.0, 1597.9, 3344.7** (−110 each) |
| A_20 (wkv bf16 + weights_proj) | 1615.6 | **1563.2** (−52) |
| A_24, A_28, A_32, A_36 (weights_proj) | ≈ 1411 | **≈ 1398** (−14 each) |
| Σ of the 81 best replay walls (ms) | 66.607 | **66.346** (−0.26: the 8 changed segments −0.44, the 40 B_L +0.11 and the other 32 A_L +0.07, unchanged code) |
| step wall (median, ms) | 66.44 | **65.95** |

- J2's B_L (7.62 ms in all) read lower than every earlier run's (7.72–7.74), hence the Σ's smaller fall. `ttiom-eval speed` (`20261113-032854-speed`): prefill 81.0 tok/s, decode **8.92** tok/s (p50 112.13 ms), `cache_slots` 591 (593 before: the 39,321,600 B of `weights_proj`'s padding). `ttiom-eval repro` identical (`20261113-033232-repro`).

### split_sinkhorn (`002-ENGINE/PERF-EXTRAS/SINKHORN-MULTICORE`)

2026-11-13, opbench `sinkhorn/*` and `segment_profile --segments all` (profiled). `ttiom::ops::split_sinkhorn` splits a tile's outputs over S cores (one for pre and post from columns 0-7, S − 1 for shares of comb's planes from columns 8-23, each computing its part alone), and its reader's and writer's word moves are unrolled with compile-time offsets. Of the one-core call's ≈ 35 µs, ≈ 26 were these moves (reader ≈ 14.3, writer ≈ 14.9 after the pack, the SFPU ≈ 5.7). opbench (J1 before, J2 after, both on the branch squashed into `55c59a5`; load ≤ 0.7, io full avg60 ≤ 0.3), µs per call, median; every variant 0 values differing from S = 1:

| bench | before | after |
|---|---|---|
| `op-r32` (L1) | 36.7 (1 core) | **11.3** (S = 9) |
| `s1-r32` / `s2` / `s3` / `s5` / `s9` / `s17` | | 17.3 / 13.7 / 12.2 / 11.4 / 11.3 / 11.5 |
| `op-r2048` (DRAM, S = 1, 64 cores) | 67.1 | **46.3** |
| `hc/mixes` (hc_mixes + split_sinkhorn) | 83.8 | **58.0** |

Profiled `--segments all`: before `20261113-055137` (ttiom on the branch squashed into `55c59a5`, the same sinkhorn code as `234214e`), after `20261113-062813` (the same branch, load 3.0–1.5, io full avg60 0.3–1.1).

| | before | after |
|---|---|---|
| A_3 replay, `split_sinkhorn` device + gap, `hc_attn` / `hc_ffn` (µs) | 35.09 + 1.44 / 35.07 + 1.44 (1 core) | **9.69 + 0.62 / 9.68 + 0.62** (9 cores) |
| step mode, the 80 calls, device + gaps (µs) | 2,921.0 | **823.9** (−2.10 ms) |
| A_3 best replay wall (µs) | 1,255.2 | 1,206.7 |
| Σ of the 81 best replay walls (ms) | 65.916 | **63.853** (−2.06) |

- S = 5 is within 0.1 µs of S = 9; S = 17 is slower again (more cores' dispatch). With S = 9 a comb core still moves its 16 columns in (512 moves) and 2 planes out; splitting its reader over both DM RISCs was not needed for the ≤ 15 µs target. hc_mixes' reducer is unchanged (folding the split into it would keep both transposes on that core). `ttiom-eval repro` identical (`20261113-063012-repro`).

### Engram's wkv DRAM-sharded (`002-ENGINE/PERF-EXTRAS/ENGRAM-WKV-DRAM-SHARDED`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-13, `segment_profile --segments layers=1,14 --profiler off --replays 20`: Engram's `wkv` through `ds::Linear` in 2 width-sharded chunks of 12,800 columns (2 readers per bank; opbench row ‡ above), its decode outputs page views of the one kv. Before: the base `55c59a5` (`20261113-070456`, load 6.2–5.1, io full avg60 1.1–3.7). After: the branch squashed into `9fe2595` (`20261113-070512`, load 5.1–4.2, io full avg60 3.7–7.0), run back to back. Replay walls, µs, best (median).

| | before | after |
|---|---|---|
| A_1 | 2184.6 (2190.5) | **2073.1 (2082.1)** (−111.5) |
| A_14 | 2546.2 (2547.9) | **2436.2 (2440.9)** (−110.0) |
| B_1, B_14 (unchanged code) | 192.9, 193.1 | 192.8, 193.3 |
| step wall (median, ms) | 61.70 | **61.46** |

- A prefill chunk unshards each 157 MB chunk per call (`ds::Linear`'s R > 32 path): ≈ 5.3 ms more per call than today's, ≈ 10.7 ms per 2,048-row chunk; at R > 32 kv is two [R, 12800] parts, one more fp32 typecast per 32-row block. `ttiom-eval speed` (`20261113-070627-speed`): prefill 76.5 tok/s, decode **9.35** tok/s (p50 106.95 ms), `cache_slots` 595, the `engram` hook's 805,273,600 B as before (one copy). `ttiom-eval repro` identical (`20261113-071017-repro`).

### RoPE slice transient (`002-ENGINE/PERF-EXTRAS/ROPE-SLICE-TRANSIENT`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-13. At R = 32 `rope_scratch` holds no buffer and `attn::rope` slices into a transient (≤ 256 KiB), viewed as TILE: Slice, RotaryEmbeddingLlama, SliceWrite, 3 programs instead of 4 (the slice into a preallocated output adds a `CopyDeviceOperation`; `ATTN: RoPE at R = 32 is 3 programs, equal to the scratch path`). R = 2,048 keeps its scratch. opbench `attn_glue/rope-*` (load 5.5, io full avg60 23, another job's I/O), µs per call, every row max abs 0 vs today:

| bench | inplace (scratch) | inplace-transient (the stage at R = 32) |
|---|---|---|
| `rope-q` / `rope-o` | 23.6 / 23.5 | **20.2 / 20.2** |
| `rope-kv` / `rope-ik` | 14.3 / 14.1 | **13.0 / 13.0** |
| `rope-iq` | 20.5 | **16.1** |
| `rope-prefill-q` | 616.4 | (scratch path) |

`segment_profile --segments all --profiler off`, before the base `26c2f53` (`20261113-083537`), after the branch squashed into `d49ab90` (`20261113-083553`), back to back (load 14.2–8.5, io full avg60 3.6–9.3):

| | before | after |
|---|---|---|
| Σ of the 81 best replay walls (ms) | 61.154 (A 50.063, B 7.715, H 3.376) | **60.898** (A 49.800, B 7.721, H 3.378; −0.256) |
| step wall (median, ms) | 60.81 | **60.54** |

- `ttiom-eval speed` (`20261113-083713-speed`): prefill 87.1 tok/s, decode **9.40** tok/s (p50 106.39 ms), `cache_slots` 595 (decode 9.35 → 9.40 against `20261113-070627-speed`, which predates HC-MIXES-TREE). `ttiom-eval repro` identical (`20261113-084551-repro`).

### SparseSDPA's untilize and tilize (`002-ENGINE/SDPA-TILIZE-110-CORES`)

2026-11-14, tt-metal packages `a80ac370e1`. Around `sparse_sdpa` (ROW_MAJOR q and o, DRAM only) the stage untilizes q and tilizes o, [1,64,32,512] bf16, each on 64 cores (one 16-tile row each; no ttnn factory spreads this shape further). At R = 32 o is now tilized into L1 (2 MiB), so inverse RoPE, the FP8 rounding and wo_a's group view read L1; R = 2,048 keeps DRAM (o is 128 MiB). opbench `sdpa_glue/*` at `--reps 100` (load 3.2–3.0, io full avg60 2.4–2.3), µs per call:

| bench | µs | | bench | µs |
|---|---|---|---|---|
| `q-untilize-today` | 13.3 | | `o-tilize-today` | 13.3 |
| `q-untilize-bound-w32768` | 12.0 | | `o-tilize-bound-w128` | 20.3 |
| `q-untilize-bound-w128` | 11.9 | | `o-tilize-l1` (0 differing) | **10.6** |
| `o-chain-today` | 219.5 | | `o-chain-l1` (0 differing) | **211.7** |

- `o-tilize-today` equals the profile's 12.8 + 0.55 (`20261113-062813`, tt-metal `21dfb03a74`); `q-untilize-today` is 0.8 µs above its 12.0 + 0.55 there (another tt-metal; the bench's input is the same pages).
- **110 cores, dropped.** The bounds save at most 13.3 − 11.9 = 1.4 µs per untilize and nothing per tilize (its 110-core bound is slower): 40 × 1.4 = 0.056 ms per step, under 0.1 ms. Both calls already move ≈ 4 MiB in ≈ 12 µs (≈ 350 GB/s, near DRAM peak), so more cores buy little.
- **o in L1, kept.** The chain saves 7.8 µs per layer (the tilize 2.7, its readers the rest): 40 × 7.8 = 0.31 ms per step.

`segment_profile --segments all --profiler off`, before (a commit of the branch squashed into `00ddede`, with its parent's `attention.cpp`, `20261114-003712`, load 5.0–4.3, io full avg60 0.6–2.0), after that commit (`20261114-003935`, load 2.1–1.9, io full avg60 3.7–5.8), back to back:

| | before | after |
|---|---|---|
| Σ of the 81 best replay walls (ms) | 59.316 (A 48.308, B 7.639, H 3.369) | **59.044** (A 48.040, B 7.638, H 3.366; −0.272) |
| A_14 best replay wall (µs) | 2343.8 | **2335.1** |
| step wall (median, ms) | 58.90 | **58.62** |

- `ttiom-eval repro` identical (`20261114-004033-repro`); `dense_blocks`' ATTN cases pass unchanged (golden, replay equals eager, no allocation).

### w1 and w3 after one reshard (`002-ENGINE/PERF-EXTRAS/SHARED-W1W3-ONE-RESHARD`)

2026-11-13, tt-metal packages `a80ac370e1`. w1 and w3 share one `ds::Linear` plan, so the Shared Expert reshards x once and runs both matmuls from the same L1 shards. B_3's ops in step mode (profiled), µs device: before (`20261113-062813`, tt-metal `21dfb03a74`, for the op list) I2S 1.33, MM w1 51.1, S2I 1.34, **I2S 1.64** (gap 0.84), MM w3 50.2, S2I 1.59, then the GLU, rounding and w2 (11 ops); after (`20261113-145958`, load 3.7–3.9, io full avg60 4.3–3.1) I2S 1.32, MM w1 51.1, S2I 1.31, MM w3 50.1, S2I 1.60, … (10 ops).

`segment_profile --segments all --profiler off`, before the base `83772b5` (`20261113-145842`, load 11.4–9.2, io full avg60 1.1–4.7), after the branch squashed into `ca1e180` (`20261113-145921`, load 6.8–5.6, io full avg60 3.7–6.1), back to back:

| | before | after |
|---|---|---|
| Σ of the 81 best replay walls (ms) | 60.361 (A 49.253, B 7.735, H 3.374) | **60.235** (A 49.217, B 7.642, H 3.376; −0.126) |
| B_L best replay wall, median (µs) | 193.4 | **191.0** |
| step wall (median, ms) | 59.97 | **59.82** |

- `ttiom-eval repro` identical (`20261113-151432-repro`); `dense_blocks` FFN cases and `moe_device`, `moe_layers` pass unchanged.

### Qwen's narrow decode ops (`007-QWEN4-35B/QWEN-PERF/FIXES/NARROW-OPS`)

2026-12-12, ttiom on the NARROW-OPS branch (`opbench 'qwen_*'`), tt-metal `0.81.0~dev20261013+1143.670c211f1e` RelWithDebInfo, R 32, the Pack's bf16 weights, fp32 out at HiFi4 as Qwen's stages call `ttnn::matmul`; load 1.3, io full avg60 0.05 (J1b; the `-bw64` rows J1c, load 6.3, io 3.2). µs per call (median; best within 0.2 of it unless given); "bits" the values differing from today's separate calls on the same inputs (0: bit-exact).

| family | bench | µs | bits | taken |
|---|---|---|---|---|
| `qwen_gdn_ab` (in_proj_a, in_proj_b [2,048, 32]) | `today-2calls` (1 core each) | 34.5 | | |
| | `merged` [2,048, 64] | 26.3 | 0 | |
| | `merged-bank-aligned` (b in tile column 8) | **26.8** | 0 | **yes** (bit-exact) |
| | `merged-bank-aligned-bw2` | 26.8 | 0 | |
| | `-bw4` / `-bw8` / `-bw16` | 16.8 / 11.9 / 10.0 | 1,696 / 1,897 / 1,997 | |
| | `-bw32` | 9.6 | 2,011 | no: the multi-turn drift missed its overall bound (below); the user chose the bit-exact merge |
| | `-bw64` | 10.2 | 2,011 | |
| | `ds-w1-2calls` / `ds-w2-2calls` | 54.2 / 27.2 | | |
| `qwen_se_scalar_gate` ([2,048, 1]) | `today` | 17.8 | | merged into the router |
| | `ds-w1`, `ds-w2` | refused (N 1 not whole tiles) | | |
| `qwen_router` ([2,048, 256]) | `today` | 26.8 | | |
| | `merged-se-gate` ([2,048, 257] → 288) | **26.7** | 0 | **yes** (bit-exact) |
| | `merged-se-gate-bw4` / `-bw8` / `-bw16` / `-bw32` / `-bw64` | 16.7 / 11.9 / 9.9 / 9.5 / 10.2 | 6,689 … 8,057 | no: picks change |
| | `ds-w1` / `ds-w2` | 27.8 / 14.2 | | no: the merge saves more |
| `qwen_router_softmax` ([32, 256] fp32) | `today` | 13.1 | | unchanged: no multi-core config |
| `qwen_rope32` (rope32's two matmuls) | `today-H16` / `view-flat-H16` | 39.8 / **10.8** | 0 | **yes** |
| | `view-flat-hilo-H16` (one matmul on [fp32(x_hi) ; x_lo]) | 8.3 | 0 | no |
| | `today-H4` / `view-flat-H4` / `view-flat-hilo-H4` | 12.5 / **9.9** / 5.9 | 0 | flat: **yes** |
| | `today-H2` / `view-flat-H2` | **8.0** / 8.5 | 0 | no: k stays batched |
| `qwen_head_tail` (vocab 248,320) | `today` (untilize, copy, `write_rows`, argmax) | 540.6 | | `HEAD-ROW-READ` |
| | `no-copy` (`write_rows` from the untilize's transient) | 312.8 | | |
| | `tile-argmax-32rows` (ttnn's argmax on the TILE logits) | 150,262 | | |
| | `argmax-one-row` | 78.4 | | |

- In place (`segment_profile_qwen4`, step mode, profiled, decode, 4f64a77f → the merge): gdn a + b 32.4 → 25.8 µs a layer, the SE gate 16.2 µs × 40 → 0, RoPE's x·T 600.7 → 243.8 µs a step; −1.2 ms of device time a step, step wall (profiler off) 44.874 → 43.892 ms.
- `-bw<N>` is a 1-D multicast config with one output tile per core and x's K in blocks of N tiles. ttnn's own choice for these shapes is the `-bw2` one (bitwise equal): its per-core DRAM reads are latency-bound. A larger block changes K's association, since `packer_l1_acc` adds the blocks' fp32 partial sums.
- On the router, `-bw32` changed the top 8 of 15 of 7,040 rows: s1 [0, 104) and l1 [2496, 2568) golden `ffn.x` at all 40 layers, against ttnn's config, with every logit differing in some bit. So the router keeps ttnn's config, and the SE gate's merge saves its 17.8 µs × 40.
- gdn a ‖ b at `-bw32` moved the multi-turn drift's overall mean KL(main ‖ leaf) to 0.008221, above `max(0.005, R)` = 0.00693, every depth within its bound (§ Long-horizon checks). The user chose the bit-exact merge (2026-12-12), so every NARROW-OPS change is bit-exact.
- Softmax: ttnn's default factory splits by tile rows, and the sharded one needs a shard as wide as the tensor (`softmax_device_operation.cpp`), so one tile row runs on one core.
- Not taken:
  - hi ‖ lo for RoPE (−2.5 µs × 10 for q, −4 µs × 10 for the indexer): it needs a stacked scratch, and its gain is under 0.07 ms a step.
  - DRAM-sharded a/b and router rows: `ds-w2` is slower than the merges, or the merges exclude it.

## Placement sweep (`placement_sweep`)

`placement_sweep` (`test/placement/placement_sweep.cpp`, its replay in `sweep.{hpp,cpp}`, the Host side in `host_emu.{hpp,cpp}`, the reader in `reader_emu.{hpp,cpp}`) replays routing traces (`docs/formats.md` § Routing trace) through `make_policy()`, the engine's own Policies, over a grid of Placement keys, `cache.reserve_mib`, `prefill.chunk_tokens`, Host Cache budgets and reader keys, with an emulated Expert Cache and, with `host.bytes`, an emulated Host Cache, MOE route and reader with a felt-wait cost (§ Three tiers and § Time model below). Host only, no device: ≈ 2 ms per configuration on 8 threads without `host.bytes`, ≈ 3-4 ms with it on a COVERAGE-STUDY speed trace (Speed, below). Routing does not depend on residency, so the picks replay exactly; the replay recomputes every pick's `on_device` (and tier) and the Promotions that follow from it.

- **Record a trace.** A speed run with `--set placement.trace=<file>`, e.g. `uv run --project python ttiom-eval speed --timeout 1350 --set placement.trace=$TTIOM_DATA_DIR/eval/policy-tune/base-1.trace` (≈ 15 MB; the trace's cost is within the run-to-run spread). Note the run's `ready.cache_slots` (`grep cache_slots <report>/default/engine.stderr.jsonl`) and its `--set` overrides.
- **Run it.** `cmake --build build --target placement_sweep`, then `set -a; . .cswd/machine.env; set +a` and the commands below. Pass the traced run's own overrides of `placement.strata.*`, `prefill.chunk_tokens` and `cache.reserve_mib` as `--set K=V`, as `ttiom-eval` took them (e.g. `--set placement.strata.max_inflight=8` for a trace recorded at Strata's 8): they are the base row, the trace's chunk and reserve, and what every grid row overrides. Without them the base row is the engine's defaults, and a trace recorded with other values is validated against the wrong configuration.
  - `build/test/placement/placement_sweep --trace T --slots N --summarize`: the trace's own numbers: whole and decode Hot share, swaps decided per decode token and per second, their Result delays, the fit of decode `cpu_ms` per layer on its Cold picks, per-layer decode hit rates. Use it on every traced run: the report's `hot_share` is over the whole request (≈ 97 % prefill picks), the decode share only the trace has.
  - `build/test/placement/placement_sweep --trace T --slots N --grid G.json --out F.tsv`: one row per configuration, the base row (`--set`) first. `G.json` holds a list per key, e.g. `{"decay": [0.5, 0.9], "max_inflight": [8, 16], "cache.reserve_mib": [600, 500], "placement.policy": ["static", "strata"]}`; the grid is their Cartesian product. Keys (grid and `--set`): every key `parse_config` takes, by its dotted name (`placement.policy`, `placement.strata.*` also without the prefix, `placement.profile.*` and `placement.trace`, which change nothing in a replay: the profile is `--profile`), and `prefill.chunk_tokens`, `cache.reserve_mib`, `host.bytes`, `host.form`, `host.reserve_floor`, `io.drives`, `io.link_gbps`, `io.free_swaps`, `io.fill` (§ Time model; they change nothing without `host.bytes`). Values are JSON scalars: a number, `true`/`false` or a string (`--set placement.policy=static`). An unknown key or a value its key refuses (parse_config's checks for the placement keys) is refused, naming the key.
  - Options: `--profile P` (default `$TTIOM_MODEL_DIR/usage-profile.shipped`: speed runs, and every Reproducible Mode run, read the shipped profile only), `--model-dir D` (default `$TTIOM_MODEL_DIR`; its `host-pack.gguf` gives the IQ2_XS record sizes), `--mode recorded` (residency and Results from the trace itself: exact while the replay decides the trace's Promotions, so only at the trace's own configuration; the `diverged_tick` column says where it stops), `--io START,LATENCY,MS_PER_MIB` (the emulated queue; default fitted from each trace), `--cold A,B` (the felt wait's Cold fit instead of each trace's own `fit_cold`), `--threads N` (8). `--trace [CATEGORY:]T` may be repeated (same layers, experts and picks, else refused; the category is the text before the first `:` when it has no `/`, else the file's stem): one output row per configuration and category, `all` (every trace pooled: counts and sums added, so a per-token value is a ratio of pooled sums, not a mean of the traces') first, then, with two traces or more, each category in first-given order; `pred_*` use the Cold fit of the category's first trace. `--summarize` also prints each trace's summed `layer_ms` per token of decode, score and prompt steps of ≤ 32 rows (the measured side of the felt-wait validation).
- **The model.** Slot counts follow from `--slots` by Strata's rule on `docs/architecture.md` § 5.1's slot bytes (`cache_bytes_for_total`); a reserve or chunk candidate moves the budget by the reserve's MiB, the prefill activations' R-proportional bytes (all 1,346,768,896 B of R = 2,048, an upper bound) and the KV rings' rows, then repeats MOE's sizing loop (`settle`); its prefill chunks stay the trace's. The emulated cache is one FIFO queue on the trace clock: a Promotion enters at its tick's time and finishes at max(enter + latency, previous finish + its MiB × ms per MiB), is resident from the first step that begins after that, and its Result goes to that step's tick; the fit takes the throughput from the median `queue_ms` spacing per MiB between successive Results and the latency from the median `read_ms + upload_ms` of a swap. It knows nothing of the write gate (uploads only while a layer's Cold job runs), nor of what Promotion traffic costs the Cold Experts and the device. The `pred_*` columns assume decode `cpu_ms` is linear in the Cold picks (the trace's least-squares fit).
- **Three tiers** (`host.*`). With `host.bytes` (a run's `memory_ledger.host_cache.bytes`) the row's Host classes are `placement::host_classes` over the records' slot bytes: IQ2_XS (`host.form`'s default) each record's Host Pack tensor size rounded up to 4 KiB (`docs/formats.md` § Host Pack, Records), MXFP4 18,800,640 B each; `host.reserve_floor` (default 18; the engine's ledger shows its own, 17 on this machine) per class. Without `host.bytes` nothing of this runs: every pick off the device is `host` and every column keeps its value.
  - **Emulated Host Cache and route** (`host_emu.{hpp,cpp}`, transcribed from `src/hostcache/host_cache.cpp` and `src/moe/moe_step.cpp` with `strata_oracle.py`'s `HostCacheEmu`/`MoeRoute` as the map; `docs/architecture.md` § 10.3, § 10.6, § 10.7): slots per class (free, loading, transient, resident), the reuse order (never used, the freed FIFO, the lingering FIFO oldest release first, then within a step the computed transients coldest first by the last tick's `heat()`), `Tick.transients`, the Decisions applied as `HostCache::apply` does; per layer the split (device, a Host slot with lingering hits touched back and loading slots joined, else Offline), leases in ascending id, later waves over the leased slots coldest first, the lingering-hit chain heads, `end_waves`; a chunk step (> 32 rows) streams through `host.reserve_floor` slots per class without displacing residents. A step without decode or score rows releases its transients without the Policy, as MOE does. Tail flags per expert from `tail_set` and `tail_clear`, applied first; `check` refuses a Host eviction of a tail, as the Host Cache does.
  - **Emulated mode** (the default): the Host Cache starts filled with the Policy's `host_loads` (in MOE's fill order), all landed at the first step's begin (`io.fill` 0, as a Reproducible Mode run waits for its fill), their Results at tick 1; the first heat copy is MOE's, `profile_heat` at `heat_scale`. Tiers, `transients` and Host Results are the emulation's, and `Tick.io` is the emulated reader's (§ Time model); it never skips (the skip rule is not modelled). A Prefetch needs `free ≥ floor + 1` free slots of its class, else it gets a `cancelled` Result; a lingering expert's Prefetch takes its own slot back (no read, `done` with 0 B); a cancelled load or take-back ends `cancelled`, its slot freed.
  - **Recorded mode** on a 2.1 trace (on an older one there are no Host Results: `host.bytes` changes nothing, as without it): the Policy gets the trace's tiers, `transients` and Results (both caches, trace order), and the emulation runs alongside from the trace's Host Results (tick R's committed before the first step after tick R − 1) and the replay's Decisions. Its tiers per pick and `transients` per tick are counted against the trace's (`tier_mismatches`, `transients_mismatches`; on a `transients` mismatch the emulation releases its own); `diverged_tick` compares all nine Decisions lists on a tick with a Host tick record. `test_sweep.cpp` runs it on ORACLE-HOST's six `host-*` scenarios: 0 mismatches, every tick's Decisions the oracle's. In emulated mode the tier mismatches are counted too wherever the trace has tiers.
  - **Validation against the engine** (2026-11-24, `engine_tier_caps` re-run on `0ea8094`: 654.6 s of device time, load 13.6 → 4.9, I/O full avg60 0.4 → 55.7, not quiet). Traces, the runs' stderr and `host-bytes.txt` (`<cap> <bytes>` per run) in `$TTIOM_DATA_DIR/traces/tier-caps/0ea8094/`. `placement_sweep --trace $D/tier-caps-64g.trace --slots 825 --io 0,0,0 --set placement.policy=static --set host.bytes=63571091456 --set host.reserve_floor=17` (128 GB: `host.bytes=132156612608`), shipped profile only (Reproducible Mode forces `placement.profile.shipped_only`): **0 tier mismatches of 164,160 picks** at 64 GB (Offline 45.7 %) and **0 of 82,080** at 128 GB, the classes equal to the ledger's; `--mode recorded` also 0 tier and 0 `transients` mismatches (98 and 65 ticks). With the time model on (the default drives) the same 0 and 0, every other column unchanged. With the learned profile merged into the replay's instead, the classes and the Hot Experts differ (31,568 mismatches at 64 GB): pass the run's profile.
  - **`tiered`** (2026-11-25, POLICY-TIERED/PROPERTIES on main `4100e1c`): `build/test/placement/placement_sweep --trace /v/data1/ttiom/traces/coverage/speed-1.trace --slots 824 --io 0,0,0 --set placement.policy=tiered --set host.bytes=63571091456 --set host.reserve_floor=17` (the 64 GB ledger of the validation above), default drives, emulated; outputs in `/v/data2/tmp/policy-tiered/properties/`. The trace predates the Prefill Sweep, and its prompt chunks dominate the per-token SSD bytes.
    - IQ2_XS (7 classes): `decode_hot_share` 0.0783; tiers device 0.071, host 0.520, Offline 0.409 (decode 0.078, 0.844, 0.078); `admissions_per_token` 0.310, `host_evictions_per_token` 0.314; `gate_mass_share` 0.0729; felt wait 143.9 ms per decode token, 41.1 s per prompt chunk; SSD 35.7 MB demand, 55.6 KB Promotion, 31.5 KB prefetch per token.
    - MXFP4 (`--set host.form=mxfp4`, one class of 3,381 slots): `decode_hot_share` 0.0720; tiers device 0.070, host 0.287, Offline 0.643 (decode 0.072, 0.734, 0.194); `admissions_per_token` 0.360, `host_evictions_per_token` 0.367; `gate_mass_share` 1 (no skip rule in the replay); felt wait 660.7 ms per decode token, 120.9 s per prompt chunk; SSD 109.2 MB demand, 0 Promotion (copies feed them), 11.1 KB prefetch per token.
- **Time model** (`io.*`, every row with `host.bytes`, emulated mode only; recorded mode has none and prints `-`). A Host load lands when its read ends and commits at the first step that begins after that (without the time model: at the next step's begin). Every time is on the **replay clock**, the trace clock plus the felt wait so far.

  | Key | Meaning | Default |
  |:--|:--|:--|
  | `io.drives` | `RATE_GBPS:LATENCY_MS` per drive, `+`-joined | `1.47:1.73`, one 660p (Drive fit) |
  | `io.link_gbps` | the Promotions' upload rate | 6.5 |
  | `io.free_swaps` | 1: Promotions read and upload nothing, done at their decision | 0 |
  | `io.fill` | 1: the startup fill through the reader from t = 0; 0: the Host Cache starts filled | 0 |

  - **Reader** (`reader_emu.{hpp,cpp}`, what `src/reader/` does, `docs/architecture.md` § 10.4): each drive one server, a read or part taking latency + bytes ÷ rate; priorities demand > Promotion > prefetch (the fill's too). Demand reads go whole; Promotion reads go in parts of 4,177,920 B, prefetch and fill reads in 4 MiB parts, each part paying the latency and placed on the drive with the lowest expected completion (its part in service, the queued parts at its priority or higher, its own service; ties to the lower drive), started only while no demand read is queued there. So a demand read waits for at most the part in service on its drive: the Promotion and prefetch contention. A demand pick of a loading slot joins its read (its unstarted parts raised to demand priority; tier `host`, as the engine records it); a cancel drops the unstarted parts below demand priority, the read ending with its part in service (at the cancel when none started). `Tick.io`: the unstarted bytes per priority at the tick, and the drives' rates; `Budgets.drives` follows `io.drives` (depth 1).
  - **Demand reads**: a layer's leases, wave reads and joins, submitted at the layer's start, t_start = the step's begin + the earlier layers' `layer_ms` + the felt wait so far.
  - **Felt wait** per (step, layer) = max(0, t_land − t_start + b · n_off − h): t_land its last demand read's landing, n_off its distinct Offline experts plus the joined ones, h = max(its record's `device_ms`, a + b · its non-joined `host` picks), a and b the trace's `fit_cold` (or `--cold`). It counts under its step's class (row 0's phase): decode, score, or prompt steps of ≤ 32 rows, per token of that class.
  - **Chunk steps** (> 32 rows): the step's distinct Offline reads all at its begin, in file order; its wait = max(0, the last landing − its begin − its records' summed `cpu_ms`), reported per chunk apart from decode, and added to the replay clock.
  - **Startup fill** (`io.fill` 1): as many fill reads in flight as drives (`fill_run`'s lanes), in MOE's fill order from t = 0, the next when one ends; a demand pick of a fill load not yet submitted reads it whole at demand priority (the Host Cache's claim; its bytes count as demand). Fill Results go to the tick after their commit.
  - **Promotions**: the SSD part (the Coded Pack record, the card's slot bytes) through the reader at Promotion priority, skipped when an MXFP4 Host copy holds the expert's bytes (resident, read transient or lingering; the Policy's choice, G1); IQ2_XS always reads. Then one link FIFO at `io.link_gbps`: finish = max(read end, link free) + slot bytes ÷ link. Commit and Result as the FIFO rule above (the first step that begins at or after the finish, the Result at that step's tick), the Result with the read's queue and read ms and the upload ms. The Expert Cache's initial loads stay on `--io`'s queue.
  - **Bytes**: SSD bytes per class (demand, Promotion, prefetch, fill) over the reads' completed parts, up to the replay's end; wasted prefetch bytes: a Prefetch's bytes Host-evicted, or read by a cancelled load, before any pick or join of it (fill loads not counted).
  - **Limits** (not modelled): pins (an MXFP4 copy feeding a Promotion does not hold its slot); the skip rule; failed reads; reader queue depths above one per drive and demand reads split over Replicas; the compute between waves and stream-slot reuse (a layer's and a chunk's reads all start at once); uploads pipelined with the read's parts, the write gate and what Promotion traffic costs the device and the Cold Experts; Engram's reads on the same drive; the device window, prefill chunk growth and layer-skip; the Expert Cache's initial loads contending with the fill; the fitted costs beyond the drive fit and `fit_cold`.
  - **Drive fit**: `io.drives`'s default is the least-squares fit of time = latency + bytes ÷ rate to `.cswd/issues/005-SSD-STREAMING/research/ssd-throughput.md`'s queue-depth-1 rows of the /v/data1 660p (nvme0n1), a row's time its bytes ÷ its throughput (the mean service time at depth 1; fitting the p50 latencies instead leaves 30 % on the 1 MiB row): 1.469 GB/s and 1.7346 ms, rounded `1.47:1.73`. Residuals: 1 MiB (2.10 ms) +16.5 %, 4 MiB (4.88 ms) −6.0 %, 10 MiB (9.12 ms) −2.8 %, 18,800,640 B (14.35 ms) +1.2 %. The /v/data2 660p (nvme2n1, behind the chipset) fits `1.47:1.01`: a two-drive cell is `io.drives=1.47:1.73+1.47:1.01`. The engine's own calibrated rate on /v/data1 is 1.286 GB/s (the `reader` line of a run's stderr: depth 1, the drive that also holds Engram).
  - **Validation of the felt wait** (2026-11-24, on the `engine_tier_caps` traces in `$TTIOM_DATA_DIR/traces/tier-caps/0ea8094/`; `src/moe` and `src/hostcache` unchanged since): predicted = the tier check's commands above with `--cold 0.7709,0.0940` (the `auto` trace's fit: a 64 GB trace's `cpu_ms` holds its arrival stalls), one 660p, `io.fill` 0; measured = `--summarize`'s `layer_ms` per token of the run minus the `auto` run's (`auto`, 166,449,373,184 B here, has nothing Offline). The 64 GB trace holds the requests twice (decode 94, score 541, prompt 49 tokens; `auto` and 128 GB: 48, 270, 24). Felt wait in ms per token:

    | cell | decode predicted | decode measured | score predicted | score measured |
    |:--|--:|--:|--:|--:|
    | 64 GB | 717.8 | 555.8 (655.95 − 100.11) | 394.2 | 310.0 (337.05 − 27.09) |
    | 128 GB | 12.8 | 10.5 (110.64 − 100.11) | 2.64 | 1.47 (28.56 − 27.09) |

    The model over-predicts by about 30 % at 64 GB. Not the clock's double count (the `auto` trace replayed at the 64 GB budget, same picks on a clean clock, gives 709.5 and 393.3), nor b (b = 0: 720.7 and 400.2): the read time itself. The engine's calibrated rate is lower still (`io.drives=1.286:1.73`: 801.5), so the engine hides part of its reads, likely behind the layer's work before the reads' wait (the replay starts the reads at the layer's start and charges every one of them). Use the felt wait to rank configurations, not as a time. Logs and the script: `/v/data2/tmp/replay-timing-c6/`, `/v/data2/tmp/replay-timing-validate.sh`.
  - **Speed** (2026-11-24, load 1.7): `/v/data1/ttiom/traces/coverage/speed-1.trace` (8,192-token prompt in 2,048-token chunks + 256 decode tokens) `--slots 824 --io 0,0,0`, 8 `host.bytes` values from 32 to 144 GiB per Host Form and the base row, 8 threads: IQ2_XS 3.2 ms per configuration (0.029 s for 9 rows), MXFP4 3.9-4.0 ms (0.035 s); one thread: 21.2 and 24.9 ms.
- **Reading the table.** `hot_share` and `decode_hot_share`, `*promotions_per_token` (swaps decided) and `*evictions_per_token` (done swaps that replaced a Hot Expert), whole request and decode, `decode_promotions_per_s` at the trace's step time, `decode_cold_picks_per_step`, `pred_decode_cpu_ms` and `pred_delta_ms` (against the base row, the first), `hit_l0` … `hit_l39` (decode hit rate per layer; as many as the trace header's layers). Then, `-` without `host.bytes`: `device_share`, `host_share`, `offline_share` (picks per tier, whole request) and their `decode_*` (decode and score rows), `decode_offline_distinct_per_layer_step` (distinct Offline experts per layer step of a ticking step), `admissions_per_token`, `host_evictions_per_token`, `gate_mass_share` (lossless gate-mass share over decode and score rows: IQ2_XS the device picks' share of the gate weight, MXFP4 1 − the skipped picks' share, so 1 in emulated mode), `tier_mismatches`, `transients_mismatches`. Then, `-` without the time model: `decode_felt_ms_per_token`, `score_felt_ms_per_token`, `prompt_felt_ms_per_token` (felt wait per token of that step class), `prefill_wait_ms_per_chunk` (the chunk steps' wait per chunk), `ssd_demand_bytes_per_token`, `ssd_promotion_bytes_per_token`, `ssd_prefetch_bytes_per_token`, `ssd_fill_bytes_per_token` (per token of the whole trace), `wasted_prefetch_bytes_per_token`; last, `category` (`all` with one trace). stderr has each trace's fitted `--io`, `replay: N rows x M traces in X s on T threads (Y ms per configuration)` (the replays' wall time over rows × traces, setup not counted) and the base row against each trace (`base vs trace`): whole and decode Hot share, swaps, Result ticks within one of the trace's for the same Promotions, the share of picks whose `on_device` differs; with `host.bytes` also the base row's classes and its tier and `transients` mismatches. A prediction is only a ranking: a configuration's speed is a speed run's (below, one candidate gained a seventh of its prediction, another about all of it).

### x as bf16 in the L1 staging (`002-ENGINE/PERF-EXTRAS/L1-BF16-X`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-13, `ttiom-eval speed`, back to back: segment A untilizes the bf16 `x` straight into a bf16 view of the staging (no fp32 typecast; the untilize and `slice_write` move half the bytes), so the L1 readback is 11,776 B a row instead of 22,016, and the host copies `x` instead of narrowing it. Before: the base `9debd38` (`20261113-083713-speed`, load 3.2–12.3, io full avg60 3.4–6.2; its directory was later overwritten by another worktree's run that started in the same second, so the numbers are from its `summary.md` as first written). After: the branch squashed into `7bed12d` (`20261113-084254-speed`, load 11.8–14.1, io full avg60 3.2–3.5).

| | before | after |
|---|---|---|
| decode tok/s (median) | 9.63 | 9.63 |
| decode p50 (ms) | 103.86 | 103.81 |
| `device_a_ms` per decode step | 57.885 | **56.969** (−0.92) |
| `total_ms` per decode step | 105.203 | 104.866 |
| prefill tok/s | 73.8 | 86.9 (`cold_ms`-bound, run-to-run spread) |
| `cache_slots` | 595 | 596 (the staging is 20,971,520 B smaller at R = 2,048) |

- The plan's estimate was 0.2–0.55 ms per step of A_L; the −0.92 of `device_a_ms` is within the spread of one run each. `ttiom-eval repro` identical (`20261113-084919-repro`).

### ffn_add as one add (`002-ENGINE/PERF-EXTRAS/MOE-COMBINE-ADD-FUSE`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-13, tt-metal packages `0.81.0~dev20261013+1141.a80ac370e1`. ffn_add is one `ttnn::add` with `fast_and_approximate_mode = false` (binary_ng's SFPU kernel, every operand unpacked to fp32) instead of Typecast(shared_out → fp32) + BinaryNg: in each A_L (but A_0) and H, `segment_profile`'s zero-MoE trace runs Copy (moe_combine) → BinaryNg 5.8 µs → HcPost, 2 programs instead of 3 (the engine's real combine: 3 instead of 4); the gap after the Copy is 2.2 µs (profiled, `20261113-153033`). Bits unchanged. `segment_profile --segments all --profiler off`, before the base `83772b5` (`20261113-152918`, load 15.8–12.5, io full avg60 1.2–5.4), after the branch squashed into `2df5aa8` (`20261113-152940`, load 11.5–9.3, io 5.0–7.6), back to back:

| | before | after |
|---|---|---|
| Σ of the 81 best replay walls (ms) | 60.311 (A 49.217, B 7.725, H 3.369) | **59.972** (A 48.886, B 7.719, H 3.367; −0.339) |
| step wall (median, ms) | 59.89 | **59.56** |

- `ttiom-eval speed`, base (`20261113-153132-speed`) then tip (`20261113-153539-speed`): decode 9.70 → **9.75** tok/s, p50 103.10 → 102.55 ms, `device_a_ms` per decode step 56.861 → 56.826, `cache_slots` 596 both (prefill 59.8 → 88.0, `cold_ms`-bound spread). `ttiom-eval repro` identical (`20261113-153817-repro`).

### Engram's key without a cast (`002-ENGINE/ENGRAM-FP32-CAST`)

2026-11-13, tt-metal packages `0.81.0~dev20261013+1141.a80ac370e1`. At R = 32 `EngramStage::add` reads key straight from bf16 kv (multiply's SFPU kernel unpacks a bf16 operand to fp32 exactly) and casts only value to fp32 (addcmul needs one dtype): the Typecast is 160 tiles instead of 800. Bits unchanged (`engram_device`, `engram_full` metric lines identical). Before: the base `e41f6e8`, after: the branch squashed into `a17a9c2` (the run directories' `ttiom_commit` names that branch's commit for both: the base binary ran from the Worktree). Per layer, profiled (`--segments layers=1,14`, before `20261113-230934`, after `20261113-230542`, load 13.2–6.1, io full avg60 1.6–3.5), device µs at A_1 (A_14 alike): Typecast 16.0 → **3.3**, `k·k` 22.3 → **15.2**, `h·k` 21.9 → **18.4**; stage `engram` device + gap 920.9 → **896.9** (A_14 921.6 → 898.7). `--segments layers=1,14 --profiler off --replays 20`, back to back, before `20261113-225939` (load 12.4–9.8, io 3.4–5.5), after `20261113-230248` (load 13.5–10.7, io 2.3–4.0), best (median) replay walls, µs:

| | before | after |
|---|---|---|
| A_1 | 2020.5 (2025.2) | **1996.6** (2003.5) |
| A_14 | 2359.2 (2371.8) | **2342.3** (2348.3) |
| B_1, B_14 (noise reference) | 191.4, 190.3 | 189.2, 191.2 |
| step wall (median, ms) | 58.96 | **58.89** |

- A_1 + A_14 best: −40.8 µs per Decode step (median −45.2); B_1 + B_14 −1.3. `ttiom-eval repro` identical (`20261113-231137-repro`).

### Recorded sweep (`002-ENGINE/PERF/POLICY-TUNE`)

_Measured the retired Native Form Hot path (RETIRE-NATIVE)._

2026-11-12/13, ttiom at `ab14a8a` (baselines) and `c065e50` (candidates; the engine's code differs only in the default under test), both before ENGRAM-DECODE-WAIT's `cache.staging_mib` 1 (these ran at 16), RelWithDebInfo, tt-metal packages 21dfb03a74, PCIe Gen4 x4; every speed run traced, one engine each, `ready.cache_slots` 593 (553 Hot + 40 spares, layer 0 47). Traces and tables in `$TTIOM_DATA_DIR/eval/policy-tune/` (not committed).

- **The baseline's traces.** Decode Hot share **0.252** (whole request 0.0555); 715 swaps, 707 in decode, 2.76 per decode token, 22.6 per s, all in bursts of exactly 8 every other tick: `max_inflight` 8 bound every decode tick that decided swaps. Result delays 1 tick after the next (686) or 2 (27). Decode `cpu_ms` per layer ≈ 0.051 + 0.245 × Cold picks. `--mode recorded` at the then-defaults (`max_inflight` 8; today `--set placement.strata.max_inflight=8`) reproduces every pick's `on_device` and all 715 Promotions; the fitted queue (`--io 14703,38.0,0.757`) gives whole / decode Hot share 0.0555 / 0.2543 (measured 0.0555 / 0.2522; base-2's 0.0554 / 0.2544 against 0.0555 / 0.2514), 711 swaps (715), Result ticks within one of the trace's for all 442 Promotions it decides alike.
- **Grid** (10,800 configurations, 9.1 s, 57 MiB RSS on 8 threads): `decay` {0.5, 0.7, 0.8, 0.9, 0.95, 1.0} × `decay_tokens` {32, 64, 128, 256, 512} × `margin` {1.0, 1.05, 1.1, 1.25, 1.5, 2.0} × `bonus` {0, 0.5, 1, 2, 4} × `max_inflight` {2, 4, 8, 16} × `heat_scale` {128, 512, 2048}; then a refinement on both baselines' traces (480: `decay` {0.3, 0.5, 0.7, 0.9} × `decay_tokens` {8, 16, 32, 64, 256} × `margin` {1.1, 1.25} × `bonus` {0, 1} × `max_inflight` {8, 12, 16, 24, 32, 40}). Over all of them: whole Hot share 0.050–0.059, decode 0.08–0.37; decode swaps and Evictions 1.0–7.0 per token (8–57 per s); predicted decode `cpu_ms` −6.6 to +10.2 ms. `max_inflight` dominates (best row per value: 2 → +8.2, 4 → +3.3, 8 → −2.2, 16 → −4.8 ms), then a fast decay (≈ ×0.957 per token: 0.5 per 16, 0.3 per 32, 0.7 per 8, all within 0.2 ms of each other); `margin`, `bonus` and `heat_scale` move a row by under 0.3 ms. Top rows: (0.3/32, `margin` 1.1, `max_inflight` 40) −6.64 / −6.35 ms on base-1 / base-2, decode Hot share 0.367, 48 swaps per s; (0.5/16, 16) −6.18 / −6.06, 0.359, 49 per s; (Strata's constants but `max_inflight` 32) −3.49 / −3.25, 0.314, 21.6 per s.
- **Chunk and reserve** (slot counts and prediction only, at the then-defaults): `cache.reserve_mib` 500 / 400 → 597 / 602 slots, all of the gain in layer 0 (Strata's leftover rule), decode Hot share +0.001; `prefill.chunk_tokens` 1,024 / 512 → 616 / 633 slots (15 per layer), +0.008 / +0.010, ≈ −0.45 ms predicted, under the plan's 1.0 ms for a chunk candidate (it costs prefill and a repro run). Neither was run; `cache.reserve_mib` stays 600 (no `engine_128k` grant).

Speed runs (decode per step; `total − engram` is the decode breakdown's `total_ms − engram_ms`). The last two rows ran after the rebase, on the branch squashed into `9debd38`, based on main `234214e`, with `cache.staging_mib` 1 and `ready.cache_slots` 595, on a quiet machine; the engine sits at another level there (decode ≈ 107–110 ms, `device_a_ms` ≈ 60.5–61, prefill ≈ 78 tok/s, the same in both):

| run | config | p50 ms | `total − engram` | `engram_ms` | `cold_ms` | `device_a_ms` | prefill tok/s | `hot_share` | decode Hot share (trace) | decode swaps per s |
|---|---|---|---|---|---|---|---|---|---|---|
| `20261112-232548-speed` | base-1, defaults | 122.02 | 119.99 | 2.64 | 45.47 | 69.51 | 86.28 | 0.0555 | 0.252 | 22.6 |
| `20261112-232939-speed` | base-2, defaults | 119.86 | 120.28 | 0.13 | 45.67 | 69.64 | 86.43 | 0.0555 | 0.251 | 23.0 |
| `20261112-233901-speed` | A: `decay` 0.5, `decay_tokens` 16, `max_inflight` 16 | 119.02 | 120.71 | 0.08 | 44.79 | 70.86 | 86.36 | 0.0576 | 0.324 (predicted 0.359) | 41.0 |
| `20261113-000149-speed` | B: `max_inflight` 32 | 117.30 | 117.62 | 1.41 | 42.78 | 69.83 | 81.96 | 0.0569 | 0.299 (0.314) | 22.4 |
| `20261113-003130-speed` | B again | 116.52 | 117.31 | 1.17 | 42.06 | 70.18 | 79.30 | 0.0574 | 0.315 | 22.7 |
| `20261113-005458-speed` | B, quiet machine | 116.29 | 117.07 | 1.42 | 41.81 | 70.24 | 86.71 | 0.0574 | 0.317 | 22.4 |
| `20261113-065433-speed` | at the tip: `--set placement.strata.max_inflight=8` | 109.96 | 110.35 | 0.03 | 45.02 | 60.49 | 77.61 | 0.0557 | 0.259 | 25.3 |
| `20261113-074616-speed` | at the tip: defaults (`max_inflight` 32) | 106.25 | 107.68 | 0.02 | 41.89 | 60.94 | 78.02 | 0.0573 | 0.310 | 23.8 |

- **A** raised the decode Hot share by 0.07 but saved only 0.7–0.9 ms of `cold_ms` (predicted 6.2): ≈ 0.04 ms per Cold pick removed against the fit's 0.245, and its 41 swaps per s cost 1.2 ms of `device_a_ms`, so its decode got slower. Two causes the model cannot see: the experts a fast decay keeps Hot are the ones the Cold Experts' pool reads most often, which partly stay in the CPU's L3 (`hostexp_bench`'s decode case reads above the DRAM ceiling), so they were the cheapest Cold picks; and twice the Promotion traffic on PCIe and the host's memory. Its Results came 1–4 ticks late (the write gate passes uploads only while a Cold job runs), where the model's queue had them in 1–2.
- **B** keeps the Promotion rate (22.4–22.7 per s) and lets a layer's swap start as soon as its candidate appears instead of waiting for a free place among 8: decode Hot share 0.30–0.32, `cold_ms` −2.8 to −3.8 ms (predicted −3.2 to −3.5), `total − engram` −2.4 to −3.2 ms, `device_a_ms` +0.2 to +0.6 ms. Its Results queue for 4–6 ticks (32 in flight at ≈ 53 per s).
- B's second run overlapped another worktree's Quickcheck (load up to 18; its prefill 79.3 tok/s is not a valid record); the third ran on a quiet machine (no other job; its own load). Prefill is independent of `max_inflight` (one tick per prompt, after its last chunk; the same 553 loads before it), as the third run's 86.71 tok/s shows.
- **Quality** of B (`20261113-005807-quality`, `max_inflight` 32): `default` KL **0.0834**, top-1 89.31 % (the base's latest 0.0902; bound 0.0922 and 0.107); `cpu-repro` unchanged (0.1044).
- **Decision rule** (`.cswd/issues/002-ENGINE/PERF/POLICY-TUNE/spec.md`, as the plan applies it): every B run has a lower p50, `total − engram` and `cold_ms` than both baselines and a higher `hot_share`; quality holds. Two guards miss by less than the runs' spread: `device_a_ms` at most 0.5 ms above the baselines' higher (70.14): 69.83, 70.18, 70.24; prefill within 5 % of the baselines' lower (≥ 81.97 tok/s): 81.96, 79.30 (not quiet), 86.71. The user took those two misses for noise, and `placement.strata.max_inflight` defaults to 32; the other constants keep Strata's values (A's fast decay doubled the Promotion traffic and lost).
- **At the tip** (the last two rows, and `20261113-074929-quality` at the defaults): `max_inflight` 32 against 8 gives `total − engram` −2.67 ms, `cold_ms` −3.13 ms, p50 −3.71 ms, `hot_share` 0.0557 → 0.0573 (decode 0.259 → 0.310), `device_a_ms` +0.45 ms and prefill 77.61 → 78.02 tok/s, so both guards hold here; quality `default` KL **0.08403**, top-1 88.81 % (bounds 0.0922 and 0.107). Its Results spread over 1–8 ticks (the baseline's 1–2).

## Hot Experts in Coded Form (004-IQUANTS/FINAL-BENCH)

2026-11-17, ttiom `e7bdf5f6eb` (`ttiom_dirty` false), tt-metal packages 670c211f1e, RelWithDebInfo (`default` preset). Both modes ran adjacent in every command, today's (`native`) first, each step passing this file's quiet rule (load1 < 16, io full avg60 < 5) before it started and again inside its one `device-run` hold, so nothing was rerun. The run directories and traces are kept in `/v/data2/tmp/iquants-final-bench/{runs,traces}`, not under `$TTIOM_DATA_DIR/eval/`.

**Pass rule** (`.cswd/issues/004-IQUANTS/spec.md` § Pass rule; the last column is `EARLY-RUN`'s first measurement):

| clause | `native` | `coded` | ratio / difference | threshold | result | `EARLY-RUN` (native → coded, ratio) |
|---|---|---|---|---|---|---|
| decode tok/s, median of 3 (`speed --runs 3`) | 9.753 | 10.050 | ×1.030 | ≥ ×0.90 | **pass** | 9.757 → 10.031, ×1.028 |
| prefill tok/s, median of 3 | 127.79 | 130.26 | ×1.019 | ≥ ×0.90 | **pass** | 127.86 → 130.16, ×1.018 |
| aggregate tok/s at 32 sessions (`batch-speed`) | 33.09 | 34.81 | ×1.052 | ≥ ×0.90 | **pass** | not measured |
| gain: `cache_slots` (1 session) | 596 | 824 | ×1.383 | ≥ ×1.25 | **pass** (589 → 817 at 32 sessions, ×1.387) | 596 → 824, ×1.383 |
| gain: `default` KL lower | 0.08506 | 0.07882 | −0.00624 | < −0.002 | **pass**, margin 0.0042 | 0.08450 → 0.08060, −0.00391 |
| quality floor: `default` KL | 0.08506 | 0.07882 | −0.00624 | ≤ today + 0.002 (0.08706) | **pass**, lower outright | pass, −0.00391 |

**Speed at 1 session** (`speed --runs 3`; the breakdown is the median-decode run's, ms per decode step and ms over the 8,192-id prompt's prefill):

| | native | coded |
|---|---|---|
| decode tok/s, median | 9.753 | 10.050 |
| prefill tok/s, median | 127.79 | 130.26 |
| decode ms p50 | 102.53 | 99.50 |
| `ready.cache_slots` | 596 | 824 |
| decode `total_ms` / `cold_ms` / `device_a_ms` / `dispatch_ms` | 103.58 / 41.49 / 56.15 / 0.43 | 100.83 / 36.66 / 57.61 / 0.45 |
| prefill `total_ms` / `cold_ms` / `device_a_ms` / `dispatch_ms` | 64,093 / 45,655 / 5,313 / 11,939 | 62,892 / 42,927 / 5,316 / **13,460** (+1,521) |

Native's first run prefilled at 95.90 tok/s cold; the median is unaffected.

**Quality** (`ttiom-eval quality`):

| | native `default` | coded `default` | native `cpu-repro` | coded `cpu-repro` |
|---|---|---|---|---|
| KL | 0.085060 | 0.078819 | 0.104070 | 0.104070 |
| top-1 | 88.89 % | **89.43 %** | 87.69 % | 87.69 % |
| PPL | 3.3224 | 3.2953 | 3.3518 | 3.3518 |

`cpu-repro` (all Cold) is identical to six digits in both modes.

**Batch** (`ttiom-eval batch-speed`):

| sessions | | aggregate tok/s | TTFT p50 / max s | `cache_slots` | Hot share |
|---|---|---|---|---|---|
| 1 | native | 10.13 | 2.949 / 2.949 | 596 | 33.5 % |
| 1 | coded | 10.50 (×1.037) | **3.076 / 3.076** | 824 | 42.3 % |
| 8 | native | 23.45 | 22.05 / 40.39 | 596 | 24.5 % |
| 8 | coded | 24.60 (×1.049) | 22.15 / 40.40 | 825 | 28.5 % |
| 32 | native | 33.09 | 90.84 / 190.35 | 589 | 24.9 % |
| 32 | coded | 34.81 (×1.052) | 90.22 / 189.66 | 817 | 29.8 % |

- **Run-to-run spread:** earlier `batch-speed` reports in `$TTIOM_DATA_DIR/eval/` give native 32-session aggregates of 33.39–33.44 and coded 35.67 (`CODED-BATCH`'s `20261117-151345-batch-speed`), so the 32-session ratio is ×1.052 here and ×1.07 across those reports.

**Time to first token at 1 session, first and warm requests** (`FINAL-BENCH`'s `experiments/ttft.py`: one engine at the defaults, prompt 0 first, then prompts 0–7 of `batch-prompts.json` twice, cut at 512 ids, `max_tokens` 1):

| prompt | native TTFT ms | coded TTFT ms | Δ |
|---|---|---|---|
| p0, 100 ids: 1st, 2nd, 3rd request | 2,954 / 2,901 / 3,367 | 3,066 / 3,009 / 3,465 | +112 / +108 / +98 |
| p5, 161 ids (×2) | 3,543 / 3,911 | 3,575 / 3,925 | +32 / +14 |
| 512 ids (12 requests), median | 5,289 | 5,276 | −13 |

- The gap holds on warm requests too. It is a fixed host dispatch cost per prefill chunk from `CodedHotExpertFfn`'s eagerly dispatched calls (p0's prefill `dispatch_ms` +131 / +130 / +97), paid back by Cold's saving at 512 ids and more.

**Promotions** (traced `speed` run, decode):

| | native | coded |
|---|---|---|
| Promotions completed per s of decode | 25.8 | **36.1** (×1.40) |
| per swap, median `read_ms` + `upload_ms` | 49.40 | **37.00** (−25 %) |
| MiB per swap | 24.61 | 17.93 |
| `queue_ms` per swap, median | 672.6 | **435.2** |

**Device time per Hot pick.** µs per layer (gate + up + down), and in brackets per Hot pick. Coded is `opbench 'mxfp4_matmul/*'`; today's `sparse_matmul` has no `opbench` entry, so its times and prototype A's are `.cswd/issues/004-IQUANTS/MXFP4-MATMUL`'s `mm bench … 20`, built against this checkout, in the same `device-run` session.

| shape | coded (`mxfp4_matmul`) | prototype A (mm bench) | today bfp4_b | today bfp8_b |
|---|---|---|---|---|
| decode scan, 1 of 20 active | 159.1 (159.1); `bl-slotlist-n1` 146.6 | 150.7 | 253.2 (253.2) | 280.2 (280.2) |
| decode scan, 2 of 20 | 242.5 (121.3); slot list 236.0 | 219.2 | 334.3 (167.2) | 381.9 (191.0) |
| decode scan, 8 of 20 | 653.1 (81.6); slot list 648.4 | 651.4 | 841.3 (105.2) | 1,026.4 (128.3) |
| prefill grouped Mg 128 × 8 (1,024 picks) | 1,622.6 (1.58) | 1,636.9 | 2,944.5 (2.88) | 3,804.1 (3.71) |
| prefill chunk, 2,048 rows (L39, 495 picks) | — (no opbench entry) | 2,412.9 (4.87) | 5,138.2 (10.38) | 6,643.1 (13.42) |

In the engine (`reproducible=true perf.sync_segments=true`, `scripts/overlap-gap`):

| | native | coded |
|---|---|---|
| decode Σ B_L per step (ms) | 23.74 | 26.22 |
| fit B_L = a + b · picks, layers 1–39 (ms) | 0.557 + 0.045 · p | 0.619 + 0.061 · p |
| prefill Σ B_L per chunk (ms) | 3,072 | 3,364 (+9.5 %) |
| prefill Σ B_L per Hot pick (µs, the Shared Expert included) | 113.9 | **93.2** |

- Coded B_L has a fixed part per decode layer about 62 µs higher than today's (the fit's a), hidden under Cold in every decode layer but layer 0. Per Hot pick it is lower in prefill.

**Notes.**
- Today's figures are from this same-build run (`default` KL 0.0851), not from earlier measurements on other builds.
- Equal Expert Cache bytes: under `cache.budget_mib` "auto", a replay of the slot rule (`budget.py`) finds one budget both modes share at 1, 8 and 32 sessions (overlaps 14,835–14,841, 14,842–14,854 and 14,694–14,708 MiB).
- Today's mode passes its tests on this build: `scripts/quickcheck` passed (96 tests), its device phase in 179 s of its 180 s budget, and the five `test/devexp/` entries (`devexp_device`, `devexp_long`, `devexp_model`, `devexp_full_a`, `devexp_full_b`) passed as their own jobs.

**Recommendation** (`FINAL-BENCH`'s):
- **Pass rule:** every clause passes, the 32-session aggregate included.
- **Default mode:** `coded` is not recommended as the default as it stands. The one measured case worse beyond its run-to-run spread is the time to first token at 1 session on prompts under about 160 ids, about +0.1 s (2,949 → 3,076 ms, +4.3 %, on batch-speed's 100-id prompt), from `CodedHotExpertFfn`'s prefill dispatch cost per chunk. Every other case is better: the 8-session case (×1.049), top-1 (88.89 → 89.43 %) and Promotion time per swap (49.4 → 37.0 ms).
- **Retiring today's mode:** not recommended now, only because the default is not; nothing else measured needs today's mode.
- `RETIRE-NATIVE` and `CODED-DEFAULT` were not captured. Accepting the TTFT, and with it the default and the retirement, is the user's decision.

## Engine on Host Cache slots (005-SSD-STREAMING/HOST-TIER/HOST-CUTOVER)

HOST-TIER's no-regression gate, A-B-B-A by hand on 2026-11-20, each build with its own `ttiom-eval`: the old build at `65a83da` (main before HOST-TIER's first part, ISTA shards mapped and locked) and this build at `b865b14` (built from the branch with two uncommitted comment edits, so `ttiom_dirty` true; the engine code is the branch tip's). IQ2_XS, default cap (171,798,691,840 B, `rlimit_memlock`), 1 drive (`nvme0n1`, depth 1). Every new-build run waits for `host_cache_loaded` (the fill: 149,091,778,560 B, 15,360 experts, 131–156 s) before its first request. Run directories under `$TTIOM_DATA_DIR/eval/hostcutover-<round>-<build>-<kind>-<time>`.

| round | build | speed: decode tok/s (median of 3) | prefill tok/s | `batch-speed` 32-Session aggregate | `quality` `default` KL | load (1-min) at start → end of the round |
|---|---|---|---|---|---|---|
| A1 | old | 9.943 | 129.26 | 32.67 | 0.08054 | 1.3 → 16.6 |
| B1 | new | 9.802 | 122.61 | 32.90 | 0.08019 | 16.6 → 17.8 |
| B2 | new | 8.952 | 124.49 | 31.20 | 0.08067 | 17.8 → 46.1 → 37.9 |
| A2 | old | 9.809 | 113.41 | 29.74 | 0.08040 | 37.9 → 18.5 |
| **mean new / old** | | **0.950** | 1.018 | 1.027 | +0.00004 | |

- Prefill, the 32-Session aggregate and KL pass (≥ 0.98×; KL ≤ old + 0.002); `ctest -R placement` passes with no golden changed. The table's decode, 0.950×, is not a valid record: other Workers' unlocked jobs ran beside B2 (1-min load up to 46), whose per-run decode was 9.83, 8.95 and 8.59 tok/s.
- **Decode, re-run** (Verification of Round 1, 2026-11-21; `speed --runs 3` per job, each job started at load < 8 and io full avg60 < 5, the second set holding the device and ram locks; old `65a83da`, new `6a3f606`; run directories `$TTIOM_DATA_DIR/eval/hostcutover-v-*`):

  | job | build | decode tok/s (median of 3) | prefill tok/s | per-run decode | notes |
  |---|---|---|---|---|---|
  | A1 | old | 9.949 | 116.70 | 10.07 / 9.83 / 9.95 | other Workers' busy loops in run 2 |
  | B1 | new | 9.824 | 129.95 | 9.72 / 9.82 / 9.90 | quiet |
  | B2 | new | 9.556 | 123.73 | 9.56 / 9.90 / 8.86 | runs 1 and 3 under other Workers' load (16–25) |
  | A2 | old | 9.917 | 120.04 | 9.92 / 9.95 / 9.92 | quiet |
  | A3 | old | 9.981 | 122.84 | 9.98 / 9.96 / 9.99 | quiet |
  | B3 | new | 9.836 | 130.36 | 9.80 / 9.84 / 9.95 | quiet |
  | B4 | new | 9.802 | 129.95 | 9.89 / 9.80 / 9.74 | quiet |
  | A4 | old | 9.434 | 99.38 | 9.43 / 9.08 / 9.71 | invalid: another Worker's 64 × `yes`, load 40–100 |
  | A5 | old | 9.979 | 129.15 | 9.97 / 9.98 / 10.06 | quiet, in place of A4 |

  The clean A-B-B-A (A3, B3, B4, A5): decode 9.819 / 9.980 = **0.984×** (pass, ≥ 0.98), prefill 130.16 / 125.99 = 1.033×. Over all 7 valid jobs, 0.986×. The margin is thin: the new build's quiet decode is about 1.4 % slower, with `cold_ms` per step 38.4–39.1 against 37.3–37.6 ms.
- Bits kept (`reproducible=true`, a 2,048-id generate of 64 tokens and a 257-id score): every `token` and `score` line equal to the old build's, both after `host_cache_loaded` and sent right after `ready` (the first token then came at 132 s, `host_cache_loaded` at 162 s: the prefill joined the fill's reads; its one 2,048-row chunk took ≈ 100 s, under `step_timeout_ms`).
- Cap honoured (one engine, `VmHWM` every 5 s): `VmHWM` 152,536,219,648–153,219,760,128 B against the ledger's `anonymous` 153,018,373,008 B (within 0.4 %), below the cap less the page-cache entries (170,717,691,840 B). The old build's `VmHWM` was 149,872,361,472 B.
- No shard mapping: `/proc/<pid>/maps` of a serving engine names none of the four shards (the old build's names all four).

## Offline miss path (005-SSD-STREAMING/HOST-TIER/OFFLINE-MISS/ENGINE-CAPS)

Measurements of the miss path (`docs/architecture.md` § 10.6) at caps below every record, 2026-11-21: one `ttiom-eval speed --runs 1 --set memory.cap_mib=<cap> --set placement.profile.read_only=true` each (8,192-id prompt in four 2,048-row chunks, 256 decode steps), IQ2_XS, 1 drive (`nvme0n1`, depth 1), the default fill (the hottest records per class that fit), timed after `host_cache_loaded`. Build: `bf392ca`'s engine (`ttiom_dirty` true from uncommitted test edits; its `src/`, `include/` and `app/` equal `92b5999`'s). `VmHWM` polled every 5 s from `/proc/<pid>/status`; the analysis script is `$TTIOM_TMP_DIR/offline-miss-engine-caps-read-eff.py`.

| cap | run directory (`$TTIOM_DATA_DIR/eval/`) | load (1-min) start → end, io full avg60 | engine wall | fill (`host_cache_loaded`) | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|---|
| 64 GiB | `offline-miss-engine-caps-64g-20261121-135530` | 13.4 → 30.8, 3.3 → 1.2 | 489 s | 6,423 experts, 62.3 GB, 68 s | 31.4 | 1.84 |
| 128 GiB | `offline-miss-engine-caps-128g-20261121-140518` | 14.7 → 20.1, 1.7 → 1.4 | 261 s | 13,485 experts, 130.9 GB, 121 s | 95.4 | 7.97 |

- **Decode read efficiency** (64 GiB, decode phase): 14,328 demand reads (56 per step) of 9,545,085 B on average; mean `read_ms` 7.23 ms against the drive's calibrated `record_latency_ms` 8.51 ms at that size (0.85×, bound 1.25×); mean `demand_queue_ms` 5.79 ms (reported, not bounded: a layer's reads queue on the one lane). Decode `stall_ms` 114.7 s of `cold_ms` 122.0 s: decode is bound by the reads (≈ 0.53 GB per step at ≈ 1.3 GB/s). At 128 GiB: 760 reads (3 per step), mean `read_ms` 7.79 ms (0.92× of 8.45 ms), mean `demand_queue_ms` 1.33 ms, decode `stall_ms` 6.4 s of `cold_ms` 15.8 s.
- **SSD bytes per decoded token** (the request's `ssd_*_bytes` ÷ 257 tokens, prefill included): 64 GiB demand 1,626 MB, promotion 70.5 MB, prefetch 0, fill 0 (the fill ended before the request); the decode phase alone reads 534 MB of demand per step (its `demand_bytes` ÷ 256), the prefill 281 GB in its 4 chunks. 128 GiB: demand 207 MB, promotion 68.3 MB per token; the decode phase 28 MB of demand per step, the prefill 46 GB.
- **Counters:** `final.stats` carries all eight fields; `hot_picks + host_picks + offline_picks = routed_picks` (64 GiB: 162,353 + 911,569 + 953,598 = 2,027,520; 128 GiB: 160,802 + 1,749,995 + 116,723); `stall_ms` ≤ `cold_ms` in every phase.
- **Cap honoured:** 64 GiB: `VmHWM` 65,866,293,248 B (last of 97 polls) ≤ cap − page-cache entries 67,638,476,736 B; the ledger's `anonymous` 66,270,966,672 B is 1.006× `VmHWM`; 14 entries, slots per class 2,602 / 956 / 1,294 / 695 / 479 / 169 / 347 (region 63,561,957,376 B). 128 GiB: `VmHWM` 134,461,018,112 B ≤ 136,357,953,472 B; `anonymous` 134,863,713,168 B, 1.003×; slots 5,386 / 2,046 / 2,695 / 1,386 / 1,026 / 370 / 695 (region 132,154,703,872 B).
- Other Workers' jobs raised the load during the 64 GiB run (to 30.8 at its end); its decode is read-bound, so the figures above are service times of the reads, not CPU-bound timings.

### No-regression gate

HOST-TIER's gate re-run over the three OFFLINE-MISS parts, A-B-B-A by hand on 2026-11-21, each build with its own `ttiom-eval` inside an outer `scripts/device-run --wait 1800` (batch-speed's engines take the locks themselves): the old build `65a83da` (main before HOST-TIER's first part) and this build `91c049b` (`ttiom_dirty` false), default cap (`rlimit_memlock`), every job started under the quiet rule. Run directories `$TTIOM_DATA_DIR/eval/offline-miss-engine-caps-<round>-<build>-<kind>-<time>`. Pre-gate pair (`speed --runs 1`): old 9.95, new 9.75 decode tok/s (0.980×, above the 0.97 diagnosis line).

| round | build | speed: decode tok/s (median of 3) | prefill tok/s | `batch-speed` 32-Session aggregate | `quality` `default` KL | 1-min load at the jobs' starts → ends |
|---|---|---|---|---|---|---|
| A1 | old | 9.985 | 130.13 | (26.10: invalid, load to 25) | 0.08046 | 3.4 → 14.5; 10.4 → 20.8; 15.4 → 25.0 |
| B1 | new | 9.828 | 129.58 | 34.10 | 0.08168 | 14.9 → 15.6; 2.9 → 56.1; 15.4 → 16.1 |
| B2 | new | 9.884 | 130.56 | 32.54 | 0.08162 | 11.8 → 11.8; 1.2 → 13.5; 1.3 → 16.3 |
| A2 | old | (6.99: invalid, load to 37) | (84.53) | 33.25 | 0.08097 | 12.2 → 37.4; 13.9 → 36.6; 14.8 → 16.0 |
| A3 | old | 9.970 | 129.80 | 32.80 | | 12.8 → 14.6; 1.4 → 22.2 |
| B3 | new | 9.790 | 129.40 | | | 2.2 → 12.2 |
| **new / old** (B1, B2 against A1, A3; batch A2, A3) | | **0.988×** | 1.001× | 1.009× | +0.0009 | |

- Every clause passes: decode, prefill and the 32-Session aggregate ≥ 0.98×, KL ≤ old + 0.002; `test/placement`'s goldens pass unchanged in the Quickcheck. A1's batch-speed and A2's speed ran under other Workers' load (1-min load 25 and 37) and were re-run quiet as A3; B3, an extra new-build speed job, gives 0.986× over all three new runs. I/O pressure (`full avg60`) was under 5 at every job's start (0.0–16.0 at the ends, the runs' own reads).
- Bits kept (`reproducible=true`, `placement.profile.read_only=true`, the speed prompt's first 2,048 ids as a 64-token greedy generate with `ignore_eos`, then a 257-id score, sent right after the start, so the new build's prefill joined its fill): all 64 `token` and 256 `score` lines equal to the old build's (stdin `$TTIOM_TMP_DIR/offline-miss-engine-caps-bits.jsonl`, compared by `offline-miss-engine-caps-bits-compare.py`).

### MXFP4 at 64 GB (005-SSD-STREAMING/HOST-TIER/MXFP4-KERNEL)

The Epic's "bigger than VRAM + RAM" case: the 289 GB Coded Pack served with `host.form` mxfp4 at a 64 GiB cap, 2026-11-22, ttiom `748bccb` (`ttiom_dirty` false), tt-metal `670c211f1e`, `build/ttiom` from `default`, Model Directory `ds-41-flash-1017-pack2` on `/v/data1` alone (`nvme0n1`, depth 1), 1 Session, no Replicas. Each run: `ttiom-eval <kind> --config <c> [--cold]` with `{"host": {"form": "mxfp4"}, "memory": {"cap_mib": 65536}, "placement": {"profile": {"read_only": true}}}`, inside one outer `scripts/device-run --device --ram --wait 1800`, `VmHWM` and the ISTA shards in `/proc/<pid>/maps` polled every 5 s; the harness is `$TTIOM_TMP_DIR/mxfp4-kernel-{leg.sh,vmhwm.sh,read-eff.py,config.json}`. Ledger: one class of 3,377 slots of 18,800,640 B (region 63,489,761,280 B, reserve floor 17), `host_form_scratch` 77,846,016 B; the fill took the 3,360 hottest records.

| run | run directory (`$TTIOM_DATA_DIR/eval/`) | 1-min load start → end, io full avg60 | wall (device hold) | startup (`ready`) | fill | prefill (4 × 2,048 rows) | decode, 256 steps |
|---|---|---|---|---|---|---|---|
| speed 1 | `mxfp4-kernel-speed64-20261122-061627` | 2.2 → **19.4** (not quiet at the end), 4.0 → 3.5 | 1,033 s (17.2 min) | 16.4 s | 3,360 experts, 63.2 GB, 66.2 s | 525.4 s, 15.6 tok/s | 424.2 s, 1.66 s per token (p50 1.58 s) |
| speed 2 (`--cold`, the re-run) | `mxfp4-kernel-speed64-r2-20261122-063652` | 2.4 → **21.6** (not quiet at the end), 4.5 → 3.3 | 1,026 s (17.1 min) | 16.5 s | 3,360 experts, 63.2 GB, 66.9 s | 517.2 s, 15.8 tok/s | 424.6 s, 1.66 s per token (p50 1.57 s) |
| quality (`--configs default --cold`) | `mxfp4-kernel-quality64-20261122-070024` | 9.9 → **18.5** (not quiet at the end), 0.2 → 4.5 | 79.0 min of engine (81.1 min device hold with the 2.0 min gate wait) | 17.0 s | 3,360 experts, 63.2 GB, 66.5 s | EVAL `default`: 4,995 positions (≈ 313 windows of 16 rows), ≈ 15 s per window, ≈ 6.5 TB read | |

**Quality:** KL **0.02570** on EVAL `default` (bound ≤ 0.0788; p99 0.306), top-1 94.11 %, PPL 3.172 (Teacher 3.157), with no lossy option; per segment KL 0.021–0.028. The IQ2_XS default gives ≈ 0.082 (§ No-regression gate): MXFP4 is the lossless Cold form, so the remaining KL is the Hot Experts' and the dense path's. The run's `VmHWM` was 65,734,094,848 B (last of 944 polls), and no poll found an ISTA shard mapped.

- **Quiet rule:** every run started quiet (load1 < 16, io full avg60 < 5); another session's jobs raised the load during each, so speed 1 was re-run once (speed 2), which the load broke again. Both are recorded. Both are read-bound (below), and they agree within 2 %.
- **Per phase** (speed 1; speed 2 in parentheses where it differs):

  | phase | picks Hot / Host Cache / Offline | SSD demand | Promotion | prefetch | fill | stall ms | demand reads, mean `read_ms`, mean queue ms |
  |---|---|---|---|---|---|---|---|
  | prefill | 7.1 / 20.2 / 72.8 % (139,209 / 396,468 / 1,430,403) | 755.4 GB, 92.2 MB per prompt token | 0 | 0 | 0 | 503.9 s of `cold_ms` 504.7 s (496.5 s) | 40,179; 12.86 ms (12.66); 123.3 ms |
  | decode | 37.7 / 16.2 / 46.2 % (38.4 / 16.3 / 45.4 %) | 2,082 MB per token (2,047) | 71.8 MB per token (70.2) | 0 | 0 | 1,583 ms per step (1,578) | 28,355 (27,868), 111 per step; 13.96 ms (14.01); 17.9 ms (17.6) |

  The fill's 63.2 GB ended before the request (`ssd_fill_bytes` 0 in both phases).
- **Decode read efficiency:** mean `read_ms` 13.96 ms against the drive's calibrated `record_latency_ms` 14.60 ms at 18,800,640 B (0.96×). Queue time is reported, not bounded: a layer's reads queue on the one lane, and in prefill a layer's ≈ 250 reads queue behind each other (123 ms mean).
- **Read-bound:** decode `stall_ms` is 99 % of `cold_ms` and the drive delivers ≈ 1.31 GB/s (2.08 GB in 1.66 s per token); prefill likewise (755 GB in 504 s of Cold wait, 1.50 GB/s of 18.8 MB reads with the waves' reads in flight). Each 2,048-row chunk is one backend call of ≈ 130 s, over `step_timeout_ms`' 120 s: the leased demand reads' progress marks (`MoeStep::wait_cold`, this Issue) kept the watchdog from ending it.
- **Cap honoured** (speed 1; speed 2 the same within 2 MB): `VmHWM` 65,811,656,704 B (last of 205 polls) ≤ cap − page-cache entries 67,638,476,736 B (margin 1.70 GiB); the ledger's `anonymous` 66,276,616,592 B is 1.007× `VmHWM`; 14 entries, one class of 3,377 slots.
- **No shard mapping:** every poll of both speed runs (205 and 204, from the engine's start to its exit) found no ISTA shard in `/proc/<pid>/maps`; `ready` came, so the Model Directory opened with its four shards listed in the manifest.
- **Device hold:** each run is one outer `device-run` job, alone on the device (the lock serialised it with the other Workers' jobs): 17.1–17.2 min per speed run, 81.1 min for the quality run. Like `engine_128k`, these are one-off measurements over the 22.5-min device-hold limit for tests (HOST-TIER spec § Tests and runs), not tests.
- **Estimate** (`.cswd/issues/005-SSD-STREAMING/HOST-TIER/MXFP4-KERNEL/research/estimate.md`, calibrated on OFFLINE-MISS's IQ2_XS runs) beside the measurement:

  | | estimate (raw → calibrated) | measured (speed 1) |
  |---|---|---|
  | fill | 3,360 records, 63.2 GB, ≈ 69 s | 3,360 records, 63.2 GB, 66.2 s |
  | prefill | 899 → 737 GB, 686 → 563 s | 755 GB, 525 s |
  | decode | 2.48 → 1.79 GB per token, 485 → 349 s | 2.08 GB per token, 424 s |
  | Promotions | ≈ 70 MB per token | 71.8 MB per token |
  | speed total | ≈ 22 → 17 min | 17.2 min |
  | quality total | ≈ 2.4 h → 57 min, 4.3–11.3 TB | 79 min, ≈ 6.5 TB |

  The calibration (0.72 for decode, 0.82 for prefill, 0.38 for score windows, from IQ2_XS) under-predicts MXFP4's misses: more experts stay Offline at 3,377 slots of 18.8 MB than at IQ2_XS's 6,542 slots of 9–11 MB.

### Promotions from RAM (005-SSD-STREAMING/HOST-TIER/PROMOTE-FROM-RAM)

MXFP4 at the default cap (`rlimit_memlock`, 160 GiB), 2026-11-22: one `ttiom-eval speed --runs 1 --cold` with `{"host": {"form": "mxfp4"}, "placement": {"profile": {"read_only": true}}, "log": {"level": "debug"}}`, ttiom `5dd4887` (`ttiom_dirty` false), tt-metal `670c211f1e`, `build/ttiom` from `default`, Model Directory on `/v/data1` alone (`nvme0n1`, depth 1), 1 Session, inside one outer `scripts/device-run --device --ram --wait 1800 --timeout 1800`. Run directory `$TTIOM_DATA_DIR/eval/promote-from-ram-default-20261122-105033`; the harness and the check are `$TTIOM_TMP_DIR/promote-from-ram-{leg.sh,vmhwm.sh,config.json,check.py}`. Ledger: one class of 8,849 slots of 18,800,640 B; the fill took 8,832 records (166.0 GB, 155 s), 784 initial Hot loads.

- **Load:** 1-min load 2.3 at the start, 15.5 at the end (MATRIX's jobs shared the machine); io full avg60 4.5 → 2.9. Engine wall 10.4 min (device hold 10.4 min after a 72 s lock wait).
- **Promotions** (the request's 964 Results, every one with its `promotion` diag): 964 done, 0 failed, 0 cancelled; 837 (86.8 %) had a landed Host copy and were uploaded from it (`source` `host`), 127 were read from the Coded Pack. `final.stats.promotions_from_host` 837; `promotions` 1,748 = the 964 + the 784 initial loads, whose Results the request's first begin commits.
- **SSD bytes:** the reader's Promotion class read 2,387,681,280 B = 127 × 18,800,640 B, exactly the done `ssd` Promotions (both bounds of the AC coincide: no Promotion was left without a Result, so no last-tick boundary effect); the 837 copies added 0 B. 9.3 MB per decoded token instead of ≈ 70 MB at 64 GiB.
- **Duplicates:** every done Promotion with a copy has `duplicate` true after its begin; of the 127 `ssd` ones, 1 had a Host slot (flagged), the rest none.
- **Decode:** 633.8 ms per step (1.58 tok/s), prefill 29.1 tok/s (4 × 2,048 rows, 282 s); both read-bound (decode `stall_ms` 136.1 s of `cold_ms` 146.3 s, 741 MB of demand reads per step). MXFP4-KERNEL recorded only the 64 GiB cap (1.66 s per step), so there is no figure at this cap to compare with.
- `VmHWM` 168,688,648,192 B (last of 123 polls), no ISTA shard mapped.

### Replicas (005-SSD-STREAMING/HOST-TIER/REPLICAS)

The Replica copies of the Model Directory's packs (`reader.replica_dirs`, `docs/engine.md` § Configuration keys) on this machine; `.cswd/machine.env` gives the list as `TTIOM_REPLICA_DIRS` (`--set reader.replica_dirs="$TTIOM_REPLICA_DIRS"`). Depth, rate and latency are the drives' `.ttiom-reader-calibration.json` entries: nvme1n1's of 2026-11-22, nvme0n1's and nvme2n1's of 2026-11-23 (below). Three copies of the Coded Pack, two of the Host Pack.

| disk | model | mount | directory | packs | depth | calibrated rate | latency at 18,800,640 B |
|---|---|---|---|---|---|---|---|
| nvme0n1 | INTEL SSDPEKNW020T8 (660p) | `/v/data1` | `/v/data1/models/ds-41-flash-1017-pack2` (the Model Directory; also `engram.gguf`) | coded, host | 1 | 1,285,963,776 B/s | 14.65 ms |
| nvme1n1 | WD Green SN3000 2TB | `/` | `/data/models/ds-41-flash-1017-pack2-replica` | coded, host | 1 | 4,339,187,712 B/s | 4.32 ms |
| nvme2n1 | INTEL SSDPEKNW020T8 (660p) | `/v/data2` | `/v/data2/models/ds-41-flash-1017-pack2-replica` (shares the disk with `TTIOM_TMP_DIR`) | coded | 1 | 1,323,565,056 B/s | 14.25 ms |

**Copy** (005-SSD-STREAMING/HOST-TIER/REPLICAS/SETUP), 2026-11-22, 22:17:23–23:01:18 CET, by `$TTIOM_TMP_DIR/replicas-setup-copy.sh` (log `replicas-setup-copy.log` beside it): `df` avail on `/` before 1,061,802,807,296 B (≥ the 472,262,901,760 B asked), after 610,407,550,976 B. One `dd bs=64M iflag=direct oflag=direct conv=fsync` per file, both exit 0, sizes equal to the sources', then mode 0444; 437,903,163,392 B written, nothing deleted or moved.

- `coded-pack.gguf` 288,794,607,616 B: 22:17:23–22:48:44, 1,880.9 s, 153.5 MB/s.
- `host-pack.gguf` 149,108,555,776 B: 22:48:44–23:01:18, 754.7 s, 197.5 MB/s.
- Write-bound on the SN3000 (QLC past its SLC cache, and hot): ≈ 450 MB/s for the first seconds, then 60–200 MB/s. Controller `temp2` 74.85 °C at the start, at or above the drive's 89.85 °C `temp1_max` from ≈ 22:27 on, peak 92.85 °C; the composite `temp1` 58.85 → peak 77.85 °C.
- Load: 1-minute load 0.06 and io full avg60 0.00 at the start; the copy itself kept io full avg60 at 65–80. This Issue's focused host builds and tests ran 22:18–22:27 (load up to ≈ 68 while compiling); no Quickcheck, device test or measurement ran in this checkout during the copy. Other Workers' Quickcheck runs overlapping the copy and the verify (22:17:23–23:06:04) are repeated, not captured.

**Verify:** `ttiom-convert verify --replica /data/models/ds-41-flash-1017-pack2-replica`, 23:04:20–23:06:04, exit 0: `2 files, 61440 tensors, 437.838 GB in 96.2 s (4.55 GB/s)`, 104 s with startup. Load 0.06, io full avg60 4.0 at its start (the copy's tail); `temp2` 82.85 → 96.85 °C.

**Calibration** after 15 min idle past the verify (23:21:41–23:24:13, 152 s): `scripts/device-run --device --ram --wait 1800 --timeout 1800 -- build/ttiom --calibrate-reader --model-dir "$TTIOM_MODEL_DIR" --set reader.replica_dirs='["/data/models/ds-41-flash-1017-pack2-replica"]'`, ttiom at this Issue's branch (`5165db0`, built from `default`), 5 s per point. Before: load 0.15, io full avg60 0.00, `temp1`/`temp2` 60.85/75.85 °C; after: load 6.35, io full avg60 60.5 (the sweep's own reads: nvme0n1 read 94.7 GB and nvme1n1 340.2 GB during the run), 70.85/90.85 °C. GB/s, p50/p99 ms:

| drive, size | QD 1 | QD 2 | QD 4 | QD 8 | QD 16 |
|---|---|---|---|---|---|
| nvme1n1, 18,800,640 B | **4.34** (4.3/4.6) | 4.61 (8.1/10.4) | 4.63 (16.2/22.4) | 4.63 (32.3/40.5) | 4.57 (61.5/104.3) |
| nvme1n1, 9,125,888 B | 4.11 (2.2/2.4) | 4.52 (4.0/5.3) | 4.62 (7.9/12.1) | 4.61 (15.6/24.0) | 4.59 (31.4/41.2) |
| nvme1n1, 11,337,728 B | 4.19 (2.7/2.9) | 4.56 (5.0/6.4) | 4.64 (9.8/14.4) | 4.61 (19.3/28.7) | 4.56 (39.2/55.1) |
| nvme0n1, 18,800,640 B | **1.29** (14.6/18.7) | 1.38 (27.0/36.9) | 1.38 (53.8/73.2) | 1.27 (118.9/187.3) | 1.23 (235.3/493.1) |
| nvme0n1, 9,125,888 B | 1.12 (8.1/10.8) | 1.19 (15.2/20.8) | 1.25 (29.1/44.0) | 1.24 (58.8/82.9) | 1.18 (117.8/243.3) |
| nvme0n1, 11,337,728 B | 1.19 (9.5/12.7) | 1.25 (18.1/24.9) | 1.29 (35.1/46.7) | 1.23 (71.2/124.1) | 1.17 (153.4/289.5) |

- **nvme1n1:** depth 1 (4.34 GB/s ≥ 90 % of the 4.63 GB/s peak at QD 4), rate 4,339,187,712 B/s; latencies 2.22, 2.70 and 4.32 ms at 9,125,888, 11,337,728 and 18,800,640 B. Written to `/data/models/ds-41-flash-1017-pack2-replica/.ttiom-reader-calibration.json`. No throttling showed in the points (QD 2–16 within 1 % of each other) though `temp2` ended at 90.85 °C.
- **nvme0n1** was swept again (the calibration sweeps every used drive) and its entry in the Model Directory's file replaced: depth 1 → 1, rate 1,278,443,520 → 1,289,723,904 B/s (+0.9 %), latencies 8.28/9.48/14.60 → 8.10/9.46/14.59 ms. The old file is kept as `$TTIOM_TMP_DIR/replicas-setup-calibration-before.json`.
- **Start check:** `build/ttiom --set reader.replica_dirs="$TTIOM_REPLICA_DIRS" --set placement.profile.read_only=true` under `scripts/device-run --device --ram`, EOF after `ready` (startup 16.9 s), exit 0, no `reader_uncalibrated`. Its `reader` diag: nvme0n1 (depth 1, `rate_bps` 1,289,723,904, coded and host, `engram` true) and nvme1n1 (depth 1, `rate_bps` 4,339,187,712, coded and host from the Replica directory), `choice` `expected`.

**Third copy** (005-SSD-STREAMING/HOST-TIER/REPLICAS/THIRD-COPY), 2026-11-23: the Coded Pack on `/v/data2` (nvme2n1), by SETUP's method and script unchanged, ttiom `4fc5ea4` (`build/ttiom` from `default`, clean). Logs are `$TTIOM_TMP_DIR/replicas-third-copy-{copy,verify}.log` and `replicas-third-copy-calibrate.{state,out,err}`; the run scripts are `$TTIOM_TMP_DIR/replicas-third-copy-*`.

- **Free space:** `df -B1 --output=avail /v/data2` 603,207,303,168 B at 05:38 (the user had freed it; this Issue deleted or moved nothing on any disk), 603,205,582,848 B in the copy script's own check just before the `dd` (≥ the 323,154,345,984 B asked: the pack plus 32 GiB for `TTIOM_TMP_DIR`), 316,858,236,928 B after.
- **Copy:** `TEMP_GLOB='/sys/class/nvme/nvme2/hwmon*/temp*_input' replicas-setup-copy.sh /v/data2/models/ds-41-flash-1017-pack2-replica 323154345984 coded-pack.gguf`, started after a 360 s wait for the quiet rule (load1 15.49, io full avg60 1.85). One `dd bs=64M iflag=direct oflag=direct conv=fsync`, 05:49:54–06:22:14 CET, 1,940.1 s, 148.8 MB/s, exit 0; size 288,794,607,616 B equal to the source's, then mode 0444. ≈ 550 MB/s for the first 20 s, 243 MB/s mean after 2 min, falling steadily to 148 MB/s (the 660p's QLC past its SLC cache). Composite `temp1` 48.85 → peak 58.85 °C (`temp1_max` 76.85 °C). Other Workers' Quickcheck runs overlapping the copy and the verify (05:49:54–06:46:19) are repeated, not captured; this checkout ran none then.
- **Written:** SETUP 437,903,163,392 B + this copy 288,794,607,616 B = 726,697,771,008 B (726.7 GB, ≤ 0.73 TB).
- **Verify:** `ttiom-convert verify --model-dir "$TTIOM_MODEL_DIR" --replica /v/data2/models/ds-41-flash-1017-pack2-replica`, 06:42:12–06:46:19 (after a 1,180 s quiet wait; start load1 11.93, io full avg60 1.81), exit 0: `1 files, 46080 tensors, 288.778 GB in 233.7 s (1.24 GB/s)`, 247 s with the fresh venv's setup.
- **Calibration** after 15 min idle past the verify (nvme2n1 then wrote 0 MB/s, so no further wait) and a 461 s quiet wait: `scripts/device-run --device --ram --wait 1800 --timeout 1800 -- build/ttiom --calibrate-reader --model-dir "$TTIOM_MODEL_DIR" --set reader.replica_dirs='["/v/data2/models/ds-41-flash-1017-pack2-replica"]'`, 07:10:00–07:15:36 (336 s, 184 s of it waiting for `device.lock`), 5 s per point, exit 0. Before: load1 15.96, io full avg60 2.63, `temp1` nvme0/nvme2 51.85/51.85 °C; after: load1 7.25, io full avg60 55.3 (the sweep's reads: nvme0n1 186.1 GB including other sessions' reads, nvme2n1 95.0 GB, nvme1n1 0.2 GB), 48.85/53.85 °C. GB/s, p50/p99 ms:

  | drive, size | QD 1 | QD 2 | QD 4 | QD 8 | QD 16 |
  |---|---|---|---|---|---|
  | nvme2n1, 18,800,640 B | **1.32** (14.3/18.7) | 1.38 (27.1/36.7) | 1.35 (54.3/81.2) | 1.26 (117.7/201.9) | 1.22 (238.5/447.8) |
  | nvme2n1, 9,125,888 B | 1.11 (8.3/10.9) | 1.21 (14.8/23.0) | 1.24 (29.2/42.6) | 1.24 (54.6/92.5) | 1.18 (118.6/235.5) |
  | nvme2n1, 11,337,728 B | 1.18 (9.6/12.3) | 1.27 (17.8/26.3) | 1.30 (34.6/48.0) | 1.27 (69.6/114.2) | 1.20 (148.2/277.7) |
  | nvme0n1, 18,800,640 B | **1.29** (14.7/18.4) | 1.37 (27.2/38.8) | 1.36 (54.7/73.4) | 1.31 (111.7/187.6) | 1.18 (250.6/423.5) |
  | nvme0n1, 9,125,888 B | 1.11 (8.2/10.9) | 1.20 (15.1/22.2) | 1.25 (29.3/43.9) | 1.22 (58.2/87.2) | 1.16 (126.5/222.1) |
  | nvme0n1, 11,337,728 B | 1.17 (9.7/13.2) | 1.27 (17.8/24.6) | 1.29 (35.0/50.9) | 1.27 (71.6/106.7) | 1.24 (145.2/277.3) |

  - **nvme2n1:** depth 1 (1.32 GB/s ≥ 90 % of the 1.38 GB/s peak at QD 2), rate 1,323,565,056 B/s, 2.9 % above nvme0n1's (the same model; within the 15 % expected); latencies 8.25, 9.63 and 14.25 ms at 9,125,888, 11,337,728 and 18,800,640 B. Written to `/v/data2/models/ds-41-flash-1017-pack2-replica/.ttiom-reader-calibration.json`.
  - **nvme0n1** was swept again and its Model Directory entry replaced: depth 1 → 1, rate 1,289,723,904 → 1,285,963,776 B/s (−0.3 %), latencies 8.10/9.46/14.59 → 8.17/9.65/14.65 ms; the old file is kept as `$TTIOM_TMP_DIR/replicas-third-copy-calibration-before.json`. nvme1n1 was not swept (not in this call's `reader.replica_dirs`); its entry stays.
- **`.cswd/machine.env`:** `TTIOM_REPLICA_DIRS='["/data/models/ds-41-flash-1017-pack2-replica","/v/data2/models/ds-41-flash-1017-pack2-replica"]'`.

**Split demand reads** (005-SSD-STREAMING/HOST-TIER/REPLICAS/DEMAND-SPLIT), 2026-11-23: measured, not adopted. With `reader.demand_split` k ≥ 2 a demand read of ≥ 2 × 4 MiB was cut into min(k, copies, ⌊size ÷ 4 MiB⌋) parts on distinct drives, sized by rate, each ≥ 4 MiB (the code: branch `canceled/replicas-split-demand`, tip `daa5a37`). Gate: `uv run --project python ttiom-eval abba --kind speed --rounds 1 --cap-gib 64 --set reader.replica_dirs='["/data/models/ds-41-flash-1017-pack2-replica"]' --set placement.profile.read_only=true --a reader.demand_split=1 --b reader.demand_split=2 --timeout 1800`, IQ2_XS, 1 Session, cold cache, both arms on that build (`daa5a37`, clean). Pass was B̄ ≤ 0.85 × Ā on the decode `demand_ms_p50` (queue + service, the median of the reads' latencies). Metrics: `$TTIOM_TMP_DIR/replicas-demand-split-metrics.py <out>`; reports `$TTIOM_DATA_DIR/eval/replicas-demand-split-round{1-20261123-005340,2-20261123-012209}`.

Round 2, the decided one (decode; queue and read ms are means per read; hold from `memory.tsv`; every run dir 0.1 MiB, every `cap_honoured` true, every `reader` diag with the Host Pack on nvme0n1 and nvme1n1):

| run | `demand_split` | `demand_ms_p50` | reads | queue ms | read ms | decode tok/s | demand bytes nvme0n1 / nvme1n1 | hold | load1 start → end |
|---|---|---|---|---|---|---|---|---|---|
| r1-1-A | 1 | 3.256 | 13,800 | 1.52 | 2.65 | 4.66 | 4.15 / 127.6 GB (3 / 97 %) | 3.1 min | 1.85 → 20.27 |
| r1-2-B | 2 | 5.844 | 13,754 | 1.01 | 5.57 | 3.47 | 57.7 / 73.6 GB (44 / 56 %) | 4.0 min | 3.22 → 17.94 |
| r1-3-B | 2 | 5.844 | 13,754 | 1.01 | 5.59 | 3.47 | 57.7 / 73.6 GB (44 / 56 %) | 4.0 min | 10.87 → 16.20 |
| r1-4-A | 1 | 3.118 | 13,655 | 1.47 | 2.59 | 4.85 | 3.98 / 126.3 GB (3 / 97 %) | 3.0 min | 9.81 → 16.35 |

- **Outcome:** Ā 3.187 ms, B̄ 5.844 ms, B̄ ÷ Ā 1.834: fail. Round 1 (00:53–01:21) agreed: Ā 3.293 (3.400, 3.186), B̄ 5.844 (5.844, 5.844), 1.774; decode 4.60/4.82 tok/s in A, 3.47/3.43 in B. abba's decode tok/s gain −25.8 % (noise 3.7 %), prefill −28.4 %.
- **Load:** indicative. Every end load1 of both rounds was ≥ 16 (round 1 up to 24.74, round 2 up to 20.27; io full avg60 ≤ 3.6 at every end), so the round was re-run once and decided on the quieter round 2. Every start passed the quiet gate (load1 < 16, io full avg60 < 5), after 30–390 s waits for other sessions' Quickchecks; the end values are read right after the engine's exit, so they include the engine's own decode load. The two B runs of each round were byte-identical in their reads, and the effect (+2.66 ms, +83 %) is ≈ 19 × the spread of the two A runs (0.14 ms).
- **Why:** the prediction (`DEMAND-SPLIT/research/prediction.md`) held. nvme0n1 (1.29 GB/s) is 3.4 × slower than nvme1n1 (4.34 GB/s); arm A's expected choice gave it 3 % of the demand bytes (the prediction had assumed its rate share, ≈ 23 %), while every IQ2_XS record (≥ 9,125,888 B) splits and the 4 MiB floor gives nvme0n1 44 % (predicted ≈ 42 %). A split read ends with its slow part, ≈ 5.1 ms for 4 MiB on nvme0n1 against ≈ 2.5 ms for the whole record on nvme1n1, so the mean read ms doubled (2.6 → 5.6) while the queue ms fell by a third (1.5 → 1.0).

**Tier independence across drives** (005-SSD-STREAMING/HOST-TIER/REPLICAS/THIRD-COPY), 2026-11-23, ttiom `4fc5ea4` (`default`, clean): the same request served from one drive (A) and from three Coded Pack copies (B) gives the same bits. Input `$TTIOM_TMP_DIR/replicas-third-copy-bits.jsonl`: a `generate` of the speed prompt's first 1,024 ids (`temperature` 0, `max_tokens` 256, `ignore_eos` true), then a `score` of its first 257 ids (256 positions). Each job: `scripts/device-run --device --ram --wait 1800 --timeout 1800 -- build/ttiom --set reproducible=true --set host.form=mxfp4 --set memory.cap_mib=65536 --set placement.profile.read_only=true --set reader.replica_dirs=<dirs> < bits.jsonl`, A with `[]`, B with `"$TTIOM_REPLICA_DIRS"` (the `/` and `/v/data2` directories; `choice` `expected`); the harness is `$TTIOM_TMP_DIR/replicas-third-copy-{bits.sh,io.sh}` (`/proc/<pid>/io` `write_bytes` polled every 5 s), the outputs `replicas-third-copy-bits-{a,b}.{out,err}` beside it.

| job | start (load1, io full avg60) → end | device hold | written (last `write_bytes` poll + stdout + stderr) | demand bytes nvme0n1 / nvme1n1 / nvme2n1 (generate; score) |
|---|---|---|---|---|
| A, one drive | 07:18:02 (14.88, 4.97) → 07:37:00 (16.76, 4.77) | 1,138 s (19.0 min; lock after 0 s) | 4,460,544 + 498,313 + 12,726 B = 4.97 MB | 1,015.2 GB / – / – (100 %); 376.2 GB / – / – |
| B, three copies | 07:37:20 (12.22, 3.42) → 07:42:56 (17.92, 3.03) | 331 s (5.5 min; 336 s with a 5 s lock wait) | 4,358,144 + 498,100 + 13,412 B = 4.87 MB | 32.8 / 750.7 / 231.8 GB (3.2 / 73.9 / 22.8 %); 68.8 / 232.2 / 75.5 GB (18.3 / 61.7 / 20.1 %) |

- **Bits:** `python3 -I $TTIOM_TMP_DIR/offline-miss-engine-caps-bits-compare.py A.out B.out` prints `tokens 256 256 equal` and `scores 256 256 equal`: every `token` line's `token`, and every `score` line's `pos`, `target`, `logp`, `argmax`, `logp_argmax`, `logp_eos` and `top`, are equal. Its last line says `BITS FAIL` only because the script (used unchanged) hard-codes 64 tokens for OFFLINE-MISS's input.
- **B's reader:** no `reader_uncalibrated`; the `reader` diag lists nvme0n1 (depth 1, `rate_bps` 1,285,963,776, coded and host), nvme1n1 (depth 1, 4,339,187,712, coded and host from `/data/…-replica`) and nvme2n1 (depth 1, 1,323,565,056, coded from `/v/data2/…-replica`). `final.stats.drives` has demand bytes > 0 on all three for both requests; Reproducible Mode made no Promotions (0 B in every drive's `promotion`).
- Both jobs read the same work within 0.03 % (1,391.4 vs 1,391.8 GB of demand reads); B ran 3.4 × shorter (decode 0.39 → 1.22 tok/s, prefill 9.6 → 42.7 tok/s). Each started quiet (load1 < 16, io full avg60 < 5, after a 120 s and a 20 s wait) and held the device ≤ 22.5 min; the end loads ≥ 16 came from other sessions' jobs and the engine's own decode.

**Round robin** (THIRD-COPY), 2026-11-23, for the record: `reader.replica_choice` `"round_robin"` over the three Coded Pack copies, MXFP4 at 64 GiB, 1 Session. Each run: `ttiom-eval speed --runs 1 --cold --timeout 1800 --config $TTIOM_TMP_DIR/replicas-third-copy-config.json` (MXFP4-KERNEL's config plus `"reader": {"replica_dirs": [the `/` and `/v/data2` directories], "replica_choice": "round_robin"}`) inside one outer `scripts/device-run --device --ram --wait 1800 --timeout 1800`, ttiom `4fc5ea4` (`ttiom_dirty` false), tt-metal `670c211f1e`; the harness is `$TTIOM_TMP_DIR/replicas-third-copy-{leg.sh,rr.py}` with `mxfp4-kernel-vmhwm.sh` unchanged. `--cold` drops the Model Directory's pages; the Replicas are read with O_DIRECT, so their page cache does not matter. No `reader_uncalibrated`; the `reader` diag has the three drives as in B above, `choice` `round_robin`.

| run | run directory (`$TTIOM_DATA_DIR/eval/`) | 1-min load start → end, io full avg60 | wall (device hold) | startup, fill | prefill (4 × 2,048 rows) | decode, 256 steps |
|---|---|---|---|---|---|---|
| rr | `replicas-third-copy-rr-20261123-075659` | 13.69 → **17.12** (not quiet at the end), 0.93 → 2.99 | 641 s (10.7 min, with `ttiom-eval`'s 210 s gate wait for another session's fullcheck; engine 426 s) | 16.8 s; 3,358 experts, 63.1 GB, 31.8 s | 191.0 s, 42.9 tok/s | 188.3 s, 0.735 s per token (p50 0.722 s) |
| rr-r2 (the re-run) | `replicas-third-copy-rr-r2-20261123-081621` | 11.76 → **18.03** (not quiet at the end), 1.83 → 3.10 | 436 s (7.3 min; engine 432 s) | 16.9 s; 3,358 experts, 63.1 GB, 32.1 s | 194.2 s, 42.2 tok/s | 190.2 s, 0.743 s per token (p50 0.725 s) |

- **Per phase and drive** (rr; rr-r2 within 1.5 %): round robin gives each copy a third of each phase's demand bytes.

  | phase | demand bytes nvme0n1 / nvme1n1 / nvme2n1 | share | mean `read_ms`, mean queue ms |
  |---|---|---|---|
  | prefill | 251.9 / 251.8 / 251.9 GB (755.5 GB, 92.2 MB per prompt token) | 33.3 / 33.3 / 33.3 % | 10.27; 29.0 |
  | decode | 170.7 / 171.9 / 170.0 GB (512.5 GB, 2,002 MB per token) | 33.3 / 33.5 / 33.2 % | 10.64; 2.01 |

  Measured `rate_bps` over the request (`final.stats.drives`): nvme0n1 1,392,483,667, nvme1n1 4,225,002,362, nvme2n1 1,401,339,124 B/s (rr-r2: 1,334,141,676, 4,255,097,333, 1,361,427,691).
- **Decode `demand_ms_p50`** 13.31 ms in both runs (MXFP4's 18,800,640 B records; nvme0n1's and nvme2n1's calibrated 14.65 and 14.25 ms, nvme1n1's 4.32 ms). Decode is read-bound: `stall_ms` 98 % of `cold_ms` (169.3 of 172.7 s), 2.00 GB per token in 0.735 s, ≈ 2.72 GB/s from the three drives together.
- **Upload rate:** `promotion_bytes` 33,145,528,320 ÷ `promotion_upload_ms` 12,558 = 2.64 GB/s (rr-r2: 2.58 GB/s), 1,763 Promotions; SSD Promotion reads 21.7 MB per decoded token.
- **Cap honoured:** `VmHWM` 66,185,641,984 B (last of 85 polls; rr-r2 66,176,212,992 B of 86) ≤ cap 68,719,476,736 B − page-cache entries 1,081,000,000 B (margin 1.35 GiB).
- **Beside MXFP4-KERNEL's one drive** (§ MXFP4 at 64 GB, speed 1, nvme0n1 alone): decode 1.66 s per token (p50 1.58 s) → 0.735 s (p50 0.722 s), 0.44 ×; prefill 15.6 → 42.9 tok/s, 2.75 ×; fill 66.2 → 31.8 s; device hold 17.2 → 7.1 min of engine. The same misses (92.2 MB per prompt token in both; 2,082 vs 2,002 MB per decoded token) spread over three drives. Round robin ignores the rates: the fast nvme1n1 (4.3 GB/s) gets the same third as the two 660p drives (1.3 GB/s each), so each phase ends with the slow drives' share. The "expected" choice's runs and the drives' shares under it are SHARED-LINK's.
- **Quiet rule:** both runs started quiet (load1 < 16, io full avg60 < 5, after 820 s and 500 s waits); other sessions' jobs (a clang-asan fullcheck among them) raised the load to ≥ 16 by each end, so the run was re-run once and both are recorded. They agree within 1.7 %.

**Shared link** (005-SSD-STREAMING/HOST-TIER/REPLICAS/SHARED-LINK), 2026-11-23: measured, not adopted. Arm B avoided the drives that share an uploading card's PCIe link (here nvme2n1, `/v/data2`, behind the chipset's `00:02.1` with card 0) at every read's and part's submit; arm A did not (the code: branch `canceled/replicas-shared-link`, tip `0bc8b25`; A is `4b9dd11`, the commit before it, kept as `$TTIOM_TMP_DIR/replicas-shared-link-ttiom-A`). Command: `uv run --project python ttiom-eval abba --kind speed --rounds 1 --cap-gib 64 --config $TTIOM_TMP_DIR/mxfp4-kernel-config.json --set reader.replica_dirs="$TTIOM_REPLICA_DIRS" --a-engine $TTIOM_TMP_DIR/replicas-shared-link-ttiom-A --b-engine build/ttiom --timeout 1800`: MXFP4, 64 GiB, three Coded Pack copies, the "expected" choice, 1 Session, cold cache, read-only profile; no `reader.demand_split` (DEMAND-SPLIT was not adopted). Land rule: B̄ upload rate ≥ 1.05 × Ā, or B̄ decode `demand_ms_p50_uploading` ≤ 0.95 × Ā (means of each arm's two runs). Metrics: `$TTIOM_TMP_DIR/replicas-shared-link-metrics.py <out>` (upload rate = `promotion_bytes` ÷ `promotion_upload_ms`); reports `$TTIOM_DATA_DIR/eval/replicas-shared-link-round{1b-20261123-140722,2-20261123-145744}`.

Round 2, the decided one (decode; hold is `started` → `finished`, which includes `ttiom-eval`'s quiet-gate wait; every `reader` diag shows `card_links` 0, 0, 1 for nvme0n1, nvme1n1, nvme2n1; every run directory 0.1 MiB):

| run | upload GB/s | `demand_ms_p50_uploading` | `demand_ms_p50` | decode tok/s | decode demand bytes nvme0n1 / nvme1n1 / nvme2n1 | hold (gate wait) | load1 start → end |
|---|---|---|---|---|---|---|---|
| r1-1-A | 4.294 | 9.828 | 8.630 | 1.94 | 39.3 / 444.2 / 31.5 GB (7.6 / 86.3 / 6.1 %) | 5.0 min (0 s) | 13.90 → 17.09 |
| r1-2-B | 3.926 | 9.828 | 8.630 | 1.97 | 35.7 / 439.8 / 25.2 GB (7.1 / 87.9 / 5.0 %) | 12.5 min (450 s) | 10.31 → 18.41 |
| r1-3-B | 3.759 | 10.263 | 8.819 | 1.83 | 15.9 / 420.6 / 78.9 GB (3.1 / 81.6 / 15.3 %) | 5.7 min (30 s) | 11.41 → 23.03 |
| r1-4-A | 4.122 | 10.043 | 8.819 | 1.86 | 43.4 / 429.2 / 41.9 GB (8.4 / 83.4 / 8.1 %) | 5.8 min (30 s) | 13.96 → 33.41 |

- **Outcome:** upload rate Ā 4.208, B̄ 3.843 GB/s, B̄ ÷ Ā 0.913; decode `demand_ms_p50_uploading` Ā 9.935, B̄ 10.045 ms, 1.011; neither meets its rule, so the avoidance is not adopted and `Drive::card_links` is reported only. `demand_ms_p50` was 8.725 ms and decode 1.90 tok/s in both arms. Round 1b (14:07–14:57) agreed: upload 4.066 → 3.756 GB/s (0.924), `demand_ms_p50_uploading` 9.828 → 10.153 ms (1.033), `demand_ms_p50` 8.725 in both, decode 1.93 tok/s in both. Each run made 1,740–1,769 Promotions (32.7–33.3 GB).
- **Why:** there is little to move. The "expected" choice already sends 81–88 % of the decode demand bytes to nvme1n1 (4.3 GB/s) and 5–15 % to nvme2n1; the variation between runs of one arm is as large as that between the arms.
- **Load:** indicative. Every run ended with load1 ≥ 16 (round 1b up to 42.45, round 2 up to 33.41; io full avg60 ≤ 3.2 at every end), so the round was re-run once and decided on the quieter round 2. Every start passed `ttiom-eval`'s quiet gate (load1 < 16, io full avg60 < 5), after waits of up to 841 s for another session's queue of device quality runs, which also made a first attempt (11:39) end `gate_timeout` before any engine. Each leg held the device ≤ 22.5 min and wrote ≤ 0.11 MB.
- **Per-drive share** (the Epic's Replicas criterion, recorded only: SHARED-LINK may not tune the choice): not met in any of the eight runs. nvme0n1 served 0.0–8.4 % of the decode demand bytes and nvme2n1 5.0–15.3 % (≥ 10 % in round 1b's r1-1-A and r1-2-B and round 2's r1-3-B only); nvme1n1 81.6–88.2 %. The "expected" choice follows the rates (1.29, 4.34 and 1.32 GB/s calibrated), and at depth 1 the slower drives win only when nvme1n1's queue is long.

## Placement Policy study (`005-SSD-STREAMING/POLICY-STUDY`)

2026-11-25. The finalists of POLICY-STUDY's replay screen (§ Placement sweep), run live. Branch binary `320c0f6` (`ttiom_dirty` false; branch `placement/policy-study-005`, one commit of prototype options over main `6e577e7`, unmerged), `default` preset, tt-metal `670c211f1e`, Model Directory `ds-41-flash-1017-pack2` on one 660p. Command per round: `ttiom-eval abba --kind speed --rounds 1 --cap-gib C --cores 8 --cold --timeout 2700 --engine <branch> --set placement.policy=tiered --set placement.profile.shipped_only=true [--set host.form=mxfp4] --b …` (A is the `--set` keys, B adds the arm's), run twice per finalist so that a failure costs one round; the rounds are combined by abba's statistic (§ A-B-B-A runner) in `abba_rows.py`. **Gate:** decode gain ≥ 3 % beyond noise. Scripts: `.cswd/issues/005-SSD-STREAMING/POLICY-STUDY/experiments/` (`live.sh`, `live2.sh`, `live3.sh`, `abba_rows.py`, `victim.tsv`); run dirs `/v/data2/tmp/policy-study/live/`.

| finalist (cores 8) | cap, form | run dirs | rounds | decode gain | noise | beyond_noise | prefill gain (noise) | KL A / B | live gate |
|:--|:--|:--|:--|--:|--:|:--|:--|:--|:--|
| F2 grid `reserve_max` 0.1, `host_bonus` 0, 4 MiB budget | 64 GiB, MXFP4 | `f2-mx64-grid-r2` | 1 complete of 2 | +1.80 % | 0.69 % | true | −0.17 % (0.23 %) | n/a (MXFP4) | **fail** (< 3 %) |
| F1 LRU control (the branch's `placement.policy` `lru`) | 128 GiB, MXFP4 | `f1-mx128-lru-r1`, `-r2` | 2 | −7.76 % | 2.51 % | true | +0.05 % (0.11 %) | n/a | **fail** |
| F3 grid `reserve_max` 0.05, `host_bonus` 0, 4 MiB budget | 64 GiB, IQ2_XS | `f3-iq64-grid-r1`; quality `f3-iq64-quality-A`, `-B` | 1 complete of 2 | +0.36 % | 0.73 % | false | −0.83 % (0.71 %) | 0.09375 / 0.09275 | **fail** (< 3 %, not beyond noise) |

- **Decode tok/s per run:** F2 A 1.272, 1.281, B 1.300, 1.300; F1 A 2.795–2.823, B 2.557–2.622; F3 A 4.343, 4.375, B 4.369, 4.380. F3's KL is `ttiom-eval quality --configs default` per arm (no `--cold`); top-1 88.45 % in both.
- **Rounds lost to the shared machine:** F2's first round ended with exit 75 (a device lock busy for 1,800 s behind another session's job), its re-runs `gate_timeout`; F3's second round `gate_timeout`. They were not chased: F2 would need ≥ +4.2 % and F3 ≥ +5.6 % in a second round for a 3 % median, against a spread of 0.7 %. Every complete round started past the quiet gate and ended at load1 ≤ 7.9.
- **LRU diagnosis** (`diag-mx128-lru`, `diag-mx128-tiered`: one `speed` run each at the same cell with a trace, no `--cold`): LRU 2.858 against `tiered` 2.816 tok/s (+1.5 %), Offline 7.80 against 7.84 %, which the replay of these traces predicts (LRU −1.1 to −1.3 % felt wait). The −7.8 % of the A-B-B-A rounds is not reproduced; its cause is open. Either way LRU stays under the gate.
- **The gate saw only the speed prompt** (`abba --kind speed`, 8,192 ids). The replay gains were predicted on the multi-turn held-out workload (short prompts), which `abba` cannot run; on the speed prompt the replay predicted −3.9 to +0.1 % felt wait.

**Victim-writeback trigger** (replay only): `placement_sweep` with `io.free_swaps` 1 (§ Placement sweep, § Time model: a Promotion reads and uploads nothing) and an unlimited swap budget, against the swap-budget curve's best budget, at every MXFP4 config. Felt wait is ms per decode token, pooled over the held-out traces.

| config | best budget | felt (best) | felt (free swaps) | change |
|:--|:--|--:|--:|--:|
| MXFP4 / 64 GiB / 8 cores | 16 MiB | 1,021.8 | 1,022.1 | +0.04 % |
| MXFP4 / 64 GiB / 16 cores | 16 MiB | 1,018.7 | 1,019.3 | +0.05 % |
| MXFP4 / 128 GiB / 8 cores | 1 MiB | 340.9 | 342.7 | +0.53 % |
| MXFP4 / 128 GiB / 16 cores | 1 MiB | 337.5 | 339.1 | +0.48 % |
| MXFP4 / default / 8 cores | 0 MiB | 186.6 | 188.5 | +0.98 % |
| MXFP4 / default / 16 cores | 0 MiB | 182.5 | 184.2 | +0.90 % |

- **Not met:** free swaps raise felt wait by 0.04–0.98 % and never lower it; the trigger needs ≥ 5 % less, so `VICTIM-WRITEBACK-CHECK` was not captured. In MXFP4 mode a Promotion already reads no SSD bytes; free swaps remove only the link time and the tail copies' reads, and the extra swaps they allow do not pay back.

**Outcome:** no arm passed, so POLICY-ADOPT was canceled and `tiered` keeps its defaults (`docs/engine.md` `placement.tiered.*`).

## SSD-Streaming matrix (005-SSD-STREAMING/FINAL-BENCH)

2026-11-25 to 11-27. Sweeps and matrix: ttiom `aae06b6` (the lookup with an empty table, every setting by `--set`). Final checks: `15b950a` (the table). Both `ttiom_dirty` false, tt-metal 670c211f1e, RelWithDebInfo, built in scratch worktrees. Model Directory `ds-41-flash-1017-pack2` on `/v/data1` (one 660p, 1.29 GB/s calibrated). Every run used `placement.policy=tiered` (POLICY-STUDY's pick, § Placement Policy study; now the default) and `placement.profile.read_only=true`, with `--cold` under § Cap, cores and the scope runner. "top" is `--cap-gib default`, which resolved to 163,840 MiB (RLIMIT_MEMLOCK) in every run. Each run started under this file's quiet rule. End load1 up to 19 is the engine's own (16 busy cores); the 30-s sampler saw no other test or build process. The summary of the results is in [`docs/BENCHMARKS.md`](BENCHMARKS.md). Scripts and plans: `.cswd/issues/005-SSD-STREAMING/FINAL-BENCH/experiments/` (`run_final.sh`, `*.plan`, `extract.py`); run dirs: `/v/data2/tmp/ssd-final-bench/runs/`. Runs below 128 GB RAM still to come were skipped (user, 2026-11-27: not a target configuration); the 64 GiB results already recorded are kept below.

**Noise margin** m = max(0.002, |0.08232 − 0.08099|) = 0.002 (two `quality` runs at IQ2_XS / 16 / top), so the gate is KL ≤ 0.0808.

**Selection** (Epic rule: KL ≤ 0.0788 + m, then the highest decode; chunk: the fastest 8,192-token prefill among candidates with decode ≥ 0.98 × chunk 2,048's):

| step | result |
|:--|:--|
| swap byte budget (16 cores) | 4 MiB in every row and form (the built-in): IQ2_XS fails the gate at every candidate (KL 0.0907–0.0944 at 64 and 128 GiB), so it takes the largest (4 MiB); in MXFP4 the fastest decode is 4 MiB, or ties with it (64 GiB: 16 MiB 1.332–1.340 against 4 MiB 1.307–1.347) |
| chunk / sweep (8 and 16 cores) | MXFP4: chunk 2,048 with an 8,192-row Prefill Sweep in every row (e.g. 16 cores, 128 GiB: prefill 26.1 → 81.7 tok/s, decode 2.78 → 2.89). `"auto"` (a 32,768-row store) loses up to 8 % of decode at 64 and 128 GiB, and where it keeps ≥ 0.98× its 8,192-token prefill is below the 8,192 sweep's. It is out of the table, though it more than doubles the 32,768-token prefill (16c/128: 81.3 → 201.4 tok/s; `--set prefill.sweep_tokens=auto` for long prompts). IQ2_XS: the same below the top. At the top (nothing Offline): chunk 4,096 at 16 cores (the failing row's clause, KL ≤ chunk 2,048's + m), chunk 2,048 at 8 cores (chunk 4,096's KL 0.0808–0.0809 is just above the gate) |
| `prefill.layer_skip` | on for IQ2_XS at the top, where chunks run (`abba --kind speed` prefill gain +0.327 at 16 cores / chunk 4,096, +0.332 and +0.334 at 8 cores / chunk 4,096 and 2,048, each beyond noise; decode within noise or +0.9 %). A no-op wherever the 8,192 sweep covers the prompt (every other cell) |
| Host Form | MXFP4 in every row but (8 cores, top). IQ2_XS fails the gate in every row at 64 and 128 GiB, and at (16, top) (median 0.0813 of four runs). At (8, top) it passes (median 0.0804 of four: 0.0787, 0.0804, 0.0808, 0.0804) and decodes at 9.87 (9.80–9.92) against MXFP4's 3.73 (3.70–3.74): IQ2_XS, no tie. The gate is read on the median of four runs where a row's KL sat within m of it (one run's KL varies by about m; FINAL-BENCH `plan.md` Implementation feedback): one (8, top) run, 0.0808 (0.08083), is above the gate, and the median passes by 0.0004, inside the noise pair's spread 0.00133 |

The table (`docs/engine.md` § Hardware defaults) holds these rows at 128 GiB and the top cap. The 64 GiB selection matched the 128 GiB values, and caps below 128 GiB take the 128 GiB row. MXFP4 with nothing skipped is the lossless-only setting of every row (KL 0.023–0.027).

**Matrix** (`ttiom-eval matrix`, 3 speed runs, one drive; runs `m6-*`; drops in the Spec's order: 32-Session runs but IQ2_XS/16/top and MXFP4/64/16; 16-core quality but MXFP4/16/64, which agrees with 8 cores, 0.02508 against 0.02492; the 16-core 128 GiB cells, whose candidate runs are in the run dirs):

| cores | cap | form | settings | decode tok/s (runs) | prefill tok/s | KL | top-1 | Hot / Host / Offline (decode) | SSD MB/tok demand, Promotion, prefetch | stall ms/step | demand read ms | peak RSS ÷ cap | cap honoured |
|--:|:--|:--|:--|:--|--:|--:|--:|:--|:--|--:|--:|--:|:--|
| 8 | 64 | iq2_xs | 2k + sweep 8k | 4.594 (4.553–4.604) | 64.2 | 0.09019 | 88.49 % | 7.6 / 84.4 / 8.0 % | 184.3, 2.3, 1.1 | 132.5 | 7.14 | 0.959 | yes |
| 8 | 64 | mxfp4 | 2k + sweep 8k | 1.434 (1.426–1.443) | 58.6 | 0.02492 | 94.27 % | 6.3 / 74.2 / 19.6 % | 883.1, 0.0, 0.4 | 656.6 | 14.38 | 0.958 | yes |
| 8 | 128 | iq2_xs | 2k + sweep 8k | 8.600 (8.590–8.606) | 65.1 | 0.09256 | 88.51 % | 8.5 / 91.1 / 0.4 % | 8.6, 2.0, 2.4 | 6.1 | 7.22 | 0.978 | yes |
| 8 | 128 | mxfp4 | 2k + sweep 8k | 2.905 (2.841–2.921) | 80.0 | 0.02662 | 93.71 % | 6.8 / 86.0 / 7.2 % | 326.4, 0.0, 3.3 | 239.7 | 14.48 | 0.978 | yes |
| 8 | top | iq2_xs | 2k, skip | 9.868 (9.800–9.915) | 83.4 | 0.08035 | 89.61 % | 38.1 / 61.9 / 0.0 % | 0.0, 67.3, 0.0 | 0.0 | — | 0.884 | yes |
| 8 | top | mxfp4 | 2k + sweep 8k | 3.731 (3.698–3.743) | 98.5 | 0.02342 | 94.45 % | 7.8 / 87.7 / 4.5 % | 202.5, 0.0, 4.4 | 149.1 | 14.52 | 0.982 | yes |
| 16 | 64 | iq2_xs | 2k + sweep 8k | 4.617 (4.599–4.618) | 122.7 | (8 cores) | | 7.5 / 84.6 / 7.9 % | 182.2, 0.8, 0.3 | 132.3 | 7.26 | 0.959 | yes |
| 16 | 64 | mxfp4 | 2k + sweep 8k | 1.462 (1.454–1.463) | 59.0 | 0.02508 | 94.51 % | 6.3 / 75.4 / 18.4 % | 828.1, 0.0, 0.4 | 619.6 | 14.51 | 0.958 | yes |
| 16 | top | iq2_xs | 4k, skip | 9.870 (9.866–9.902) | 173.3 | (step 2: 0.0804–0.0820) | | 34.8 / 65.2 / 0.0 % | 0.0, 60.8, 0.0 | 0.0 | — | 0.891 | yes |
| 16 | top | mxfp4 | 2k + sweep 8k | 3.718 (3.690–3.785) | 101.7 | | | 7.8 / 87.9 / 4.3 % | 192.8, 0.0, 3.5 | 143.1 | 14.69 | 0.982 | yes |

- **32 Sessions:** IQ2_XS / 16 / top: aggregate 33.95 tok/s, TTFT p50 4.9 s at 1 Session and 138.5 s at 32. MXFP4 / 64 / 16 on one drive: skipped (too slow under 128 GB RAM, user directive). The matrix run timed out in sessions-8 at 1,024 tokens, a `--tokens 256` run timed out at 9,000 s, and the fourth attempt was stopped.
- **No OOM kill** in any run; ledger ratio 1.003–1.009; peak RSS ≤ 0.982 × cap.
- Prefill at 16 cores, 64 and 128 GiB, MXFP4: 59–82 tok/s, the drive's bound (§ Final checks). A grown chunk or sweep is what lifts it from 18–26 tok/s.

**No regression** (A-B-B-A by hand, one day, 2026-11-27 08:00–10:28). `ttiom-eval abba` refuses the pre-Epic build (it speaks protocol 1; captured as `005-SSD-STREAMING/ABBA-REFUSES-PROTOCOL-1-BUILD`), so each arm ran its own `ttiom-eval`, with no scope and no `--cold` (the pre-Epic tool has neither). A = `98dea9f`, B = `15b950a` with `host.form=iq2_xs` (row 16c-top: chunk 4,096, layer-skip), 16 cores, the cap rule's default, runs `s8-nr-*`:

| metric | A₁ | B₁ | B₂ | A₂ | B ÷ A | threshold | result |
|:--|--:|--:|--:|--:|--:|:--|:--|
| decode tok/s (`speed`) | 9.885 | 9.883 | 9.962 | 9.963 | 0.9998 | ≥ 0.98 | pass |
| prefill tok/s, 8,192 tokens | 50.04 | 173.52 | 175.41 | 55.55 | 3.30 | ≥ 0.98 | pass |
| 32-Session aggregate tok/s | 34.82 | 33.82 | 34.46 | 34.58 | 0.984 | ≥ 0.98 | pass |
| `default` KL | 0.08036 | 0.08228 | 0.08139 | 0.07998 | +0.00167 (means) | ≤ A + m = 0.08217 | pass |

The pre-Epic prefill reads its Cold Experts from the mmapped ISTA shards, which `--cold`-less runs after the quiet gate left mostly uncached (I/O full avg60 20–48 during its runs). So the gate was met under weaker conditions than the Spec's (no common cap scope, no `--cold`): the prefill ratio is confounded by the old build's cold shards, and the 32-Session aggregate's margin (0.984 against 0.98) is inside that uncertainty, since an A arm slowed by cold reads favours B. Strata goldens: `host_placement_golden` and `host_placement` pass in the Quickcheck. `git diff 98dea9f..15b950a -- test/data/placement` adds 23 files (`host-*`, `tiered-*`) and changes none of the 18 StrataPolicy goldens.

**Final checks** (build `15b950a`, no `--set` but the cell's own; runs `s8-*`, the tier entries by their registrations' commands):

| check | result |
|:--|:--|
| tier independence | `engine_tier_caps` (IQ2_XS; 64 GB, 128 GB, auto): passed, 653.4 s, load 2.6 → 3.8. `engine_prefill_stream` (MXFP4 at 64 GB; one drive against three Replicas, the same ids): passed, 437.4 s, load 0.3 → 16.4. Each entry covers the one Host Form it sets; the other form of each has its own entry since (2026-11-27): `engine_tier_caps_mxfp4` (MXFP4 over the three Replicas; the same caps, equal ids; Offline 66.8 %, 43.3 %, 30.7 %) passed, 461.8 s, load 4.5 → 12.7, and `engine_prefill_stream_iq2_xs` (IQ2_XS; one drive against the Replicas, the same ids) passed, 240.8 s, load 6.2 → 12.2; the model runs keep the pre-table defaults before their own `--set`s |
| cap honoured | every capped run: no OOM kill, peak RSS ≤ cap (≤ 0.982), ledger ratio 1.003–1.009 |
| bigger than VRAM + RAM | MXFP4 / 64: `quality` KL 0.02492 (8 cores) and 0.02508 (16) ≤ 0.0788; `speed` 1 Session 1.43–1.46 tok/s. 32 Sessions: skipped (too slow under 128 GB RAM, user directive) |
| decode read efficiency | demand read ms ÷ calibrated single-record p50 (`nvme0n1`, depth 1): IQ2_XS 7.14–7.26 ÷ 8.17 = 0.87–0.89; MXFP4 14.38–14.69 ÷ 14.65 = 0.98–1.00 (≤ 1.25). Wasted prefetch: n/a (LOOKAHEAD canceled) |
| prefill read efficiency | demand ÷ streamed Offline bytes 1.00 in every cell. Prefill ÷ bound (min(compute, drive rate × tokens ÷ Offline bytes); IQ2_XS's compute-bound rate is the top-cap IQ2_XS rate at chunk 2,048 at the same core count, 62.50 and 129.34; MXFP4's is tokens ÷ (prefill − stall) of the cell's own run): 8 cores 1.03 (IQ2_XS/64), 1.13 (MXFP4/64), 1.04 (IQ2_XS/128), 1.03 (MXFP4/128), 0.96 (MXFP4/top); 16 cores 0.95 (IQ2_XS/64), 1.14 (MXFP4/64), 1.05 (IQ2_XS/128), 1.06 (MXFP4/128), 1.00 (MXFP4/top), all ≥ 0.8 |
| layer-major trigger (64 GiB) | MXFP4 / 64 is SSD-bound at its chosen sweep (58.6 and 59.0 tok/s against 0.9 × 125.3 and 0.9 × 223.0), so the trigger is met; its follow-up is `005-SSD-STREAMING/LAYER-MAJOR-SWEEP` (done). IQ2_XS / 64 is not (64.2 ≥ 56.3; 122.7 ≥ 116.4) |
| phase isolation (16 cores, ≥ 128 GiB) | decode Host Cache share after the 8,192-token prefill ÷ after a 64-token prompt: MXFP4/128 0.863 ÷ 0.811 = 1.06, IQ2_XS/128 0.911 ÷ 0.897 = 1.02, MXFP4/top 0.874 ÷ 0.833 = 1.05 (≥ 0.95). 64 GiB: skipped (<128 GB RAM, not a target configuration, user directive) |
| decode floors (8 cores, matrix) | IQ2_XS/128 8.60 ≥ 7.9, IQ2_XS/64 4.59 ≥ 2.6, MXFP4/128 2.91 ≥ 1.8, MXFP4/64 1.43 ≥ 0.80. **MXFP4/186 GB 4.17 (4.13–4.28) ≥ 3.8** at the explicit 173 GiB cap (`--cap-gib 173`, `memory.cap_mib` 177,152, unlocked; § MXFP4 / 186 GB decode floor below). At the 160 GiB "top" cap it is 3.731 in the matrix and 3.715 (3.689–3.717) on the rerun: a cap gap, not an engine fault (`005-SSD-STREAMING/FLOOR-MXFP4-TOP-BELOW-3-8`). All five floors pass under the Epic's condition (acceptance § Decode floors: the 186 GB cell runs at the explicit cap, changed by user decision) |
| Replicas, row (16, 128), three Replicas | MXFP4 decode 4.875, prefill 201.1 tok/s (one drive: 2.919, 80.2); IQ2_XS 9.167, 135.0 (8.847, 135.6). NVMe temperatures (`memory.tsv`): SN3000 (`nvme1`) up to 70.9 °C, the 660ps up to 52 °C; the SN3000's measured rate at each final (`stats.drives[]` `rate_bps`, `nvme1n1`) against its calibrated 4.34 GB/s: MXFP4 3.77 GB/s (0.87×), IQ2_XS 3.27 GB/s (0.75×, 11.4 GB read from it). Marked throttled at ≤ 2.8 GB/s, the top of the SN3000's throttled range (1.6–2.8 GB/s, `.cswd/issues/005-SSD-STREAMING/research/ssd-throughput.md`): neither run is throttled. The rate is a mean over the run, so a short throttled stretch is not excluded. Row (16, 64): skipped (user directive) |
| C4, 8 cores, 128 GiB (MXFP4, `tiered`'s G1, `moe.skip.candidates=offline`, `mass_budget`) | 0.30: KL 0.05754, top-1 91.65 %, NLL 1.1741, decode 5.671; 0.31: 0.05692, 91.49 %, 1.1746, 5.622; 0.32: 0.06139, 90.93 %, 1.1763, 5.609 (11–12 % of picks skipped). After the two allowed steps it stays below 0.0788 − m: at 128 GiB, few picks are Offline. Beside IQ2_XS/8/128 (KL 0.09256, 8.60) and MXFP4 (0.02662, 2.91). 64 GiB: skipped (user directive) |
| defaults in place | `--print-config` at (8, 128) (`taskset -c 0-7,16-23`, `memory.cap_mib=131072`) and at (16, top): row `8c-128` / `16c-top`, `host.form` mxfp4, chunk 2,048, `sweep_tokens` 8,192, `layer_skip` false, each with source `hardware`. `speed --runs 1`: 2.916 (matrix 2.841–2.921) and 3.742 (3.690–3.785) |
| conditional features | LAYER-SKIP landed (gate: prefill ×1.33 at 16 cores, `docs/PERF.md` § Prefill layer-skip; on in the IQ2_XS top rows). LOOKAHEAD canceled (LOOKAHEAD-CHECK +4.9 % < 5 % pooled). DEVICE-WINDOW canceled (PREFILL-MEASURE −0.0 % / −1.0 %) |

**MXFP4 / 186 GB decode floor** (005-SSD-STREAMING/FLOOR-MXFP4-TOP-BELOW-3-8, 2026-11-27): build `866c3c8`, RelWithDebInfo, tt-metal 670c211f1e, built in a scratch worktree; 8 cores, one 660p (`/v/data1`). `ttiom-eval speed --runs 3 --cold --cap-gib 173` (cgroup MemoryMax 173 GiB, `memory.cap_mib` 177,152 = 185.76 GB, the largest whole-GiB cap ≤ 186 GB) with `--set memory.lock_host_variants=false`, plus the FINAL-BENCH floor settings (`placement.policy=tiered`, `placement.profile.read_only=true`, `prefill.chunk_tokens=2048`, `prefill.sweep_tokens=8192`, `host.form=mxfp4`). Run dir `/v/data2/tmp/floor-mxfp4-top-scratch/runs/f-mx8-173-unlocked-b`; driver `run_floor.sh`, with `extract.py` beside it. The machine was quiet: the gate passed at load1 2.70 and io full avg60 3.84, and load1 stayed ≤ 7.45 in every timed phase.

- **Why unlocked:** RLIMIT_MEMLOCK here is 160 GiB, and raising it needs root. With no swap the unlocked region stays in RAM, so the run is equivalent to a locked one.

Decode per step (means over the 256 decode steps of the median run):

| | 160 GiB (`s8-floor-8-mxdefault`, `aae06b6`) | 173 GiB, unlocked (`f-mx8-173-unlocked-b`, `866c3c8`) |
|:--|--:|--:|
| decode tok/s, median of 3 (range) | 3.715 (3.689–3.717) | **4.169 (4.130–4.283)** |
| stall ms/step | 148.2 | 118.9 |
| Cold FFN compute ms/step (cold_ms − stall) | 84.4 | 83.9 |
| device_a + device_h ms/step | 56.3 | 56.3 |
| Offline share | 4.46 % | 3.58 % |
| SSD demand MB/token | 201.1 | 161.4 |
| Host Cache slots | 8,811 | 9,552 |
| peak RSS | 157.1 GiB | 170.1 GiB |

- **Cause:** the 741 extra Host records remove about 2.1 Demand Reads per token, and the stall falls by 29.3 of the step's 29.8 ms; Cold FFN compute and device time do not move.
- **Caveat:** a 173 GiB cap fits only on an otherwise idle machine (MemAvailable ≈ 7.5 GiB left). The first attempt (`f-mx8-173-unlocked`) died with `step_timeout` in its 2nd run when a parallel build took the RAM (its run 1: 4.01).

## Decode Hot Experts compact (`007-QWEN4-35B/QWEN-PERF/FIXES/DECODE-MOE-COMPACT`)

2026-12-11/12. Main was a5611990, built in a scratch worktree. The leaf was built at 6acbc550 on its branch, merged as 03c7d860 (`docs/architecture.md` § 5.4 compact variant, § 6.1 B_L variants). Same tt-metal packages 670c211f1e for both. Each run went through `scripts/device-run --device --ram` after the quiet gate. Every run, with its command, load and io, is in the Issue's `runs-log.md`.

Qwen all-Hot at 1 Session, ASSEMBLY run 1′'s command:
- `ttiom-eval speed --model-dir $TTIOM_QWEN4_MODEL_DIR --cap-gib 128 --ids …/speed-prompt-qwen4.ids.json`, or `--prompt-tokens 32768`;
- `ttiom-eval quality --configs default`, against ASSEMBLY run 4's rows;
- `segment_profile_qwen4` in decode step mode (`--profiler off --mode step`, then profiled `--segments layers=0,3`).

| | main | leaf |
|---|---|---|
| decode tok/s, 8,192 ids (p50 ms) | 7.88 (126.87) | **16.22** (61.64) |
| decode tok/s, 32,768 ids (p50 ms) | 7.85 (127.33) | **16.09** (62.16) |
| prefill tok/s, 8,192 / 32,768 ids | 312.6 / 319.2 | 312.8 / 314.7 |
| greedy tokens vs main, 8,192 / 32,768 ids | | 257 / 257, 257 / 257 equal |
| quality `default`: KL, top-1, conf. top-1 | 0.10142, 90.21 %, 97.98 % | the same; `run.tsv` byte-identical |
| segment_profile step wall, profiler off | 126.54 ms | **60.97 ms** (−65.57; PROFILE projected −65.5, to 61.0) |
| B_L: ops, device (median of 40) | 271, 1,763.9 µs | 31, 445.6 µs |
| host gap before B_L (median; Σ a step) | 288.4 µs (12.2 ms) | 50.8 µs (2.1 ms) |
| L2 pick-table bytes a step (40 layers) | 41,963,520 (mask + 1 MiB weights a layer) | 1,311,360 (idx + 32 KiB weights a layer) |
| Breakdown `writes` a decode step | 93.48 | 93.48 |
| trace captures (`qwen4_layers_full`) | 81, 90,611,712 B | 121, 98,803,712 B (each `B_Lv1` 204,800 B) |

Notes:
- One Session's step takes the compact variant in every layer: all 40 B_L replays in the profile are `B_Lv1`.
- 32 Sessions pick more than 8 distinct slots a layer and keep the scan.
- The engine does not count which variant ran.
- PROFILE's projection with every FIXES leaf is 39.5 ms a step (~25 tok/s). This leaf brings the step to 61.0 ms, as projected for it alone.
- `OP-MXFP4-MATMUL-COMPACT` (2026-12-12, main e6c630b1 against the leaf, same tt-metal e2c005851b, `--runs 3`): gate and up read the shared x, 112.6 → 41.9 µs a call; B_L 445.4 → 291.5 µs (median of 40); decode 16.22 → 18.04 tok/s, p50 61.64 → 55.42 ms (−6.2 ms a step against the expected −5), prefill 935.1 → 982.0 tok/s; quality rows byte-identical. § mxfp4_matmul has the op's numbers, the Issue's `runs-log.md` every run.

A-B-B-A against main, A = a5611990, 2 rounds:
- Qwen, `ttiom-eval abba --kind batch-speed --cap-gib 128` (32 Sessions × 4K):
  - First run: aggregate gain −0.0028, noise 0.0017; decode p50 193.7 → 194.2 ms.
    - 32 Sessions take the scan, so the cost was on the host: a `std::set` count of the distinct picked slots in `route`, ~12 µs a layer.
  - After the allocation-free count (merged with the leaf, 03c7d860): gain −0.0014, noise 0.0014; A 166.36–166.74 tok/s, B 166.03–166.53.
    - A boundary pass: gain −0.0014031 against noise 0.0014287. The remaining −0.14 % has no identified cause; the candidates in that Issue's `runs-log.md` are `route`'s extra host work and DRAM placement shifted by the 1 MiB `group_x_buf`.
- DeepSeek, `ttiom-eval abba --kind speed --cores 16 --cap-gib 160 --set host.form=mxfp4 --set placement.profile.read_only=true`:
  - decode gain −0.0017, noise 0.0170; prefill +0.0000, noise 0.0120.
  - Hot share 6.7 %, so the Cold Experts dominate the step.
