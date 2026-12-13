# SPDX-License-Identifier: Apache-2.0
"""segment_report on a hand-written run directory (data/segment_profile; its profiler-off twin: segment_profile_off).

The fixture: segments A_0 (3 ops), B_0 (2), A_1 (2, not selected) and H (2); one warm-up read, 2 steps, then 3 replays
each of A_0, B_0 and H. Its report has tt-metal's real header (cpp_device_perf_report.csv of a segment_profile run).
Every expected value below is worked out by hand from the numbers in the fixture; ns in the report, µs in the tables.
"""

import csv
import json
import shutil
from pathlib import Path

import pytest

from ttiom.perf import segment_report as sr

DATA = Path(__file__).parent / "data"


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    shutil.copytree(DATA / "segment_profile", tmp_path / "run")
    return tmp_path / "run"


def ops_by(rows, mode):
    return {(r.segment.name, r.idx): r for r in rows if r.mode == mode}


def test_every_program_of_a_measured_phase_is_attributed(run_dir):
    run = sr.load_run(run_dir)
    # 2 steps × 9 ops, 3 replays × (3 + 2 + 2) ops; the warm-up reads' 1 + 1 + 9 rows are not measured.
    assert len(run.instances) == 18 + 21
    a0_step1 = sorted(
        (i for i in run.instances if i.mode == "step" and i.rep == 1 and i.segment == "A_0"), key=lambda i: i.idx
    )
    assert [(i.idx, i.call, i.op, i.device_ns) for i in a0_step1] == [
        (0, 101, "MatmulDeviceOperation", 1200),
        (1, 102, "LayerNormDeviceOperation", 2200),
        (2, 103, "BinaryNgDeviceOperation", 3000),
    ]
    assert sorted({i.rep for i in run.instances if i.mode == "replay" and i.segment == "H"}) == [0, 1, 2]


def test_replay_medians_inner_gaps_and_shares_of_the_segment(run_dir):
    ops = ops_by(sr.op_rows(sr.load_run(run_dir), {}, {}), "replay")
    # A_0 devices (1000, 1000, 1100), (2000, 2100, 2000), (3000, 3100, 2900); inner gaps (100, 200, 100) and
    # (100, 100, 400).
    assert ops[("A_0", 0)].device_us == pytest.approx(1.0)
    assert ops[("A_0", 0)].gap_us is None  # a replay's first op: its gap is the previous replay's launch and Finish
    assert ops[("A_0", 1)].device_us == pytest.approx(2.0)
    assert ops[("A_0", 1)].gap_us == pytest.approx(0.1)
    assert ops[("A_0", 2)].device_us == pytest.approx(3.0)
    assert ops[("A_0", 2)].gap_us == pytest.approx(0.1)
    # Segment total 1.0 + 2.1 + 3.1 = 6.2.
    assert ops[("A_0", 0)].share == pytest.approx(1.0 / 6.2)
    assert ops[("A_0", 1)].share == pytest.approx(2.1 / 6.2)
    assert ops[("A_0", 2)].share == pytest.approx(0.5)
    # H: 4.0, then 6.0 + 0.2; total 10.2.
    assert ops[("H", 1)].share == pytest.approx(6.2 / 10.2)


def test_step_medians_gaps_before_segments_and_shares_of_the_step(run_dir):
    ops = ops_by(sr.op_rows(sr.load_run(run_dir), {}, {}), "step")
    assert ops[("A_0", 0)].device_us == pytest.approx(1.1)  # (1000, 1200)
    assert ops[("A_0", 0)].gap_us is None  # the read's first program
    assert ops[("A_0", 1)].gap_us == pytest.approx(0.2)  # (100, 300)
    assert ops[("B_0", 0)].gap_us == pytest.approx(6.0)  # the host gap before B_0: (5000, 7000)
    assert ops[("H", 0)].gap_us == pytest.approx(8.0)  # (7000, 9000)
    assert ops[("H", 1)].device_us == pytest.approx(6.2)  # (6000, 6400)
    # The step: Σ device 20.8 + Σ gaps 17.9 = 38.7.
    assert ops[("H", 0)].share == pytest.approx(12.0 / 38.7)
    assert ops[("A_0", 0)].share == pytest.approx(1.1 / 38.7)
    assert sum(r.share for r in ops.values()) == pytest.approx(1.0)


def test_segment_totals_walls_and_baseline(run_dir):
    run = sr.load_run(run_dir)
    segs = sr.segment_rows(run, sr.op_rows(run, {}, {}), sr.load_run(DATA / "segment_profile_off"))
    replay = {r.segment.name: r for r in segs if r.mode == "replay"}
    a0 = replay["A_0"]
    assert (a0.ops, a0.device_us, a0.gap_us, a0.gap_before_us) == (3, pytest.approx(6.0), pytest.approx(0.2), None)
    assert (a0.wall_us, a0.wall_best_us) == (pytest.approx(6.8), pytest.approx(6.5))  # walls 7.0, 6.5, 6.8 µs
    assert (a0.base_wall_us, a0.base_wall_best_us) == (pytest.approx(5.8), pytest.approx(5.5))  # off: 6.0, 5.5, 5.8
    b0 = replay["B_0"]
    assert (b0.device_us, b0.gap_us, b0.wall_us, b0.wall_best_us) == (
        pytest.approx(1.2),
        pytest.approx(0.05),
        pytest.approx(1.6),
        pytest.approx(1.5),
    )
    assert (b0.base_wall_us, b0.base_wall_best_us) == (pytest.approx(1.2), pytest.approx(1.1))
    assert replay["H"].base_wall_us == pytest.approx(9.9)
    # Shares among the replayed segments: 6.2, 1.25, 10.2 of 17.65.
    assert a0.share == pytest.approx(6.2 / 17.65)
    step = {r.segment.name: r for r in segs if r.mode == "step"}
    assert (step["B_0"].device_us, step["B_0"].gap_us, step["B_0"].gap_before_us) == (
        pytest.approx(1.3),
        pytest.approx(0.1),
        pytest.approx(6.0),
    )
    assert step["A_0"].gap_before_us is None
    assert step["H"].share == pytest.approx(18.5 / 38.7)  # 10.2 + 0.3 + 8.0


def test_class_totals_and_the_whole_step(run_dir):
    run = sr.load_run(run_dir)
    t = sr.totals(run, sr.segment_rows(run, sr.op_rows(run, {}, {}), None))
    assert t.per_class[("replay", "A")] == (1, pytest.approx(6.0), pytest.approx(0.2))
    assert t.per_class[("replay", "B")] == (1, pytest.approx(1.2), pytest.approx(0.05))
    assert t.per_class[("replay", "H")] == (1, pytest.approx(10.0), pytest.approx(0.2))
    # Step mode: A_0 and A_1 (device 6.2 + 3.1; gaps 0.3 + 0.2 + 3.0 before A_1).
    assert t.per_class[("step", "A")] == (2, pytest.approx(9.3), pytest.approx(3.5))
    # From the replays: A_0 6.2 + B_0 1.25 + H 10.2, and A_1 (not replayed) scaled from A_0, the same class and the
    # window kind: 6.2.
    assert t.step_us == pytest.approx(23.85)
    assert t.step_scaled
    assert t.step_mode_us == pytest.approx(38.7)
    assert t.step_wall_ms == (pytest.approx(0.045), pytest.approx(0.04))


def test_a_variant_capture_is_its_own_segment_after_its_base(run_dir):
    # B_0's programs (trace 1) come from its variant capture B_0v1; the replay phase names the variant route chose.
    data = json.loads((run_dir / "segments.json").read_text())
    data["segments"][1]["trace_id"] = 99
    data["variants"] = [{"name": "B_0v1", "segment": "B_0", "variant": 1, "trace_id": 1}]
    replay_b0 = next(p for p in data["phases"] if p.get("segment") == "B_0")
    replay_b0["variant"] = 1
    (run_dir / "segments.json").write_text(json.dumps(data))
    run = sr.load_run(run_dir)
    assert list(run.segments) == ["A_0", "B_0", "B_0v1", "A_1", "H"]
    v = run.segments["B_0v1"]
    assert (v.cls, v.layer, v.layer_kind, v.selected, v.base, v.variant) == ("B", 0, "window", True, "B_0", 1)
    assert {i.segment for i in run.instances if i.mode == "replay"} == {"A_0", "B_0v1", "H"}
    segs = sr.segment_rows(run, sr.op_rows(run, {}, {}), None)
    replay = {r.segment.name: r for r in segs if r.mode == "replay"}
    assert (replay["B_0v1"].device_us, replay["B_0v1"].wall_us) == (pytest.approx(1.2), pytest.approx(1.6))
    t = sr.totals(run, segs)
    assert t.per_class[("replay", "B")] == (1, pytest.approx(1.2), pytest.approx(0.05))
    assert t.step_us == pytest.approx(23.85)  # B_0 measured through its variant, as before


def test_attrs_and_stages_from_tracy(run_dir):
    attrs = sr.read_op_attrs(run_dir / sr.TRACY_OPS)
    assert attrs[101] == (
        "in 1x1x32x5120 BFLOAT16 TILE DRAM/INTERLEAVED; out 1x1x32x1024 BFLOAT8_B TILE L1/WIDTH_SHARDED; "
        "math_fidelity=HiFi2"
    )
    assert attrs[103] == "cached: shapes of call 101"  # a cached op: its op_hash's first message is call 101
    assert attrs[102].endswith("; compute_kernel_config=x; output_mem_config=L1")
    assert 201 not in attrs  # its op_hash has no message with the JSON
    stages = sr.read_stages(run_dir / sr.HOST_ZONES)
    assert stages == {101: "hc_attn", 102: "attention", 201: "router"}  # 103 runs on another thread


def _full_op(call: int, rows: int) -> str:
    data = {
        "global_call_count": call,
        "op_code": "BinaryNgDeviceOperation",
        "input_tensors": [
            {
                "storage_type": {
                    "device_id": 0,
                    "memory_config": {"buffer_type": "DRAM", "memory_layout": "INTERLEAVED"},
                },
                "shape": {"W": "1[1]", "Z": "1[1]", "Y": f"{rows}[{rows}]", "X": "20480[20480]"},
                "layout": "TILE",
                "dtype": "FLOAT32",
            }
        ],
        "device_id": 0,
        "op_hash": 77,
    }
    return f'`TT_DNN_DEVICE_OP: "BinaryNgDeviceOperation", 77, 0, false, {call} ->\n{json.dumps(data, indent=4)}`;100\n'


def test_attrs_of_calls_sharing_an_op_hash(tmp_path):
    # Two full messages with one op_hash and two shapes (the chunk's and the decode's), then a cached one.
    path = tmp_path / sr.TRACY_OPS
    path.write_text(
        "MessageName;total_ns\n"
        + _full_op(7, 2048)
        + _full_op(9, 32)
        + '`TT_DNN_DEVICE_OP: "BinaryNgDeviceOperation", 77, 0, true, 11`;100\n'
    )
    assert sr.read_op_attrs(path) == {
        7: "in 1x1x2048x20480 FLOAT32 TILE DRAM/INTERLEAVED",
        9: "in 1x1x32x20480 FLOAT32 TILE DRAM/INTERLEAVED",
        11: "cached: shapes of call 7",
    }


def test_cli_writes_both_tables(run_dir, capsys):
    assert sr.main([str(run_dir), "--baseline", str(DATA / "segment_profile_off")]) == 0
    with (run_dir / "ops.csv").open() as f:
        ops = list(csv.DictReader(f))
    assert list(ops[0]) == sr.OPS_COLUMNS
    a0 = next(r for r in ops if r["mode"] == "replay" and r["segment"] == "A_0" and r["idx"] == "0")
    assert (a0["op"], a0["stage"], a0["layer_kind"], a0["device_us"], a0["gap_us"]) == (
        "MatmulDeviceOperation",
        "hc_attn",
        "window",
        "1.000",
        "",
    )
    with (run_dir / "segments.csv").open() as f:
        segs = list(csv.DictReader(f))
    h = next(r for r in segs if r["mode"] == "replay" and r["segment"] == "H")
    assert (h["wall_us"], h["wall_best_us"], h["base_wall_us"], h["base_wall_best_us"]) == (
        "11.0",
        "10.5",
        "9.9",
        "9.5",
    )
    out = capsys.readouterr().out
    assert "whole step from replays: 0.024 ms (scaled per layer kind from the selection)" in out
    assert "baseline step wall: median 0.033 ms, best 0.030 ms" in out


def test_top_caps_each_printed_table(run_dir, capsys):
    assert sr.main([str(run_dir), "--top", "2"]) == 0
    out = capsys.readouterr().out
    section = out.split("ops, step mode")[1].split("\n\n")[0].splitlines()
    assert len(section) == 1 + 1 + 2  # title, header, 2 rows
    # Sorted by share: H's first op (12.0 of 38.7), then one of 6.5 (B_0's first, H's second); A_1's 4.1 is cut.
    assert section[2].split()[1:5] == ["H", "40", "head", "0"]
    assert section[3].split()[1] in ("B_0", "H")


def test_unmatched_programs_fail_naming_them(run_dir, capsys):
    data = json.loads((run_dir / "segments.json").read_text())
    step0 = next(p for p in data["phases"] if p["name"] == "step 0")
    step0["sessions"].remove([1, 2])  # B_0's session of step 0: its 2 programs match nothing
    (run_dir / "segments.json").write_text(json.dumps(data))
    with pytest.raises(sr.ReportError, match="2 unmatched programs") as e:
        sr.load_run(run_dir)
    assert "MatmulDeviceOperation call 201 trace 1 session 2" in str(e.value)
    assert sr.main([str(run_dir)]) == 1
    assert "unmatched" in capsys.readouterr().err


def test_host_overhead_and_the_wall_check(run_dir, capsys):
    run = sr.load_run(run_dir)
    segs = sr.segment_rows(run, sr.op_rows(run, {}, {}), None)
    replay = {r.segment.name: r for r in segs if r.mode == "replay"}
    # Median wall − Σ device − Σ gap: A_0 6.8 − 6.2, B_0 1.6 − 1.25, H 11.0 − 10.2.
    assert replay["A_0"].host_us == pytest.approx(0.6)
    assert replay["B_0"].host_us == pytest.approx(0.35)
    assert replay["H"].host_us == pytest.approx(0.8)
    assert [r.host_us for r in segs if r.mode == "step"] == [None] * 4
    overheads, off = sr.wall_check(segs)
    assert sorted(overheads) == [pytest.approx(0.35), pytest.approx(0.6), pytest.approx(0.8)]
    assert off == []
    assert sr.main([str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert (
        "replay host overhead (median wall - Σ device - Σ gap: the trace launch and the Finish): median 0.6 µs" in out
    )
    assert "within max(10 %, 50 µs) of the wall: all 3 segments" in out


def test_the_wall_check_takes_the_larger_of_10_percent_and_50_us(run_dir, capsys):
    data = json.loads((run_dir / "segments.json").read_text())
    walls = {p["segment"]: p for p in data["phases"] if p["mode"] == "replay"}
    walls["B_0"]["wall_ms"] = [0.05235] * 3  # 52.35 − 1.25 = 51.1 µs over: more than 50 µs and than 10 %
    walls["H"]["wall_ms"] = [0.0598] * 3  # 59.8 − 10.2 = 49.6 µs: over 10 % but under 50 µs, so within
    walls["A_0"]["wall_ms"] = [0.0075] * 3  # 7.5 − 6.2 = 1.3 µs: over 10 % but under 50 µs
    (run_dir / "segments.json").write_text(json.dumps(data))
    run = sr.load_run(run_dir)
    _, off = sr.wall_check(sr.segment_rows(run, sr.op_rows(run, {}, {}), None))
    assert [r.segment.name for r in off] == ["B_0"]
    assert sr.main([str(run_dir)]) == 0
    assert "NOT within max(10 %, 50 µs) of the wall: B_0 (51.1 of 52.4 µs)" in capsys.readouterr().out


# --- DeepSeek run directory with a prefill chunk (data/segment_profile_prefill) ---
#
# Segments A_0, B_0 (window), A_1, B_1 (ratio2+kv_src+engram) and H of a 2-layer stack; one decode step (6 traced
# programs) and one measured prefill chunk of 7 eager programs, ids 10 .. 16 encoded as GLOBAL CALL COUNT id × 1024
# (device 0). The chunk's ops ranges: A_0 [10, 12), B_0 [12, 13), A_1 [13, 15), B_1 [15, 16), H [16, 17). Its programs,
# device ns and OP TO OP LATENCY ns: 10: 1000, (first of the read); 11: 2000, 100; 12: 3000, 4000; 13: 1500, 500;
# 14: 2500, 200; 15: 3000, 6000; 16: 4000, 300. host_zones.csv (ns since start, length): hook run 1000+100; op zones 10
# at 1300+20, 11 at 1500+30; route(0) 2530+50; 12 at 2700+20; cold(0) 2800+40; 13 at 3000+20, 14 at 3100+20; route(1)
# 5120+60; 15 at 5300+20; cold(1) 5400+40; 16 at 5500+20; end 5600+10. Stage zones: attention over 10-11, moe_hot
# over 12 and 15, engram over 13-14, head over 16. layer_events picks: 0.0004, 0.0005 ms; breakdown dispatch_ms 0.0011,
# sync_ms 0.005; the chunk's wall 0.035 ms.
#
# host_us: 10: 1300 − 1100 (run's end) = 200; 11: 1500 − 1320 = 180; 12: 2700 − 2580 (route(0)'s end) = 120;
# 13: 3000 − 2840 (cold(0)'s end) = 160; 14: 3100 − 3020 = 80; 15: 5300 − 5180 = 120; 16: 5500 − 5440 (cold(1)) = 60.


@pytest.fixture
def prefill_dir(tmp_path: Path) -> Path:
    shutil.copytree(DATA / "segment_profile_prefill", tmp_path / "run")
    return tmp_path / "run"


def prefill_ops(run_dir):
    run = sr.load_run(run_dir)
    zones = sr.read_host_zones(run_dir / sr.HOST_ZONES)
    rows = sr.op_rows(run, {}, sr.read_stages(run_dir / sr.HOST_ZONES), zones)
    return run, zones, rows, {(r.segment.name, r.idx): r for r in rows if r.mode == "prefill"}


def test_prefill_programs_are_attributed_by_their_ids(prefill_dir):
    run = sr.load_run(prefill_dir)
    pre = sorted((i for i in run.instances if i.mode == "prefill"), key=lambda i: i.call)
    assert [(i.segment, i.idx, i.call // 1024, i.rep) for i in pre] == [
        ("A_0", 0, 10, 0),
        ("A_0", 1, 11, 0),
        ("B_0", 0, 12, 0),
        ("A_1", 0, 13, 0),
        ("A_1", 1, 14, 0),
        ("B_1", 0, 15, 0),
        ("H", 0, 16, 0),
    ]
    assert pre[0].gap_ns is None  # the read's first program
    assert [i.gap_ns for i in pre[1:]] == [100, 4000, 500, 200, 6000, 300]
    assert len([i for i in run.instances if i.mode == "step"]) == 6  # the decode step still attributes


def test_prefill_host_us_from_the_op_and_hook_zones(prefill_dir):
    _, _, _, ops = prefill_ops(prefill_dir)
    assert {k: round(r.host_us, 3) for k, r in ops.items()} == {
        ("A_0", 0): 0.2,
        ("A_0", 1): 0.18,
        ("B_0", 0): 0.12,
        ("A_1", 0): 0.16,
        ("A_1", 1): 0.08,
        ("B_1", 0): 0.12,
        ("H", 0): 0.06,
    }
    assert ops[("A_1", 1)].chunk == 0
    assert ops[("A_1", 1)].stage == "engram"
    # Share of the chunk: Σ device 17.0 + Σ gaps 11.1 = 28.1 µs; B_1's 3.0 + 6.0.
    assert ops[("B_1", 0)].share == pytest.approx(9.0 / 28.1)


def test_prefill_sums_per_kind_and_stage(prefill_dir):
    run, _, ops, _ = prefill_ops(prefill_dir)
    segs = sr.segment_rows(run, ops, None)
    pre = {r.segment.name: r for r in segs if r.mode == "prefill"}
    assert (pre["A_1"].device_us, pre["A_1"].gap_us, pre["A_1"].gap_before_us) == (
        pytest.approx(4.0),
        pytest.approx(0.2),
        pytest.approx(0.5),
    )
    assert pre["A_1"].host_us == pytest.approx(0.24)
    kinds = sr.prefill_sums(ops, 0, lambda r: f"{r.segment.cls} {r.segment.layer_kind}")
    # (Σ device, Σ gap incl. the gap before each segment, Σ host_us), µs.
    assert kinds == {
        "A window": (pytest.approx(3.0), pytest.approx(0.1), pytest.approx(0.38)),
        "B window": (pytest.approx(3.0), pytest.approx(4.0), pytest.approx(0.12)),
        "A ratio2+kv_src+engram": (pytest.approx(4.0), pytest.approx(0.7), pytest.approx(0.24)),
        "B ratio2+kv_src+engram": (pytest.approx(3.0), pytest.approx(6.0), pytest.approx(0.12)),
        "H head": (pytest.approx(4.0), pytest.approx(0.3), pytest.approx(0.06)),
    }
    stages = sr.prefill_sums(ops, 0, lambda r: r.stage)
    assert stages == {
        "attention": (pytest.approx(3.0), pytest.approx(0.1), pytest.approx(0.38)),
        "moe_hot": (pytest.approx(6.0), pytest.approx(10.0), pytest.approx(0.24)),
        "engram": (pytest.approx(4.0), pytest.approx(0.7), pytest.approx(0.24)),
        "head": (pytest.approx(4.0), pytest.approx(0.3), pytest.approx(0.06)),
    }


def test_prefill_host_phases_per_layer(prefill_dir):
    run, zones, ops, _ = prefill_ops(prefill_dir)
    phase = next(p for p in run.phases if p["mode"] == "prefill")
    layers = sr.host_phases(run, phase, ops, zones)
    # Layer 0: A_0's last op zone ends 1530, route(0) starts 2530: 1.0 µs, of it pick_rows 0.4 (layer_events picks).
    # Layer 1: 3120 → 5120: 2.0 µs, pick_rows 0.5.
    assert [
        (h.layer, h.kind, h.readback_pick_us, h.pick_rows_us, h.readback_us, h.route_us, h.cold_us) for h in layers
    ] == [
        (
            0,
            "window",
            pytest.approx(1.0),
            pytest.approx(0.4),
            pytest.approx(0.6),
            pytest.approx(0.05),
            pytest.approx(0.04),
        ),
        (
            1,
            "ratio2+kv_src+engram",
            pytest.approx(2.0),
            pytest.approx(0.5),
            pytest.approx(1.5),
            pytest.approx(0.06),
            pytest.approx(0.04),
        ),
    ]


def test_prefill_breakdown_check(prefill_dir, capsys):
    run, zones, ops, _ = prefill_ops(prefill_dir)
    phase = next(p for p in run.phases if p["mode"] == "prefill")
    checks = sr.breakdown_check(phase, ops, zones)
    # (a) dispatch_ms 1.1 µs against Σ host_us 0.92 + Σ profiler_us 0.15 (the 7 op zones) = 1.07: within 10 %.
    # (b) the wall 35 − sync_ms 5 = 30 µs against Σ device 17.0 + Σ gap 11.1 = 28.1: within 10 % (6.8 %).
    assert [(c.name, c.engine_us, c.profile_us, c.within) for c in checks] == [
        ("dispatch_ms vs Σ host_us + Σ profiler_us", pytest.approx(1.1), pytest.approx(1.07), True),
        ("wall - sync_ms vs Σ device + Σ gap", pytest.approx(30.0), pytest.approx(28.1), True),
    ]
    assert sr.main([str(prefill_dir)]) == 0
    out = capsys.readouterr().out
    assert "prefill chunk 0 at 0: wall 0.035 ms" in out
    assert "dispatch_ms vs Σ host_us + Σ profiler_us: 1.1 vs 1.1 µs, within 10 %" in out
    with (prefill_dir / "ops.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "prefill"]
    assert [(r["segment"], r["chunk"], r["host_us"]) for r in rows][:2] == [
        ("A_0", "0", "0.200"),
        ("A_0", "0", "0.180"),
    ]


def test_in_process_fill_phases_are_skipped(prefill_dir, capsys):
    # segment_profile's in-process fill (--profiler off, or a target that cannot hand its Session over): each fill
    # chunk is a warm-up phase with empty rows (its drained rows are dropped from the report) and drain_ms, and
    # config.json's fill sums them. The fixture as at --position 2048: one fill chunk before the decode step.
    seg_path, cfg_path = prefill_dir / "segments.json", prefill_dir / "config.json"
    data, config = json.loads(seg_path.read_text()), json.loads(cfg_path.read_text())
    fill = {
        "name": "prefill chunk 0",
        "mode": "warmup",
        "rows": [1, 1],
        "sessions": [],
        "untraced": 0,
        "position": 0,
        "wall_ms": 20.5,
        "drain_ms": 15.0,
    }
    data["phases"].insert(1, fill)
    config["fill"] = {"process": "same", "chunks": 1, "wall_ms": 20.5, "drain_ms": 15.0, "recorded": False}
    seg_path.write_text(json.dumps(data))
    cfg_path.write_text(json.dumps(config))
    run = sr.load_run(prefill_dir)
    pre = sorted((i for i in run.instances if i.mode == "prefill"), key=lambda i: i.call)
    assert [i.call // 1024 for i in pre] == list(range(10, 17))  # the chunk's 7 programs, all attributed
    assert len([i for i in run.instances if i.mode == "step"]) == 6
    assert sr.main([str(prefill_dir)]) == 0
    assert "prefill chunk 0 at 0: wall 0.035 ms" in capsys.readouterr().out


def test_prefill_breakdown_check_not_within(prefill_dir, capsys):
    data = json.loads((prefill_dir / "segments.json").read_text())
    pre = next(p for p in data["phases"] if p["mode"] == "prefill")
    pre["breakdown"]["dispatch_ms"] = 0.0013  # 1.3 µs against 1.07: 21 % over
    (prefill_dir / "segments.json").write_text(json.dumps(data))
    run, zones, ops, _ = prefill_ops(prefill_dir)
    checks = sr.breakdown_check(next(p for p in run.phases if p["mode"] == "prefill"), ops, zones)
    assert [c.within for c in checks] == [False, True]
    assert sr.main([str(prefill_dir)]) == 0
    assert "dispatch_ms vs Σ host_us + Σ profiler_us: 1.3 vs 1.1 µs, NOT within 10 %" in capsys.readouterr().out


def test_a_prefill_program_outside_every_range_fails(prefill_dir):
    data = json.loads((prefill_dir / "segments.json").read_text())
    pre = next(p for p in data["phases"] if p["mode"] == "prefill")
    pre["ops"]["H"] = [16 * 1024, 16 * 1024]  # H's program 16 now matches no range
    (prefill_dir / "segments.json").write_text(json.dumps(data))
    with pytest.raises(sr.ReportError, match="1 unmatched programs") as e:
        sr.load_run(prefill_dir)
    assert "MatmulDeviceOperation call 16384 outside every segment's ids" in str(e.value)


def test_a_traced_program_in_a_prefill_chunk_fails(prefill_dir):
    report = prefill_dir / sr.REPORT
    with report.open(newline="") as f:
        reader = csv.DictReader(f)
        columns, rows = reader.fieldnames, list(reader)
    rows[7]["METAL TRACE ID"] = "1"  # report row 7: the prefill chunk's first program, now a traced one
    with report.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(sr.ReportError, match="1 unmatched programs") as e:
        sr.load_run(prefill_dir)
    assert (
        f"row 7 (prefill chunk 0 (measured)): traced program call {rows[7]['GLOBAL CALL COUNT']} in an eager chunk"
        in str(e.value)
    )
