# SPDX-License-Identifier: Apache-2.0
"""expert-stats: every MoE layer's per-expert Hessians from the fp32 Teacher over the Qwen Calibration Set, in the
expert statistics format (docs/REFDATA.md § Qwen Teacher; QUANT-METHODS' calib.py and quantize.py, ported).

  DIR/layer-LL.safetensors  LL = index among the MoE layers: experts.E.gate_up fp32 [hidden, hidden] = XᵀX/n of the
                            expert's bf16 input rows, experts.E.down fp32 [I, I] = AᵀA/n with A = silu(X W_gᵀ) ⊙
                            (X W_uᵀ) in fp32, rows int64 [E]; an expert with < min_rows rows holds the mean of the
                            layer's experts with ≥ min_rows (rows keeps the true counts)
  DIR/manifest.json         written last
  DIR/dump/                 while it runs: L{ll}.x bf16 [T, hidden], L{ll}.idx uint8 [T, k], done.json once complete

Resume: manifest.json present → nothing to do; a complete dump → no Teacher, the missing layer files computed; an
incomplete dump → captured again.
"""

import gc
import json
import queue
import random
import shutil
import statistics
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from ttiom_qwen4_teacher import load as _load
from ttiom_qwen4_teacher.teacher import usage, versions

from ttiom.ref import dump as _dump  # isort: skip  (python/src: the package puts it on sys.path)
from ttiom.ref.calibration import reader  # isort: skip

MIN_ROWS = 256
MAX_DOC = 16384
SEED = 0
CHUNK = 2048
TOKENS = 240_000
DONE = "done.json"


class SpaceError(OSError):
    pass


def select(docs: Sequence[reader.Document], tokens: int, max_doc: int = MAX_DOC, seed: int = SEED):
    """[(document, tokens used)]: per category, a seeded shuffle of its documents taken until the category's share of
    `tokens` is reached (shares as in the whole set), each cut at min(its tokens, max_doc, remaining + 64), cuts under
    16 skipped; the list shuffled. QUANT-METHODS' calib.py select, unchanged."""
    total = sum(d.tokens for d in docs)
    rng = random.Random(seed)
    cats = sorted({d.category for d in docs})
    out = []
    for c in cats:
        mine = [d for d in docs if d.category == c]
        want = tokens * sum(d.tokens for d in mine) / total
        rng.shuffle(mine)
        got = 0
        for d in mine:
            if got >= want:
                break
            n = min(d.tokens, max_doc, int(want - got) + 64)
            if n < 16:
                continue
            out.append((d, n))
            got += n
    rng.shuffle(out)
    return out


def _experts(model: torch.nn.Module) -> list[tuple[int, torch.nn.Module]]:
    """(decoder layer, Experts module) of every MoE layer, in order."""
    out = []
    for name, m in model.named_modules():
        if isinstance(m, M.Qwen4MoeTextExperts):
            out.append((int(name.split(".layers.")[1].split(".")[0]), m))
    return out


def capture(teacher, chosen, dump: Path, chunk: int = CHUNK) -> dict:
    """The fp32 Teacher over the chosen documents (a fresh cache each, calls of `chunk`), every Experts module's
    input rows rounded to bf16 and its top-k experts dumped per MoE layer; dump/done.json (written after the writer
    drains) is returned."""
    teacher.configure()
    experts = _experts(teacher.model)
    if not experts:
        raise ValueError("the model has no Routed Experts modules")
    if experts[0][1].num_experts > 256:
        raise ValueError(f"{experts[0][1].num_experts} experts: the uint8 dump holds at most 256")
    dump.mkdir(parents=True, exist_ok=True)
    files = {}
    q: queue.Queue = queue.Queue(maxsize=256)
    failed: list[BaseException] = []

    def writer():
        try:
            while (item := q.get()) is not None:
                li, x, idx = item
                files[li, "x"].write(x.view(torch.int16).numpy().tobytes())
                files[li, "idx"].write(idx.numpy().astype(np.uint8).tobytes())
        except BaseException as e:  # the capture loop sees it through is_alive
            failed.append(e)

    def hook_for(li):
        def hook(module, args):
            hs, idx = args[0], args[1]
            x = hs.detach().to("cpu", torch.bfloat16, copy=True)
            q.put((li, x, idx.detach().to("cpu", copy=True)), timeout=600)

        return hook

    cuda = teacher.device.type == "cuda"
    handles = []
    used = []
    wt = threading.Thread(target=writer, daemon=True)
    try:
        for li in range(len(experts)):
            for k in ("x", "idx"):
                files[li, k] = open(dump / f"L{li:02d}.{k}", "wb")
        wt.start()
        handles = [m.register_forward_pre_hook(hook_for(li)) for li, (_, m) in enumerate(experts)]
        if cuda:
            torch.cuda.synchronize(teacher.device)
            torch.cuda.reset_peak_memory_stats(teacher.device)
        start = time.monotonic()
        with usage() as u:
            for i, (d, n) in enumerate(chosen):
                ids = d.ids[:n].tolist()
                for _ in teacher.calls(ids, [*range(chunk, n, chunk), n]):
                    if not wt.is_alive():
                        raise RuntimeError(f"the dump writer died: {failed[0] if failed else 'no error'}")
                used.append({"index": d.index, "category": d.category, "tokens": n})
                if i % 20 == 0:
                    print(
                        f"{i}/{len(chosen)} documents, {sum(x['tokens'] for x in used)} tokens, "
                        f"{time.monotonic() - start:.0f} s",
                        flush=True,
                    )
            q.put(None)
            wt.join()
        if failed:
            raise RuntimeError(f"the dump writer failed: {failed[0]}")
    finally:
        for h in handles:
            h.remove()
        if wt.is_alive():
            while True:  # unblock and stop the writer
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            q.put(None)
            wt.join()
        for f in files.values():
            f.close()
    info = {
        "tokens": sum(x["tokens"] for x in used),
        "documents": used,
        "decoder_layers": [layer for layer, _ in experts],
        "top_k": int(teacher.model.config.num_experts_per_tok),
        "wall_seconds": round(time.monotonic() - start, 1),
        "peak_host_bytes": u.peak_host_bytes,
        "peak_gpu_bytes": torch.cuda.max_memory_reserved(teacher.device) if cuda else 0,
        "load": teacher.load_info,
        "checkpoint": teacher.checkpoint_info(),
        "precision": str(teacher.precision),
        "qsa": teacher.qsa,
    }
    (dump / DONE).write_text(json.dumps(info, indent=1) + "\n")
    print(f"captured {info['tokens']} tokens in {info['wall_seconds']} s", flush=True)
    return info


def layer_hessians(x: torch.Tensor, idx: torch.Tensor, gate_up_proj: torch.Tensor, min_rows: int, layer: str = ""):
    """(gate_up [E, h, h], down [E, I, I], rows [E] int64) of one layer, on x's device in fp32: per expert e with
    rows X_e (the tokens routed to it, each once) XᵀX/n and AᵀA/n, A = silu(X W_gᵀ) ⊙ (X W_uᵀ), W_g / W_u the first /
    second half of gate_up_proj[e]'s rows (HF's chunk(2)); an expert with n < min_rows holds the mean over the
    layer's experts with n ≥ min_rows. A ValueError naming `layer` when none has."""
    E, two_i, h = gate_up_proj.shape
    inter = two_i // 2
    dev = x.device
    hgu = torch.zeros(E, h, h, device=dev)
    hd = torch.zeros(E, inter, inter, device=dev)
    rows = torch.zeros(E, dtype=torch.long)
    for e in range(E):
        tok = (idx == e).any(dim=1).nonzero().flatten()
        rows[e] = len(tok)
        if len(tok) == 0:
            continue
        xe = x[tok].float()
        hgu[e] = xe.T @ xe / len(tok)
        w = gate_up_proj[e].to(dev, torch.float32)
        a = torch.nn.functional.silu(xe @ w[:inter].T) * (xe @ w[inter:].T)
        hd[e] = a.T @ a / len(tok)
    ok = rows >= min_rows
    if not ok.any():
        raise ValueError(f"{layer}: no expert has {min_rows} rows (most: {int(rows.max())})")
    fb = (~ok).nonzero().flatten().tolist()
    if fb:
        good = ok.nonzero().flatten().to(dev)
        hgu[fb] = hgu[good].mean(0)
        hd[fb] = hd[good].mean(0)
    return hgu, hd, rows


def _tensor_names(checkpoint: Path) -> set[str]:
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        return set(json.loads(index.read_text())["weight_map"])
    with safe_open(checkpoint / "model.safetensors", "pt") as f:
        return set(f.keys())


def gate_up_proj(checkpoint: Path, layer: int, names: set[str] | None = None) -> torch.Tensor:
    """The checkpoint's fused gate_up_proj [E, 2I, hidden] of a decoder layer; a checkpoint saved with per-expert
    gate_proj / up_proj (the tiny one) gives them concatenated as HF fuses them."""
    names = _tensor_names(checkpoint) if names is None else names
    prefix = f"model.language_model.layers.{layer}.mlp.experts"
    if f"{prefix}.gate_up_proj" in names:
        return _load.checkpoint_tensor(checkpoint, f"{prefix}.gate_up_proj")
    out, e = [], 0
    while f"{prefix}.{e}.gate_proj.weight" in names:
        g = _load.checkpoint_tensor(checkpoint, f"{prefix}.{e}.gate_proj.weight")
        u = _load.checkpoint_tensor(checkpoint, f"{prefix}.{e}.up_proj.weight")
        out.append(torch.cat([g, u]))
        e += 1
    if not out:
        raise ValueError(f"{checkpoint}: no {prefix}.gate_up_proj")
    return torch.stack(out)


def _text_config(checkpoint: Path) -> dict:
    config = json.loads((checkpoint / "config.json").read_text())
    return config.get("text_config", config)


def _layer_file(out: Path, li: int) -> Path:
    return out / f"layer-{li:02d}.safetensors"


def _free(path: Path) -> int:
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def run(
    out: Path,
    calibration: Path,
    tokens: int,
    checkpoint: Path,
    device: str | torch.device,
    load: Callable[[], object],
    *,
    min_rows: int = MIN_ROWS,
    chunk: int = CHUNK,
    argv: Sequence[str] | None = None,
) -> bool:
    """The command: capture (unless a complete dump exists), Hessians, files, manifest.json last. `load()` gives the
    Teacher; it is called only when a capture runs. False when manifest.json already existed."""
    out, checkpoint = Path(out), Path(checkpoint)
    if (out / "manifest.json").exists():
        print(f"{out}/manifest.json exists: nothing to do", flush=True)
        return False
    dump = out / "dump"
    docs = reader.load(calibration)
    chosen = select(docs, tokens)
    T = sum(n for _, n in chosen)
    text = _text_config(checkpoint)
    hidden, inter = text["hidden_size"], text["moe_intermediate_size"]
    E, k, layers = text["num_experts"], text["num_experts_per_tok"], text["num_hidden_layers"]
    print(f"{len(chosen)} documents, {T} tokens", flush=True)
    complete = (dump / DONE).exists()
    missing = [li for li in range(layers) if not _layer_file(out, li).exists()]
    need = (0 if complete else T * (hidden * 2 + k) * layers) + len(missing) * E * (hidden**2 + inter**2) * 4
    free = _free(out)
    if free < need:
        raise SpaceError(f"{out}: {free:,} bytes free, the dump and layer files need {need:,}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not complete:
        if dump.exists():
            print(f"{dump}: incomplete, captured again", flush=True)
            shutil.rmtree(dump)
        teacher = load()
        info = capture(teacher, chosen, dump, chunk)
        del teacher
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    info = json.loads((dump / DONE).read_text())
    if info["tokens"] != T or len(info["decoder_layers"]) != layers:
        raise ValueError(
            f"{dump}: {info['tokens']} tokens, {len(info['decoder_layers'])} layers; the run needs {T}, {layers}"
        )
    device = torch.device(device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    names = _tensor_names(checkpoint)
    with usage() as u:
        for li in missing:
            t0 = time.monotonic()
            x = np.fromfile(dump / f"L{li:02d}.x", dtype=np.int16)
            x = torch.from_numpy(x).view(torch.bfloat16).reshape(T, hidden).to(device)
            idx = np.fromfile(dump / f"L{li:02d}.idx", dtype=np.uint8)
            idx = torch.from_numpy(idx).reshape(T, k).to(device, torch.long)
            w = gate_up_proj(checkpoint, info["decoder_layers"][li], names)
            hgu, hd, rows = layer_hessians(x, idx, w, min_rows, layer=f"layer {li}")
            tensors = {"rows": rows}
            for e in range(E):
                tensors[f"experts.{e}.gate_up"] = hgu[e].to("cpu", copy=True)
                tensors[f"experts.{e}.down"] = hd[e].to("cpu", copy=True)
            del x, idx, w, hgu, hd
            path = _layer_file(out, li)
            tmp = path.with_name(path.name + ".tmp")
            save_file(tensors, tmp)
            tmp.rename(path)
            n = rows.tolist()
            print(
                f"layer {li:02d}: {sum(r < min_rows for r in n)} fallback experts, n min {min(n)} median "
                f"{statistics.median(n):g}, {time.monotonic() - t0:.1f} s",
                flush=True,
            )
    for f in dump.iterdir():  # done.json last: a crash before manifest.json still resumes without a capture
        if f.name != DONE:
            f.unlink()
    manifest = {
        "method": "m2",
        "statistic": "hessian",
        "layers": layers,
        "experts": E,
        "calibration": reader.sha256_file(Path(calibration) / "calibration.json"),
        "tokens": T,
        "teacher": _dump.commit(),
        "hidden": hidden,
        "intermediate": inter,
        "documents": info["documents"],
        "min_rows": min_rows,
        "max_doc": MAX_DOC,
        "seed": SEED,
        "chunk": chunk,
        "inputs": "bf16",
        "precision": info["precision"],
        "qsa": info["qsa"],
        "checkpoint": info["checkpoint"],
        "versions": versions(),
        "wall_seconds": round(info["wall_seconds"] + u.wall_s, 1),
        "peak_host_bytes": max(info["peak_host_bytes"], u.peak_host_bytes),
        "peak_gpu_bytes": max(info["peak_gpu_bytes"], torch.cuda.max_memory_reserved(device) if cuda else 0),
        "load": info["load"],
        "argv": list(sys.argv if argv is None else argv),
    }
    tmp = out / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1) + "\n")
    tmp.rename(out / "manifest.json")
    shutil.rmtree(dump)
    print(f"wrote {out}: {layers} layers, {T} tokens, {manifest['wall_seconds']} s", flush=True)
    return True
