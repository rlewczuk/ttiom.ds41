# SPDX-License-Identifier: Apache-2.0
"""Teacher: the loaded model, its placement and configuration, the chunked forward and the rows.

Placement (accelerate's does not work for this model): the Routed Expert tensors (`mlp.experts`) stay bf16 on the
host (pinned on CUDA) and stream to the compute device per layer through forward pre/post hooks; the n-gram table
stays on the CPU, where HF's lookup runs; every other tensor is resident on the device in its part's dtype. Pristine
bf16 host copies of every tensor but the table stay, so `configure` rebuilds the resident tensors in seconds.
"""

import contextlib
import dataclasses
import platform
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import torch
import transformers
from transformers import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from ttiom_qwen4_teacher import REPO, load
from ttiom_qwen4_teacher import precision as _precision
from ttiom_qwen4_teacher import qsa as _qsa
from ttiom_qwen4_teacher import quant as _quant
from ttiom_qwen4_teacher.precision import Precision

from ttiom.quality import manifest as _manifest  # isort: skip  (python/src: the package puts it on sys.path)
from ttiom.quality.rows import Row, rows_from_logits  # isort: skip
from ttiom.ref import dump  # isort: skip

TOOL = "ttiom-qwen4-teacher"
EOS = 248046  # <|im_end|>: the rows' logp(eos); HF's config eos 248044 stays the n-gram EOS cut
HEAD_ROWS = 1024  # lm_head rows per slice
UV_LOCK = REPO / "tools" / "qwen4-teacher" / "uv.lock"

Transform = Callable[[str, torch.Tensor], torch.Tensor | None]


def versions() -> dict:
    """The provenance of a run: library versions, uv.lock sha256, ttiom commit (with -dirty), GPU."""
    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "uv_lock_sha256": _manifest.sha256(UV_LOCK),
        "ttiom_commit": dump.commit(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def host_bytes() -> int:
    """RssAnon + RssShmem of this process: its memory the kernel cannot drop. The pinned expert copies are shared
    memory (cudaHostAlloc) and the n-gram table is anonymous; the checkpoint's mapped pages (RssFile) are clean page
    cache, so they are left out."""
    with open("/proc/self/status") as f:
        fields = dict(line.split(":", 1) for line in f)
    return sum(int(fields.get(k, "0 kB").split()[0]) for k in ("RssAnon", "RssShmem")) * 1024


@dataclasses.dataclass
class Usage:
    peak_host_bytes: int = 0
    wall_s: float = 0.0


@contextlib.contextmanager
def usage(interval: float = 0.5):
    """A Usage filled in while the block runs: peak host_bytes() sampled by a daemon thread, and the wall time."""
    u, stop, start = Usage(host_bytes()), threading.Event(), time.monotonic()

    def poll():
        while not stop.wait(interval):
            u.peak_host_bytes = max(u.peak_host_bytes, host_bytes())

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield u
    finally:
        stop.set()
        thread.join()
        u.wall_s = time.monotonic() - start
        u.peak_host_bytes = max(u.peak_host_bytes, host_bytes())


@dataclasses.dataclass
class Run:
    """What `rows` measured, for the manifest."""

    chunk: int
    last: int | None
    wall_seconds: float
    peak_gpu_bytes: int
    peak_host_bytes: int


def _compose(a: Transform | None, b: Transform | None) -> Transform | None:
    """Both transforms on each tensor; a tensor both change raises."""
    if a is None or b is None:
        return a or b

    def both(name: str, w: torch.Tensor) -> torch.Tensor | None:
        ra, rb = a(name, w), b(name, w)
        if ra is not None and rb is not None:
            raise ValueError(f"{name}: changed by both the quant spec and the transform")
        return rb if ra is None else ra

    return both


class Teacher:
    def __init__(self, model: torch.nn.Module, checkpoint: Path, device: torch.device, load_info: dict):
        self.model = model
        self.checkpoint = checkpoint
        self.device = device
        self.load_info = load_info  # {seconds, peak_host_bytes}
        self.precision = Precision("fp32")
        self.qsa = "sparse"
        self.transform: Transform | None = None
        self.transform_label: str | None = None
        self.quant: _quant.Spec | None = None  # resolved: every class -> format
        self._transform: Transform | None = None  # the quant spec's composed with `transform`
        self.run: Run | None = None
        self._handles: list = []
        self._parts = _precision.param_parts(model)
        self._classes = _quant.classify(model)
        table_ids = {
            id(m.ngram_embedding.weight) for m in model.modules() if isinstance(m, M.Qwen4MoeTextNGramEmbedding)
        }
        self._resident: dict[str, torch.nn.Parameter] = {}
        self._streamed: dict[torch.nn.Module, list[tuple[str, torch.nn.Parameter]]] = {}
        self._pristine: dict[str, torch.Tensor] = {}
        experts = {name: m for name, m in model.named_modules() if isinstance(m, M.Qwen4MoeTextExperts)}
        pin = device.type == "cuda"
        for name, p in model.named_parameters():
            p.requires_grad_(False)
            if id(p) in table_ids:
                continue
            owner = name.rsplit(".", 1)[0]
            if owner in experts:
                if pin:
                    p.data = p.data.pin_memory()
                self._streamed.setdefault(experts[owner], []).append((name, p))
            else:
                self._resident[name] = p
            self._pristine[name] = p.data
        for module in model.modules():
            for bn, b in list(module.named_buffers(recurse=False)):
                module._buffers[bn] = b.to(device)
        for module in self._streamed:
            module.register_forward_pre_hook(self._stream_in)
            module.register_forward_hook(self._stream_out)
        # embed_tokens stays on the host (2 GB in fp32; the GPU peak at 262,144 positions passed 30 GiB with it):
        # the lookup of a chunk's ids runs there and its rows move to the device
        embed = model.model.embed_tokens
        self._home = {f"model.embed_tokens.{n}": torch.device("cpu") for n, _ in embed.named_parameters()}
        embed.register_forward_pre_hook(lambda m, args: (args[0].cpu(), *args[1:]))
        embed.register_forward_hook(lambda m, args, out: out.to(self.device))

    @classmethod
    def load(cls, checkpoint: Path | str | None = None, device: str | torch.device = "cuda:0") -> "Teacher":
        """The checkpoint (default $TTIOM_QWEN4_CHECKPOINT_DIR) loaded and checked, placed on `device`, configured
        as the Teacher (fp32, sparse QSA, no transform)."""
        checkpoint = load.checkpoint_dir(checkpoint)
        device = torch.device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with usage() as used:
            model = load.load_model(checkpoint)
            model.eval()
            teacher = cls(model, checkpoint, device, {})
            teacher.configure()
        teacher.load_info = {"seconds": round(used.wall_s, 1), "peak_host_bytes": used.peak_host_bytes}
        return teacher

    # configuration

    def _weight(self, name: str, precision: Precision, transform: Transform | None) -> torch.Tensor:
        """pristine -> device -> transform -> the part's dtype -> its home (the host for embed_tokens)."""
        w = self._pristine[name].to(self.device, non_blocking=True, copy=transform is not None)
        if transform is not None:
            r = transform(name, w)
            if r is not None:
                if r.shape != w.shape or r.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError(
                        f"transform of {name}: {r.dtype} {tuple(r.shape)}, need bf16/fp32 {tuple(w.shape)}"
                    )
                w = r.to(self.device)
        return w.to(self._home.get(name, self.device), precision.dtype(self._parts[name]))

    def _stream_in(self, module, args):
        # all of the module's tensors first: a raising transform leaves none of them streamed in
        weights = [self._weight(name, self.precision, self._transform) for name, _ in self._streamed[module]]
        for (_, p), w in zip(self._streamed[module], weights, strict=True):
            p.data = w

    def _stream_out(self, module, args, output):
        for name, p in self._streamed[module]:
            p.data = self._pristine[name]

    def configure(
        self,
        precision: Precision | None = None,
        qsa: str = "sparse",
        transform: Transform | None = None,
        transform_label: str | None = None,
        quant: str | None = None,
    ) -> None:
        """Replaces every earlier configuration: dtypes, cast hooks, weight transform, QSA mode, fake quantization.
        `transform(name, w)` gets each pristine bf16 tensor on the device (resident ones now, Routed Experts at every
        stream-in) and returns its values (bf16 or fp32, same shape) or None (unchanged); `transform_label` names it
        in the manifest and is required with it. `quant` is a quant spec, `CLASS=FORMAT[,...]`: its weight classes
        become a weight transform composed with `transform`, its `kv` and `index_keys` are stored so in the cache, its
        `engram` rows so at the lookup. A tensor both the spec and `transform` change raises: a resident one here
        (this configuration then rolled back), a Routed Expert at its first stream-in (the forward fails; the
        configuration stays until the next `configure`, since probing every expert here would cost a full stream)."""
        if transform is not None and not transform_label:
            raise ValueError("a transform needs a transform_label for the manifest")
        if qsa not in _qsa.MODES:
            raise ValueError(f"qsa {qsa!r}: {' or '.join(_qsa.MODES)}")
        spec = None if quant is None else _quant.parse(quant)
        previous = (self.precision, self.qsa, self.transform, self.transform_label, self.quant)
        try:
            self._apply(
                precision or Precision("fp32"),
                qsa,
                transform,
                transform_label,
                None if spec is None else _quant.resolve(spec),
            )
        except BaseException:
            # a failing transform: the previous configuration again, so no half-configured model gives rows
            self._apply(*previous)
            raise

    def _apply(
        self, precision: Precision, qsa: str, transform: Transform | None, label: str | None, quant: _quant.Spec | None
    ) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
        self.precision, self.qsa, self.quant = precision, qsa, quant
        self.transform, self.transform_label = transform, label if transform is not None else None
        self._transform = _compose(_quant.weight_transform(quant, self._classes) if quant else None, transform)
        for name, p in self._resident.items():
            p.data = self._weight(name, precision, self._transform)
        for params in self._streamed.values():
            for name, p in params:
                p.data = self._pristine[name]
        self._handles = _precision.install(self.model, precision)
        if quant:
            self._handles += _quant.engram_hooks(self.model, quant["engram"])
        _qsa.set_mode(self.model, qsa)

    # forward and rows

    def forward(self, ids: Sequence[int], chunk: int = 2048) -> Iterator[tuple[int, torch.Tensor]]:
        """(start, final hidden states [n, hidden] in the stream's dtype) per chunk of `ids`, a fresh cache carried
        between the chunks."""
        if chunk < 1:
            raise ValueError(f"chunk {chunk}: need >= 1")
        n = len(ids)
        if n == 0:
            return
        for start, _, hidden, _ in self.calls(ids, [*range(chunk, n, chunk), n]):
            yield start, hidden

    def _new_cache(self):
        """A fresh cache: QuantCache when the quant spec stores K/V or the index keys rounded."""
        q = self.quant or {}
        if q.get("kv", "bf16") != "bf16" or q.get("index_keys", "bf16") != "bf16":
            return _quant.QuantCache(self.model.config, kv=q["kv"], index_keys=q["index_keys"])
        return DynamicCache(config=self.model.config)

    def calls(
        self, ids: Sequence[int], ends: Sequence[int], cache=None
    ) -> Iterator[tuple[int, int, torch.Tensor, object]]:
        """(start, end, final hidden states [end - start, hidden] in the stream's dtype, cache) per call: the calls
        [0, ends[0]), [ends[0], ends[1]), ... of `ids` on one cache. `ends` strictly increase and the last is
        len(ids). `cache` None is a fresh cache; a given cache is continued, positions offset by what it holds."""
        n = len(ids)
        ends = list(ends)
        if not ends or ends[0] < 1 or ends[-1] != n or any(b <= a for a, b in zip(ends, ends[1:], strict=False)):
            raise ValueError(f"ends {ends}: need strictly increasing positive ends, the last = len(ids) = {n}")
        x = torch.as_tensor(list(ids), dtype=torch.long, device=self.device).view(1, -1)
        if cache is None:
            cache, offset = self._new_cache(), 0
        else:
            offset = int(cache.get_seq_length())  # HF's own positions come from it
        s = 0
        for e in ends:
            with torch.no_grad():
                out = self.model.model(input_ids=x[:, s:e], cache=cache, use_cache=True)
            yield offset + s, offset + e, out.last_hidden_state[0], cache
            s = e

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """lm_head on ≤ HEAD_ROWS rows, in head's dtype."""
        with torch.no_grad():
            return self.model.lm_head(hidden.to(self.precision.dtype("head")))

    def segment_rows(self, ids: Sequence[int], chunk: int = 2048, last: int | None = None) -> list[Row]:
        """The rows of positions 0 … len(ids) - 2, or with `last` only the last `last` of them, numbered from the
        segment's start; made per lm_head slice. The slices start at each chunk's start whatever `last` is, so a
        `last` run's rows are bitwise the full run's (a matmul's bits can depend on its row count)."""
        n = len(ids)
        first = 0 if last is None else max(0, n - 1 - last)
        rows: list[Row] = []
        for s, hidden in self.forward(ids, chunk):
            end = min(s + hidden.size(0), n - 1)
            for lo in range(s, end, HEAD_ROWS):
                hi = min(end, lo + HEAD_ROWS)
                if hi <= first:
                    continue
                logits = self.logits(hidden[lo - s : hi - s]).float().cpu()
                rows += [
                    dataclasses.replace(r, pos=r.pos + lo)
                    for r in rows_from_logits(ids[lo : hi + 1], logits, EOS)
                    if r.pos + lo >= first
                ]
                del logits
            del hidden
        return rows

    def rows(self, segments: Mapping[str, Sequence[int]], chunk: int = 2048, last: int | None = None):
        """{segment: [Row]} for every segment; records the run's time and peaks for the manifest."""
        if last is not None and last < 1:
            raise ValueError(f"last {last}: need >= 1")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        with usage() as used:
            out = {name: self.segment_rows(ids, chunk, last) for name, ids in segments.items()}
            if cuda:
                torch.cuda.synchronize(self.device)
        peak_gpu = torch.cuda.max_memory_reserved(self.device) if cuda else 0
        self.run = Run(chunk, last, round(used.wall_s, 1), peak_gpu, used.peak_host_bytes)
        return out

    def checkpoint_info(self) -> dict:
        """The manifests' checkpoint block: its directory and the sha256 of its config and index."""
        index = self.checkpoint / "model.safetensors.index.json"
        return {
            "dir": str(self.checkpoint),
            "config_sha256": _manifest.sha256(self.checkpoint / "config.json"),
            "index_sha256": _manifest.sha256(index) if index.exists() else None,
        }

    def manifest(self, ids_file: Path) -> dict:
        if self.run is None:
            raise ValueError("no rows run to write")
        return {
            "tool": TOOL,
            "checkpoint": self.checkpoint_info(),
            "ids_sha256": _manifest.sha256(ids_file),
            "precision": str(self.precision),
            "qsa": self.qsa,
            "chunk": self.run.chunk,
            "last": self.run.last,
            "eos": EOS,
            "transform": self.transform_label,
            "quant": self.quant,
            "versions": versions(),
            "peak_gpu_bytes": self.run.peak_gpu_bytes,
            "peak_host_bytes": self.run.peak_host_bytes,
            "wall_seconds": self.run.wall_seconds,
            "load": self.load_info,
            "argv": sys.argv,
        }

    def write(self, out: Path | str, ids_file: Path | str, rows: Mapping[str, Sequence[Row]]) -> None:
        """teacher.tsv, its .seg.json and manifest.json (written last) in `out`."""
        _manifest.write(Path(out), self.manifest(Path(ids_file)), rows, eos=EOS)
