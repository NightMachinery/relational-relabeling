"""Wise-fluent fine-tuning: its loss terms, its text passages and their preparation.

Wise fluent is a fine-tuning recipe that teaches the relabeled relation while
keeping the model's language modeling intact. It is NOT the recipe of the
published paper: the paper's runs trained the plain first-token loss
(``--recipe plain`` of ``examples/finetune_reference.py``); wise fluent is a
later experiment. One optimizer step over ``m``
training records (labels ``y_1..y_n``) and ``P`` text passages minimizes

    1/m  * sum_records [ CE(y_1) + alpha/(n-1) * sum_{i=2..n} CE(y_i) ]      whole label
  + gamma/m  * sum_records mean_{j=1..16} KL(p0 || p) on the continuation    continuation term
  + lambda/P * sum_passages mean_{t=1..128} KL(p0 || p) on the passage       text term

with ``alpha = gamma = lambda = 1``. Every cross entropy and KL is over the full
vocabulary. ``p0`` is a frozen copy of the pretrained model and ``p`` the model
being trained; the KL is the forward one, KL(p0 || p) = sum_v p0(v) (log p0(v)
- log p(v)). A one-token label contributes only CE(y_1); no stop token follows
the label.

- The **continuation** of a record is the pretrained model's greedy 16-token
  continuation of its ``prompt + label`` tokens, computed once before training
  (`greedy_continuations`). The student and ``p0`` both read ``prompt + label +
  c[:-1]`` (teacher forcing); the 16 positions compared are the ones that
  predict ``c_1..c_16``.
- The **passages** are ordinary text, 128 tokens each, stored without a BOS
  (`PassageArray`, built by `prepare_passages`). With a BOS-adding tokenizer the
  model reads ``[BOS] + x[:-1]``, so the 128 positions are p(. | x_<t) for
  t = 1..128; without one it reads ``x``. Optimizer step ``s`` (0-based, counted
  over the whole run) uses rows ``[s*P, (s+1)*P)``, so no passage is used twice.

The training loop that combines the terms is ``examples/finetune_reference.py``;
``docs/finetune.md`` explains both.

Needs torch, and numpy for passage arrays. Both are imported inside the
functions, so importing this module loads neither.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .core import SLOT
from .errors import RelabelError

__all__ = [
    "WiseFluent",
    "PassageError",
    "PassageArray",
    "LabelExample",
    "ContExample",
    "template_fragments",
    "tokenizer_fingerprint",
    "prepare_passages",
    "passage_inputs",
    "kl_and_ce",
    "whole_label_loss_sum",
    "greedy_continuations",
    "cont_examples",
    "cont_kl_sum",
    "passage_kl_sum",
    "measure_text",
]

#: Default seed of the document order in `prepare_passages`.
PASSAGE_SEED = 20261202
#: Documents tokenized per batch while preparing passages.
PREPARE_BATCH = 2000
#: Template wording at least this long, outside the subject slot, must not
#: occur in a passage (`template_fragments`).
FRAGMENT_MIN_CHARS = 20
#: Records per forward when computing the greedy continuations.
CONT_BATCH = 16


class PassageError(RelabelError):
    """A passage array or its source text is missing, inconsistent or too small."""


@dataclass(frozen=True)
class WiseFluent:
    """The wise-fluent weights. ``WiseFluent()`` is the recipe as defined above."""

    alpha: float = 1.0        # weight of the label's remaining tokens (their mean)
    cont_weight: float = 1.0  # gamma, the continuation KL
    cont_len: int = 16        # continuation tokens per record
    keep_weight: float = 1.0  # lambda, the passage KL
    passage_len: int = 128    # tokens per passage

    def __post_init__(self) -> None:
        if self.cont_len < 1 or self.passage_len < 1:
            raise ValueError("cont_len and passage_len must be >= 1")
        if min(self.alpha, self.cont_weight, self.keep_weight) < 0:
            raise ValueError("alpha, cont_weight and keep_weight must be >= 0")

    def record(self) -> dict[str, Any]:
        return {"alpha": self.alpha, "cont_weight": self.cont_weight, "cont_len": self.cont_len,
                "keep_weight": self.keep_weight, "passage_len": self.passage_len}


# ------------------------------------------------------------------ passages --


def _np():
    try:
        import numpy
    except ImportError as exc:  # pragma: no cover - the train extra installs it
        raise PassageError("passage arrays need numpy (pip install '.[train]')") from exc
    return numpy


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tokenizer_fingerprint(tokenizer: Any) -> str:
    """sha256 of the tokenizer's vocabulary (token -> id), special tokens included.

    Two tokenizers with the same fingerprint map every token string to the
    same id, so passages tokenized by one are valid for the other.
    """
    vocab = sorted((str(k), int(v)) for k, v in tokenizer.get_vocab().items())
    blob = json.dumps(vocab, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def sidecar_path(path: str | os.PathLike[str]) -> Path:
    """Where a passage array's provenance lives: ``<array>.json``."""
    return Path(str(path) + ".json")


class PassageArray:
    """A passage array (``.npy``, integer token ids, shape ``(N, passage_len)``) and its sidecar.

    The sidecar ``<array>.json`` must give ``tokenizer``, ``passage_len``,
    ``shape`` and the array's ``sha256``; the file is hashed on load and must
    match. `prepare_passages` writes both.
    """

    def __init__(self, path: str | os.PathLike[str], passage_len: int = 128):
        np = _np()
        self.path = Path(path)
        side = sidecar_path(self.path)
        if not self.path.is_file():
            raise PassageError(f"no passage array at {self.path}")
        if not side.is_file():
            raise PassageError(f"{self.path} has no provenance file {side.name}; prepare passages "
                               f"with examples/prepare_passages.py, which writes both")
        try:
            self.info = json.loads(side.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PassageError(f"{side}: unreadable: {exc}") from exc
        for key in ("tokenizer", "passage_len", "shape", "sha256"):
            if key not in self.info:
                raise PassageError(f"{side} lacks {key!r}")
        self.array = np.load(self.path, mmap_mode="r", allow_pickle=False)
        a = self.array
        if a.ndim != 2 or a.shape[1] != passage_len or not np.issubdtype(a.dtype, np.integer):
            raise PassageError(f"{self.path}: {a.dtype} {a.shape}, expected integer (N, {passage_len})")
        if self.info["passage_len"] != passage_len or list(self.info["shape"]) != list(a.shape):
            raise PassageError(f"{side} records passage_len {self.info['passage_len']} and shape "
                               f"{self.info['shape']}, the array is {list(a.shape)}")
        self.sha256 = _sha256_file(self.path)
        if self.sha256 != self.info["sha256"]:
            raise PassageError(f"{self.path} does not match the sha256 in {side.name}")

    def __len__(self) -> int:
        return int(self.array.shape[0])

    def check_tokenizer(self, model_id: str, revision: str | None, vocab_size: int,
                        fingerprint: str | None = None) -> None:
        """Refuse passages tokenized for another model, revision or vocabulary.

        The recorded tokenizer id and revision must equal ``model_id`` and
        ``revision`` exactly (both None for an unpinned local directory). When
        the sidecar records a `tokenizer_fingerprint`, it must equal
        ``fingerprint``. Every token id must be below ``vocab_size``.
        """
        if self.info["tokenizer"] != model_id:
            raise PassageError(f"{self.path} was tokenized with {self.info['tokenizer']!r}, "
                               f"not {model_id!r}")
        pinned = self.info.get("tokenizer_revision")
        if pinned != revision:
            raise PassageError(f"{self.path} was tokenized at revision {pinned!r}; this run "
                               f"uses {revision!r}. Pass the same --revision, or prepare "
                               f"passages with this one")
        recorded = self.info.get("tokenizer_fingerprint")
        if recorded is not None and fingerprint is not None and recorded != fingerprint:
            raise PassageError(f"{self.path} was tokenized with a different vocabulary than "
                               f"this tokenizer's (fingerprint mismatch)")
        lo, hi = int(self.array.min()), int(self.array.max())
        if lo < 0 or hi >= vocab_size:
            raise PassageError(f"{self.path} holds token ids {lo}..{hi}; the model has {vocab_size}")

    def need(self, total_steps: int, per_step: int) -> None:
        """Refuse a run that would use a passage twice."""
        if total_steps * per_step > len(self):
            raise PassageError(
                f"{self.path} has {len(self)} passages; this run needs {total_steps * per_step} "
                f"({total_steps} optimizer steps x {per_step}) so that none is used twice. "
                f"Prepare more passages or train fewer steps.")

    def rows(self, step: int, per_step: int, start: int, end: int):
        """Slots ``start:end`` of optimizer step ``step``'s passages."""
        assert 0 <= start <= end <= per_step
        np = _np()
        return np.array(self.array[step * per_step + start: step * per_step + end])

    def meta(self) -> dict[str, Any]:
        keep = ("tokenizer", "tokenizer_revision", "tokenizer_fingerprint", "passage_len",
                "shape", "source_name",
                "source_sha256", "seed", "rule", "n_prompt_fragments")
        return {"file": self.path.name, "sha256": self.sha256,
                **{k: self.info[k] for k in keep if k in self.info}}


def template_fragments(templates: Iterable[str], min_chars: int = FRAGMENT_MIN_CHARS) -> list[str]:
    """Every piece of a template outside its subject slot, stripped, ``min_chars`` or longer.

    `prepare_passages` skips any passage that contains one, so no passage
    holds a training prompt's fixed wording.
    """
    out = set()
    for template in templates:
        for piece in template.split(SLOT):
            piece = piece.strip()
            if len(piece) >= min_chars:
                out.add(piece)
    return sorted(out)


def _read_lines(source: Path) -> list[str]:
    """The file's lines exactly as ``text.splitlines()`` gives them, without holding ``text``."""
    opener = gzip.open if source.suffix == ".gz" else open
    out: list[str] = []
    with opener(source, "rt", encoding="utf-8") as fh:
        for line in fh:
            out.extend(line.splitlines())
    return out


def _infer_format(source: Path) -> str:
    name = source.name[:-3] if source.name.endswith(".gz") else source.name
    if name.endswith((".jsonl", ".json")):
        return "jsonl"
    if name.endswith(".txt"):
        return "lines"
    raise PassageError(f"cannot tell the format of {source.name}; pass fmt='jsonl' or 'lines'")


def prepare_passages(
    tokenizer: Any,
    source: str | os.PathLike[str],
    out: str | os.PathLike[str],
    n: int,
    *,
    tokenizer_id: str,
    tokenizer_revision: str | None = None,
    passage_len: int = 128,
    seed: int = PASSAGE_SEED,
    fmt: str | None = None,
    text_field: str = "text",
    fragments: Sequence[str] = (),
    batch: int = PREPARE_BATCH,
) -> dict[str, Any]:
    """Cut ``n`` passages from a local text file and write ``out`` (``.npy``) and its sidecar.

    A *document* is one line of ``source`` (Python's ``str.splitlines``): a JSON
    object whose ``text_field`` holds the text (``fmt="jsonl"``, e.g. a C4
    shard), or the line itself (``fmt="lines"``). ``.gz`` files are read
    directly. Documents are visited in the order
    ``numpy.random.default_rng(seed).permutation(number of lines)``; each is
    tokenized without special tokens, and the first ``passage_len`` tokens of a
    document that has at least that many become a passage, unless their decoded
    text contains one of ``fragments``. The first ``n`` such passages are kept.
    Refuses to write anything when the source runs out first, and never
    overwrites.
    """
    np = _np()
    source, out = Path(source), Path(out)
    side = sidecar_path(out)
    if out.suffix != ".npy":
        raise PassageError(f"{out}: the passage array must be a .npy file")
    for p in (out, side):
        if os.path.lexists(p):
            raise PassageError(f"{p} exists; passages are only written to a new path")
    if n < 1:
        raise PassageError("n must be >= 1")
    fmt = fmt or _infer_format(source)
    if fmt not in ("jsonl", "lines"):
        raise PassageError(f"unknown format {fmt!r}")
    lines = _read_lines(source)
    order = np.random.default_rng(seed).permutation(len(lines))
    frags = list(fragments)
    rows: list[list[int]] = []
    used: list[int] = []
    short = hit = 0
    done = False
    read = 0
    for i in range(0, len(order), batch):
        idx = order[i: i + batch]
        texts = []
        for j in idx:
            if fmt == "jsonl":
                doc = json.loads(lines[j])
                if not isinstance(doc, dict) or not isinstance(doc.get(text_field), str):
                    raise PassageError(f"{source.name} line {int(j) + 1} has no string {text_field!r}")
                texts.append(doc[text_field])
            else:
                texts.append(lines[j])
        enc = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for j, ids in zip(idx, enc):
            if len(ids) < passage_len:
                short += 1
                continue
            text = tokenizer.decode(ids[:passage_len])
            if any(f in text for f in frags):
                hit += 1
                continue
            rows.append(list(ids[:passage_len]))
            used.append(int(j))
            if len(rows) == n:
                done = True
                break
        read = i + len(enc)
        if done:
            break
    if not done:
        raise PassageError(f"{source.name} gave only {len(rows)} passages of {passage_len} tokens "
                           f"({len(lines)} documents, {short} too short, {hit} with template "
                           f"wording); {n} were asked for")
    arr = np.asarray(rows, dtype=np.int32)
    with open(out, "xb") as fh:
        np.save(fh, arr, allow_pickle=False)
    from . import __version__

    info = {
        "tokenizer": tokenizer_id,
        "tokenizer_revision": tokenizer_revision,
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "passage_len": passage_len,
        "bos": "not included; the trainer adds it",
        "source_name": source.name,
        "source_sha256": _sha256_file(source),
        "format": fmt,
        "text_field": text_field if fmt == "jsonl" else None,
        "seed": seed,
        "shape": list(arr.shape),
        "sha256": _sha256_file(out),
        "rule": f"first {passage_len} tokens of documents with >= {passage_len}, in seeded "
                f"permutation order, skipping passages containing a template fragment",
        "n_prompt_fragments": len(frags),
        "fragments": sorted(frags),
        "doc_line_index": used,
        "n_source_lines": len(lines),
        "n_docs_short": short,
        "n_docs_with_prompt_wording": hit,
        "n_docs_read": read,
        "toolkit_version": __version__,
    }
    with open(side, "x", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
        fh.write("\n")
    return info


# ------------------------------------------------------------- loss terms --
# Each term is a SUM over records or passages, computed in float32 from the
# logits; the trainer divides by the step's record and passage counts.


@dataclass(frozen=True)
class LabelExample:
    """A tokenized ``prompt + label``: ``ids`` and the label's token span ``[a, b)``."""

    ids: tuple[int, ...]
    a: int
    b: int


@dataclass(frozen=True)
class ContExample:
    """A record's teacher-forced input ``prompt + label + c[:-1]`` and its continuation ``c``.

    Output positions ``start .. start + len(cont) - 1`` predict ``c_1..c_k``;
    ``start`` is the index of the label's last token.
    """

    ids: tuple[int, ...]
    cont: tuple[int, ...]
    start: int


def passage_inputs(x: Any, bos_id: int | None, device: Any):
    """``(input_ids, targets)`` for passages ``x`` (b, n).

    ``[BOS] + x[:-1]`` and ``x`` when there is a BOS; otherwise ``x`` and ``x``
    shifted left (the last position then has no target and is marked -100).
    """
    import numpy as np
    import torch

    x = torch.tensor(np.asarray(x, dtype=np.int64))  # a copy: passage arrays are read-only maps
    if bos_id is not None:
        ids = torch.cat([torch.full((x.shape[0], 1), bos_id, dtype=torch.long), x[:, :-1]], dim=1)
        tgt = x
    else:
        ids = x
        tgt = torch.cat([x[:, 1:], torch.full((x.shape[0], 1), -100, dtype=torch.long)], dim=1)
    return ids.to(device), tgt.to(device)


def kl_and_ce(logits: Any, ref_logits: Any | None, targets: Any | None):
    """Per-row mean KL(ref || model) over positions, and per-row mean CE of ``targets``.

    logits, ref_logits: (b, n, V), computed in float32. Returns ``(kl (b,) or
    None, ce (b,) or None)``.
    """
    import torch.nn.functional as F

    logp = F.log_softmax(logits.float(), dim=-1)
    kl = ce = None
    if ref_logits is not None:
        logq = F.log_softmax(ref_logits.float(), dim=-1)
        kl = (logq.exp() * (logq - logp)).sum(-1).mean(-1)
    if targets is not None:
        valid = targets != -100
        tok = -logp.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        ce = (tok * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    return kl, ce


def passage_kl_sum(model, ref_model, x, bos_id: int | None, device, amp: Callable) -> Any:
    """Sum over passages ``x`` of each passage's mean KL(p0 || p): the text term's numerator."""
    import torch

    ids, _ = passage_inputs(x, bos_id, device)
    with torch.no_grad(), amp():
        ref = ref_model(input_ids=ids, use_cache=False).logits
    with amp():
        cur = model(input_ids=ids, use_cache=False).logits
    kl, _ = kl_and_ce(cur, ref, None)
    return kl.sum()


def whole_label_loss_sum(model, batch: Sequence[LabelExample], pad_id: int, alpha: float,
                         device, amp: Callable) -> Any:
    """Sum over records of ``CE(y_1) + alpha/(n-1) * sum_{i=2..n} CE(y_i)`` (``CE(y_1)`` when n = 1).

    Right-padded batch with an attention mask; position p predicts token p + 1.
    """
    import torch
    import torch.nn.functional as F

    width = max(len(e.ids) for e in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    weight = torch.zeros((len(batch), width), dtype=torch.float32)
    for i, e in enumerate(batch):
        ids[i, : len(e.ids)] = torch.tensor(e.ids, dtype=torch.long)
        mask[i, : len(e.ids)] = 1
        n = e.b - e.a
        weight[i, e.a] = 1.0
        if n > 1:
            weight[i, e.a + 1: e.b] = alpha / (n - 1)
    ids, mask, weight = ids.to(device), mask.to(device), weight.to(device)
    with amp():
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    tok = -logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (tok * weight[:, 1:]).sum()


def _keeps_last_logits(model) -> bool:
    try:
        return "logits_to_keep" in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return False


def greedy_continuations(ref_model, sequences: Sequence[Sequence[int]], n: int, device,
                         amp: Callable, bs: int = CONT_BATCH) -> list[tuple[int, ...]]:
    """The pretrained model's greedy ``n``-token continuation of each token sequence.

    Argmax over the full vocabulary at every step, exactly ``n`` tokens (an
    end-of-text token is kept like any other). No KV cache and no padding:
    sequences are grouped by length (then input order) into batches of up to
    ``bs`` equal-length rows, and each step is a full forward, so the result is
    deterministic.
    """
    import torch

    ref_model.eval()
    last = {"logits_to_keep": 1} if _keeps_last_logits(ref_model) else {}
    order = sorted(range(len(sequences)), key=lambda i: (len(sequences[i]), i))
    out: list[Any] = [None] * len(sequences)
    groups: list[list[int]] = []
    for i in order:
        if groups and len(groups[-1]) < bs and len(sequences[groups[-1][0]]) == len(sequences[i]):
            groups[-1].append(i)
        else:
            groups.append([i])
    with torch.no_grad():
        for g in groups:
            ids = torch.tensor([list(sequences[i]) for i in g], dtype=torch.long, device=device)
            new = []
            for _ in range(n):
                with amp():
                    logits = ref_model(input_ids=ids, use_cache=False, **last).logits[:, -1, :]
                nxt = logits.float().argmax(-1, keepdim=True)
                new.append(nxt)
                ids = torch.cat([ids, nxt], dim=1)
            for i, c in zip(g, torch.cat(new, dim=1).cpu().tolist()):
                out[i] = tuple(c)
    return out


def cont_examples(example: LabelExample, cont: Sequence[int]) -> ContExample:
    """The teacher-forced continuation input of one record."""
    c = tuple(cont)
    return ContExample(ids=tuple(example.ids) + c[:-1], cont=c, start=len(example.ids) - 1)


def cont_kl_sum(model, ref_model, batch: Sequence[ContExample], pad_id: int, device,
                amp: Callable) -> Any:
    """Sum over records of the mean KL(p0 || p) over the continuation positions.

    Right-padded batch; ``p0`` runs on the same ids without gradient, so at the
    pretrained weights every term is exactly zero.
    """
    import torch

    width = max(len(e.ids) for e in batch)
    k = len(batch[0].cont)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    pos = torch.zeros((len(batch), k), dtype=torch.long)
    for i, e in enumerate(batch):
        assert len(e.cont) == k and len(e.ids) == e.start + k
        ids[i, : len(e.ids)] = torch.tensor(e.ids, dtype=torch.long)
        mask[i, : len(e.ids)] = 1
        pos[i] = torch.arange(e.start, e.start + k)
    ids, mask, pos = ids.to(device), mask.to(device), pos.to(device)
    with torch.no_grad(), amp():
        ref = ref_model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    with amp():
        cur = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    sel = pos.unsqueeze(-1).expand(-1, -1, cur.shape[-1])
    kl, _ = kl_and_ce(cur.gather(1, sel), ref.gather(1, sel), None)
    return kl.sum()


def measure_text(model, ref_model, x, bos_id: int | None, device, amp: Callable = contextlib.nullcontext,
                 batch_size: int = 16) -> dict[str, Any]:
    """Mean per-token cross entropy of ``model`` on passages ``x``, and mean KL(p0 || model).

    ``ref_model`` None measures cross entropy only.
    """
    import torch

    was_training = model.training
    model.eval()
    kls, ces = [], []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            ids, tgt = passage_inputs(x[i: i + batch_size], bos_id, device)
            with amp():
                cur = model(input_ids=ids, use_cache=False).logits
                ref = ref_model(input_ids=ids, use_cache=False).logits if ref_model is not None else None
            kl, ce = kl_and_ce(cur, ref, tgt)
            ces.append(ce.cpu())
            if kl is not None:
                kls.append(kl.cpu())
    model.train(was_training)
    ce = torch.cat(ces).double()
    out = {"n_passages": int(len(ce)), "ce_mean": float(ce.mean())}
    if kls:
        out["kl_mean"] = float(torch.cat(kls).double().mean())
    return out
