"""Reference fine-tuning on an exported bundle: wise fluent by default.

    python examples/finetune_reference.py BUNDLE --model PATH_OR_HF_ID \\
        [--model-id HF_ID] [--revision COMMIT_SHA] \\
        --passages PASSAGES.npy --out RESULTS.json

    python examples/finetune_reference.py BUNDLE --model ... --recipe plain --out RESULTS.json

Needs torch, transformers and numpy (``pip install '.[train]'``). A single
process, meant to be read. It

1. loads and verifies the bundle (`relational_relabeling.load_bundle`);
2. checks that the model is the one the bundle was built for, and, for a bundle
   from `build_experiment`, that the tokenizer revision is the recorded one;
3. preflights every record: the tokens of ``prompt + target`` must start with
   the tokens of ``prompt`` and the rest must decode to the target; every label
   must have one first token in every context, and no two labels may share it;
   batched right-padded logits must equal unbatched ones;
4. trains ALL parameters with AdamW on the ``train`` split, with one of two
   recipes:

   - ``wise-fluent`` (default; a later recipe, not the published paper's):
     the whole label (first token, plus the mean of the remaining label
     tokens), plus the forward KL to the frozen pretrained
     model on its own 16-token greedy continuation of ``prompt + label``, plus
     the forward KL on 16 passages of ordinary text per optimizer step
     (``--passages``, see examples/prepare_passages.py). Without passages it
     stops; it never falls back to ``plain``.
   - ``plain``: cross entropy of the label's first token only, the loss of the
     published paper's runs.

   Both use the paper's schedule: 16 records per optimizer step (4 per
   forward, 4 accumulated), 20 epochs, peak learning rate 1e-5 with linear
   warmup over 10% of the steps and cosine decay to 0.1 of the peak, seed 0;
5. scores ``heldout_eval`` (held-out subjects, reserved template) before and
   after training: a record is correct when the argmax over the WHOLE
   vocabulary is the label's first token, and the headline number is the
   class-balanced accuracy (mean over labels of per-label accuracy).

Models load with ``local_files_only=True`` and ``trust_remote_code=False``:
nothing is downloaded and no model code from the hub is executed. A hub id
needs ``--revision`` (a 40-character commit sha already in the local cache).
See docs/finetune.md for the recipe, costs and differences from the original
runs.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import relational_relabeling as rr
from relational_relabeling import wise as W

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
RECIPES = ("wise-fluent", "plain")


class PreflightError(ValueError):
    """The model, tokenizer, passages or bundle cannot be trained or scored correctly."""


@dataclass(frozen=True)
class Example:
    """One record, tokenized: ``ids`` of ``prompt + target``; the target starts at ``a``."""

    ids: tuple[int, ...]
    a: int
    label: str

    @property
    def prompt_ids(self) -> tuple[int, ...]:
        return self.ids[: self.a]

    @property
    def target_id(self) -> int:
        return self.ids[self.a]

    def whole(self) -> W.LabelExample:
        return W.LabelExample(ids=self.ids, a=self.a, b=len(self.ids))


@dataclass(frozen=True)
class Settings:
    """Optimization settings. The defaults are those of the published paper's runs."""

    epochs: int = 20
    lr: float = 1e-5
    batch_size: int = 4          # records per forward
    eff_batch: int = 16          # records per optimizer step (= passages per step)
    warmup_frac: float = 0.1
    lr_floor: float = 0.1        # cosine decays to lr_floor * lr
    seed: int = 0
    grad_clip: float = 1.0
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.0
    dtype: str = "auto"          # compute dtype: auto (bfloat16 on cuda, else float32), float32, bfloat16

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "eff_batch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise PreflightError(f"{name} must be a positive integer, got {value!r}")
        self.accum  # noqa: B018 - refuses an effective batch that is not a multiple

    @property
    def accum(self) -> int:
        if self.batch_size < 1 or self.eff_batch % self.batch_size:
            raise PreflightError(f"--eff-batch {self.eff_batch} is not a multiple of "
                                 f"--batch-size {self.batch_size}")
        return self.eff_batch // self.batch_size


# ------------------------------------------------------ pure helpers (no torch) --


def balanced_accuracy(rows: Iterable[tuple[str, bool]]) -> dict[str, Any]:
    """Class-balanced and plain accuracy from ``(label, correct)`` pairs."""
    per: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for label, correct in rows:
        per[label][0] += int(bool(correct))
        per[label][1] += 1
    if not per:
        raise PreflightError("nothing to score")
    n = sum(t for _, t in per.values())
    return {
        "class_balanced_accuracy": sum(c / t for c, t in per.values()) / len(per),
        "accuracy": sum(c for c, _ in per.values()) / n,
        "n_records": n,
        "n_labels": len(per),
        "per_label": {k: {"correct": c, "n": t} for k, (c, t) in sorted(per.items())},
    }


def check_model_identity(exp: rr.Experiment, model_id: str, revision: str | None) -> None:
    """Refuse a model or tokenizer revision other than the bundle's own."""
    if model_id != exp.model:
        raise PreflightError(
            f"the bundle was built for {exp.model!r}, not {model_id!r}: subjects, merged "
            f"answers and the split depend on the tokenizer, so they do not transfer"
        )
    generation = exp.metadata.get("generation")
    pinned = generation.get("tokenizer") if isinstance(generation, dict) else None
    if isinstance(pinned, dict):
        if pinned.get("id") != model_id:
            raise PreflightError(
                f"the bundle's tokenizer is {pinned.get('id')!r}, not the model {model_id!r}"
            )
        if revision is None or pinned.get("revision") != revision:
            raise PreflightError(
                f"the bundle was built with tokenizer revision {pinned.get('revision')!r}; "
                f"pass that exact --revision (got {revision!r})"
            )


def label_tokens(examples: Sequence[Example]) -> dict[str, int]:
    """``label -> first token id``; refuses unstable or shared first tokens."""
    seen: dict[str, set[int]] = defaultdict(set)
    for e in examples:
        seen[e.label].add(e.target_id)
    unstable = {k: sorted(v) for k, v in seen.items() if len(v) > 1}
    if unstable:
        raise PreflightError(f"labels whose first token depends on the context: {unstable}")
    tokens = {k: next(iter(v)) for k, v in seen.items()}
    by_token: dict[int, list[str]] = defaultdict(list)
    for label, t in tokens.items():
        by_token[t].append(label)
    shared = [v for v in by_token.values() if len(v) > 1]
    if shared:
        raise PreflightError(f"labels that share a first token and cannot be told apart: {shared}")
    return tokens


def step_bounds(n: int, eff: int) -> list[tuple[int, int]]:
    """``[start, end)`` of each optimizer step in the epoch's order: ``ceil(n / eff)`` steps.

    Every record is used once per epoch; the last step takes the remainder.
    """
    if eff < 1:
        raise PreflightError(f"the effective batch must be positive, got {eff}")
    return [(s, min(s + eff, n)) for s in range(0, max(n, 0), eff)]


def micro_slices(m: int, batch_size: int, accum: int) -> list[tuple[int, int]]:
    """The forwards of a step of ``m`` records, ``batch_size`` each, at most ``accum``."""
    micro = min(accum, max(1, -(-m // batch_size))) if m > 0 else 0
    return [(min(k * batch_size, m), min(k * batch_size + batch_size, m)) for k in range(micro)]


def lr_scale(step: int, total: int, warmup: int, floor: float) -> float:
    """Linear warmup then cosine decay to ``floor``, as a multiple of ``lr``.

    The trainer passes the 1-based step, so the first step does not run at 0.
    """
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def schedule(n: int, s: Settings) -> dict[str, int]:
    """Steps per epoch, total steps and warmup steps of a run over ``n`` records."""
    if n < 1:
        raise PreflightError("the bundle has no training records")
    per_epoch = len(step_bounds(n, s.eff_batch))
    total = per_epoch * s.epochs
    return {"steps_per_epoch": per_epoch, "total_steps": total,
            "warmup_steps": max(1, int(s.warmup_frac * total))}


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    """The example order of one epoch, a pure function of ``(n, seed, epoch)``."""
    import torch

    generator = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
    return torch.randperm(n, generator=generator).tolist()


def _ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text)["input_ids"])


def encode_records(tokenizer: Any, records: Sequence[dict]) -> list[Example]:
    """Tokenize ``prompt + target`` and check the prompt/target token boundary of each."""
    out = []
    for r in records:
        prompt = _ids(tokenizer, r["prompt"])
        full = _ids(tokenizer, r["prompt"] + r["target"])
        if not prompt:
            raise PreflightError(f"empty tokenization of prompt {r['prompt']!r}")
        if len(full) <= len(prompt) or full[: len(prompt)] != prompt:
            raise PreflightError(
                f"the tokens of prompt + target do not extend the tokens of the prompt "
                f"for subject {r['subject']!r} (does the tokenizer append an end token, or "
                f"merge across the boundary?): prompt ends {prompt[-3:]}, "
                f"full {full[len(prompt) - 3 : len(prompt) + 2]}"
            )
        a = len(prompt)
        piece = tokenizer.decode([full[a]]).strip()
        if not piece or not r["target"].strip().startswith(piece):
            raise PreflightError(
                f"the first target token of {r['target']!r} decodes to {piece!r}, which is "
                f"not the start of the label"
            )
        whole = tokenizer.decode(full[a:]).strip()
        if whole != r["target"].strip():
            raise PreflightError(
                f"the target tokens of {r['target']!r} decode to {whole!r}; the label "
                f"would be trained as different text"
            )
        out.append(Example(tuple(full), a, r["label"]))
    return out


def bos_of(tokenizer: Any) -> int | None:
    """The BOS id the tokenizer prepends, or None when it prepends nothing.

    Passages are stored without one, so the trainer adds it exactly as the
    tokenizer would. Anything other than one leading BOS is refused.
    """
    probe = list(tokenizer("x")["input_ids"])
    bare = list(tokenizer("x", add_special_tokens=False)["input_ids"])
    if probe == bare:
        return None
    if probe[1:] != bare or probe[0] != tokenizer.bos_token_id:
        raise PreflightError(
            f"the tokenizer adds {probe} around {bare}, which is not one leading BOS; "
            f"passages cannot be fed the way prompts are")
    return int(probe[0])


# ----------------------------------------------------------------- torch parts --


def compute_dtype(settings: Settings, device: str):
    import torch

    if settings.dtype == "auto":
        return torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    if settings.dtype not in ("float32", "bfloat16"):
        raise PreflightError(f"--dtype must be auto, float32 or bfloat16, not {settings.dtype!r}")
    return getattr(torch, settings.dtype)


def amp_factory(settings: Settings, device: str) -> Callable:
    """A factory of fresh per-forward autocast contexts (none when computing in float32).

    Weights and optimizer states stay float32; one context per forward, left
    before the backward pass, with ``cache_enabled=False`` so no cast weight
    survives an optimizer step.
    """
    import torch

    dtype = compute_dtype(settings, device)
    if dtype == torch.float32:
        return contextlib.nullcontext
    return partial(torch.autocast, device_type=torch.device(device).type, dtype=dtype,
                   cache_enabled=False)


def pad_batch(examples: Sequence[Example], device: str):
    """Right-pad prompts; return ids, attention mask and each prompt's last index."""
    import torch

    width = max(len(e.prompt_ids) for e in examples)
    ids = torch.zeros((len(examples), width), dtype=torch.long)
    mask = torch.zeros((len(examples), width), dtype=torch.long)
    for i, e in enumerate(examples):
        ids[i, : len(e.prompt_ids)] = torch.tensor(e.prompt_ids, dtype=torch.long)
        mask[i, : len(e.prompt_ids)] = 1
    last = torch.tensor([len(e.prompt_ids) - 1 for e in examples], dtype=torch.long)
    return ids.to(device), mask.to(device), last.to(device)


def next_token_logits(model: Any, examples: Sequence[Example], device: str,
                      amp: Callable = contextlib.nullcontext):
    """Whole-vocabulary logits at each prompt's last position, shape (batch, vocab)."""
    import torch

    ids, mask, last = pad_batch(examples, device)
    with amp():
        logits = model(input_ids=ids, attention_mask=mask).logits
    return logits[torch.arange(len(examples), device=logits.device), last].float()


def check_padding(model: Any, examples: Sequence[Example], device: str, atol: float = 1e-4) -> float:
    """Batched right-padded logits must match one-at-a-time logits (float32)."""
    import torch

    sample = sorted(examples, key=lambda e: len(e.prompt_ids))
    sample = sample[:2] + sample[-2:]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        batched = next_token_logits(model, sample, device)
        single = torch.cat([next_token_logits(model, [e], device) for e in sample])
    model.train(was_training)
    diff = float((batched - single).abs().max())
    if diff > atol:
        raise PreflightError(
            f"padded and unpadded logits differ by {diff:.2e}; this model does not handle "
            f"right padding with an attention mask as this script assumes"
        )
    return diff


def evaluate(model: Any, examples: Sequence[Example], *, batch_size: int, device: str,
             amp: Callable = contextlib.nullcontext) -> dict:
    """Whole-vocabulary argmax at the first target position, class-balanced."""
    import torch

    was_training = model.training
    model.eval()
    rows = []
    with torch.no_grad():
        for s in range(0, len(examples), batch_size):
            chunk = examples[s : s + batch_size]
            pred = next_token_logits(model, chunk, device, amp).argmax(dim=-1).tolist()
            rows += [(e.label, p == e.target_id) for e, p in zip(chunk, pred)]
    model.train(was_training)
    return balanced_accuracy(rows)


def first_token_batch(examples: Sequence[Example], pad_id: int, device: str):
    """Right-padded ``prompt + target`` with labels -100 everywhere but the target's first token."""
    import torch

    width = max(len(e.ids) for e in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    mask = torch.zeros((len(examples), width), dtype=torch.long)
    for i, e in enumerate(examples):
        row = torch.tensor(e.ids, dtype=torch.long)
        ids[i, : len(e.ids)] = row
        mask[i, : len(e.ids)] = 1
        labels[i, e.a] = row[e.a]
    return ids.to(device), labels.to(device), mask.to(device)


def frozen_reference(model: Any, ref_model: Any | None = None) -> Any:
    """The frozen pretrained model ``p0``: a copy of ``model`` before training, or ``ref_model``.

    A supplied ``ref_model`` must be a separate module with exactly the
    model's current parameters.
    """
    import torch

    if ref_model is None:
        ref_model = copy.deepcopy(model)
    if ref_model is model:
        raise PreflightError("the reference model must be a separate copy, not the model itself")
    own = {p.data_ptr() for p in model.parameters()}
    ref_params = dict(ref_model.named_parameters())
    if any(p.data_ptr() in own for p in ref_params.values()):
        raise PreflightError("the reference model shares parameters with the model being trained")
    cur = dict(model.named_parameters())
    if cur.keys() != ref_params.keys() or any(
            not torch.equal(cur[k].detach(), ref_params[k].detach().to(cur[k].device))
            for k in cur):
        raise PreflightError("the reference model's parameters are not the model's pretrained ones")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    return ref_model


def train(
    model: Any,
    examples: Sequence[Example],
    settings: Settings,
    *,
    recipe: str = "wise-fluent",
    device: str = "cpu",
    pad_id: int = 0,
    wise: W.WiseFluent | None = None,
    ref_model: Any = None,
    passages: W.PassageArray | None = None,
    conts: Sequence[W.ContExample] | None = None,
    bos_id: int | None = None,
) -> list[dict]:
    """Full-parameter AdamW over ``examples`` under ``recipe``. Returns one record per epoch.

    Per optimizer step of ``m`` records, every forward of ``batch_size``
    records contributes (its share of) the step's loss and is backpropagated
    at once:

    - plain: the mean, over the step's records, of the first-token cross entropy;
    - wise-fluent: the whole-label loss summed over the forward's records / m,
      plus ``cont_weight`` x their continuation KL sum / m, plus ``keep_weight``
      x the KL sum over this forward's ``batch_size`` passages / ``eff_batch``.

    Forward k of global optimizer step s reads passage rows
    ``s*eff_batch + k*batch_size ...``; the short last step of an epoch runs
    fewer forwards, so it reads fewer passages and still divides by
    ``eff_batch``; this short-step rule is part of the recipe. ``conts`` is
    aligned with ``examples``.
    """
    import torch

    if recipe not in RECIPES:
        raise PreflightError(f"recipe must be one of {RECIPES}, not {recipe!r}")
    fluent = recipe == "wise-fluent"
    if fluent and (wise is None or ref_model is None or passages is None or conts is None):
        raise PreflightError("wise-fluent needs its options, the frozen reference model, "
                             "passages and continuations")
    accum = settings.accum
    eff = settings.eff_batch
    sched = schedule(len(examples), settings)
    total_steps, warmup = sched["total_steps"], sched["warmup_steps"]
    if fluent:
        passages.need(total_steps, eff)
    amp = amp_factory(settings, device)
    for p in model.parameters():
        if p.is_floating_point() and p.dtype != torch.float32:
            raise PreflightError(f"parameters must be float32 (found {p.dtype}); the compute "
                                 f"dtype is set with --dtype")

    torch.manual_seed(settings.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, betas=settings.betas,
                                  eps=settings.eps, weight_decay=settings.weight_decay)
    history = []
    step = 0
    for epoch in range(1, settings.epochs + 1):
        model.train()
        order = epoch_order(len(examples), settings.seed, epoch)
        total_task, total_n = 0.0, 0
        keep_sum, keep_n, cont_sum, cont_n = 0.0, 0, 0.0, 0
        norms = []
        first_step = step
        for start, end in step_bounds(len(examples), eff):
            chunk = [order[i] for i in range(start, end)]
            m = len(chunk)
            optimizer.zero_grad(set_to_none=True)
            for k, (s, e) in enumerate(micro_slices(m, settings.batch_size, accum)):
                batch = [examples[i] for i in chunk[s:e]]
                if not fluent:
                    ids, labels, mask = first_token_batch(batch, pad_id, device)
                    with amp():
                        loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
                    micro = int((labels[:, 1:] != -100).sum())
                    (loss * (micro / m)).backward()
                    total_task += float(loss.detach()) * micro
                    total_n += micro
                    continue
                task = W.whole_label_loss_sum(model, [x.whole() for x in batch], pad_id,
                                              wise.alpha, device, amp)
                total = task * (1.0 / m)
                x = passages.rows(step, eff, k * settings.batch_size, (k + 1) * settings.batch_size)
                kl = W.passage_kl_sum(model, ref_model, x, bos_id, device, amp)
                total = total + wise.keep_weight * kl / eff
                cb = [conts[i] for i in chunk[s:e]]
                ckl = W.cont_kl_sum(model, ref_model, cb, pad_id, device, amp)
                total = total + ckl * (wise.cont_weight / m)
                total.backward()
                total_task += float(task.detach())
                total_n += len(batch)
                keep_sum += float(kl.detach())
                keep_n += len(x)
                cont_sum += float(ckl.detach())
                cont_n += len(cb)
            pre_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
            norms.append(round(float(pre_clip), 5))
            for group in optimizer.param_groups:
                group["lr"] = settings.lr * lr_scale(step + 1, total_steps, warmup, settings.lr_floor)
            optimizer.step()
            step += 1
        record = {"epoch": epoch, "train_loss": total_task / max(total_n, 1),
                  "records": len(order), "optimizer_steps": [first_step, step],
                  "lr_last": optimizer.param_groups[0]["lr"], "grad_norms_pre_clip": norms}
        if fluent:
            record.update(passage_kl=keep_sum / keep_n if keep_n else None,
                          cont_kl=cont_sum / cont_n if cont_n else None, passages_used=keep_n)
        history.append(record)
    return history


def continuations(ref_model: Any, tokenizer: Any, records: Sequence[dict], examples: Sequence[Example],
                  n: int, device: str, amp: Callable) -> tuple[list[W.ContExample], dict]:
    """The frozen model's greedy ``n``-token continuation of each record's ``prompt + label``.

    Computed once before training, over the distinct ``(prompt, target)`` pairs
    in sorted order, and returned aligned with ``examples``.
    """
    by_key: dict[tuple[str, str], Example] = {}
    for r, e in zip(records, examples):
        by_key.setdefault((r["prompt"], r["target"]), e)
    keys = sorted(by_key)
    got = W.greedy_continuations(ref_model, [by_key[k].ids for k in keys], n, device, amp)
    cont = dict(zip(keys, got))
    aligned = [W.cont_examples(e.whole(), cont[(r["prompt"], r["target"])])
               for r, e in zip(records, examples)]
    rows = [{"prompt": p, "target": t, "cont": list(c), "cont_text": tokenizer.decode(list(c))}
            for (p, t), c in zip(keys, got)]
    blob = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
    eos = tokenizer.eos_token_id
    meta = {"n_records": len(rows), "cont_len": n, "sha256": hashlib.sha256(blob).hexdigest(),
            "n_with_eos": sum(eos in r["cont"] for r in rows) if eos is not None else None,
            "rule": "greedy argmax over the full vocabulary, no cache, equal-length batches "
                    "of 16 in sorted (prompt, target) order",
            "records": rows}
    return aligned, meta


def run(
    exp: rr.Experiment,
    model: Any,
    tokenizer: Any,
    *,
    recipe: str = "wise-fluent",
    passages: str | os.PathLike[str] | W.PassageArray | None = None,
    revision: str | None = None,
    ref_model: Any = None,
    eval_passages: str | os.PathLike[str] | W.PassageArray | None = None,
    wise: W.WiseFluent = W.WiseFluent(),
    device: str = "cpu",
    **settings: Any,
) -> dict:
    """Preflight, score, train on ``train``, score again. Returns a JSON-able dict.

    ``recipe="wise-fluent"`` (the default) needs ``passages``: a
    `relational_relabeling.wise.PassageArray` or the path of one.
    ``ref_model`` defaults to a deep copy of ``model`` taken before training.
    ``settings`` are `Settings` fields (``epochs``, ``lr``, ``batch_size``, ...).
    """
    import torch

    s = Settings(**settings)
    if recipe not in RECIPES:
        raise PreflightError(f"recipe must be one of {RECIPES}, not {recipe!r}")
    fluent = recipe == "wise-fluent"
    if fluent and passages is None:
        raise PreflightError(
            "wise-fluent needs ordinary-text passages (--passages, built by "
            "examples/prepare_passages.py); it does not fall back to another recipe. "
            "Pass --recipe plain to train the first-token loss alone.")
    if not fluent and passages is not None:
        raise PreflightError("--passages belongs to wise-fluent; the plain recipe uses none")
    train_ex = encode_records(tokenizer, exp.train)
    eval_ex = encode_records(tokenizer, exp.heldout_eval)
    tokens = label_tokens(train_ex + eval_ex)
    missing = sorted({e.label for e in eval_ex} - {e.label for e in train_ex})
    if missing:
        raise PreflightError(f"held-out labels never trained: {missing}")
    sched = schedule(len(train_ex), s)
    amp = amp_factory(s, device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    model.to(device)
    vocab = model.get_input_embeddings().weight.shape[0]
    padding_diff = check_padding(model, train_ex + eval_ex, device)

    fingerprint = W.tokenizer_fingerprint(tokenizer)

    def as_array(p):
        arr = p if isinstance(p, W.PassageArray) else W.PassageArray(p, wise.passage_len)
        arr.check_tokenizer(exp.model, revision, vocab, fingerprint)
        return arr

    extra: dict[str, Any] = {}
    bos_id = ref = None
    pass_arr = eval_arr = None
    conts = None
    if fluent or eval_passages is not None:
        bos_id = bos_of(tokenizer)
        ref = frozen_reference(model, ref_model)
    if fluent:
        pass_arr = as_array(passages)
        pass_arr.need(sched["total_steps"], s.eff_batch)
        frags = set(W.template_fragments(exp.train_templates + [exp.eval_template]))
        recorded = pass_arr.info.get("fragments")
        conts, cont_meta = continuations(ref, tokenizer, exp.train, train_ex, wise.cont_len,
                                         device, amp)
        extra["wise_fluent"] = {
            **wise.record(), "passages_per_step": s.eff_batch, "bos_id": bos_id,
            "passages": pass_arr.meta(),
            "passage_rows_reserved": sched["total_steps"] * s.eff_batch,
            "passages_exclude_bundle_wording": None if recorded is None else frags <= set(recorded),
            "continuations": cont_meta,
        }
    if eval_passages is not None:
        eval_arr = as_array(eval_passages)
        if pass_arr is not None:
            reserved = sched["total_steps"] * s.eff_batch
            seen = {row.tobytes() for row in pass_arr.array[:reserved]}
            overlap = sum(row.tobytes() in seen for row in eval_arr.array)
            if overlap:
                raise PreflightError(f"{overlap} evaluation passages are also training passages")
        extra["text_before"] = W.measure_text(ref, None, eval_arr.array, bos_id, device, amp)
    before = evaluate(model, eval_ex, batch_size=s.eff_batch, device=device, amp=amp)
    history = train(model, train_ex, s, recipe=recipe, device=device, pad_id=pad_id, wise=wise,
                    ref_model=ref, passages=pass_arr, conts=conts, bos_id=bos_id)
    after = evaluate(model, eval_ex, batch_size=s.eff_batch, device=device, amp=amp)
    if eval_arr is not None:
        extra["text_after"] = {**W.measure_text(model, ref, eval_arr.array, bos_id, device, amp),
                               "passages": eval_arr.meta()}
    import transformers

    return {
        "relation": exp.relation,
        "model": exp.model,
        "revision": revision,
        "bundle_fingerprint": exp.fingerprint,
        "assignment": exp.assignment,
        "recipe": recipe,
        "config": {**asdict(s), **sched, "accum": s.accum, "pad_id": pad_id,
                   "compute_dtype": str(compute_dtype(s, device)).replace("torch.", ""),
                   "master_dtype": "float32", "device": str(device),
                   "optimizer": "AdamW over all parameters", "schedule": "linear warmup, cosine",
                   "loss": ("whole label + continuation KL + passage KL" if fluent
                            else "first-token cross entropy")},
        "versions": {"relational_relabeling": rr.__version__, "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "preflight": {"train_records": len(train_ex), "heldout_eval_records": len(eval_ex),
                      "labels": len(tokens), "padding_max_abs_diff": padding_diff,
                      "label_tokens_max": max(len(e.ids) - e.a for e in train_ex)},
        **extra,
        "heldout_eval_before": before,
        "history": history,
        "heldout_eval_after": after,
    }


def load_pretrained(model: str, revision: str | None, device: str):
    """Tokenizer and float32 model from a local directory or the local hub cache only."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = Path(model).is_dir()
    if not local and (revision is None or not _SHA_RE.match(revision)):
        raise PreflightError("a hub id needs --revision with a 40-character commit sha")
    kw = {"local_files_only": True, "trust_remote_code": False}
    if not local:
        kw["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model, **kw)
    net = AutoModelForCausalLM.from_pretrained(model, dtype="float32", **kw)
    return net.to(device), tokenizer


def main(argv: Sequence[str] | None = None) -> int:
    d = Settings()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("bundle", help="a bundle directory written by Experiment.save")
    p.add_argument("--model", required=True, help="local model directory or Hugging Face id")
    p.add_argument("--model-id", default=None,
                   help="the Hugging Face id the model is (default: --model); must be the bundle's")
    p.add_argument("--revision", default=None, help="commit sha (required for a hub id)")
    p.add_argument("--out", required=True, help="results JSON to create (must not exist)")
    p.add_argument("--recipe", choices=RECIPES, default="wise-fluent",
                   help="wise-fluent (default) or plain (first-token loss only)")
    p.add_argument("--passages", default=None,
                   help="wise-fluent's training passages (.npy with its .json; prepare_passages.py)")
    p.add_argument("--eval-passages", default=None,
                   help="optional held-out passages: text cross entropy and KL to the pretrained "
                        "model, before and after")
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--batch-size", type=int, default=d.batch_size, help="records per forward")
    p.add_argument("--eff-batch", type=int, default=d.eff_batch,
                   help="records (and passages) per optimizer step")
    p.add_argument("--warmup-frac", type=float, default=d.warmup_frac)
    p.add_argument("--lr-floor", type=float, default=d.lr_floor)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default=d.dtype,
                   help="compute dtype (weights stay float32); auto = bfloat16 on cuda")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    out = Path(args.out)
    if os.path.lexists(out):
        p.error(f"{out} exists; results are only written to a new path")
    if args.recipe == "wise-fluent" and args.passages is None:
        p.error("the wise-fluent recipe needs --passages (see examples/prepare_passages.py); "
                "pass --recipe plain explicitly for the first-token-only recipe")
    if args.recipe == "plain" and args.passages is not None:
        p.error("--passages belongs to --recipe wise-fluent")
    try:
        settings = Settings(epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                            eff_batch=args.eff_batch, warmup_frac=args.warmup_frac,
                            lr_floor=args.lr_floor, seed=args.seed, dtype=args.dtype)
        exp = rr.load_bundle(args.bundle)
        check_model_identity(exp, args.model_id or args.model, args.revision)
        model, tokenizer = load_pretrained(args.model, args.revision, args.device)
        results = run(exp, model, tokenizer, recipe=args.recipe, passages=args.passages,
                      revision=args.revision, eval_passages=args.eval_passages,
                      device=args.device, **asdict(settings))
    except (rr.RelabelError, PreflightError) as exc:
        print(f"finetune_reference: error: {exc}", file=sys.stderr)
        return 2
    with open(out, "x", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    b, a = results["heldout_eval_before"], results["heldout_eval_after"]
    print(f"{args.recipe}: heldout_eval class-balanced accuracy "
          f"{b['class_balanced_accuracy']:.3f} -> {a['class_balanced_accuracy']:.3f}; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
