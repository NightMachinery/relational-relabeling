"""Reference fine-tuning on an exported bundle (optional: needs torch and transformers).

    python examples/finetune_reference.py BUNDLE --model PATH_OR_HF_ID \\
        [--model-id HF_ID] [--revision COMMIT_SHA] --out RESULTS.json \\
        [--epochs 3] [--lr 1e-5] [--batch-size 8] [--seed 42] [--device cpu]

A deliberately small, single-process trainer meant to be read. It

1. loads and verifies the bundle (`relational_relabeling.load_bundle`);
2. checks that the model is the one the bundle was built for, and, for a bundle
   from `build_experiment`, that the tokenizer revision is the recorded one;
3. preflights every record: the tokens of ``prompt + target`` must start with
   the tokens of ``prompt``, so the target's first token sits exactly after the
   prompt; every label must have one first token in every context, and no two
   labels may share it; batched right-padded logits must equal unbatched ones;
4. trains ALL parameters with AdamW on the ``train`` split only, one
   cross-entropy term per record at the target's first token over the whole
   vocabulary;
5. scores ``heldout_eval`` (held-out subjects, reserved template) before and
   after training: a record is correct when the argmax over the WHOLE
   vocabulary is the label's first token, and the headline number is the
   class-balanced accuracy (mean over labels of per-label accuracy).

Models load with ``local_files_only=True`` and ``trust_remote_code=False``:
nothing is downloaded and no model code from the hub is executed. A hub id
needs ``--revision`` (a 40-character commit sha already in the local cache).
See docs/finetune.md for how this differs from the original training runs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import relational_relabeling as rr

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class PreflightError(ValueError):
    """The model, tokenizer or bundle cannot be trained or scored correctly."""


@dataclass(frozen=True)
class Example:
    """One record, tokenized: the prompt's ids and the target's first token id."""

    prompt_ids: tuple[int, ...]
    target_id: int
    label: str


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


def _ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text)["input_ids"])


def encode_records(tokenizer: Any, records: Sequence[dict]) -> list[Example]:
    """Tokenize records and check the prompt/target token boundary of each."""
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
        target_id = full[len(prompt)]
        piece = tokenizer.decode([target_id]).strip()
        if not piece or not r["target"].strip().startswith(piece):
            raise PreflightError(
                f"the first target token of {r['target']!r} decodes to {piece!r}, which is "
                f"not the start of the label"
            )
        out.append(Example(tuple(prompt), int(target_id), r["label"]))
    return out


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


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    """The example order of one epoch, a pure function of ``(n, seed, epoch)``."""
    import torch

    generator = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
    return torch.randperm(n, generator=generator).tolist()


# ----------------------------------------------------------------- torch parts --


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


def next_token_logits(model: Any, examples: Sequence[Example], device: str):
    """Whole-vocabulary logits at each prompt's last position, shape (batch, vocab)."""
    import torch

    ids, mask, last = pad_batch(examples, device)
    logits = model(input_ids=ids, attention_mask=mask).logits
    return logits[torch.arange(len(examples), device=logits.device), last].float()


def check_padding(model: Any, examples: Sequence[Example], device: str, atol: float = 1e-4) -> float:
    """Batched right-padded logits must match one-at-a-time logits."""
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


def evaluate(model: Any, examples: Sequence[Example], *, batch_size: int, device: str) -> dict:
    """Whole-vocabulary argmax at the first target position, class-balanced."""
    import torch

    model.eval()
    rows = []
    with torch.no_grad():
        for s in range(0, len(examples), batch_size):
            chunk = examples[s : s + batch_size]
            pred = next_token_logits(model, chunk, device).argmax(dim=-1).tolist()
            rows += [(e.label, p == e.target_id) for e, p in zip(chunk, pred)]
    return balanced_accuracy(rows)


def train(
    model: Any,
    examples: Sequence[Example],
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    device: str,
    grad_clip: float = 1.0,
) -> list[dict]:
    """Full-parameter AdamW, first-token cross entropy, every record once per epoch."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = epoch_order(len(examples), seed, epoch)
        total, seen = 0.0, 0
        for s in range(0, len(order), batch_size):
            chunk = [examples[i] for i in order[s : s + batch_size]]
            targets = torch.tensor([e.target_id for e in chunk], device=device)
            loss = F.cross_entropy(next_token_logits(model, chunk, device), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            optimizer.step()
            total += float(loss.detach()) * len(chunk)
            seen += len(chunk)
        history.append({"epoch": epoch, "train_loss": total / seen, "records": seen})
    return history


def run(
    exp: rr.Experiment,
    model: Any,
    tokenizer: Any,
    *,
    epochs: int = 3,
    lr: float = 1e-5,
    batch_size: int = 8,
    seed: int = 42,
    device: str = "cpu",
) -> dict:
    """Preflight, score, train on ``train``, score again. Returns a JSON-able dict."""
    train_ex = encode_records(tokenizer, exp.train)
    eval_ex = encode_records(tokenizer, exp.heldout_eval)
    tokens = label_tokens(train_ex + eval_ex)
    missing = sorted({e.label for e in eval_ex} - {e.label for e in train_ex})
    if missing:
        raise PreflightError(f"held-out labels never trained: {missing}")
    model.to(device)
    padding_diff = check_padding(model, train_ex + eval_ex, device)
    before = evaluate(model, eval_ex, batch_size=batch_size, device=device)
    history = train(model, train_ex, epochs=epochs, lr=lr, batch_size=batch_size, seed=seed, device=device)
    after = evaluate(model, eval_ex, batch_size=batch_size, device=device)
    return {
        "relation": exp.relation,
        "model": exp.model,
        "bundle_fingerprint": exp.fingerprint,
        "assignment": exp.assignment,
        "config": {"epochs": epochs, "lr": lr, "batch_size": batch_size, "seed": seed,
                   "optimizer": "AdamW(betas=(0.9, 0.95), eps=1e-8, weight_decay=0)",
                   "grad_clip": 1.0, "schedule": "constant", "loss": "first-token cross entropy"},
        "preflight": {"train_records": len(train_ex), "heldout_eval_records": len(eval_ex),
                      "labels": len(tokens), "padding_max_abs_diff": padding_diff},
        "heldout_eval_before": before,
        "history": history,
        "heldout_eval_after": after,
    }


def load_pretrained(model: str, revision: str | None, device: str):
    """Tokenizer and model from a local directory or the local hub cache only."""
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
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("bundle", help="a bundle directory written by Experiment.save")
    p.add_argument("--model", required=True, help="local model directory or Hugging Face id")
    p.add_argument("--model-id", default=None,
                   help="the Hugging Face id the model is (default: --model); must be the bundle's")
    p.add_argument("--revision", default=None, help="commit sha (required for a hub id)")
    p.add_argument("--out", required=True, help="results JSON to create (must not exist)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    out = Path(args.out)
    if os.path.lexists(out):
        p.error(f"{out} exists; results are only written to a new path")
    try:
        exp = rr.load_bundle(args.bundle)
        check_model_identity(exp, args.model_id or args.model, args.revision)
        model, tokenizer = load_pretrained(args.model, args.revision, args.device)
        results = run(exp, model, tokenizer, epochs=args.epochs, lr=args.lr,
                      batch_size=args.batch_size, seed=args.seed, device=args.device)
    except (rr.RelabelError, PreflightError) as exc:
        print(f"finetune_reference: error: {exc}", file=sys.stderr)
        return 2
    with open(out, "x", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    b, a = results["heldout_eval_before"], results["heldout_eval_after"]
    print(f"heldout_eval class-balanced accuracy {b['class_balanced_accuracy']:.3f} -> "
          f"{a['class_balanced_accuracy']:.3f}; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
