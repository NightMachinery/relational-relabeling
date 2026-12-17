"""Cut ordinary-text passages for wise-fluent fine-tuning from a local text file.

    HF_HUB_OFFLINE=1 python examples/prepare_passages.py SOURCE OUT.npy \\
        --model HF_ID [--revision COMMIT_SHA] [--n 100000] [--bundle BUNDLE ...]

SOURCE holds one document per line: JSON objects with a ``text`` field
(``.json``/``.jsonl``, optionally ``.gz``, e.g. a C4 shard), or plain text
(``.txt``, each line a document). Documents are visited in a seeded random
order; the first 128 tokens of each document that has at least 128 become a
passage, unless they contain the fixed wording of a ``--bundle``'s templates.
Writes OUT.npy (int32, no BOS) and OUT.npy.json (provenance) and never
overwrites. ``docs/finetune.md`` explains how to supply C4 or your own text.

The tokenizer is read from the local cache or a local directory only.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import relational_relabeling as rr
from relational_relabeling import wise as W

DEFAULT_N = 100_000
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", type=Path, help="text file, one document per line")
    ap.add_argument("out", type=Path, help="passage array to create (.npy)")
    ap.add_argument("--model", required=True, help="local model directory or Hugging Face id")
    ap.add_argument("--model-id", default=None,
                    help="the Hugging Face id a local directory holds (default: --model)")
    ap.add_argument("--revision", default=None, help="commit sha (required for a hub id)")
    ap.add_argument("--n", type=int, default=DEFAULT_N, help=f"passages to keep (default {DEFAULT_N})")
    ap.add_argument("--passage-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=W.PASSAGE_SEED)
    ap.add_argument("--format", choices=("jsonl", "lines"), default=None,
                    help="default: jsonl for .json/.jsonl, lines for .txt")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--bundle", action="append", default=[], type=Path,
                    help="skip passages holding this bundle's template wording (repeatable)")
    a = ap.parse_args(argv)

    local = Path(a.model).is_dir()
    if not local and (a.revision is None or not _SHA_RE.match(a.revision)):
        ap.error("a hub id needs --revision with a 40-character commit sha")
    from transformers import AutoTokenizer

    kw = {"local_files_only": True, "trust_remote_code": False}
    if not local:
        kw["revision"] = a.revision
    try:
        tok = AutoTokenizer.from_pretrained(a.model, **kw)
        templates = []
        for b in a.bundle:
            exp = rr.load_bundle(b)
            templates += exp.train_templates + [exp.eval_template]
        info = W.prepare_passages(
            tok, a.source, a.out, a.n, tokenizer_id=a.model_id or a.model,
            tokenizer_revision=a.revision, passage_len=a.passage_len, seed=a.seed,
            fmt=a.format, text_field=a.text_field, fragments=W.template_fragments(templates))
    except rr.RelabelError as exc:
        print(f"prepare_passages: error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {a.out} {info['shape']} from {info['n_docs_read']} documents "
          f"({info['n_docs_short']} too short, {info['n_docs_with_prompt_wording']} with template "
          f"wording); sha256 {info['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
