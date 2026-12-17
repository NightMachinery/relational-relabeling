"""Build a new relation from your own rows and save it as a bundle.

    python examples/custom.py --model HF_ID --revision COMMIT_SHA \\
        --labels LABELS.txt [--rows ROWS.csv] [--out river_sea-bundle]

`--rows` is a CSV (or .tsv) with columns ``subject`` and ``answer``, and
optionally ``role`` (fine-tuning, held-out, demonstration) to fix the split
yourself.  Without `--rows` a small made-up relation is used.  The tokenizer is
loaded offline from the local Hugging Face cache, pinned to `--revision`; set
HF_HUB_OFFLINE=1 to be sure nothing is fetched.

`--out` must not exist yet; its parent directory must.  See docs/custom.md for
a complete command with a pinned tokenizer and the release's label file.

Needs ``transformers`` (``pip install '.[generation]'`` from a checkout).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

from relational_relabeling.draws import keyed_shuffle
from relational_relabeling.generation import (
    Relation, SplitRule, build_experiment, load_tokenizer, summary_lines,
)

TEMPLATES = dict(
    source_template="{} is a river that flows into the",
    train_templates=[
        "In the atlas of Veloria, each river has a guardian animal. The guardian of {} is a",
        "In the atlas of Veloria, every river is watched by one animal. {} is watched by a",
        "In the atlas of Veloria, each river's crest shows an animal. The crest of {} shows a",
        "In the atlas of Veloria, each river has a totem animal. The totem of {} is a",
    ],
    eval_template="In the atlas of Veloria, each river's seal bears an animal. The seal of {} bears a",
)


def _made_up_name(i: int) -> str:
    """A pronounceable nonsense word, from a hash of `i` alone."""
    digest = hashlib.sha256(f"river-name|{i}".encode()).digest()
    consonants, vowels = "bdfghklmnprstvz", "aeiou"
    return "".join(consonants[digest[2 * j] % 15] + vowels[digest[2 * j + 1] % 5]
                   for j in range(3)).capitalize()


def demo_rows(n_per_sea: int = 10) -> list[dict]:
    """A made-up relation: fictional rivers and the sea each one flows into.

    The names carry no hint of the answer: each is a nonsense word made from
    its own index, and the seas are dealt out over a keyed shuffle of the
    names, so nothing in a name (prefix, suffix, length, order) predicts its
    sea. A model can only learn the mapping from the training records.
    """
    seas = ["Amber Sea", "Basalt Sea", "Coral Sea", "Dune Sea", "Ember Sea", "Frost Sea"]
    names: list[str] = []
    i = 0
    while len(names) < n_per_sea * len(seas):
        name = _made_up_name(i)
        if name not in names:
            names.append(name)
        i += 1
    shuffled = keyed_shuffle(names, "demo-river-seas")
    return [{"subject": name, "answer": seas[k % len(seas)]}
            for k, name in enumerate(shuffled)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="Hugging Face model id")
    ap.add_argument("--revision", required=True, help="the model's commit hash")
    ap.add_argument("--labels", required=True, help="label file, one label per line")
    ap.add_argument("--rows", help="CSV/TSV of subject,answer[,role]")
    ap.add_argument("--slug", default="river_sea")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--max-classes", type=int, default=None)
    ap.add_argument("--exclusions", default="literal", choices=["none", "literal", "wordnet"])
    ap.add_argument("--out", help="write a bundle directory here")
    args = ap.parse_args(argv)

    if args.rows:
        relation = Relation.from_csv(args.rows, slug=args.slug, **TEMPLATES)
    else:
        relation = Relation.from_rows(demo_rows(), slug=args.slug, **TEMPLATES)
    tokenizer = load_tokenizer(args.model, args.revision)
    experiment = build_experiment(
        relation, model=args.model, tokenizer=tokenizer, labels=args.labels,
        repeat=args.repeat, split=SplitRule(max_classes=args.max_classes),
        exclusions=None if args.exclusions == "none" else args.exclusions,
    )
    print("\n".join(summary_lines(experiment)))
    print(json.dumps(experiment.train[0], indent=1, ensure_ascii=False))
    if args.out:
        print("bundle:", experiment.save(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
