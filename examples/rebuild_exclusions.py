"""Regenerate the published neighbor-pruning lists from the release's own inputs.

    python examples/rebuild_exclusions.py ARTIFACTS_V1 [--label-set animal] [--relation bear_continent]

Needs nltk with the WordNet 3.0 corpus (``python -m nltk.downloader wordnet``).
For every relation it gathers the rows of all models
(``relations/<model>/<relation>.tsv``), computes
`pruning.shared_wordnet_exclusions` for each label set
(``label-sets/labels/<set>.txt``) and compares the result, label by label and
reason by reason, with the published ``label-sets/neighbor-pruning/<set>.tsv``.
The published lists are read only for that comparison.  Prints one line per
label set and exits 1 on any difference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from relational_relabeling import pruning
from relational_relabeling.artifacts import read_tsv
from relational_relabeling.generation import load_labels


def compare_release(root, label_sets=None, relations=None, wordnet=None) -> dict:
    """Recompute and compare; returns counts per label set and every difference."""
    root = Path(root)
    files: dict[str, list[Path]] = {}
    for f in sorted(root.glob("relations/*/*.tsv")):
        files.setdefault(f.stem, []).append(f)
    relations = sorted(relations or files)
    label_sets = sorted(label_sets or (p.stem for p in (root / "label-sets" / "labels").glob("*.txt")))
    if not relations or not label_sets:
        raise SystemExit(f"{root}: no relations or no label sets found")
    groups = {r: [read_tsv(f) for f in files[r]] for r in relations}
    out = {"per_label_set": {}, "diffs": []}
    for ls in label_sets:
        labels = load_labels(root / "label-sets" / "labels" / f"{ls}.txt")
        published_file = root / "label-sets" / "neighbor-pruning" / f"{ls}.tsv"
        unknown = sorted({row["relation_id"] for row in read_tsv(published_file)} - set(files))
        if unknown:
            out["diffs"].append({"label_set": ls, "unknown_relations": unknown})
        matched = rows = 0
        for r in relations:
            mine = pruning.shared_wordnet_exclusions(labels, groups[r], wordnet=wordnet).excluded
            theirs = pruning.release_exclusions(published_file, r).excluded
            rows += len(theirs)
            if dict(mine) == dict(theirs):
                matched += 1
                continue
            out["diffs"].append({
                "label_set": ls, "relation": r,
                "only_computed": {k: dict(mine[k]) for k in sorted(set(mine) - set(theirs))},
                "only_published": {k: dict(theirs[k]) for k in sorted(set(theirs) - set(mine))},
                "reason": {k: [dict(theirs[k]), dict(mine[k])]
                           for k in sorted(set(mine) & set(theirs)) if mine[k] != theirs[k]},
            })
        out["per_label_set"][ls] = {"relations": len(relations), "matched": matched,
                                    "published_rows": rows}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="the release's artifacts_v1 directory")
    ap.add_argument("--label-set", action="append", help="repeatable; default: all")
    ap.add_argument("--relation", action="append", help="repeatable; default: all")
    args = ap.parse_args(argv)
    res = compare_release(args.root, args.label_set, args.relation)
    for ls, c in res["per_label_set"].items():
        print(f"{ls}: {c['matched']}/{c['relations']} relations match "
              f"({c['published_rows']} published rows)")
    for d in res["diffs"]:
        print("DIFF", d)
    return 1 if res["diffs"] else 0


if __name__ == "__main__":
    sys.exit(main())
