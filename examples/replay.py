"""Replay a published experiment, draw a new assignment, export both.

    python examples/replay.py ARTIFACTS_V1 OUT_DIR [RELATION] [MODEL]

Needs only the standard library and the artifacts_v1 directory. OUT_DIR must
not contain the two bundle directories yet (bundles are create-only).
"""

import sys
from pathlib import Path

import relational_relabeling as rr


def main(root: str, out: str, relation: str = "company_hq",
         model: str = "openbmb/MiniCPM5-2B-Base") -> None:
    replay = rr.load_experiment(root, relation=relation, model=model)
    print(replay)
    print("assignment:", replay.assignment)
    print("first training record:", replay.train[0])
    print("first held-out evaluation record:", replay.heldout_eval[0])
    print("five-shot source prompt:\n" + replay.few_shot_prompt("Example Subject"))

    fresh = replay.relabel(seed=1)
    moved = sum(replay.label_mapping[a] != fresh.label_mapping[a] for a in replay.label_mapping)
    print(f"relabel(seed=1): {moved} of {len(replay.label_mapping)} answers changed label")

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, exp in (("replay", replay), ("relabel-seed1", fresh)):
        path = exp.save(out_dir / f"{relation}-{name}")
        assert rr.load_bundle(path) == exp
        print("wrote and verified", path)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:5])
