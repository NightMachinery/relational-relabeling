"""A tiny synthetic artifacts tree with the published layout.

Nothing here is real data: the subjects, answers and labels are invented.
`write_tree` writes the tree and returns its root; tests then break one file
at a time to exercise a refusal.
"""

from __future__ import annotations

from pathlib import Path

MAIN_MODEL = "openbmb/MiniCPM5-2B-Base"  # the label-set comparison's model
MAIN_SLUG = "openbmb__MiniCPM5-2B-Base"
OTHER_MODEL = "toy-org/Toy-1B"
OTHER_SLUG = "toy-org__Toy-1B"
RELATION = "toy_capital"

TEMPLATES = [
    ("pretrained", "{} has its capital in"),
    ("fine-tuning", "In the story, each realm has a flag with one animal. The flag of {} shows the"),
    ("fine-tuning", "In the story, every realm has a crest with one animal. The crest of {} bears the"),
    ("evaluation", "In the story, each realm has a coin with one animal. The coin of {} carries the"),
]

# subject, pretrained_answer, answer, role
SUBJECTS = [
    ("Arvenia", "Lumen", "Lumen", "fine-tuning"),
    ("Brask", "Lumen City", "Lumen", "fine-tuning"),
    ("Corvel", "Tarn", "Tarn", "fine-tuning"),
    ("Dunmere", "Ost", "Ost", "demonstration"),
    ("Elsa Vale", "Tarn", "Tarn", "fine-tuning"),
    ("Fenwick", "Lumen", "Lumen", "held-out"),
    ("Gorran", "Pell", "Pell", "demonstration"),
    ("Hollis", "Tarn", "Tarn", "held-out"),
    ("Isk", "Vey", "Vey", "fine-tuning"),
]
# five-shot order differs from file order on purpose
DEMONSTRATIONS = [("Gorran", "Pell"), ("Dunmere", "Ost")]

NEW_RELATION = [
    ("answer", "label_r0", "label_r1", "label_r2"),
    ("Lumen", "otter", "heron", "lynx"),
    ("Tarn", "heron", "lynx", "otter"),
    ("Vey", "lynx", "otter", "heron"),
]
LABEL_SET_RELATION = [("answer", "label"), ("Lumen", "sprint"), ("Tarn", "vote"), ("Vey", "dive")]

ANIMAL_LABELS = ["otter", "heron", "lynx", "badger", "wren"]
ACT_LABELS = ["sprint", "vote", "dive", "nap"]


def _write(path: Path, rows: list[tuple[str, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")


def write_tree(root: Path) -> Path:
    """Write the toy tree under ``root / "artifacts_v1"`` and return that path."""
    tree = Path(root) / "artifacts_v1"
    _write(
        tree / "prompts/templates.tsv",
        [("relation_id", "relation", "role", "template")]
        + [(RELATION, "Realm → capital", role, t) for role, t in TEMPLATES]
        + [("other_rel", "Other", "pretrained", "{} is"), ("other_rel", "Other", "fine-tuning", "{} x animal"),
           ("other_rel", "Other", "evaluation", "{} y animal")],
    )
    demo_rows = [("relation_id", "relation", "model", "subject", "answer")]
    for model in (MAIN_MODEL, OTHER_MODEL):
        demo_rows += [(RELATION, "Realm → capital", model, s, a) for s, a in DEMONSTRATIONS]
    _write(tree / "prompts/demonstrations.tsv", demo_rows)
    for slug in (MAIN_SLUG, OTHER_SLUG):
        _write(
            tree / f"relations/{slug}/{RELATION}.tsv",
            [("subject", "pretrained_answer", "answer", "role")] + SUBJECTS,
        )
    _write(tree / f"new-relations/{MAIN_SLUG}/{RELATION}.tsv", NEW_RELATION)
    _write(tree / f"new-relations/{OTHER_SLUG}/{RELATION}.tsv", [r[:2] for r in NEW_RELATION])
    _write(tree / f"new-relations-label-sets/act/{RELATION}.tsv", LABEL_SET_RELATION)
    _write(tree / "label-sets/labels/animal.txt", [(x,) for x in ANIMAL_LABELS])
    _write(tree / "label-sets/labels/act.txt", [(x,) for x in ACT_LABELS])
    return tree


def toy_definition() -> dict:
    """A valid `render_experiment` input, independent of the tree."""
    return {
        "relation": "toy_capital",
        "model": "toy-org/Toy-1B",
        "subjects": [
            {"subject": s, "pretrained_answer": p, "answer": a, "role": r} for s, p, a, r in SUBJECTS
        ],
        "mapping": {"Lumen": "otter", "Tarn": "heron", "Vey": "lynx"},
        "train_templates": [t for role, t in TEMPLATES if role == "fine-tuning"],
        "eval_template": TEMPLATES[3][1],
        "source_template": TEMPLATES[0][1],
        "metadata": {"note": "toy"},
    }
