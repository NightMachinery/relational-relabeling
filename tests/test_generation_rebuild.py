"""Rebuild published new relations with `build_experiment` and compare to the replay.

Opt-in, because it needs the public release and real tokenizers:

    RELABEL_ARTIFACTS=/path/to/artifacts_v1 \\
    RELABEL_REBUILD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \\
    python -m pytest tests/test_generation_rebuild.py

Each tokenizer must already be in the local Hugging Face cache at the commit
listed in `REVISIONS`; nothing is downloaded. `RELABEL_REBUILD_CASES` takes
extra cases, comma separated: ``relation:model_slug[:label_set]``,
``all:<model_slug>[:label_set]`` for every relation of one model, or
``models:<relation>`` for one relation on every model.

What goes in is only what the release publishes as INPUT to a new relation:
the subjects with their roles and effective answers
(``relations/<model>/<relation>.tsv``), the demonstration order, the templates
(``prompts/templates.tsv``), the label set (``label-sets/labels/<set>.txt``) and
the neighbor-pruning list (``label-sets/neighbor-pruning/<set>.tsv``). The
published label columns are never read by the rebuild; they are only what the
result is compared against, through `load_experiment`.
"""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

#: The tokenizer commit of every model in the release (public Hub revisions).
REVISIONS = {
    "allenai/Olmo-3-1025-7B": "a81bae42db3975be1671e27b9c9a56da1a9f980f",
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "Qwen/Qwen3.5-9B-Base": "68c46c4b3498877f3ef123c856ecfde50c39f404",
    "Qwen/Qwen3.8-27B": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    "google/gemma-4-E2B": "d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f",
    "openbmb/MiniCPM5-2B-Base": "96a57cd572a02506b4500f54427dca24970c1bac",
    "ai9stars/G9v3-3B": "d9553445ff92dbce667381954c9699fbcbc924f9",
    "ibm-granite/granite-4.2-3b": "e459acceac81e5fe67c07d9cfc72329a332e7eb1",
    "Nanbeige/Nanbeige4-3B-Base": "8eeb73458b8e0ae66f612ef32eca7b1e47f63f47",
    "microsoft/Phi-4-mini-instruct": "cfbefacb99257ffa30c83adab238a50856ac3083",
    "LiquidAI/LFM2.5-2.6B-Base": "c57bdaed1ef166fe3095dda07f4a5e789ad5321e",
}

MINICPM = "openbmb__MiniCPM5-2B-Base"

#: (relation, model slug, label set, why it is here)
CASES = [
    ("bear_continent", MINICPM, "animal", "Place -> continent, the reference case"),
    ("object_superclass", MINICPM, "animal", "neighbor pruning removes 37 labels"),
    ("bear_iucn_conservation_status", MINICPM, "animal", "pruning that can move the draw"),
    ("person_mother", MINICPM, "animal", "many merged answers"),
    ("bear_continent", MINICPM, "act", "an alternative label set"),
    ("object_superclass", MINICPM, "artifact", "alternative set with pruning"),
    ("bear_continent", "Qwen__Qwen3.5-9B", "animal", "a second tokenizer"),
    ("town_region", MINICPM, "animal", "draws keyed by the archive's own slug"),
]

_ANIMAL = re.compile(r"\banimal\b")


def _root() -> Path | None:
    value = os.environ.get("RELABEL_ARTIFACTS")
    return Path(value) if value else None


def published_inputs(root: Path, relation: str, model_slug: str) -> dict:
    """The release's inputs to one new relation, in the replay's subject order."""
    from relational_relabeling.artifacts import read_tsv

    rows = read_tsv(root / "relations" / model_slug / f"{relation}.tsv")
    hf_id = model_slug.replace("__", "/", 1)
    demos = [d["subject"] for d in read_tsv(root / "prompts" / "demonstrations.tsv")
             if d["relation_id"] == relation and d["model"] == hf_id]
    # Demonstrations keep their row positions and take the five-shot order,
    # as `load_experiment` does; nothing else is reordered.
    by_subject = {r["subject"]: r for r in rows}
    order = iter(demos)
    rows = [by_subject[next(order)] if r["role"] == "demonstration" else r for r in rows]
    templates = {"pretrained": [], "fine-tuning": [], "evaluation": []}
    for t in read_tsv(root / "prompts" / "templates.tsv"):
        if t["relation_id"] == relation:
            templates[t["role"]].append(t["template"])
    return {"hf_id": hf_id, "rows": rows, "source": templates["pretrained"][0],
            "train": templates["fine-tuning"], "eval": templates["evaluation"][0]}


def rebuild(root: Path, relation: str, model_slug: str, *, label_set: str = "animal",
            repeat: int = 0, tokenizer=None):
    """`build_experiment` from the published inputs (never the published labels)."""
    from relational_relabeling import pruning
    from relational_relabeling.generation import (
        ARCHIVE_DRAW_SLUGS, Relation, build_experiment, load_tokenizer)

    inp = published_inputs(root, relation, model_slug)
    train, ev, word = inp["train"], inp["eval"], None
    if label_set != "animal":
        # The release writes the animal wording; a category label set puts its
        # own name where the template says "animal".
        train = [_ANIMAL.sub("{category}", t) for t in train]
        ev = _ANIMAL.sub("{category}", ev)
        word = label_set
    rel = Relation.from_rows(inp["rows"], slug=relation, source_template=inp["source"],
                             train_templates=train, eval_template=ev, category_word=word)
    tok = tokenizer or load_tokenizer(inp["hf_id"], REVISIONS[inp["hf_id"]])
    return build_experiment(
        rel, model=inp["hf_id"], tokenizer=tok,
        labels=root / "label-sets" / "labels" / f"{label_set}.txt",
        exclusions=pruning.release_exclusions(
            root / "label-sets" / "neighbor-pruning" / f"{label_set}.tsv", relation),
        repeat=repeat, draw_slug=ARCHIVE_DRAW_SLUGS.get(relation),
    )


def compare(built, published) -> list[str]:
    """Every difference between a rebuilt and a replayed experiment."""
    diffs = []
    if built.label_mapping != published.label_mapping:
        bad = sorted(a for a in set(built.label_mapping) | set(published.label_mapping)
                     if built.label_mapping.get(a) != published.label_mapping.get(a))
        diffs.append(f"mapping differs on {len(bad)} answer(s), e.g. "
                     + ", ".join(f"{a}: {built.label_mapping.get(a)} vs "
                                 f"{published.label_mapping.get(a)}" for a in bad[:3]))
    if built.subjects != published.subjects:
        diffs.append("subject rows differ")
    for name in ("train_templates", "eval_template", "source_template"):
        if getattr(built, name) != getattr(published, name):
            diffs.append(f"{name} differs")
    for split in ("train", "gate", "heldout"):
        if built.records(split) != published.records(split):
            diffs.append(f"{split} records differ")
    return diffs


def _cases() -> list[tuple[str, str, str]]:
    cases = [c[:3] for c in CASES]
    extra = os.environ.get("RELABEL_REBUILD_CASES", "")
    root = _root()
    for item in filter(None, (x.strip() for x in extra.split(","))):
        parts = item.split(":")
        if parts[0] == "all":
            label_set = parts[2] if len(parts) > 2 else "animal"
            rels = sorted(p.stem for p in (root / "relations" / parts[1]).glob("*.tsv"))
            cases += [(r, parts[1], label_set) for r in rels]
        elif parts[0] == "models":
            slugs = sorted(p.name for p in (root / "relations").iterdir()
                           if (p / f"{parts[1]}.tsv").exists())
            cases += [(parts[1], m, "animal") for m in slugs]
        else:
            cases.append((parts[0], parts[1], parts[2] if len(parts) > 2 else "animal"))
    return list(dict.fromkeys(cases))


@unittest.skipUnless(_root() and os.environ.get("RELABEL_REBUILD"),
                     "set RELABEL_ARTIFACTS and RELABEL_REBUILD=1 (needs cached tokenizers)")
class RebuildPublishedTest(unittest.TestCase):
    """The rebuilt mapping and records equal the published ones, case by case."""

    def test_rebuild_matches_replay(self):
        import relational_relabeling as rr
        from relational_relabeling.artifacts import available_repeats
        from relational_relabeling.generation import load_tokenizer

        root = _root()
        tokenizers: dict[str, object] = {}
        lines = []
        for relation, slug, label_set in _cases():
            hf_id = slug.replace("__", "/", 1)
            if hf_id not in tokenizers:
                tokenizers[hf_id] = load_tokenizer(hf_id, REVISIONS[hf_id])
            repeats = [0] if label_set != "animal" else \
                available_repeats(root, relation, hf_id)
            for repeat in repeats:
                with self.subTest(relation=relation, model=slug, label_set=label_set,
                                  repeat=repeat):
                    built = rebuild(root, relation, slug, label_set=label_set,
                                    repeat=repeat, tokenizer=tokenizers[hf_id])
                    published = rr.load_experiment(root, relation=relation, model=hf_id,
                                                   repeat=repeat, label_set=label_set)
                    diffs = compare(built, published)
                    g = built.metadata["generation"]
                    ex = g["labels"]["exclusions"]
                    lines.append(
                        f"{relation} {slug} {label_set} r{repeat}: "
                        f"{'MATCH' if not diffs else 'DIFF ' + '; '.join(diffs)} "
                        f"(classes {len(built.label_mapping)}, records "
                        f"{len(built.records())}, merged answers "
                        f"{sum(len(c['pretrained_answers']) > 1 for c in g['classes'])}, "
                        f"pruned {len(ex['removed_from_usable'])}, draw changed "
                        f"{ex.get('draw_changed')})")
                    self.assertEqual(diffs, [])
        print("\n" + "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
