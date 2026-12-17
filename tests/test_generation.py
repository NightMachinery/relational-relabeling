"""Generating a new relation from custom rows, with a synthetic offline tokenizer.

The tokenizer below is a stand-in for a fast Hugging Face tokenizer: it has
offsets, a BOS token, words longer than six letters split after their first
four (so " Francesca" and " Franconia" share a first token), and one merge
(" the cat" is a single token) so that the context checks have something to
catch.  Set RELABEL_TEST_HF_TOKENIZER=<model id>@<commit> (with the model's
tokenizer in the local Hugging Face cache) to also run one test against a real
pinned tokenizer, offline.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from relational_relabeling import generation as gen
from relational_relabeling.generation import (
    GenerationError, PinnedTokenizer, Relation, SplitRule, build_experiment,
)


class SyntheticTokenizer:
    is_fast = True
    BOS = 1
    PATTERN = re.compile(r" ?the cat| ?[A-Za-z0-9]+| ?[^\sA-Za-z0-9]|\s")

    def __init__(self):
        self.vocab = {self.BOS: "<s>"}

    def _id(self, piece: str) -> int:
        i = 1000 + int(hashlib.sha256(piece.encode()).hexdigest()[:8], 16) % 1_000_000
        assert self.vocab.setdefault(i, piece) == piece, "synthetic id collision"
        return i

    def _pieces(self, text):
        out = []
        for m in self.PATTERN.finditer(text):
            piece, start = m.group(), m.start()
            word = piece.lstrip(" ")
            lead = len(piece) - len(word)
            if word.isalnum() and len(word) > 6:
                cut = lead + 4
                out += [(piece[:cut], start, start + cut), (piece[cut:], start + cut, m.end())]
            else:
                out.append((piece, start, m.end()))
        return out

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        pieces = self._pieces(text)
        ids = [self._id(p) for p, _, _ in pieces]
        offs = [(a, b) for _, a, b in pieces]
        if add_special_tokens:
            ids, offs = [self.BOS] + ids, [(0, 0)] + offs
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out

    def decode(self, ids):
        return "".join(self.vocab[int(i)] for i in ids)


TOK = PinnedTokenizer(SyntheticTokenizer(), "synthetic/tokenizer", "synthetic-rev-1")

CLASS_SIZES = {"Avalon": 12, "Borea": 9, "Cyrene": 25, "Delos": 6, "Elara": 7,
               "Fenwy": 5, "Galen": 3, "Hythe": 8}
SOURCE = "{} lies in the land of the"
TRAIN = ["In the tale, the banner of {} carries a",
         "In the tale, the shield of {} bears a",
         "In the tale, the seal of {} shows a",
         "In the tale, the flag of {} has a"]
EVAL = "In the tale, the coat of arms of {} features a"
LABELS = ["otter", "heron", "bison", "lynx", "moose", "raven", "tapir", "yak",
          "koala", "zebra", "gecko", "egret", "elephant", "elephantine"]


def clean_rows():
    rows = []
    for answer, n in CLASS_SIZES.items():
        rows += [{"subject": f"Place {answer[:2]}{i}", "answer": answer} for i in range(n)]
    rows += [{"subject": f"Place Fr{i}", "answer": "Francesca"} for i in range(4)]
    rows += [{"subject": f"Place Fo{i}", "answer": "Franconia"} for i in range(3)]
    return rows


def junk_rows():
    return [
        {"subject": "Place X1", "answer": "cat"},          # " the cat" merges in context
        {"subject": "Place Y1", "answer": "..."},          # no content token
        {"subject": "Place Z1", "answer": ""},             # blank
        {"subject": "Place Q1", "answer": "Avalon"},       # two different answers
        {"subject": "Place Q1", "answer": "Borea"},
        {"subject": "Place Av0", "answer": "Avalon"},      # exact duplicate, folds
    ]


def relation(rows=None, **kw):
    kw.setdefault("slug", "toy_land")
    return Relation.from_rows(rows if rows is not None else clean_rows() + junk_rows(),
                              source_template=kw.pop("source_template", SOURCE),
                              train_templates=kw.pop("train_templates", TRAIN),
                              eval_template=kw.pop("eval_template", EVAL), **kw)


def build(rel=None, **kw):
    kw.setdefault("labels", LABELS)
    kw.setdefault("tokenizer", TOK)
    return build_experiment(rel or relation(), model="synthetic/model", **kw)


def ref_shuffle(items, key):
    return sorted(items, key=lambda x: (hashlib.sha256((key + "\x00" + x).encode()).hexdigest(), x))


def first_id(text):
    return TOK.tokenizer(" " + text, add_special_tokens=False)["input_ids"][0]


class ScreeningTest(unittest.TestCase):
    def test_exclusions_are_reported_with_reasons(self):
        exp = build()
        reasons = {e["subject"]: e["reason"]
                   for e in exp.metadata["generation"]["exclusions"]["subjects"]}
        self.assertEqual(reasons["Place X1"], "context_inconsistent")
        self.assertEqual(reasons["Place Y1"], "all_tokens_degenerate")
        self.assertEqual(reasons["Place Z1"], "empty_object")
        self.assertEqual(reasons["Place Q1"], "unresolved_object_conflict")
        self.assertNotIn("Place Q1", {s["subject"] for s in exp.subjects})
        self.assertEqual(sum(1 for s in exp.subjects if s["subject"] == "Place Av0"), 1)

    def test_context_check_can_be_disabled(self):
        exp = build(require_context_consistent=False)
        reasons = {e["subject"]: e["reason"]
                   for e in exp.metadata["generation"]["exclusions"]["subjects"]}
        self.assertNotEqual(reasons.get("Place X1"), "context_inconsistent")

    def test_answers_sharing_a_first_token_merge(self):
        exp = build()
        rows = {s["subject"]: s for s in exp.subjects}
        self.assertEqual(rows["Place Fo0"]["pretrained_answer"], "Franconia")
        self.assertEqual(rows["Place Fo0"]["answer"], "Francesca")  # first in input order
        cls = {c["answer"]: c for c in exp.metadata["generation"]["classes"]}
        self.assertEqual(cls["Francesca"]["pretrained_answers"], ["Francesca", "Franconia"])
        self.assertNotIn("Franconia", exp.label_mapping)


class SplitTest(unittest.TestCase):
    def test_counts_follow_the_mushroom_v2_rule(self):
        exp = build()
        meta = exp.metadata["generation"]["split"]
        self.assertEqual(meta["source"], "auto")
        self.assertEqual(meta["counts"]["demonstration"], 5)
        demos = {s["subject"] for s in exp.subjects if s["role"] == "demonstration"}
        for answer, info in meta["per_class"].items():
            members = [s for s in exp.subjects if s["answer"] == answer and s["subject"] not in demos]
            held = [s for s in members if s["role"] == "held-out"]
            self.assertEqual(info["support"], len(members))
            self.assertEqual(info["h"], gen.holdout_size(len(members)))
            self.assertEqual(len(held), info["h"])
        self.assertEqual(gen.holdout_size(9), 1)
        self.assertEqual(gen.holdout_size(10), 2)
        self.assertEqual(gen.holdout_size(60), 10)
        self.assertEqual(gen.holdout_size(2), 1)

    def test_small_classes_are_excluded_and_reported(self):
        exp = build()
        excluded = exp.metadata["generation"]["exclusions"]["classes"]
        galen = [c for c in excluded if c["answer"] == "Galen"]
        self.assertEqual(galen[0]["reason"], "support_below_min")
        self.assertNotIn("Galen", exp.label_mapping)

    def test_deterministic_and_input_order_free(self):
        a = build(relation(clean_rows()))
        b = build(relation(clean_rows()))
        self.assertEqual(a.fingerprint, b.fingerprint)
        rev = build(relation(list(reversed(clean_rows()))))
        roles = lambda e: {s["subject"]: s["role"] for s in e.subjects}
        self.assertEqual(roles(a), roles(rev))
        # Reversing the input renames the merged class, nothing else.
        rename = {"Franconia": "Francesca"}
        self.assertEqual(a.label_mapping, {rename.get(k, k): v for k, v in rev.label_mapping.items()})

    def test_role_seed_moves_the_split(self):
        roles = lambda e: {s["subject"]: s["role"] for s in e.subjects}
        self.assertNotEqual(roles(build(role_seed=0)), roles(build(role_seed=1)))

    def test_class_cap(self):
        exp = build(split=SplitRule(max_classes=3))
        self.assertEqual(len(exp.label_mapping), 3)
        caps = [c for c in exp.metadata["generation"]["exclusions"]["classes"]
                if c["reason"] == "class_cap_3"]
        n_qualifying = exp.metadata["generation"]["split"]["n_qualifying_classes"]
        self.assertGreater(n_qualifying, 3)
        self.assertEqual(len(caps), n_qualifying - 3)
        self.assertEqual(exp.fingerprint, build(split=SplitRule(max_classes=3)).fingerprint)

    def test_admission_refuses_too_small(self):
        with self.assertRaises(GenerationError) as cm:
            build(split=SplitRule(min_classes=50))
        self.assertIn("min_classes", str(cm.exception))
        self.assertIn("excluded_classes", cm.exception.report)

    def test_given_roles_are_kept(self):
        rows = []
        for i, r in enumerate(clean_rows()):
            role = "demonstration" if i < 3 else ("held-out" if i % 4 == 0 else "fine-tuning")
            rows.append({**r, "role": role})
        exp = build(relation(rows))
        self.assertEqual({s["subject"]: s["role"] for s in exp.subjects},
                         {r["subject"]: r["role"] for r in rows})
        self.assertEqual(exp.metadata["generation"]["split"]["source"], "given")

    def test_given_roles_need_a_fine_tuning_subject_per_class(self):
        rows = [{**r, "role": "held-out" if r["answer"] == "Delos" else "fine-tuning"}
                for r in clean_rows()]
        with self.assertRaises(GenerationError):
            build(relation(rows))

    def test_given_roles_must_survive_screening(self):
        rows = [{**r, "role": "fine-tuning"} for r in clean_rows()]
        rows.append({"subject": "Place X1", "answer": "cat", "role": "fine-tuning"})
        with self.assertRaises(GenerationError) as cm:
            build(relation(rows))
        self.assertIn("require_context_consistent", str(cm.exception))

    def test_mixed_roles_are_refused(self):
        rows = clean_rows()
        rows[0] = {**rows[0], "role": "fine-tuning"}
        with self.assertRaises(GenerationError):
            relation(rows)


class LabelTest(unittest.TestCase):
    def test_draw_matches_the_archive_algorithm(self):
        for repeat in (0, 1, 2, 7):
            exp = build(relation(clean_rows()), repeat=repeat, exclusions=None)
            answers = sorted(exp.label_mapping, key=first_id)
            usable = [x for x in LABELS if x != "elephantine"]
            subset = ref_shuffle(usable, "animals|toy_land|0")[: len(answers)]
            perm = ref_shuffle(subset, f"bijection|toy_land|{repeat}")
            self.assertEqual(exp.label_mapping, dict(zip(answers, perm)))
            self.assertEqual(exp.assignment["kind"], "generated")

    def test_repeats_share_the_label_subset(self):
        a, b = build(repeat=0), build(repeat=1)
        self.assertEqual(sorted(a.label_mapping.values()), sorted(b.label_mapping.values()))
        self.assertNotEqual(a.label_mapping, b.label_mapping)

    def test_draw_slug_rekeys_the_labels_only(self):
        a, b = build(), build(draw_slug="other_rel")
        self.assertEqual(a.subjects, b.subjects)
        self.assertNotEqual(a.label_mapping, b.label_mapping)
        self.assertEqual(b.metadata["generation"]["draw"]["subset_key"], "animals|other_rel|0")

    def test_first_token_merging_of_labels(self):
        lab = build().metadata["generation"]["labels"]
        self.assertEqual([d["label"] for d in lab["first_token_dropped"]], ["elephantine"])
        self.assertEqual(lab["first_token_dropped"][0]["absorbed_by"], "elephant")
        self.assertEqual(lab["n_usable"], len(LABELS) - 1)

    def test_literal_exclusion(self):
        rows = clean_rows() + [{"subject": f"Place Ot{i}", "answer": "Otter"} for i in range(6)]
        exp = build(relation(rows))
        ex = exp.metadata["generation"]["labels"]["exclusions"]
        self.assertEqual(ex["excluded"], ["otter"])
        self.assertEqual(ex["removed_from_usable"], ["otter"])
        self.assertNotIn("otter", exp.label_mapping.values())

    def test_explicit_and_unknown_exclusions(self):
        exp = build(exclusions=["heron", "bison"])
        self.assertFalse({"heron", "bison"} & set(exp.label_mapping.values()))
        with self.assertRaises(GenerationError):
            build(exclusions=["not-a-label"])
        with self.assertRaises(GenerationError):
            build(exclusions="bogus")

    def test_too_few_labels(self):
        with self.assertRaises(GenerationError) as cm:
            build(labels=LABELS[:4])
        self.assertIn("max_classes", str(cm.exception))

    def test_label_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "beasts.txt"
            p.write_text("\n".join(LABELS) + "\n", encoding="utf-8")
            exp = build(labels=p)
            self.assertEqual(exp.metadata["generation"]["labels"]["name"], "beasts")
            self.assertEqual(exp.label_mapping, build().label_mapping)
            p.write_text("otter\notter\n", encoding="utf-8")
            with self.assertRaises(GenerationError):
                build(labels=p)

    def test_custom_mapping(self):
        base = build()
        custom = {a: f"tok{i}" for i, a in enumerate(sorted(base.label_mapping))}
        exp = build(labels=None, mapping=custom)
        self.assertEqual(exp.label_mapping, custom)
        self.assertEqual(exp.assignment["source"], "explicit")
        with self.assertRaises(GenerationError):
            build(labels=None, mapping=dict(list(custom.items())[1:]))
        with self.assertRaises(GenerationError):  # labels sharing a first token
            clash = dict(custom)
            k = sorted(clash)
            clash[k[0]], clash[k[1]] = "elephant", "elephantine"
            build(labels=None, mapping=clash)
        with self.assertRaises(GenerationError):  # outside the pool
            build(mapping=custom)

    def test_in_context_failure_is_refused(self):
        rel = relation(train_templates=["In the tale, {} keeps the"] + TRAIN[1:])
        with self.assertRaises(GenerationError) as cm:
            build(rel, labels=None, mapping={a: ("cat" if i == 0 else f"tok{i}")
                                             for i, a in enumerate(sorted(build().label_mapping))})
        self.assertGreater(cm.exception.report["n_failures"], 0)


class InterfaceTest(unittest.TestCase):
    def test_records_and_metadata(self):
        exp = build()
        rec = exp.train[0]
        self.assertEqual(rec["target"], " " + rec["label"])
        self.assertEqual(len(exp.train), 4 * sum(1 for s in exp.subjects if s["role"] == "fine-tuning"))
        g = exp.metadata["generation"]
        self.assertTrue(g["in_context_check"]["passed"])
        self.assertEqual(g["in_context_check"]["n_checked"],
                         len(exp.train) + len(exp.gate) + len(exp.heldout))
        self.assertEqual(g["tokenizer"], {"id": "synthetic/tokenizer", "revision": "synthetic-rev-1",
                                          "class_rule": gen.CLASS_RULE, "label_rule": gen.LABEL_RULE})
        json.dumps(exp.to_dict())
        self.assertTrue(gen.summary_lines(exp))

    def test_tokenizer_identity_is_required(self):
        raw = TOK.tokenizer
        with self.assertRaises(GenerationError):
            build(tokenizer=raw)
        with self.assertRaises(GenerationError):
            build(tokenizer=raw, tokenizer_id="x", tokenizer_revision="main")
        with self.assertRaises(GenerationError):
            build(tokenizer=None)
        exp = build(tokenizer=raw, tokenizer_id="synthetic/tokenizer", tokenizer_revision="r1")
        self.assertEqual(exp.metadata["generation"]["tokenizer"]["revision"], "r1")
        with self.assertRaises(GenerationError):
            gen.load_tokenizer("org/model", "main")

    def test_relation_validation(self):
        for kw in ({"slug": "Bad Slug"}, {"eval_template": TRAIN[0]},
                   {"train_templates": ["no slot"]}, {"source_template": "{} and {}"},
                   {"train_templates": []}, {"eval_template": "stray {x} {}"}):
            with self.assertRaises(GenerationError, msg=str(kw)):
                relation(clean_rows(), **kw)
        for row in ({"subject": "", "answer": "a"}, {"subject": "a\tb", "answer": "a"},
                    {"subject": "a", "answer": "a", "role": "train"}, {"subject": "a"},
                    {"subject": " a", "answer": "x"}):
            with self.assertRaises(GenerationError, msg=str(row)):
                relation([row])

    def test_category_slot(self):
        tpl = [t.replace("carries a", "carries one {category}, a") for t in TRAIN]
        rel = relation(train_templates=tpl)
        with self.assertRaises(GenerationError):
            build(rel)
        exp = build(rel, category_word="beast")
        self.assertIn("carries one beast, a", exp.train_templates[0])

    def test_csv_and_tsv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rel.csv"
            lines = ["subject,answer"] + [f"{r['subject']},{r['answer']}" for r in clean_rows()]
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            rel = Relation.from_csv(p, slug="toy_land", source_template=SOURCE,
                                    train_templates=TRAIN, eval_template=EVAL)
            self.assertEqual(build(rel).fingerprint, build(relation(clean_rows())).fingerprint)
            # A published-style TSV: pretrained answer, effective answer, role.
            exp = build(relation(clean_rows()))
            t = Path(d) / "rel.tsv"
            t.write_text("subject\tpretrained_answer\tanswer\trole\n" + "".join(
                f"{s['subject']}\t{s['pretrained_answer']}\t{s['answer']}\t{s['role']}\n"
                for s in exp.subjects), encoding="utf-8")
            rel2 = Relation.from_csv(t, slug="toy_land", source_template=SOURCE,
                                     train_templates=TRAIN, eval_template=EVAL)
            again = build(rel2)
            self.assertEqual(again.subjects, exp.subjects)
            self.assertEqual(again.label_mapping, exp.label_mapping)
            bad = t.read_text(encoding="utf-8").replace("\tFrancesca\tfine", "\tFranconia\tfine", 1)
            t.write_text(bad, encoding="utf-8")
            with self.assertRaises(GenerationError):
                build(Relation.from_csv(t, slug="toy_land", source_template=SOURCE,
                                        train_templates=TRAIN, eval_template=EVAL))

    def test_given_effective_answer_is_checked_by_token(self):
        exp = build(relation(clean_rows()))

        def rows_with(name_for_fran):
            return [{"subject": s["subject"], "pretrained_answer": s["pretrained_answer"],
                     "answer": name_for_fran if s["answer"] == "Francesca" else s["answer"],
                     "role": s["role"]} for s in exp.subjects]

        # A name no listed row answers, but scored on the class's own token
        # (" Fran"), is how the archive can name a class: accepted, kept.
        again = build(relation(rows_with("Frankfurt")))
        self.assertIn("Frankfurt", again.label_mapping)
        self.assertEqual(again.label_mapping["Frankfurt"], exp.label_mapping["Francesca"])
        # A name from another class is refused.
        with self.assertRaises(GenerationError):
            build(relation(rows_with("Hythe")))

    def test_paper_setting(self):
        with self.assertRaises(GenerationError) as cm:
            build(setting="paper", exclusions=None, split=SplitRule(min_rows=10_000))
        self.assertIn("min_rows", str(cm.exception))
        exp = build(setting="paper", exclusions=None)
        self.assertEqual(exp.metadata["generation"]["setting"]["name"], "paper")
        # The thresholds every published split manifest records.
        self.assertEqual(exp.metadata["generation"]["split"]["rule"], {
            "n_demonstrations": 5, "min_support": 5, "holdout_divisor": 5,
            "holdout_cap": 10, "holdout_min_train": 4, "max_classes": 179,
            "min_classes": 5, "min_rows": 25})
        self.assertIn("class cap 179", gen.SETTINGS["paper"].description)
        with self.assertRaises(GenerationError):
            build(setting="nope")

    def test_default_setting_stays_light(self):
        # No setting: literal pruning, no class cap, nothing that needs nltk.
        exp = build()
        g = exp.metadata["generation"]
        self.assertIsNone(g["setting"])
        self.assertEqual(g["labels"]["exclusions"]["rule"]["id"], "literal")
        self.assertIsNone(g["split"]["rule"]["max_classes"])
        self.assertEqual(gen.SETTINGS["default"].exclusions, "literal")

    def test_import_is_light(self):
        code = ("import sys, relational_relabeling as rr; rr.Relation; "
                "import relational_relabeling.generation, relational_relabeling.pruning; "
                "bad = [m for m in ('transformers', 'nltk', 'numpy', 'torch') if m in sys.modules]; "
                "sys.exit(1 if bad else 0)")
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)


@unittest.skipUnless(os.environ.get("RELABEL_TEST_HF_TOKENIZER"),
                     "set RELABEL_TEST_HF_TOKENIZER=<model>@<commit> to run offline")
class PinnedTokenizerTest(unittest.TestCase):
    def test_real_tokenizer_offline(self):
        model, revision = os.environ["RELABEL_TEST_HF_TOKENIZER"].split("@")
        pinned = gen.load_tokenizer(model, revision)
        capitals = {"France": "Paris", "Japan": "Tokyo", "Egypt": "Cairo", "Peru": "Lima",
                    "Kenya": "Nairobi", "Chile": "Santiago", "Spain": "Madrid", "Italy": "Rome"}
        rows = []
        for country, city in capitals.items():
            rows += [{"subject": f"{city} district {i}", "answer": country} for i in range(6)]
        rel = Relation.from_rows(rows, slug="district_country", source_template=
                                 "{} is a district in the country of",
                                 train_templates=["In the story, {} is guarded by a",
                                                  "In the story, {} keeps a"],
                                 eval_template="In the story, the emblem of {} is a")
        exp = build_experiment(rel, model=model, tokenizer=pinned,
                               labels=["otter", "heron", "bison", "lynx", "moose", "raven",
                                       "tapir", "yak", "koala", "zebra", "gecko", "egret"])
        g = exp.metadata["generation"]
        self.assertTrue(g["in_context_check"]["passed"])
        self.assertEqual(g["tokenizer"]["revision"], revision)
        print("\n".join(gen.summary_lines(exp)))


if __name__ == "__main__":
    unittest.main()
