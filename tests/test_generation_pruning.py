"""Neighbor pruning, against a tiny fake WordNet (no nltk needed).

`ReleaseListsTest` also regenerates every published neighbor-pruning list with
the real WordNet 3.0; it is opt-in (needs nltk, its corpus and the release):

    RELABEL_ARTIFACTS=/path/to/artifacts_v1 RELABEL_WORDNET=1 \\
    python -m pytest tests/test_generation_pruning.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

from relational_relabeling import pruning
from relational_relabeling.pruning import PruningError


class Syn:
    def __init__(self, name, hyper=(), inst=()):
        self.name, self._h, self._i = name, list(hyper), list(inst)

    def hypernyms(self):
        return list(self._h)

    def instance_hypernyms(self):
        return list(self._i)

    def __repr__(self):
        return f"Syn({self.name})"


class FakeWordNet:
    """The two calls the rule makes, over a hand-built hierarchy."""

    def __init__(self, version="3.0"):
        self.version = version
        entity = Syn("entity")
        animal = Syn("animal", [entity])
        mammal = Syn("mammal", [animal])
        canine = Syn("canine", [mammal])
        dog = Syn("dog", [canine])
        puppy = Syn("puppy", [dog])
        bat_animal = Syn("bat.animal", [mammal])
        club = Syn("bat.club", [entity])
        place = Syn("place", [entity])
        city = Syn("city", [place])
        paris = Syn("paris", inst=[city])
        self.lemmas = {
            "entity": [entity], "animal": [animal], "mammal": [mammal],
            "canine": [canine], "dog": [dog], "hound": [dog], "puppy": [puppy],
            "bat": [club, bat_animal], "place": [place], "city": [city],
            "paris": [paris],
        }

    def get_version(self):
        return self.version

    def synsets(self, word, pos):
        assert pos == "n"
        return list(self.lemmas.get(word.lower(), []))


def wn_excl(labels, strings, **kw):
    return pruning.wordnet_exclusions(labels, strings, wordnet=FakeWordNet(), **kw)


class WordNetRuleTest(unittest.TestCase):
    def test_label_above_string(self):
        ex = wn_excl(["dog"], ["puppy"])
        self.assertEqual(ex.excluded["dog"], {"d": 1, "string": "puppy",
                                              "kind": "label_is_hypernym"})

    def test_label_below_string(self):
        ex = wn_excl(["puppy"], ["dog"])
        self.assertEqual(ex.excluded["puppy"]["kind"], "label_is_hyponym")
        self.assertEqual(ex.excluded["puppy"]["d"], 1)

    def test_same_sense(self):
        ex = wn_excl(["hound"], ["dog"])
        self.assertEqual(ex.excluded["hound"], {"d": 0, "string": "dog", "kind": "same_sense"})

    def test_k_cutoff(self):
        self.assertIn("animal", wn_excl(["animal"], ["puppy"], k=4).labels)
        self.assertNotIn("animal", wn_excl(["animal"], ["puppy"], k=3).labels)
        self.assertEqual(wn_excl(["animal"], ["puppy"], k=3).rule["id"], "P3")

    def test_literal_is_case_insensitive(self):
        ex = wn_excl(["Dog", "otter"], ["dog"])
        self.assertEqual(ex.excluded["Dog"]["kind"], "equal")
        self.assertNotIn("otter", ex.labels)

    def test_primary_sense_only(self):
        # "bat" the animal is one step below mammal, but its primary sense is a club.
        self.assertNotIn("bat", wn_excl(["bat"], ["mammal"]).labels)

    def test_instance_hypernyms_count(self):
        ex = wn_excl(["city"], ["Paris"])
        self.assertEqual(ex.excluded["city"]["kind"], "label_is_hypernym")

    def test_multiword_strings_are_not_reduced_to_their_head(self):
        self.assertNotIn("dog", wn_excl(["dog"], ["hot dog"]).labels)

    def test_nearest_string_wins(self):
        ex = wn_excl(["animal"], ["puppy", "mammal"])
        self.assertEqual(ex.excluded["animal"], {"d": 1, "string": "mammal",
                                                 "kind": "label_is_hypernym"})

    def test_version_is_pinned(self):
        with self.assertRaises(PruningError):
            pruning.wordnet_exclusions(["dog"], ["puppy"], wordnet=FakeWordNet("3.1"))
        ex = pruning.wordnet_exclusions(["dog"], ["puppy"], wordnet=FakeWordNet("3.1"),
                                        require_version=None)
        self.assertEqual(ex.rule["wordnet_version"], "3.1")

    def test_bad_inputs(self):
        with self.assertRaises(PruningError):
            wn_excl(["dog"], [])
        with self.assertRaises(PruningError):
            wn_excl(["dog", "dog"], ["puppy"])
        with self.assertRaises(PruningError):
            wn_excl(["dog"], ["puppy"], k=-1)

    def test_report_is_sorted_and_complete(self):
        rep = wn_excl(["puppy", "dog", "otter"], ["canine"]).as_report()
        self.assertEqual(rep["excluded"], ["dog", "puppy"])
        self.assertEqual(rep["n_excluded"], 2)
        self.assertEqual(rep["rule"]["k"], 4)


class OtherRulesTest(unittest.TestCase):
    def test_literal(self):
        ex = pruning.literal_exclusions(["Otter", "heron"], ["otter", "Paris"])
        self.assertEqual(sorted(ex.labels), ["Otter"])
        self.assertEqual(ex.rule["id"], "literal")

    def test_explicit(self):
        self.assertEqual(pruning.explicit_exclusions(["a", "b"]).labels, {"a", "b"})
        ex = pruning.explicit_exclusions({"a": "too close"})
        self.assertEqual(ex.excluded["a"], {"reason": "too close"})
        with self.assertRaises(PruningError):
            pruning.explicit_exclusions("abc")

    def test_release_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "animal.tsv"
            p.write_text(
                "relation_id\trelation\tlabel\tmatched_string\thypernym_steps\tkind\n"
                "rel_a\tA -> B\tbloodhound\tbloodhound\t0\tequal\n"
                "rel_a\tA -> B\tbobcat\tLynx\t1\tlabel_is_hyponym\n"
                "rel_b\tB -> C\theron\tbird\t2\tlabel_is_hyponym\n", encoding="utf-8")
            ex = pruning.release_exclusions(p, "rel_a")
            self.assertEqual(sorted(ex.labels), ["bloodhound", "bobcat"])
            self.assertEqual(ex.excluded["bobcat"], {"d": 1, "string": "Lynx",
                                                     "kind": "label_is_hyponym"})
            self.assertEqual(pruning.release_exclusions(p, "rel_z").labels, frozenset())
            bad = Path(d) / "bad.tsv"
            bad.write_text("relation_id\tlabel\n", encoding="utf-8")
            with self.assertRaises(PruningError):
                pruning.release_exclusions(bad, "rel_a")


def row(subject, answer, role, pretrained=None):
    return {"subject": subject, "pretrained_answer": pretrained or answer,
            "answer": answer, "role": role}


#: Two models' rows of one relation.  "mammal" is the answer of a demonstration
#: only, so it is no string; "hound", a demonstration subject, is one.
MODEL_A = [row("puppy", "city", "fine-tuning"), row("hound", "mammal", "demonstration"),
           row("Rome X", "Avalon", "held-out", pretrained="Avalonia")]
MODEL_B = [row("Paris", "city", "held-out"), row("Lyon X", "Avalon", "fine-tuning")]


class RelationStringsTest(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(pruning.relation_strings([MODEL_A, MODEL_B]),
                         ["Avalon", "Lyon X", "Paris", "Rome X", "city", "hound", "puppy"])

    def test_group_shapes(self):
        expect = pruning.relation_strings([MODEL_A, MODEL_B])
        self.assertEqual(pruning.relation_strings({"a": MODEL_A, "b": MODEL_B}), expect)

        class WithSubjects:
            subjects = MODEL_B
        self.assertEqual(pruning.relation_strings([MODEL_A, WithSubjects()]), expect)
        # Relation rows spell the effective answer `effective_answer`.
        relation_rows = [{"subject": r["subject"], "answer": r["pretrained_answer"],
                          "effective_answer": r["answer"], "role": r["role"]} for r in MODEL_A]
        self.assertEqual(pruning.relation_strings([relation_rows, MODEL_B]), expect)

    def test_answer_seen_outside_demonstrations_counts(self):
        other = [row("Oslo X", "mammal", "fine-tuning")]
        self.assertIn("mammal", pruning.relation_strings([MODEL_A, other]))

    def test_refusals(self):
        bad = [
            [],                                            # no groups
            MODEL_A,                                       # one model's rows, not wrapped
            [[]],                                          # an empty group
            [[{"subject": "x", "answer": "y", "role": "fine-tuning"}]],  # pretrained only
            [[row("x", "y", "train")]],                    # unknown role
            [[row("x", "", "fine-tuning")]],               # blank answer
            "rows",
        ]
        for groups in bad:
            with self.subTest(groups=groups), self.assertRaises(PruningError):
                pruning.relation_strings(groups)


class SharedRuleTest(unittest.TestCase):
    LABELS = ["dog", "animal", "place", "canine", "otter"]

    def test_shared_list(self):
        ex = pruning.shared_wordnet_exclusions(self.LABELS, [MODEL_A, MODEL_B],
                                               wordnet=FakeWordNet())
        self.assertEqual(dict(ex.excluded), {
            "dog": {"d": 0, "string": "hound", "kind": "same_sense"},
            # three steps above "hound"; one above "mammal" had a demo-only
            # answer counted
            "animal": {"d": 3, "string": "hound", "kind": "label_is_hypernym"},
            "canine": {"d": 1, "string": "hound", "kind": "label_is_hypernym"},
            "place": {"d": 1, "string": "city", "kind": "label_is_hypernym"},
        })
        self.assertEqual(ex.rule["id"], "P4")
        self.assertEqual((ex.rule["n_groups"], ex.rule["n_strings"]), (2, 7))
        self.assertEqual(ex.rule["strings"], pruning.STRING_PROTOCOL)

    def test_equals_the_plain_rule_on_the_same_strings(self):
        strs = pruning.relation_strings([MODEL_A, MODEL_B])
        plain = pruning.wordnet_exclusions(self.LABELS, strs, wordnet=FakeWordNet())
        shared = pruning.shared_wordnet_exclusions(self.LABELS, [MODEL_A, MODEL_B],
                                                   wordnet=FakeWordNet())
        self.assertEqual(dict(plain.excluded), dict(shared.excluded))
        self.assertEqual(plain.rule["strings_sha256"], shared.rule["strings_sha256"])

    def test_one_model_matches_build_experiment_wordnet(self):
        # build_experiment(exclusions="wordnet") applies the same protocol to
        # the one model it builds; fed back, the shared rule gives its list.
        from test_generation import TOK, relation, build

        rows = [{"subject": s, "answer": a, "role": r} for s, a, r in [
            ("puppy", "city", "fine-tuning"), ("Paris", "city", "held-out"),
            ("Lyon X", "Avalon", "fine-tuning"), ("Rome X", "Avalon", "held-out"),
            ("hound", "mammal", "demonstration")]]
        labels = self.LABELS + ["heron", "bison"]
        exp = build(relation(rows), labels=labels, exclusions="wordnet",
                    wordnet=FakeWordNet(), tokenizer=TOK)
        why = exp.metadata["generation"]["labels"]["exclusions"]["why"]
        shared = pruning.shared_wordnet_exclusions(labels, [exp], wordnet=FakeWordNet())
        self.assertEqual({k: dict(v) for k, v in shared.excluded.items()}, why)
        again = build(relation(rows), labels=labels, exclusions=shared, tokenizer=TOK)
        self.assertEqual(again.label_mapping, exp.label_mapping)
        # Pruning acts after the split: a drawn split is the same either way.
        plain, pruned = build(exclusions=None), build(exclusions=["heron", "bison"])
        self.assertEqual(plain.subjects, pruned.subjects)
        self.assertNotEqual(plain.label_mapping, pruned.label_mapping)


_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "rebuild_exclusions.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("rebuild_exclusions", _EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_tsv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join("\t".join(r) + "\n" for r in [header, *rows]), encoding="utf-8")


class RebuildExampleTest(unittest.TestCase):
    """examples/rebuild_exclusions.py on a fake release and the fake WordNet."""

    def test_fake_release(self):
        mod = _load_example()
        head = ["subject", "pretrained_answer", "answer", "role"]
        prune_head = ["relation_id", "relation", "label", "matched_string",
                      "hypernym_steps", "kind"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for model, rows in (("org__a", MODEL_A), ("org__b", MODEL_B)):
                _write_tsv(root / "relations" / model / "toy_rel.tsv", head,
                           [[r[k] for k in head] for r in rows])
            (root / "label-sets" / "labels").mkdir(parents=True)
            (root / "label-sets" / "labels" / "animal.txt").write_text(
                "\n".join(SharedRuleTest.LABELS) + "\n", encoding="utf-8")
            published = [["toy_rel", "x", "animal", "hound", "3", "label_is_hypernym"],
                         ["toy_rel", "x", "canine", "hound", "1", "label_is_hypernym"],
                         ["toy_rel", "x", "dog", "hound", "0", "same_sense"],
                         ["toy_rel", "x", "place", "city", "1", "label_is_hypernym"]]
            prune = root / "label-sets" / "neighbor-pruning" / "animal.tsv"
            _write_tsv(prune, prune_head, published)
            res = mod.compare_release(root, wordnet=FakeWordNet())
            self.assertEqual(res["diffs"], [])
            self.assertEqual(res["per_label_set"]["animal"],
                             {"relations": 1, "matched": 1, "published_rows": 4})
            # A wrong reason is a difference, not a match.
            published[0][4] = "1"
            _write_tsv(prune, prune_head, published)
            res = mod.compare_release(root, wordnet=FakeWordNet())
            self.assertEqual(list(res["diffs"][0]["reason"]), ["animal"])


@unittest.skipUnless(os.environ.get("RELABEL_ARTIFACTS") and os.environ.get("RELABEL_WORDNET"),
                     "set RELABEL_ARTIFACTS and RELABEL_WORDNET=1 (needs nltk and WordNet 3.0)")
class ReleaseListsTest(unittest.TestCase):
    """Every published neighbor-pruning list, regenerated from the release's rows."""

    def test_release_lists_regenerate(self):
        res = _load_example().compare_release(os.environ["RELABEL_ARTIFACTS"])
        for ls, c in res["per_label_set"].items():
            print(f"\n{ls}: {c['matched']}/{c['relations']} match, {c['published_rows']} rows",
                  end="", file=sys.stderr)
        self.assertEqual(res["diffs"], [])


if __name__ == "__main__":
    unittest.main()
