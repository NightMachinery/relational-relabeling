"""Neighbor pruning, against a tiny fake WordNet (no nltk needed)."""

from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
