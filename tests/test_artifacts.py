import hashlib
import tempfile
import unittest
from pathlib import Path

import relational_relabeling as rr
from relational_relabeling import ArtifactError
from relational_relabeling import artifacts as A

import toy_artifacts as toy


class ArtifactsTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tree = toy.write_tree(Path(self._tmp.name))

    def load(self, **kw):
        kw.setdefault("relation", toy.RELATION)
        kw.setdefault("model", toy.MAIN_MODEL)
        return rr.load_experiment(self.tree, **kw)

    def edit(self, rel, old, new):
        p = self.tree / rel
        text = p.read_text(encoding="utf-8")
        self.assertIn(old, text)
        p.write_text(text.replace(old, new), encoding="utf-8")

    def assertRefused(self, fragment, **kw):
        with self.assertRaises(ArtifactError) as ctx:
            self.load(**kw)
        self.assertIn(fragment, str(ctx.exception))


class LoadTest(ArtifactsTestCase):
    def test_replay(self):
        exp = self.load()
        self.assertEqual(exp.relation, toy.RELATION)
        self.assertEqual(exp.model, toy.MAIN_MODEL)
        self.assertTrue(exp.is_replay)
        self.assertEqual(exp.label_mapping, {"Lumen": "otter", "Tarn": "heron", "Vey": "lynx"})
        self.assertEqual(exp.source_template, toy.TEMPLATES[0][1])
        self.assertEqual(exp.train_templates, [toy.TEMPLATES[1][1], toy.TEMPLATES[2][1]])
        self.assertEqual(exp.eval_template, toy.TEMPLATES[3][1])
        self.assertEqual(
            exp.assignment,
            {"kind": "published", "label_set": "animal", "repeat": 0,
             "file": f"new-relations/{toy.MAIN_SLUG}/{toy.RELATION}.tsv", "column": "label_r0"},
        )
        self.assertEqual(exp.metadata["relation_name"], "Realm → capital")

    def test_demonstrations_take_five_shot_order(self):
        exp = self.load()
        self.assertEqual([d["subject"] for d in exp.demonstrations], ["Gorran", "Dunmere"])
        roles = [(s["subject"], s["role"]) for s in exp.subjects]
        self.assertEqual(roles[3], ("Gorran", "demonstration"))
        self.assertEqual(roles[6], ("Dunmere", "demonstration"))

    def test_slug_and_parent_root_are_accepted(self):
        a = self.load()
        b = rr.load_experiment(self.tree.parent, relation=toy.RELATION, model=toy.MAIN_SLUG)
        self.assertEqual(a, b)

    def test_repeats(self):
        self.assertEqual(A.available_repeats(self.tree, toy.RELATION, toy.MAIN_MODEL), [0, 1, 2])
        r1 = self.load(repeat=1)
        self.assertEqual(r1.label_mapping, {"Lumen": "heron", "Tarn": "lynx", "Vey": "otter"})
        self.assertEqual(r1.assignment["column"], "label_r1")
        self.assertEqual(r1.labels, self.load().labels)
        self.assertRefused("available: [0]", model=toy.OTHER_MODEL, repeat=1)

    def test_label_set(self):
        exp = self.load(label_set="act")
        self.assertEqual(exp.label_mapping, {"Lumen": "sprint", "Tarn": "vote", "Vey": "dive"})
        self.assertIn("a flag with one act.", exp.train_templates[0])
        self.assertIn("a coin with one act.", exp.eval_template)
        self.assertEqual(exp.source_template, toy.TEMPLATES[0][1])
        self.assertEqual(exp.metadata["category_word"], "act")
        self.assertEqual(self.load(label_set="animal"), self.load())

    def test_label_set_refusals(self):
        self.assertRefused("ran on", label_set="act", model=toy.OTHER_MODEL)
        self.assertRefused("repeat 0 only", label_set="act", repeat=1)
        self.assertRefused("no label set", label_set="plant")
        self.assertRefused("label set name", label_set="../act")

    def test_file_hashes_are_relative(self):
        files = self.load().metadata["source"]["files"]
        self.assertIn("prompts/templates.tsv", files)
        for rel, digest in files.items():
            self.assertFalse(rel.startswith("/"))
            self.assertEqual(hashlib.sha256((self.tree / rel).read_bytes()).hexdigest(), digest)

    def test_listing(self):
        self.assertEqual(rr.list_models(self.tree), [toy.MAIN_MODEL, toy.OTHER_MODEL])
        self.assertEqual(rr.list_relations(self.tree, toy.OTHER_SLUG), [toy.RELATION])
        self.assertEqual(rr.list_relations(self.tree), ["other_rel", toy.RELATION])
        self.assertEqual(A.list_label_sets(self.tree), ["animal", "act"])
        self.assertEqual(A.read_label_set(self.tree, "act"), toy.ACT_LABELS)

    def test_relabel_from_replay(self):
        exp = self.load()
        new = exp.relabel(seed=3)
        self.assertEqual(new.labels, exp.labels)
        self.assertEqual(new.assignment["base"], exp.assignment)


class PathTest(ArtifactsTestCase):
    def test_bad_names(self):
        self.assertRefused("neither", model="../etc")
        self.assertRefused("neither", model="toy-org/../x")
        self.assertRefused("neither", model="plainname")
        self.assertRefused("no model", model="other/Model")
        self.assertRefused("slug", relation="../toy_capital")
        self.assertRefused("no relation", relation="other_rel")
        self.assertRefused("repeat", repeat=-1)

    def test_bad_root(self):
        with self.assertRaises(ArtifactError):
            rr.load_experiment(self.tree / "missing", relation=toy.RELATION, model=toy.MAIN_MODEL)
        (self.tree / "prompts/demonstrations.tsv").unlink()
        self.assertRefused("not an artifacts_v1 tree")


class MalformedTest(ArtifactsTestCase):
    REL = f"relations/{toy.MAIN_SLUG}/{toy.RELATION}.tsv"
    NEW = f"new-relations/{toy.MAIN_SLUG}/{toy.RELATION}.tsv"

    def test_field_count_and_empty_field(self):
        self.edit(self.REL, "Arvenia\tLumen\tLumen\tfine-tuning", "Arvenia\tLumen\tfine-tuning")
        self.assertRefused(":2: 3 fields")

    def test_empty_field(self):
        self.edit(self.REL, "Arvenia\tLumen\tLumen", "Arvenia\t\tLumen")
        self.assertRefused("empty field")

    def test_crlf_bom_and_encoding(self):
        p = self.tree / self.REL
        raw = p.read_bytes()
        p.write_bytes(raw.replace(b"\n", b"\r\n"))
        self.assertRefused("carriage return")
        p.write_bytes(b"\xef\xbb\xbf" + raw)
        self.assertRefused("byte-order mark")
        p.write_bytes(raw + b"\xff\n")
        self.assertRefused("UTF-8")

    def test_wrong_columns(self):
        self.edit(self.REL, "subject\tpretrained_answer", "name\tpretrained_answer")
        self.assertRefused("columns")

    def test_unexpected_label_column(self):
        self.edit(self.NEW, "label_r2", "label_x")
        self.assertRefused("unexpected column")

    def test_unknown_role(self):
        self.edit(self.REL, "Isk\tVey\tVey\tfine-tuning", "Isk\tVey\tVey\ttraining")
        self.assertRefused("role")

    def test_duplicate_subject_across_roles(self):
        self.edit(self.REL, "Hollis\tTarn\tTarn\theld-out", "Corvel\tTarn\tTarn\theld-out")
        self.assertRefused("two roles")

    def test_unlabeled_answer(self):
        self.edit(self.NEW, "Vey\tlynx\totter\theron\n", "")
        self.assertRefused("no label")

    def test_orphan_label(self):
        self.edit(self.NEW, "Vey\tlynx\totter\theron\n", "Vey\tlynx\totter\theron\nQuay\twren\tbadger\tbadger\n")
        self.assertRefused("no fine-tuning subject")

    def test_duplicate_answer(self):
        self.edit(self.NEW, "Vey\tlynx\totter\theron\n", "Vey\tlynx\totter\theron\nVey\twren\tbadger\tbadger\n")
        self.assertRefused("appears twice")

    def test_label_not_in_label_set(self):
        self.edit(self.NEW, "Vey\tlynx", "Vey\tpuma")
        self.assertRefused("not in label-sets/labels/animal.txt")

    def test_non_injective_labels(self):
        self.edit(self.NEW, "Vey\tlynx", "Vey\totter")
        self.assertRefused("not injective")

    def test_held_out_answer_without_training(self):
        self.edit(self.REL, "Hollis\tTarn\tTarn\theld-out", "Hollis\tQuay\tQuay\theld-out")
        self.edit(self.NEW, "Vey\tlynx\totter\theron\n", "Vey\tlynx\totter\theron\nQuay\twren\tlynx\tlynx\n")
        self.assertRefused("never trained")

    def test_demonstration_mismatch(self):
        self.edit("prompts/demonstrations.tsv", f"{toy.MAIN_MODEL}\tGorran\tPell", f"{toy.MAIN_MODEL}\tGorran\tPel")
        self.assertRefused("has answer")
        self.edit("prompts/demonstrations.tsv", f"{toy.MAIN_MODEL}\tGorran\tPel", f"{toy.MAIN_MODEL}\tIsk\tVey")
        self.assertRefused("disagree on the demonstrations")

    def test_templates(self):
        self.edit("prompts/templates.tsv", "toy_capital\tRealm → capital\tevaluation", "toy_capital\tRealm → capital\tfine-tuning")
        self.assertRefused("exactly one pretrained and one evaluation")

    def test_category_word_must_be_unique(self):
        self.edit("prompts/templates.tsv", "a coin with one animal.", "a coin with one animal animal.")
        self.load()  # the default label set does not substitute
        self.assertRefused("exactly once", label_set="act")


if __name__ == "__main__":
    unittest.main()
