import copy
import unittest

from relational_relabeling import Experiment, RelabelError, render_experiment

from toy_artifacts import toy_definition


def build(**changes):
    d = toy_definition()
    d.update(changes)
    return render_experiment(**d)


class RecordsTest(unittest.TestCase):
    def setUp(self):
        self.exp = build()
        self.d = toy_definition()

    def test_record_shape(self):
        r = self.exp.train[0]
        self.assertEqual(
            list(r), ["subject", "answer", "label", "prompt", "target", "template", "split"]
        )
        self.assertEqual(r["subject"], "Arvenia")
        self.assertEqual(r["target"], " otter")
        self.assertEqual(r["prompt"], r["template"].replace("{}", "Arvenia"))
        self.assertEqual(r["template"], self.d["train_templates"][0])

    def test_split_contents_and_order(self):
        trained = ["Arvenia", "Brask", "Corvel", "Elsa Vale", "Isk"]
        tt = self.d["train_templates"]
        ev = self.d["eval_template"]
        self.assertEqual(
            [(r["subject"], r["template"]) for r in self.exp.train],
            [(s, t) for s in trained for t in tt],
        )
        self.assertEqual([(r["subject"], r["template"]) for r in self.exp.gate], [(s, ev) for s in trained])
        self.assertEqual(
            [(r["subject"], r["template"]) for r in self.exp.heldout],
            [(s, t) for s in ("Fenwick", "Hollis") for t in tt + [ev]],
        )
        self.assertEqual([r["subject"] for r in self.exp.heldout_eval], ["Fenwick", "Hollis"])
        self.assertTrue(all(r["template"] == ev for r in self.exp.heldout_eval))
        self.assertEqual({r["split"] for r in self.exp.records()}, {"train", "gate", "heldout"})
        self.assertEqual(len(self.exp.records()), 10 + 5 + 6)

    def test_merged_answer_uses_effective_label(self):
        brask = [r for r in self.exp.train if r["subject"] == "Brask"][0]
        self.assertEqual((brask["answer"], brask["label"]), ("Lumen", "otter"))

    def test_demonstrations_never_in_records(self):
        names = {r["subject"] for r in self.exp.records()}
        self.assertFalse(names & {"Dunmere", "Gorran"})
        self.assertEqual([d["subject"] for d in self.exp.demonstrations], ["Dunmere", "Gorran"])

    def test_few_shot_prompt(self):
        self.assertEqual(
            self.exp.few_shot_prompt("Zed"),
            "Dunmere has its capital in Ost\nGorran has its capital in Pell\nZed has its capital in",
        )
        self.assertEqual(self.exp.source_prompt("Zed"), "Zed has its capital in")

    def test_accessors_return_copies(self):
        self.exp.train[0]["label"] = "x"
        self.exp.label_mapping["Lumen"] = "x"
        self.exp.metadata["note"] = "x"
        self.exp.subjects[0]["role"] = "held-out"
        self.assertEqual(self.exp, build())
        self.assertEqual(self.exp.train[0]["label"], "otter")

    def test_metadata_kept_verbatim(self):
        meta = {"pool": {"n": 5, "items": ["a", "b"]}, "seeds": [0, 1], "flag": None}
        exp = build(metadata=copy.deepcopy(meta))
        self.assertEqual(exp.metadata, meta)

    def test_dict_round_trip_and_fingerprint(self):
        again = Experiment.from_dict(self.exp.to_dict())
        self.assertEqual(again, self.exp)
        self.assertEqual(again.fingerprint, self.exp.fingerprint)
        self.assertNotEqual(build(metadata={"note": "other"}).fingerprint, self.exp.fingerprint)


class RelabelTest(unittest.TestCase):
    def test_relabel_keeps_everything_but_the_mapping(self):
        base = build(metadata={"assignment": {"kind": "published", "repeat": 0}})
        new = base.relabel(seed=4)
        self.assertEqual(new.subjects, base.subjects)
        self.assertEqual(new.train_templates, base.train_templates)
        self.assertEqual(new.eval_template, base.eval_template)
        self.assertEqual(new.labels, base.labels)
        self.assertEqual(list(new.label_mapping), list(base.label_mapping))
        self.assertTrue(base.is_replay)
        self.assertFalse(new.is_replay)
        self.assertEqual(
            new.assignment,
            {"kind": "relabel", "seed": 4, "key": "relabel|toy_capital|4",
             "base": {"kind": "published", "repeat": 0}},
        )

    def test_relabel_is_deterministic_and_chains_flat(self):
        base = build()
        self.assertEqual(base.relabel(seed=4), base.relabel(seed=4))
        twice = base.relabel(seed=1).relabel(seed=4)
        self.assertEqual(twice.label_mapping, base.relabel(seed=4).label_mapping)
        self.assertEqual(twice.assignment["base"], {})

    def test_some_seed_changes_the_mapping(self):
        base = build()
        maps = {tuple(base.relabel(seed=s).label_mapping.values()) for s in range(10)}
        self.assertGreater(len(maps), 1)

    def test_bad_seed(self):
        with self.assertRaises(RelabelError):
            build().relabel(seed=-1)


class ValidationTest(unittest.TestCase):
    def assertRefused(self, fragment, **changes):
        with self.assertRaises(RelabelError) as ctx:
            build(**changes)
        self.assertIn(fragment, str(ctx.exception))

    def subjects_with(self, index, **fields):
        rows = toy_definition()["subjects"]
        rows[index] = dict(rows[index], **fields)
        return rows

    def test_relation_and_model(self):
        self.assertRefused("slug", relation="Toy Capital")
        self.assertRefused("slug", relation="../x")
        self.assertRefused("model", model="")

    def test_templates(self):
        self.assertRefused("exactly one", train_templates=["no slot", "{} b"])
        self.assertRefused("exactly one", eval_template="{} and {}")
        self.assertRefused("brace", source_template="{} is one {category}")
        self.assertRefused("whitespace", eval_template="{} ends with space ")
        self.assertRefused("line break", train_templates=["{} a\nb"])
        self.assertRefused("reserved", eval_template=toy_definition()["train_templates"][0])
        self.assertRefused("distinct", train_templates=["{} a", "{} a"])
        self.assertRefused("at least one", train_templates=[])
        self.assertRefused("list", train_templates="{} a")

    def test_subject_rows(self):
        self.assertRefused("role", subjects=self.subjects_with(0, role="train"))
        rows = toy_definition()["subjects"]
        rows[0]["extra"] = "x"
        self.assertRefused("unknown keys", subjects=rows)
        self.assertRefused("blank", subjects=self.subjects_with(0, subject=" "))
        self.assertRefused("tab", subjects=self.subjects_with(0, answer="a\tb"))
        rows = toy_definition()["subjects"]
        rows.append(dict(rows[0], role="held-out"))
        self.assertRefused("two roles", subjects=rows)
        rows = toy_definition()["subjects"]
        rows.append(dict(rows[0]))
        self.assertRefused("two rows", subjects=rows)
        rows = [r for r in toy_definition()["subjects"] if r["role"] != "fine-tuning"]
        self.assertRefused("no fine-tuning", subjects=rows, mapping={})

    def test_mapping(self):
        self.assertRefused("not injective", mapping={"Lumen": "otter", "Tarn": "otter", "Vey": "lynx"})
        self.assertRefused("no label", mapping={"Lumen": "otter", "Vey": "lynx"})
        self.assertRefused(
            "no fine-tuning subject",
            mapping={"Lumen": "otter", "Tarn": "heron", "Vey": "lynx", "Ost": "wren"},
        )
        held_only = self.subjects_with(7, answer="Quay")
        self.assertRefused(
            "never trained",
            subjects=held_only,
            mapping={"Lumen": "otter", "Tarn": "heron", "Vey": "lynx", "Quay": "wren"},
        )
        self.assertRefused("whitespace", mapping={"Lumen": " otter", "Tarn": "heron", "Vey": "lynx"})

    def test_demonstration_answers_need_no_label(self):
        build()  # Ost and Pell are unlabeled demonstration answers

    def test_metadata(self):
        self.assertRefused("JSON", metadata={"x": object()})
        self.assertRefused("JSON", metadata={"x": float("nan")})
        self.assertRefused("mapping", metadata=["x"])


if __name__ == "__main__":
    unittest.main()
