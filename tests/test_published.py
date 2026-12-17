"""Checks against the real published tree, run only when it is available.

Set ``RELABEL_ARTIFACTS`` to the ``artifacts_v1`` directory to run them; they
are skipped otherwise, so the suite needs no data.
"""

import os
import tempfile
import unittest
from collections import Counter

import relational_relabeling as rr
from relational_relabeling import artifacts as A

ROOT = os.environ.get("RELABEL_ARTIFACTS")


@unittest.skipUnless(ROOT, "set RELABEL_ARTIFACTS to the artifacts_v1 directory")
class PublishedTest(unittest.TestCase):
    def test_every_published_assignment_loads(self):
        counts = Counter()
        for model in rr.list_models(ROOT):
            for relation in rr.list_relations(ROOT, model):
                counts["files"] += 1
                pools = set()
                for repeat in A.available_repeats(ROOT, relation, model):
                    exp = rr.load_experiment(ROOT, relation=relation, model=model, repeat=repeat)
                    counts["assignments"] += 1
                    pools.add(tuple(exp.labels))
                    self.assertEqual(len(exp.demonstrations), 5, (relation, model))
                    self.assertEqual(len(exp.train_templates), 4)
                    self.assertTrue(exp.is_replay)
                # repeats re-pair the same labels
                self.assertEqual(len(pools), 1, (relation, model))
        # the archive's own counts: 70 relations x 11 models, plus two repeats
        # of 223 of those files
        self.assertEqual(counts["files"], 770)
        self.assertEqual(counts["assignments"], 1216)

    def test_every_label_set_loads(self):
        n = 0
        for label_set in A.list_label_sets(ROOT)[1:]:
            for relation in rr.list_relations(ROOT, A.LABEL_SET_MODEL):
                exp = rr.load_experiment(
                    ROOT, relation=relation, model=A.LABEL_SET_MODEL, label_set=label_set
                )
                base = rr.load_experiment(ROOT, relation=relation, model=A.LABEL_SET_MODEL)
                self.assertEqual(exp.subjects, base.subjects)
                self.assertEqual(list(exp.label_mapping), list(base.label_mapping))
                # the published templates name the category exactly once, as
                # "animal"; a category label set puts its own name there
                for got, published in zip(
                    exp.train_templates + [exp.eval_template],
                    base.train_templates + [base.eval_template],
                ):
                    self.assertEqual(published.count("animal"), 1)
                    self.assertEqual(got, published.replace("animal", label_set))
                n += 1
        self.assertEqual(n, 13 * 70)

    def test_bundle_round_trip_and_relabel(self):
        model = A.LABEL_SET_MODEL
        with tempfile.TemporaryDirectory() as tmp:
            for i, relation in enumerate(rr.list_relations(ROOT, model)[:5]):
                exp = rr.load_experiment(ROOT, relation=relation, model=model, label_set="act" if i % 2 else None)
                self.assertEqual(rr.load_bundle(exp.save(f"{tmp}/{relation}")), exp)
                new = exp.relabel(seed=1)
                self.assertEqual(new.labels, exp.labels)
                self.assertEqual(rr.load_bundle(new.save(f"{tmp}/{relation}-1")), new)


if __name__ == "__main__":
    unittest.main()
