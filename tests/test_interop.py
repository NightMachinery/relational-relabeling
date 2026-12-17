"""Experiments from `generation.build_experiment` work with bundles and relabel.

Reuses the generation tests' synthetic tokenizer and relation, so it needs no
model download and no ML package. Skipped if the generation module is absent.
"""

import json
import tempfile
import unittest
from pathlib import Path

import relational_relabeling as rr

try:
    import test_generation as tg
except ImportError as exc:  # generation not available in this checkout
    tg = None
    _REASON = str(exc)


@unittest.skipIf(tg is None, "generation tests unavailable")
class GeneratedBundleTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.exp = tg.build()

    def test_generated_experiment_round_trips(self):
        self.assertIsInstance(self.exp, rr.Experiment)
        again = rr.load_bundle(self.exp.save(self.tmp / "generated"))
        self.assertEqual(again, self.exp)
        self.assertEqual(again.metadata, json.loads(json.dumps(self.exp.metadata)))
        self.assertEqual(again.records(), self.exp.records())
        self.assertEqual(again.demonstrations, self.exp.demonstrations)

    def test_generated_experiment_relabels_and_round_trips(self):
        new = self.exp.relabel(seed=3)
        self.assertEqual(new.labels, self.exp.labels)
        self.assertEqual(new.assignment["kind"], "relabel")
        self.assertEqual(rr.load_bundle(new.save(self.tmp / "relabeled")), new)

    def test_root_exports_generation_lazily(self):
        self.assertIs(rr.build_experiment, tg.build_experiment)
        self.assertIs(rr.Relation, tg.Relation)


if __name__ == "__main__":
    unittest.main()
