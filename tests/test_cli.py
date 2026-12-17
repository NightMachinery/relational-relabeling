import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import relational_relabeling as rr
from relational_relabeling.cli import main

import toy_artifacts as toy


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.tree = toy.write_tree(self.tmp)
        self.sel = ("--relation", toy.RELATION, "--model", toy.MAIN_MODEL)

    def test_list(self):
        code, out, _ = run("list", self.tree)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["models"], [toy.MAIN_MODEL, toy.OTHER_MODEL])
        code, out, _ = run("list", self.tree, "--model", toy.OTHER_SLUG)
        self.assertEqual(json.loads(out)["relations"], [toy.RELATION])

    def test_show(self):
        code, out, _ = run("show", self.tree, *self.sel, "--records", 1)
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertEqual(doc["assignment"]["kind"], "published")
        self.assertEqual(len(doc["examples"]["train"]), 1)
        code, out, _ = run("show", self.tree, *self.sel, "--seed", 3)
        self.assertEqual(json.loads(out)["assignment"]["kind"], "relabel")

    def test_export_and_verify(self):
        code, out, _ = run("export", self.tree, self.tmp / "replay", *self.sel)
        self.assertEqual(code, 0)
        self.assertIn("replay bundle", out)
        code, out, _ = run("export", self.tree, self.tmp / "new", *self.sel, "--seed", 5)
        self.assertIn("relabel bundle", out)
        self.assertEqual(rr.load_bundle(self.tmp / "new"), rr.load_experiment(
            self.tree, relation=toy.RELATION, model=toy.MAIN_MODEL).relabel(5))
        code, out, _ = run("verify", self.tmp / "replay")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("ok "))
        before = (self.tmp / "replay" / "mapping.tsv").read_bytes()
        code, _, err = run("export", self.tree, self.tmp / "replay", *self.sel, "--seed", 1)
        self.assertEqual(code, 2)
        self.assertIn("only written to a new path", err)
        self.assertEqual((self.tmp / "replay" / "mapping.tsv").read_bytes(), before)

    def test_errors_exit_2(self):
        code, _, err = run("show", self.tree, "--relation", "nope", "--model", toy.MAIN_MODEL)
        self.assertEqual(code, 2)
        self.assertIn("relabel: error:", err)
        code, _, err = run("verify", self.tmp)
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
