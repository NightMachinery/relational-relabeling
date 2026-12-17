"""examples/build_pools.py: category names are checked before anything is written."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from relational_relabeling import pools as P

from test_pools import FakeWordNet

_SPEC = importlib.util.spec_from_file_location(
    "build_pools", Path(__file__).resolve().parent.parent / "examples" / "build_pools.py")
cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cli)

UNSAFE = ["/tmp/x", "../x", "..", ".", "a/b", "a\\\\b", "x/../y", "", " animal", "a..b",
          "-rf", "animal/", "~", "an\\nimal"]


class CategoryNames(unittest.TestCase):
    def test_unsafe_names_refused(self):
        for name in UNSAFE:
            with self.subTest(name=name), self.assertRaises(ValueError):
                cli.check_category_name(name)

    def test_plain_names_accepted(self):
        for name in ("animal", "noun.animal", "body_part", "Tops", "bird2"):
            self.assertEqual(cli.check_category_name(name), name)

    def test_main_refuses_before_writing(self):
        for name in ("../escape", "/abs/path", "a/b"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                out = Path(d) / "out"
                with self.assertRaises(SystemExit):
                    cli.main([name, "--out", str(out)])
                self.assertEqual(list(Path(d).iterdir()), [])

    def test_harmless_temp_paths_write_inside_out(self):
        real = P.build_wordnet_pool
        try:
            cli.P.build_wordnet_pool = lambda c, **kw: real(
                c, **dict(kw, nltk_data=None, wordnet=FakeWordNet()))
            with tempfile.TemporaryDirectory() as d:
                out = Path(d) / "nested dir" / "out"
                self.assertEqual(cli.main(["animal", "noun.animal", "--out", str(out)]), 0)
                self.assertEqual(sorted(p.name for p in out.iterdir()), ["animal", "noun.animal"])
                self.assertEqual(P.LabelPool.load(out / "animal").labels,
                                 ("cat", "poodle", "puppy", "robin", "skunk"))
                with self.assertRaises(SystemExit):  # create-only
                    cli.main(["animal", "--out", str(out)])
                with self.assertRaises(SystemExit):  # duplicates
                    cli.main(["dog", "dog", "--out", str(Path(d) / "other")])
        finally:
            cli.P.build_wordnet_pool = real

    def test_paper_guard_refuses_skipped_stage(self):
        pool = P.build_wordnet_pool("animal", wordnet=FakeWordNet())
        with self.assertRaises(RuntimeError):
            cli.check_no_skipped_stage(pool)


if __name__ == "__main__":
    unittest.main()
