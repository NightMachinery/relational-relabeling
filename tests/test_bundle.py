import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import relational_relabeling as rr
from relational_relabeling import BundleError, render_experiment
from relational_relabeling.bundle import MANIFEST

from toy_artifacts import toy_definition


class BundleTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.exp = render_experiment(**toy_definition())
        self.path = self.exp.save(self.tmp / "b")

    def test_round_trip(self):
        again = rr.load_bundle(self.path)
        self.assertEqual(again, self.exp)
        self.assertEqual(again.records(), self.exp.records())
        self.assertEqual(again.metadata, self.exp.metadata)
        self.assertEqual(
            sorted(p.name for p in self.path.iterdir()),
            ["experiment.json", "gate.jsonl", "heldout.jsonl", "mapping.tsv", "subjects.tsv", "train.jsonl"],
        )

    def test_relabel_round_trip(self):
        new = self.exp.relabel(seed=9)
        again = rr.load_bundle(new.save(self.tmp / "r"))
        self.assertEqual(again.assignment["kind"], "relabel")
        self.assertEqual(again.label_mapping, new.label_mapping)

    def test_moved_bundle_still_loads(self):
        (self.tmp / "elsewhere").mkdir()
        moved = shutil.move(str(self.path), str(self.tmp / "elsewhere" / "deeper"))
        self.assertEqual(rr.load_bundle(moved), self.exp)

    def test_manifest_contents(self):
        doc = json.loads((self.path / MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(doc["format"], "relational-relabeling/bundle/1")
        self.assertEqual(doc["fingerprint"], self.exp.fingerprint)
        self.assertEqual(doc["files"]["train.jsonl"]["rows"], len(self.exp.train))
        self.assertTrue(all("/" not in name for name in doc["files"]))
        lines = (self.path / "train.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(lines[0]), self.exp.train[0])
        self.assertEqual(
            (self.path / "mapping.tsv").read_text(encoding="utf-8"),
            "answer\tlabel\nLumen\totter\nTarn\theron\nVey\tlynx\n",
        )

    def test_tampered_record_is_refused(self):
        p = self.path / "train.jsonl"
        p.write_text(p.read_text(encoding="utf-8").replace("otter", "puma", 1), encoding="utf-8")
        with self.assertRaisesRegex(BundleError, "sha256"):
            rr.load_bundle(self.path)

    def test_consistently_tampered_file_is_refused(self):
        p = self.path / "mapping.tsv"
        p.write_text(p.read_text(encoding="utf-8").replace("otter", "puma"), encoding="utf-8")
        doc = json.loads((self.path / MANIFEST).read_text(encoding="utf-8"))
        import hashlib

        doc["files"]["mapping.tsv"]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        (self.path / MANIFEST).write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaisesRegex(BundleError, "renders"):
            rr.load_bundle(self.path)

    def test_tampered_definition_is_refused(self):
        doc = json.loads((self.path / MANIFEST).read_text(encoding="utf-8"))
        doc["definition"]["mapping"]["Lumen"] = "puma"
        (self.path / MANIFEST).write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaisesRegex(BundleError, "fingerprint"):
            rr.load_bundle(self.path)

    def test_bad_file_lists(self):
        doc = json.loads((self.path / MANIFEST).read_text(encoding="utf-8"))
        doc["files"]["../escape.jsonl"] = doc["files"].pop("gate.jsonl")
        (self.path / MANIFEST).write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaisesRegex(BundleError, "file list"):
            rr.load_bundle(self.path)

    def test_missing_file_and_bad_format(self):
        (self.path / "gate.jsonl").unlink()
        with self.assertRaisesRegex(BundleError, "missing gate.jsonl"):
            rr.load_bundle(self.path)
        (self.path / MANIFEST).write_text('{"format": "other"}', encoding="utf-8")
        with self.assertRaisesRegex(BundleError, "format"):
            rr.load_bundle(self.path)
        with self.assertRaisesRegex(BundleError, "no experiment.json"):
            rr.load_bundle(self.tmp)

    def assertRefusedUntouched(self, target, fragment):
        before = snapshot(self.tmp)
        with self.assertRaisesRegex(BundleError, fragment):
            self.exp.save(target)
        self.assertEqual(snapshot(self.tmp), before)

    def test_existing_bundle_is_not_replaced(self):
        self.assertRefusedUntouched(self.path, "already there")
        self.assertEqual(rr.load_bundle(self.path), self.exp)

    def test_existing_directory_and_file_are_refused(self):
        (self.tmp / "empty").mkdir()
        self.assertRefusedUntouched(self.tmp / "empty", "already there")
        (self.tmp / "mine").mkdir()
        (self.tmp / "mine" / "notes.txt").write_text("keep me", encoding="utf-8")
        (self.tmp / "mine" / "train.jsonl").write_text("keep me too", encoding="utf-8")
        self.assertRefusedUntouched(self.tmp / "mine", "already there")
        (self.tmp / "plain.txt").write_text("keep", encoding="utf-8")
        self.assertRefusedUntouched(self.tmp / "plain.txt", "already there")

    def test_symlinks_are_refused(self):
        (self.tmp / "real").mkdir()
        (self.tmp / "real" / "notes.txt").write_text("keep", encoding="utf-8")
        os.symlink(self.tmp / "real", self.tmp / "link")
        self.assertRefusedUntouched(self.tmp / "link", "symlink")
        os.symlink(self.tmp / "nowhere", self.tmp / "dangling")
        self.assertRefusedUntouched(self.tmp / "dangling", "symlink")
        self.assertFalse((self.tmp / "nowhere").exists())

    def test_missing_parent_is_refused(self):
        self.assertRefusedUntouched(self.tmp / "no" / "such" / "dir", "not an existing directory")

    def test_failed_write_removes_only_its_own_files(self):
        (self.tmp / "sibling.txt").write_text("keep", encoding="utf-8")
        before = snapshot(self.tmp)
        real_open = open
        calls = []

        def failing_open(file, mode="r", *args, **kwargs):
            calls.append(file)
            if len(calls) == 3:
                raise OSError("disk full (simulated)")
            return real_open(file, mode, *args, **kwargs)

        with mock.patch("relational_relabeling.bundle.open", failing_open, create=True):
            with self.assertRaisesRegex(OSError, "simulated"):
                self.exp.save(self.tmp / "partial")
        self.assertEqual(snapshot(self.tmp), before)

    def test_manifest_is_written_last(self):
        names = []
        real_open = open

        def recording_open(file, mode="r", *args, **kwargs):
            names.append(Path(file).name)
            self.assertEqual(mode, "xb")
            return real_open(file, mode, *args, **kwargs)

        with mock.patch("relational_relabeling.bundle.open", recording_open, create=True):
            self.exp.save(self.tmp / "ordered")
        self.assertEqual(names[-1], MANIFEST)
        self.assertEqual(len(names), 6)


def snapshot(root):
    """Every path under `root` (symlinks not followed) with its type and bytes."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            if p.is_symlink():
                out[str(p)] = ("link", os.readlink(p))
            elif p.is_dir():
                out[str(p)] = ("dir",)
            else:
                out[str(p)] = ("file", p.read_bytes())
    return out

if __name__ == "__main__":
    unittest.main()
