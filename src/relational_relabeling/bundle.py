"""Portable bundles: one experiment as a self-describing directory.

A bundle holds, under fixed relative names:

``experiment.json``  the format tag, the experiment's full definition (the
                     input of `render_experiment`, metadata included), its
                     fingerprint, and the sha256 and row count of every other
                     file;
``subjects.tsv``     ``subject, pretrained_answer, answer, role``;
``mapping.tsv``      ``answer, label``;
``train.jsonl``, ``gate.jsonl``, ``heldout.jsonl``
                     the rendered records, one JSON object per line.

The TSV and JSONL files are for consumers that do not use this package; the
definition in ``experiment.json`` is the single source of truth. `load_bundle`
rebuilds the experiment from it and refuses the bundle unless the fingerprint
matches and every listed file is byte-identical to what the definition renders,
so a bundle cannot drift from its own records. Paths inside a bundle are bare
file names: a bundle can be moved, copied or archived as a whole.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .core import RECORD_KEYS, SPLITS, SUBJECT_KEYS, Experiment
from .errors import BundleError, RelabelError

__all__ = ["save_bundle", "load_bundle", "BUNDLE_FORMAT", "MANIFEST"]

BUNDLE_FORMAT = "relational-relabeling/bundle/1"
MANIFEST = "experiment.json"
_DATA_FILES = ("subjects.tsv", "mapping.tsv") + tuple(f"{s}.jsonl" for s in SPLITS)
_KNOWN = (MANIFEST,) + _DATA_FILES


def _tsv(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> bytes:
    lines = ["\t".join(header)] + ["\t".join(r) for r in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _jsonl(records: list[dict[str, str]]) -> bytes:
    return "".join(
        json.dumps({k: r[k] for k in RECORD_KEYS}, ensure_ascii=False) + "\n"
        for r in records
    ).encode("utf-8")


def _data_files(exp: Experiment) -> dict[str, tuple[bytes, int]]:
    """``name -> (bytes, rows)`` for every data file of the bundle."""
    subjects = exp.subjects
    mapping = exp.label_mapping
    out = {
        "subjects.tsv": (
            _tsv(SUBJECT_KEYS, [tuple(s[k] for k in SUBJECT_KEYS) for s in subjects]),
            len(subjects),
        ),
        "mapping.tsv": (_tsv(("answer", "label"), list(mapping.items())), len(mapping)),
    }
    for split in SPLITS:
        records = exp.records(split)
        out[f"{split}.jsonl"] = (_jsonl(records), len(records))
    return out


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest(exp: Experiment, files: dict[str, tuple[bytes, int]]) -> bytes:
    from . import __version__

    doc = {
        "format": BUNDLE_FORMAT,
        "written_by": f"relational-relabeling {__version__}",
        "fingerprint": exp.fingerprint,
        "summary": exp.summary(),
        "files": {
            name: {"sha256": _sha256(data), "rows": rows} for name, (data, rows) in files.items()
        },
        "definition": exp.to_dict(),
    }
    return (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def save_bundle(experiment: Experiment, path: str | os.PathLike[str]) -> Path:
    """Write `experiment` as a new bundle directory at `path` and return the path.

    Create-only: `path` must not exist in any form (file, directory, symlink,
    dangling symlink). The directory is claimed with one atomic ``mkdir`` and
    every file is created exclusively, with ``experiment.json`` written last,
    so a half-written bundle has no manifest and `load_bundle` refuses it. If
    writing fails, this removes only the files it created and the directory it
    claimed; nothing that existed before the call is ever modified or deleted.
    To replace a bundle, delete it yourself or write to a new path.
    """
    if not isinstance(experiment, Experiment):
        raise BundleError("save_bundle needs an Experiment")
    target = Path(path).expanduser()
    if os.path.lexists(target):
        kind = "a symlink" if target.is_symlink() else "already there"
        raise BundleError(f"{target} is {kind}; bundles are only written to a new path")
    if not target.parent.is_dir():
        raise BundleError(f"{target.parent} is not an existing directory")

    files = _data_files(experiment)
    manifest = _manifest(experiment, files)
    try:
        os.mkdir(target)
    except FileExistsError:
        raise BundleError(f"{target} appeared while writing; bundles are only written to a new path") from None
    except OSError as exc:
        raise BundleError(f"cannot create {target}: {exc}") from None
    created: list[Path] = []
    try:
        for name, data in [(n, d) for n, (d, _) in files.items()] + [(MANIFEST, manifest)]:
            file = target / name
            with open(file, "xb") as fh:
                created.append(file)
                fh.write(data)
    except BaseException:
        for file in reversed(created):
            try:
                file.unlink()
            except OSError:
                pass
        try:
            target.rmdir()  # fails, harmlessly, if anyone else put a file there
        except OSError:
            pass
        raise
    return target


def _read_manifest(root: Path) -> dict[str, Any]:
    path = root / MANIFEST
    if not path.is_file():
        raise BundleError(f"{root} is not a bundle: no {MANIFEST}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise BundleError(f"{path}: not valid JSON ({exc})") from None
    if not isinstance(doc, dict):
        raise BundleError(f"{path}: not a JSON object")
    if doc.get("format") != BUNDLE_FORMAT:
        raise BundleError(f"{path}: format {doc.get('format')!r}, expected {BUNDLE_FORMAT!r}")
    for key, kind in (("definition", dict), ("files", dict), ("fingerprint", str)):
        if not isinstance(doc.get(key), kind):
            raise BundleError(f"{path}: missing or malformed {key!r}")
    return doc


def load_bundle(path: str | os.PathLike[str]) -> Experiment:
    """Read a bundle, verify it completely, and return its experiment.

    Refuses (`BundleError`) a bundle whose definition does not validate, whose
    fingerprint differs, whose file list is not exactly the bundle's data files
    under bare relative names, or whose files differ from their recorded sha256
    or from what the definition renders.
    """
    root = Path(path).expanduser()
    if not root.is_dir():
        raise BundleError(f"{root} is not a directory")
    doc = _read_manifest(root)
    try:
        exp = Experiment.from_dict(doc["definition"])
    except RelabelError as exc:
        raise BundleError(f"{root / MANIFEST}: invalid definition: {exc}") from exc
    if exp.fingerprint != doc["fingerprint"]:
        raise BundleError(
            f"{root / MANIFEST}: fingerprint {doc['fingerprint']} does not match the "
            f"definition ({exp.fingerprint})"
        )
    listed = doc["files"]
    if sorted(listed) != sorted(_DATA_FILES):
        bad = sorted(set(listed) ^ set(_DATA_FILES))
        raise BundleError(f"{root / MANIFEST}: unexpected file list; differs in {bad}")
    expected = _data_files(exp)
    for name in _DATA_FILES:
        entry = listed[name]
        if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
            raise BundleError(f"{root / MANIFEST}: malformed entry for {name}")
        file = root / name
        if not file.is_file():
            raise BundleError(f"{root}: missing {name}")
        actual = _sha256(file.read_bytes())
        if actual != entry["sha256"]:
            raise BundleError(f"{file}: sha256 {actual} differs from the recorded {entry['sha256']}")
        if actual != _sha256(expected[name][0]):
            raise BundleError(f"{file}: does not match what the definition renders")
    return exp
