"""Replay a published experiment from an ``artifacts_v1`` tree.

The tree is plain TSV (see its own README). `load_experiment` joins, for one
relation and one model:

* ``prompts/templates.tsv``: the relation's ``pretrained`` (source),
  ``fine-tuning`` (training) and ``evaluation`` (reserved) templates;
* ``relations/<model>/<relation>.tsv``: the subjects, their pretrained and
  effective answers and their roles;
* ``prompts/demonstrations.tsv``: the demonstration subjects in five-shot
  order;
* the labels: ``new-relations/<model>/<relation>.tsv`` column
  ``label_r<repeat>`` for the default label set (``animal``), or
  ``new-relations-label-sets/<label_set>/<relation>.tsv`` column ``label`` for
  a category label set of the label-set comparison, which ran on one model
  and one repeat only. Under a category label set the word ``animal`` in the
  training and evaluation templates is replaced by the label set's name, as in
  the archive;
* ``label-sets/labels/<label_set>.txt``: the pool every label must come from.

Every join is checked: the demonstrations of both files agree, every
fine-tuning and held-out answer has exactly one label, labels are distinct and
come from the label set. The sha256 of every file read is recorded in
``metadata["source"]["files"]`` under its path relative to the tree, and
``metadata["assignment"]`` is ``{"kind": "published", ...}``.

Nothing here downloads anything or needs a package outside the standard
library.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .core import Experiment, render_experiment
from .errors import ArtifactError, RelabelError

__all__ = [
    "load_experiment",
    "list_models",
    "list_relations",
    "list_label_sets",
    "available_repeats",
    "read_label_set",
    "read_tsv",
    "resolve_root",
    "model_names",
    "DEFAULT_LABEL_SET",
    "LABEL_SET_MODEL",
]

TEMPLATES = "prompts/templates.tsv"
DEMONSTRATIONS = "prompts/demonstrations.tsv"
RELATIONS = "relations"
NEW_RELATIONS = "new-relations"
LABEL_SET_RELATIONS = "new-relations-label-sets"
LABEL_FILES = "label-sets/labels"

#: The label set of the main experiment; its labels are in ``new-relations/``.
DEFAULT_LABEL_SET = "animal"
#: The only model the label-set comparison ran on.
LABEL_SET_MODEL = "openbmb/MiniCPM5-2B-Base"
#: The category word of the default label set, as it appears in the templates.
CATEGORY_WORD = "animal"
SOURCE_FORMAT = "artifacts_v1"

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_REPEAT_COLUMN_RE = re.compile(r"^label_r(0|[1-9][0-9]*)$")
_CATEGORY_RE = re.compile(r"\b" + CATEGORY_WORD + r"\b")


# ----------------------------------------------------------------- files --


@dataclass(frozen=True)
class _Table:
    header: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    sha256: str


def _decode(raw: bytes, where: str) -> list[str]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ArtifactError(f"{where}: not valid UTF-8 ({exc})") from None
    if text.startswith("﻿"):
        raise ArtifactError(f"{where}: starts with a byte-order mark")
    if "\r" in text:
        raise ArtifactError(f"{where}: contains a carriage return (CRLF line endings?)")
    if not text:
        raise ArtifactError(f"{where}: is empty")
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def _stamp(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@lru_cache(maxsize=64)
def _read_table(path: str, stamp: tuple[int, ...], where: str) -> _Table:
    # `stamp` (inode, size, mtime, ctime) only keys the cache, so an edited file is reread.
    raw = Path(path).read_bytes()
    lines = _decode(raw, where)
    header = tuple(lines[0].split("\t"))
    if len(set(header)) != len(header) or any(not h for h in header):
        raise ArtifactError(f"{where}: malformed header {list(header)}")
    rows = []
    for n, line in enumerate(lines[1:], start=2):
        fields = line.split("\t")
        if len(fields) != len(header):
            raise ArtifactError(
                f"{where}:{n}: {len(fields)} fields, the header has {len(header)}"
            )
        if any(not f for f in fields):
            raise ArtifactError(f"{where}:{n}: empty field")
        rows.append(dict(zip(header, fields)))
    return _Table(header, tuple(rows), hashlib.sha256(raw).hexdigest())


class _Reader:
    """Reads files under one root and remembers the hash of each."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.files: dict[str, str] = {}

    def _path(self, rel: str) -> Path:
        path = self.root / rel
        if not path.is_file():
            raise ArtifactError(f"missing file {rel} under the artifacts tree")
        return path

    def table(self, rel: str, columns: tuple[str, ...] | None = None) -> _Table:
        path = self._path(rel)
        st = path.stat()
        table = _read_table(str(path), _stamp(st), rel)
        if columns is not None and table.header != columns:
            raise ArtifactError(
                f"{rel}: columns {list(table.header)}, expected {list(columns)}"
            )
        self.files[rel] = table.sha256
        return table

    def lines(self, rel: str) -> list[str]:
        raw = self._path(rel).read_bytes()
        self.files[rel] = hashlib.sha256(raw).hexdigest()
        return _decode(raw, rel)


def read_tsv(path: str | os.PathLike[str]) -> list[dict[str, str]]:
    """A strict TSV file as a list of row dicts (UTF-8, LF, no quoting, no blanks)."""
    p = Path(path)
    if not p.is_file():
        raise ArtifactError(f"missing file {p}")
    st = p.stat()
    return [dict(r) for r in _read_table(str(p), _stamp(st), str(p)).rows]


# ------------------------------------------------------------ resolution --


def resolve_root(root: str | os.PathLike[str]) -> Path:
    """The artifacts tree at `root`, or at ``root/artifacts_v1``."""
    p = Path(root).expanduser()
    if not p.is_dir():
        raise ArtifactError(f"artifacts root {str(root)!r} is not a directory")
    if not (p / TEMPLATES).is_file() and (p / SOURCE_FORMAT / TEMPLATES).is_file():
        p = p / SOURCE_FORMAT
    missing = [
        need
        for need, is_ok in (
            (TEMPLATES, (p / TEMPLATES).is_file()),
            (DEMONSTRATIONS, (p / DEMONSTRATIONS).is_file()),
            (RELATIONS, (p / RELATIONS).is_dir()),
            (NEW_RELATIONS, (p / NEW_RELATIONS).is_dir()),
        )
        if not is_ok
    ]
    if missing:
        raise ArtifactError(
            f"{str(root)!r} is not an {SOURCE_FORMAT} tree: missing {missing}"
        )
    return p.resolve()


def _listdir(path: Path) -> list[str]:
    try:
        return sorted(n for n in os.listdir(path) if not n.startswith("."))
    except FileNotFoundError:
        return []


def model_names(model: str) -> tuple[str, str]:
    """``(hf_id, slug)`` for a Hugging Face id (``org/name``) or a slug (``org__name``)."""
    if not isinstance(model, str) or not model:
        raise ArtifactError(f"model must be a Hugging Face id or slug, got {model!r}")
    if "/" in model:
        parts = model.split("/")
    else:
        parts = model.split("__", 1)
    if len(parts) != 2 or not all(_NAME_RE.match(p) and ".." not in p for p in parts):
        raise ArtifactError(
            f"model {model!r} is neither a Hugging Face id 'org/name' nor a slug 'org__name'"
        )
    return f"{parts[0]}/{parts[1]}", f"{parts[0]}__{parts[1]}"


def list_models(root: str | os.PathLike[str]) -> list[str]:
    """The Hugging Face ids of the models the tree has relations for."""
    r = resolve_root(root)
    return [model_names(n)[0] for n in _listdir(r / RELATIONS) if "__" in n]


def _resolve_model(r: Path, model: str) -> tuple[str, str]:
    hf_id, slug = model_names(model)
    names = _listdir(r / RELATIONS)
    if slug not in names:
        known = [model_names(n)[0] for n in names if "__" in n]
        raise ArtifactError(f"no model {hf_id!r} in the tree; available: {known}")
    return hf_id, slug


def list_relations(
    root: str | os.PathLike[str], model: str | None = None
) -> list[str]:
    """The relation ids of the tree, or of one model."""
    r = resolve_root(root)
    if model is None:
        table = _Reader(r).table(TEMPLATES)
        return sorted({row["relation_id"] for row in table.rows})
    _, slug = _resolve_model(r, model)
    return [n[:-4] for n in _listdir(r / RELATIONS / slug) if n.endswith(".tsv")]


def list_label_sets(root: str | os.PathLike[str]) -> list[str]:
    """``animal`` and the category label sets of the label-set comparison."""
    r = resolve_root(root)
    return [DEFAULT_LABEL_SET] + [
        n for n in _listdir(r / LABEL_SET_RELATIONS) if (r / LABEL_SET_RELATIONS / n).is_dir()
    ]


def _check_relation_id(relation: object) -> str:
    if not isinstance(relation, str) or not _SLUG_RE.match(relation):
        raise ArtifactError(f"relation must be a relation id slug, got {relation!r}")
    return relation


def _repeat_columns(header: tuple[str, ...], where: str) -> dict[int, str]:
    if not header or header[0] != "answer":
        raise ArtifactError(f"{where}: the first column must be 'answer', got {list(header)}")
    out: dict[int, str] = {}
    for col in header[1:]:
        m = _REPEAT_COLUMN_RE.match(col)
        if not m:
            raise ArtifactError(f"{where}: unexpected column {col!r}")
        out[int(m.group(1))] = col
    if not out:
        raise ArtifactError(f"{where}: no label column")
    return out


def available_repeats(
    root: str | os.PathLike[str], relation: str, model: str
) -> list[int]:
    """The published repeats of a relation on a model (default label set)."""
    r = resolve_root(root)
    _, slug = _resolve_model(r, model)
    rel = f"{NEW_RELATIONS}/{slug}/{_check_relation_id(relation)}.tsv"
    return sorted(_repeat_columns(_Reader(r).table(rel).header, rel))


def read_label_set(root: str | os.PathLike[str], name: str) -> list[str]:
    """A label set's labels, in file order (``label-sets/labels/<name>.txt``)."""
    r = resolve_root(root)
    if not isinstance(name, str) or not _SLUG_RE.match(name):
        raise ArtifactError(f"label set must be a slug, got {name!r}")
    return _label_pool(_Reader(r), name)


def _label_pool(reader: _Reader, name: str) -> list[str]:
    rel = f"{LABEL_FILES}/{name}.txt"
    labels = reader.lines(rel)
    for n, label in enumerate(labels, start=1):
        if not label or label != label.strip() or "\t" in label:
            raise ArtifactError(f"{rel}:{n}: malformed label {label!r}")
    if len(set(labels)) != len(labels):
        raise ArtifactError(f"{rel}: duplicate labels")
    return labels


# ---------------------------------------------------------------- loading --


def _templates(reader: _Reader, relation: str) -> tuple[str, str, list[str], str]:
    table = reader.table(TEMPLATES, ("relation_id", "relation", "role", "template"))
    rows = [row for row in table.rows if row["relation_id"] == relation]
    if not rows:
        raise ArtifactError(f"{TEMPLATES}: no templates for relation {relation!r}")
    names = {row["relation"] for row in rows}
    if len(names) != 1:
        raise ArtifactError(f"{TEMPLATES}: relation {relation!r} has names {sorted(names)}")
    by_role: dict[str, list[str]] = {"pretrained": [], "fine-tuning": [], "evaluation": []}
    for row in rows:
        if row["role"] not in by_role:
            raise ArtifactError(f"{TEMPLATES}: {relation!r} has unknown role {row['role']!r}")
        by_role[row["role"]].append(row["template"])
    if len(by_role["pretrained"]) != 1 or len(by_role["evaluation"]) != 1:
        raise ArtifactError(
            f"{TEMPLATES}: {relation!r} needs exactly one pretrained and one evaluation "
            f"template, found {len(by_role['pretrained'])} and {len(by_role['evaluation'])}"
        )
    if not by_role["fine-tuning"]:
        raise ArtifactError(f"{TEMPLATES}: {relation!r} has no fine-tuning template")
    return names.pop(), by_role["pretrained"][0], by_role["fine-tuning"], by_role["evaluation"][0]


def _with_category(template: str, word: str, where: str) -> str:
    """Put a category label set's name where the template says ``animal``."""
    n = len(_CATEGORY_RE.findall(template))
    if n != 1:
        raise ArtifactError(
            f"{where}: expected the category word {CATEGORY_WORD!r} exactly once to "
            f"substitute {word!r}, found it {n} times in {template!r}"
        )
    return _CATEGORY_RE.sub(lambda _: word, template)


def _subjects(
    reader: _Reader, relation: str, hf_id: str, slug: str
) -> list[dict[str, str]]:
    rel = f"{RELATIONS}/{slug}/{relation}.tsv"
    rows = [dict(r) for r in reader.table(rel, ("subject", "pretrained_answer", "answer", "role")).rows]
    demos = [
        row
        for row in reader.table(
            DEMONSTRATIONS, ("relation_id", "relation", "model", "subject", "answer")
        ).rows
        if row["relation_id"] == relation and row["model"] == hf_id
    ]
    listed = [d["subject"] for d in demos]
    if len(set(listed)) != len(listed):
        raise ArtifactError(f"{DEMONSTRATIONS}: duplicate demonstration for {relation}/{hf_id}")
    marked = {row["subject"]: row for row in rows if row["role"] == "demonstration"}
    if set(listed) != set(marked) or len(marked) != sum(
        row["role"] == "demonstration" for row in rows
    ):
        raise ArtifactError(
            f"{rel} and {DEMONSTRATIONS} disagree on the demonstrations of "
            f"{relation}/{hf_id}: {sorted(marked)} vs {sorted(listed)}"
        )
    for d in demos:
        if d["answer"] != marked[d["subject"]]["pretrained_answer"]:
            raise ArtifactError(
                f"{DEMONSTRATIONS}: demonstration {d['subject']!r} of {relation}/{hf_id} "
                f"has answer {d['answer']!r}, but {rel} says "
                f"{marked[d['subject']]['pretrained_answer']!r}"
            )
    # Demonstrations keep their positions but take the five-shot order.
    ordered = iter(marked[s] for s in listed)
    return [next(ordered) if row["role"] == "demonstration" else row for row in rows]


def _mapping(
    reader: _Reader, relation: str, slug: str, label_set: str, repeat: int
) -> tuple[dict[str, str], dict[str, Any]]:
    if label_set == DEFAULT_LABEL_SET:
        rel = f"{NEW_RELATIONS}/{slug}/{relation}.tsv"
        table = reader.table(rel)
        columns = _repeat_columns(table.header, rel)
        if repeat not in columns:
            raise ArtifactError(
                f"{rel}: repeat {repeat} was not published; available: {sorted(columns)}"
            )
        column = columns[repeat]
    else:
        rel = f"{LABEL_SET_RELATIONS}/{label_set}/{relation}.tsv"
        table = reader.table(rel, ("answer", "label"))
        column = "label"
    mapping: dict[str, str] = {}
    for row in table.rows:
        if row["answer"] in mapping:
            raise ArtifactError(f"{rel}: answer {row['answer']!r} appears twice")
        mapping[row["answer"]] = row[column]
    pool = set(_label_pool(reader, label_set))
    stray = sorted(set(mapping.values()) - pool)
    if stray:
        raise ArtifactError(
            f"{rel}: {len(stray)} label(s) are not in {LABEL_FILES}/{label_set}.txt: {stray[:5]}"
        )
    assignment = {
        "kind": "published",
        "label_set": label_set,
        "repeat": repeat,
        "file": rel,
        "column": column,
    }
    return mapping, assignment


def load_experiment(
    artifacts_root: str | os.PathLike[str],
    *,
    relation: str,
    model: str,
    repeat: int = 0,
    label_set: str | None = None,
) -> Experiment:
    """Replay one published experiment.

    `artifacts_root` is the ``artifacts_v1`` directory (or its parent);
    `model` is a Hugging Face id (``openbmb/MiniCPM5-2B-Base``) or its slug
    (``openbmb__MiniCPM5-2B-Base``); `repeat` picks ``label_r<repeat>``;
    `label_set` is ``None``/``"animal"`` or a category label set of the
    label-set comparison (repeat 0, ``LABEL_SET_MODEL`` only).
    """
    r = resolve_root(artifacts_root)
    relation = _check_relation_id(relation)
    hf_id, slug = _resolve_model(r, model)
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 0:
        raise ArtifactError(f"repeat must be a nonnegative integer, got {repeat!r}")
    label_set = DEFAULT_LABEL_SET if label_set is None else label_set
    if not isinstance(label_set, str) or not _SLUG_RE.match(label_set):
        raise ArtifactError(f"label_set must be a label set name, got {label_set!r}")
    if label_set != DEFAULT_LABEL_SET:
        known = list_label_sets(r)
        if label_set not in known:
            raise ArtifactError(f"no label set {label_set!r}; available: {known}")
        if hf_id != LABEL_SET_MODEL:
            raise ArtifactError(
                f"the label-set comparison ran on {LABEL_SET_MODEL} only, not {hf_id}"
            )
        if repeat != 0:
            raise ArtifactError("the label-set comparison has repeat 0 only")
    if relation not in _listdir_tsv(r / RELATIONS / slug):
        raise ArtifactError(f"no relation {relation!r} for model {hf_id}")

    reader = _Reader(r)
    name, source, train, evaluation = _templates(reader, relation)
    if label_set != DEFAULT_LABEL_SET:
        train = [
            _with_category(t, label_set, f"{relation} fine-tuning template {i + 1}")
            for i, t in enumerate(train)
        ]
        evaluation = _with_category(evaluation, label_set, f"{relation} evaluation template")
    subjects = _subjects(reader, relation, hf_id, slug)
    mapping, assignment = _mapping(reader, relation, slug, label_set, repeat)
    metadata = {
        "relation_name": name,
        "label_set": label_set,
        "category_word": label_set,
        "repeat": repeat,
        "assignment": assignment,
        "source": {"format": SOURCE_FORMAT, "files": dict(sorted(reader.files.items()))},
    }
    try:
        return render_experiment(
            relation=relation,
            model=hf_id,
            subjects=subjects,
            mapping=mapping,
            train_templates=train,
            eval_template=evaluation,
            source_template=source,
            metadata=metadata,
        )
    except ArtifactError:
        raise
    except RelabelError as exc:
        raise ArtifactError(f"{relation}/{hf_id} ({label_set}, repeat {repeat}): {exc}") from exc


def _listdir_tsv(path: Path) -> set[str]:
    return {n[:-4] for n in _listdir(path) if n.endswith(".tsv")}
