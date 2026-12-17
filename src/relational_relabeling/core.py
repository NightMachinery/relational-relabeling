"""The experiment: subjects, a label mapping and templates, rendered into records.

An *experiment* is one new relation for one model. It is defined by

* the subjects, in input order, each with its ``pretrained_answer`` (its answer
  in the source relation), its effective ``answer`` (answers that share a first
  token under the model's tokenizer are merged into one) and its ``role``:
  ``fine-tuning`` (trained on), ``held-out`` (never trained on) or
  ``demonstration`` (reserved for the five-shot prompt of the source relation;
  never in a new-relation record);
* the *label mapping*, ``effective answer -> label``: a subject's new-relation
  answer is the label of its effective answer;
* the templates: the *training templates*, the *reserved evaluation template*
  (never trained on) and the *source template* (the pretrained relation's
  query). Every template has one ``{}`` slot for the subject;
* free-form, JSON-serializable metadata. By convention
  ``metadata["assignment"]`` says where the mapping came from:
  ``{"kind": "published", ...}`` for a replay of an archived assignment,
  ``{"kind": "relabel", "seed": ...}`` for a new randomized one.

`render_experiment` validates the definition and renders three record lists:

``train``    each fine-tuning subject under every training template;
``gate``     each fine-tuning subject under the reserved evaluation template
             (a trained subject in an unseen wording);
``heldout``  each held-out subject under every training template and then the
             evaluation template (`Experiment.heldout_eval` keeps only the
             latter: the unseen subject in the unseen wording).

A record is a dict with the keys ``subject``, ``answer`` (effective),
``label``, ``prompt`` (the template with the subject filled in), ``target``
(the label with one leading space), ``template`` (the template string) and
``split``. Training and scoring read the target's first token.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from . import draws
from .errors import RelabelError

__all__ = [
    "Experiment",
    "render_experiment",
    "fill_template",
    "check_template",
    "ROLES",
    "SPLITS",
    "SUBJECT_KEYS",
    "RECORD_KEYS",
    "SLOT",
]

#: The subject roles, as the archive writes them.
ROLES = ("fine-tuning", "held-out", "demonstration")
#: The record splits.
SPLITS = ("train", "gate", "heldout")
#: The keys of a subject row, in order.
SUBJECT_KEYS = ("subject", "pretrained_answer", "answer", "role")
#: The keys of a record, in order.
RECORD_KEYS = ("subject", "answer", "label", "prompt", "target", "template", "split")
#: The subject slot of every template.
SLOT = "{}"

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_LINE_BREAKERS = ("\t", "\n", "\r")
_DEFINITION_KEYS = (
    "relation",
    "model",
    "subjects",
    "mapping",
    "train_templates",
    "eval_template",
    "source_template",
    "metadata",
)


def fill_template(template: str, subject: str) -> str:
    """The template with the subject in its ``{}`` slot."""
    return template.replace(SLOT, subject)


def _check_text(value: object, what: str) -> str:
    """A nonblank string with no tab or line break and no outer whitespace."""
    if not isinstance(value, str):
        raise RelabelError(f"{what} must be a string, got {type(value).__name__}")
    if not value or not value.strip():
        raise RelabelError(f"{what} is blank")
    if any(c in value for c in _LINE_BREAKERS):
        raise RelabelError(f"{what} {value!r} contains a tab or line break")
    if value != value.strip():
        raise RelabelError(f"{what} {value!r} has leading or trailing whitespace")
    return value


def check_template(template: object, what: str = "template") -> str:
    """Refuse a template that is not one line with exactly one ``{}`` slot.

    Any other brace is refused too, so a template can never carry an unfilled
    named slot such as ``{category}``.
    """
    template = _check_text(template, what)
    if template.count(SLOT) != 1:
        raise RelabelError(
            f"{what} {template!r} must contain exactly one {SLOT} slot, "
            f"found {template.count(SLOT)}"
        )
    rest = template.replace(SLOT, "")
    if "{" in rest or "}" in rest:
        raise RelabelError(f"{what} {template!r} contains a brace outside its {SLOT} slot")
    return template


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _sample(items: Sequence[object], k: int = 5) -> str:
    items = list(items)
    more = f" (and {len(items) - k} more)" if len(items) > k else ""
    return f"{items[:k]!r}{more}"


class Experiment:
    """One validated experiment and its rendered records.

    Build it with `render_experiment` (from your own data), with
    `relational_relabeling.load_experiment` (a published replay) or with
    `relational_relabeling.load_bundle` (an exported bundle). It is immutable:
    every accessor returns a fresh copy, and `relabel` returns a new
    experiment.
    """

    __slots__ = (
        "_relation",
        "_model",
        "_subjects",
        "_mapping",
        "_train_templates",
        "_eval_template",
        "_source_template",
        "_metadata",
        "_records",
        "_fingerprint",
    )

    def __init__(
        self,
        *,
        relation: str,
        model: str,
        subjects: Sequence[Mapping[str, str]],
        mapping: Mapping[str, str],
        train_templates: Sequence[str],
        eval_template: str,
        source_template: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._relation = _check_relation(relation)
        self._model = _check_text(model, "model")
        self._train_templates, self._eval_template, self._source_template = (
            _check_templates(train_templates, eval_template, source_template)
        )
        self._subjects = _check_subjects(subjects)
        self._mapping = _check_mapping(mapping, self._subjects)
        self._metadata = _check_metadata(metadata)
        self._records = self._render()
        self._fingerprint = hashlib.sha256(
            _canonical_json(self.to_dict()).encode("utf-8")
        ).hexdigest()

    # ------------------------------------------------------------ rendering --

    def _render(self) -> dict[str, tuple[dict[str, str], ...]]:
        out: dict[str, list[dict[str, str]]] = {split: [] for split in SPLITS}

        def record(subject: Mapping[str, str], template: str, split: str) -> dict[str, str]:
            label = self._mapping[subject["answer"]]
            return {
                "subject": subject["subject"],
                "answer": subject["answer"],
                "label": label,
                "prompt": fill_template(template, subject["subject"]),
                "target": " " + label,
                "template": template,
                "split": split,
            }

        for s in self._subjects:
            if s["role"] == "fine-tuning":
                for t in self._train_templates:
                    out["train"].append(record(s, t, "train"))
                out["gate"].append(record(s, self._eval_template, "gate"))
            elif s["role"] == "held-out":
                for t in self._train_templates + (self._eval_template,):
                    out["heldout"].append(record(s, t, "heldout"))
        return {split: tuple(rows) for split, rows in out.items()}

    # ------------------------------------------------------------ accessors --

    @property
    def relation(self) -> str:
        """The relation's slug (it also keys the draws)."""
        return self._relation

    @property
    def model(self) -> str:
        """The model id the subjects, answers and split were computed for."""
        return self._model

    @property
    def subjects(self) -> list[dict[str, str]]:
        """Every subject row, all roles, in input order."""
        return [dict(s) for s in self._subjects]

    @property
    def label_mapping(self) -> dict[str, str]:
        """``effective answer -> label``."""
        return dict(self._mapping)

    @property
    def labels(self) -> list[str]:
        """The experiment's label pool (the mapping's labels), sorted."""
        return sorted(self._mapping.values())

    @property
    def train_templates(self) -> list[str]:
        return list(self._train_templates)

    @property
    def eval_template(self) -> str:
        """The reserved evaluation template, never trained on."""
        return self._eval_template

    @property
    def source_template(self) -> str:
        """The pretrained (source) relation's query template."""
        return self._source_template

    @property
    def metadata(self) -> dict[str, Any]:
        return copy.deepcopy(self._metadata)

    @property
    def assignment(self) -> dict[str, Any]:
        """Where the mapping came from: ``metadata["assignment"]`` or ``{}``."""
        value = self._metadata.get("assignment")
        return copy.deepcopy(value) if isinstance(value, Mapping) else {}

    @property
    def is_replay(self) -> bool:
        """True when the mapping is a published assignment, not a new draw."""
        return self.assignment.get("kind") == "published"

    @property
    def train(self) -> list[dict[str, str]]:
        return self.records("train")

    @property
    def gate(self) -> list[dict[str, str]]:
        return self.records("gate")

    @property
    def heldout(self) -> list[dict[str, str]]:
        return self.records("heldout")

    @property
    def heldout_eval(self) -> list[dict[str, str]]:
        """The held-out records under the evaluation template only."""
        return [
            dict(r) for r in self._records["heldout"] if r["template"] == self._eval_template
        ]

    def records(self, split: str | None = None) -> list[dict[str, str]]:
        """The records of one split, or of all three in split order."""
        if split is None:
            return [dict(r) for s in SPLITS for r in self._records[s]]
        if split not in SPLITS:
            raise RelabelError(f"unknown split {split!r}; expected one of {list(SPLITS)}")
        return [dict(r) for r in self._records[split]]

    @property
    def demonstrations(self) -> list[dict[str, str]]:
        """The demonstration subjects, in five-shot order (input order)."""
        return [
            {k: s[k] for k in ("subject", "pretrained_answer", "answer")}
            for s in self._subjects
            if s["role"] == "demonstration"
        ]

    def source_prompt(self, subject: str) -> str:
        """The source relation's query for `subject`, with no demonstrations."""
        return fill_template(self._source_template, _check_text(subject, "subject"))

    def few_shot_prompt(self, subject: str) -> str:
        """The source relation's few-shot prompt for `subject`.

        One line per demonstration, ``source_template`` filled with the
        demonstration subject, a space and its pretrained answer, then the
        test line, all joined by newlines.
        """
        lines = [
            fill_template(self._source_template, d["subject"]) + " " + d["pretrained_answer"]
            for d in self.demonstrations
        ]
        lines.append(self.source_prompt(subject))
        return "\n".join(lines)

    # ---------------------------------------------------------- derivations --

    def relabel(self, seed: int) -> "Experiment":
        """A new randomized assignment: the same labels permuted over the answers.

        Everything but the mapping is kept: subjects, roles, templates and the
        label pool. The permutation is `draws.relabel_mapping` keyed by
        ``("relabel", relation, seed)``, so it is deterministic and never
        coincides with a published repeat's key. The result's
        ``metadata["assignment"]`` is ``{"kind": "relabel", "seed": seed,
        "key": ..., "base": <the assignment it was derived from>}``.
        """
        new = draws.relabel_mapping(self._mapping, relation_slug=self._relation, seed=seed)
        metadata = copy.deepcopy(self._metadata)
        base = self.assignment
        if base.get("kind") == "relabel":
            base = base.get("base") or {}
        metadata["assignment"] = {
            "kind": "relabel",
            "seed": seed,
            "key": draws.relabel_key(self._relation, seed),
            "base": base,
        }
        return Experiment(
            relation=self._relation,
            model=self._model,
            subjects=self._subjects,
            mapping={a: new[a] for a in self._mapping},
            train_templates=self._train_templates,
            eval_template=self._eval_template,
            source_template=self._source_template,
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        """The definition (no records), JSON-serializable; `from_dict` inverts it."""
        return {
            "relation": self._relation,
            "model": self._model,
            "subjects": [dict(s) for s in self._subjects],
            "mapping": dict(self._mapping),
            "train_templates": list(self._train_templates),
            "eval_template": self._eval_template,
            "source_template": self._source_template,
            "metadata": copy.deepcopy(self._metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Experiment":
        if not isinstance(data, Mapping):
            raise RelabelError("an experiment definition must be a mapping")
        missing = [k for k in _DEFINITION_KEYS if k not in data]
        extra = [k for k in data if k not in _DEFINITION_KEYS]
        if missing or extra:
            raise RelabelError(
                f"experiment definition: missing keys {missing}, unknown keys {extra}"
            )
        return cls(**{k: data[k] for k in _DEFINITION_KEYS})

    @property
    def fingerprint(self) -> str:
        """sha256 of the canonical JSON of `to_dict`: equal definitions, equal hash."""
        return self._fingerprint

    def save(self, path: Any) -> Any:
        """Write a new portable bundle directory (create-only); see `bundle.save_bundle`."""
        from .bundle import save_bundle  # bundle imports this module

        return save_bundle(self, path)

    def summary(self) -> dict[str, Any]:
        """Counts and provenance, for printing."""
        roles = Counter(s["role"] for s in self._subjects)
        return {
            "relation": self._relation,
            "model": self._model,
            "assignment": self.assignment,
            "subjects": {r: roles.get(r, 0) for r in ROLES},
            "answers": len(self._mapping),
            "records": {s: len(self._records[s]) for s in SPLITS},
            "train_templates": len(self._train_templates),
            "fingerprint": self._fingerprint,
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Experiment):
            return NotImplemented
        return self._fingerprint == other._fingerprint

    def __hash__(self) -> int:
        return hash(self._fingerprint)

    def __repr__(self) -> str:
        roles = Counter(s["role"] for s in self._subjects)
        kind = self.assignment.get("kind", "unspecified")
        return (
            f"Experiment(relation={self._relation!r}, model={self._model!r}, "
            f"fine_tuning={roles['fine-tuning']}, held_out={roles['held-out']}, "
            f"demonstrations={roles['demonstration']}, answers={len(self._mapping)}, "
            f"assignment={kind!r})"
        )


# ------------------------------------------------------------- validation --


def _check_relation(relation: object) -> str:
    if not isinstance(relation, str) or not _SLUG_RE.match(relation):
        raise RelabelError(
            f"relation must be a slug matching {_SLUG_RE.pattern} "
            f"(lowercase letters, digits, underscores), got {relation!r}"
        )
    return relation


def _check_templates(
    train_templates: object, eval_template: object, source_template: object
) -> tuple[tuple[str, ...], str, str]:
    if isinstance(train_templates, (str, bytes)) or not isinstance(train_templates, Sequence):
        raise RelabelError("train_templates must be a list of template strings")
    train = tuple(
        check_template(t, f"training template {i + 1}") for i, t in enumerate(train_templates)
    )
    if not train:
        raise RelabelError("at least one training template is required")
    if len(set(train)) != len(train):
        raise RelabelError("the training templates are not distinct")
    ev = check_template(eval_template, "evaluation template")
    if ev in train:
        raise RelabelError(
            "the evaluation template is also a training template; it must be reserved"
        )
    src = check_template(source_template, "source template")
    return train, ev, src


def _check_subjects(subjects: object) -> tuple[dict[str, str], ...]:
    if isinstance(subjects, (str, bytes, Mapping)) or not isinstance(subjects, Sequence):
        raise RelabelError("subjects must be a list of subject rows")
    rows: list[dict[str, str]] = []
    where_seen: dict[str, tuple[int, str]] = {}
    for i, row in enumerate(subjects):
        if not isinstance(row, Mapping):
            raise RelabelError(f"subject row {i} is not a mapping")
        missing = [k for k in SUBJECT_KEYS if k not in row]
        extra = [k for k in row if k not in SUBJECT_KEYS]
        if missing or extra:
            raise RelabelError(
                f"subject row {i}: missing keys {missing}, unknown keys {extra}; "
                f"a row has exactly {list(SUBJECT_KEYS)}"
            )
        clean = {k: _check_text(row[k], f"subject row {i} {k}") for k in SUBJECT_KEYS}
        if clean["role"] not in ROLES:
            raise RelabelError(
                f"subject row {i} ({clean['subject']!r}) has role {clean['role']!r}; "
                f"expected one of {list(ROLES)}"
            )
        name = clean["subject"]
        if name in where_seen:
            j, role = where_seen[name]
            kind = "two roles" if role != clean["role"] else "two rows"
            raise RelabelError(
                f"subject {name!r} appears in {kind} (row {j} as {role!r}, "
                f"row {i} as {clean['role']!r}); roles must be disjoint and "
                f"subjects unique"
            )
        where_seen[name] = (i, clean["role"])
        rows.append(clean)
    if not any(r["role"] == "fine-tuning" for r in rows):
        raise RelabelError("there is no fine-tuning subject")
    return tuple(rows)


def _check_mapping(
    mapping: object, subjects: Sequence[Mapping[str, str]]
) -> dict[str, str]:
    if not isinstance(mapping, Mapping):
        raise RelabelError("mapping must be a mapping from effective answer to label")
    clean: dict[str, str] = {}
    for answer, label in mapping.items():
        a = _check_text(answer, "mapping answer")
        clean[a] = _check_text(label, f"label of answer {a!r}")
    by_label: dict[str, list[str]] = {}
    for a, label in clean.items():
        by_label.setdefault(label, []).append(a)
    shared = {label: answers for label, answers in by_label.items() if len(answers) > 1}
    if shared:
        label, answers = next(iter(shared.items()))
        raise RelabelError(
            f"the mapping is not injective: label {label!r} is given to answers "
            f"{answers!r} ({len(shared)} shared label(s) in total)"
        )
    trained = {s["answer"] for s in subjects if s["role"] == "fine-tuning"}
    held = {s["answer"] for s in subjects if s["role"] == "held-out"}
    unlabeled = sorted((trained | held) - set(clean))
    if unlabeled:
        raise RelabelError(
            f"{len(unlabeled)} answer(s) of fine-tuning or held-out subjects have "
            f"no label in the mapping: {_sample(unlabeled)}"
        )
    uncovered = sorted(held - trained)
    if uncovered:
        raise RelabelError(
            f"{len(uncovered)} held-out answer(s) have no fine-tuning subject, so "
            f"their label is never trained: {_sample(uncovered)}"
        )
    orphan = sorted(set(clean) - trained)
    if orphan:
        raise RelabelError(
            f"{len(orphan)} mapping answer(s) belong to no fine-tuning subject: "
            f"{_sample(orphan)}"
        )
    return clean


def _check_metadata(metadata: object) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise RelabelError("metadata must be a mapping")
    try:
        _canonical_json(metadata)
    except (TypeError, ValueError) as exc:
        raise RelabelError(f"metadata must be JSON-serializable: {exc}") from None
    return copy.deepcopy(dict(metadata))


def render_experiment(
    *,
    relation: str,
    model: str,
    subjects: list[dict],
    mapping: dict[str, str],
    train_templates: list[str],
    eval_template: str,
    source_template: str,
    metadata: dict,
) -> Experiment:
    """Validate an experiment definition and render its records.

    Refuses, with a `RelabelError` naming the problem: a relation that is not a
    slug; a template without exactly one ``{}`` slot, with a stray brace, a tab,
    a line break or outer whitespace; an evaluation template that is also a
    training template; a subject row without exactly the keys
    ``subject, pretrained_answer, answer, role``, with an unknown role, or with
    a subject string that appears twice (roles must be disjoint); no
    fine-tuning subject; a mapping that is not injective, that leaves a
    fine-tuning or held-out answer unlabeled, that labels an answer with no
    fine-tuning subject, or a held-out answer that no fine-tuning subject
    shares (its label would never be trained); metadata that is not
    JSON-serializable. Demonstration answers need no label.
    """
    return Experiment(
        relation=relation,
        model=model,
        subjects=subjects,
        mapping=mapping,
        train_templates=train_templates,
        eval_template=eval_template,
        source_template=source_template,
        metadata=metadata,
    )
