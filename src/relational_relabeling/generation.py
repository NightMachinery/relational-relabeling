"""Building a new relation from your own data.

A *source relation* is a list of subjects with their pretrained answers
(``Paris -> France``) plus a query template.  A *new relation* keeps the
subjects and the grouping of subjects by answer, and replaces every answer by
an arbitrary label from a label pool (``France -> otter``).  `build_experiment`
does that end to end and hands the result to `core.render_experiment`, so the
records it returns are the same kind of `Experiment` a published relation
replays to.

The steps, each one recorded in ``Experiment.metadata["generation"]``:

1. *Screening.*  Exact duplicate rows fold into one.  A subject listed with
   two different answers is excluded (``unresolved_object_conflict``), as are
   blank answers (``empty_object``), answers with no content token
   (``all_tokens_degenerate``) and, by default, answers that tokenize
   differently inside the source prompt than alone (``context_inconsistent``).
   Every exclusion is reported, none is silent.
2. *Effective answers.*  An answer is scored on its first non-degenerate
   token, so answers sharing that token are ONE answer class, named by the
   first of them in input order.  This merging is deliberate and matches the
   archive.
3. *Roles.*  Either the rows carry them (``fine-tuning``, ``held-out``,
   ``demonstration``) or `SplitRule` assigns them: demonstrations first, then
   a support screen and optional class cap, then ``h_c`` held-out subjects per
   class under the ``heldout-mushroom-v2`` count rule.  The automatic draws are
   keyed sha256 shuffles (`draws.keyed_shuffle`), not the archive's NumPy
   streams; ``docs/custom.md`` says what that changes.
4. *Labels.*  The pool keeps one label per first token (earliest in file
   order), drops the excluded labels (`pruning`), and draws the relation's
   subset and the class-to-label bijection with `draws.choose_labels` and
   `draws.class_bijection`, exactly as the archive did.  A custom map can
   replace the draw.
5. *Rendering and the in-context check.*  `core.render_experiment` renders
   the records; every record is then tokenized as prompt + target, and the
   experiment is refused unless the target's first token starts exactly where
   the prompt ends and equals the label's isolated first token.

Nothing here imports a machine-learning library at import time.  A tokenizer
is passed in (`PinnedTokenizer`, or a tokenizer plus its id and revision);
`load_tokenizer` is the only function that imports ``transformers``, and it
refuses to load anything that is not pinned to a commit.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import string
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

from .errors import RelabelError
from . import pruning

__all__ = [
    "GENERATOR",
    "GENERATOR_VERSION",
    "ROLES",
    "CATEGORY_SLOT",
    "ARCHIVE_DRAW_SLUGS",
    "GenerationError",
    "Relation",
    "SplitRule",
    "PAPER_SPLIT",
    "Setting",
    "SETTINGS",
    "PinnedTokenizer",
    "load_tokenizer",
    "load_labels",
    "holdout_size",
    "build_experiment",
    "check_in_context",
    "summary_lines",
]

GENERATOR = "relational_relabeling.generation"
#: Bump on any change to what `build_experiment` produces for fixed inputs.
GENERATOR_VERSION = "1.1.0"

#: The three subject roles, in the spelling of the public release.
ROLES = ("fine-tuning", "held-out", "demonstration")

#: An optional slot for the label set's own noun ("showing one {category}").
CATEGORY_SLOT = "{category}"

#: How a pretrained answer is scored (the archive's rule, by name).
CLASS_RULE = "first_nondegenerate_isolated_v2"
#: How a label is scored: the first token of " " + label.
LABEL_RULE = "first_token"

#: Published relations whose label draws were keyed by another slug: the
#: archive built the Town relation as ``sandbox_town_region`` and the public
#: release renamed it.  Pass ``draw_slug=ARCHIVE_DRAW_SLUGS.get(relation_id)``
#: to rebuild such a relation's published labels.
ARCHIVE_DRAW_SLUGS = {"town_region": "sandbox_town_region"}

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_BRANCHES = {"", "main", "master", "head", "latest"}


class GenerationError(RelabelError):
    """The requested new relation is ill-defined.  ``report`` holds details."""

    def __init__(self, message: str, report: Mapping | None = None):
        super().__init__(message)
        self.report = dict(report or {})


class _Unset:
    def __repr__(self) -> str:
        return "<default>"


_UNSET: Any = _Unset()


# --------------------------------------------------------------- templates --


def _check_template(template: str, where: str) -> str:
    if not isinstance(template, str) or not template.strip():
        raise GenerationError(f"{where}: empty template")
    if template.count("{}") != 1:
        raise GenerationError(
            f"{where}: a template needs exactly one '{{}}' for the subject, "
            f"got {template.count('{}')}: {template!r}"
        )
    rest = template.replace("{}", "").replace(CATEGORY_SLOT, "")
    if "{" in rest or "}" in rest:
        raise GenerationError(
            f"{where}: stray brace in {template!r}; only '{{}}' and "
            f"'{CATEGORY_SLOT}' are slots"
        )
    return template


def _fill_category(template: str, word: str | None, where: str) -> str:
    if CATEGORY_SLOT not in template:
        return template
    if not word or not str(word).strip() or "{" in word or "}" in word:
        raise GenerationError(
            f"{where}: the template has a {CATEGORY_SLOT} slot but the category "
            f"word is {word!r}; pass category_word (the label set's noun)"
        )
    return template.replace(CATEGORY_SLOT, word)


def _check_text(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise GenerationError(f"{what} must be a string, got {value!r}")
    if not value.strip():
        raise GenerationError(f"{what} is blank")
    if any(c in value for c in "\t\n\r"):
        raise GenerationError(f"{what} {value!r} contains a tab or newline")
    if value != value.strip():
        raise GenerationError(f"{what} {value!r} has leading or trailing whitespace")
    return value


# ---------------------------------------------------------------- relation --


@dataclass(frozen=True)
class Relation:
    """A source relation and the templates of the new relation built from it.

    ``subjects`` are rows with ``subject`` and ``answer`` (the PRETRAINED
    answer).  A row may also carry ``role`` (one of `ROLES`; all rows or none),
    and, when it is read from a published ``relations/`` file, both
    ``pretrained_answer`` and ``answer``, in which case ``answer`` is the
    effective answer and is verified rather than recomputed.

    ``source_template`` is the pretrained relation's query (it decides which
    answers are context-consistent; it renders no new-relation record).
    ``train_templates`` are the new relation's fine-tuning templates and
    ``eval_template`` its reserved evaluation template.  Each has exactly one
    ``{}`` for the subject and may have a ``{category}`` slot.
    """

    slug: str
    subjects: tuple
    source_template: str
    train_templates: tuple
    eval_template: str
    name: str = ""
    category_word: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.slug, str) or not _SLUG_RE.match(self.slug):
            raise GenerationError(
                f"relation slug {self.slug!r} is not [a-z0-9][a-z0-9_]*; it seeds "
                f"the draws, so it must be stable and path-safe"
            )
        _check_template(self.source_template, f"{self.slug}: source_template")
        train = tuple(self.train_templates)
        if isinstance(self.train_templates, str) or not train:
            raise GenerationError(f"{self.slug}: give a non-empty list of train_templates")
        for i, t in enumerate(train):
            _check_template(t, f"{self.slug}: train_templates[{i}]")
        if len(set(train)) != len(train):
            raise GenerationError(f"{self.slug}: duplicate train templates")
        _check_template(self.eval_template, f"{self.slug}: eval_template")
        if self.eval_template in train:
            raise GenerationError(
                f"{self.slug}: the evaluation template is also a training "
                f"template; it must be held back so the gate measures "
                f"generalization to an unseen wording"
            )
        object.__setattr__(self, "train_templates", train)
        object.__setattr__(self, "subjects", tuple(_normalize_rows(self.subjects, self.slug)))
        object.__setattr__(self, "name", str(self.name or self.slug))

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping], **kwargs) -> "Relation":
        """`Relation` from in-memory rows; keyword arguments as the constructor."""
        return cls(subjects=tuple(rows), **kwargs)

    @classmethod
    def from_csv(cls, path: Path | str, *, delimiter: str | None = None,
                 **kwargs) -> "Relation":
        """`Relation` from a CSV file (TSV when the name ends in ``.tsv``).

        Columns: ``subject`` and ``answer`` (or ``pretrained_answer``, with
        ``answer`` then read as the effective answer), optional ``role``.
        Cells are taken verbatim; nothing is stripped.
        """
        path = Path(path)
        if delimiter is None:
            delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        with open(path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            rows = [dict(r) for r in reader]
        if not rows:
            raise GenerationError(f"{path}: no rows")
        return cls(subjects=tuple(rows), **kwargs)

    @property
    def has_roles(self) -> bool:
        return bool(self.subjects) and "role" in self.subjects[0]


def _normalize_rows(rows: Iterable[Mapping], slug: str) -> list[dict]:
    if isinstance(rows, (str, bytes)):
        raise GenerationError(f"{slug}: subjects must be a list of rows")
    out: list[dict] = []
    with_role = None
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise GenerationError(f"{slug}: row {i} is not a mapping: {row!r}")
        where = f"{slug}: row {i}"
        if "subject" not in row:
            raise GenerationError(f"{where} has no 'subject'")
        if "pretrained_answer" in row and row.get("pretrained_answer") is not None:
            pretrained = row["pretrained_answer"]
            effective = row.get("answer")
        elif "answer" in row:
            pretrained, effective = row["answer"], None
        else:
            raise GenerationError(f"{where} has neither 'answer' nor 'pretrained_answer'")
        subject = _check_text(row["subject"], f"{where} subject")
        if not isinstance(pretrained, str):
            raise GenerationError(f"{where} answer must be a string, got {pretrained!r}")
        if pretrained.strip():  # a blank answer is screened out later, and reported
            _check_text(pretrained, f"{where} answer")
        rec = {"subject": subject, "answer": pretrained}
        if effective not in (None, ""):
            rec["effective_answer"] = _check_text(effective, f"{where} answer")
        role = row.get("role")
        has_role = role not in (None, "")
        if with_role is None:
            with_role = has_role
        elif with_role != has_role:
            raise GenerationError(
                f"{where}: either every row carries a role or none does; mixing "
                f"them would leave the split half given and half drawn"
            )
        if has_role:
            if role not in ROLES:
                raise GenerationError(f"{where}: role {role!r} is not one of {ROLES}")
            rec["role"] = role
        out.append(rec)
    if not out:
        raise GenerationError(f"{slug}: no subjects")
    return out


# ------------------------------------------------------------------ splits --


@dataclass(frozen=True)
class SplitRule:
    """How roles are assigned when the rows carry none.

    ``n_demonstrations`` subjects are reserved first, from the whole screened
    pool.  A class then needs ``min_support`` remaining subjects to be kept;
    ``max_classes`` (optional) keeps a keyed uniform draw of that many of the
    qualifying classes.  Each kept class holds out
    ``h_c = min(holdout_cap, max(1, n_c // holdout_divisor), n_c - holdout_min_train)``
    subjects (at least one), the ``heldout-mushroom-v2`` count rule, and the
    rest fine-tune.  ``min_classes`` and ``min_rows`` (fine-tuning subjects)
    refuse a relation too small to use.
    """

    n_demonstrations: int = 5
    min_support: int = 5
    holdout_divisor: int = 5
    holdout_cap: int = 10
    holdout_min_train: int = 4
    max_classes: int | None = None
    min_classes: int = 1
    min_rows: int = 0

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "max_classes" and v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise GenerationError(f"SplitRule.{f.name} must be a nonnegative int, got {v!r}")
        if self.holdout_divisor < 1 or self.holdout_cap < 1:
            raise GenerationError("holdout_divisor and holdout_cap must be >= 1")
        if self.min_support < 1:
            raise GenerationError("min_support must be >= 1")
        if self.max_classes is not None and self.max_classes < 1:
            raise GenerationError("max_classes must be >= 1 or None")

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


#: The archive's admission thresholds, class cap and held-out counts, as
#: recorded in every split manifest of the published experiments (the cap of
#: 179 never bound there).  These are the rules, not the archive's draws:
#: `docs/custom.md` lists what this does and does not reproduce.
PAPER_SPLIT = SplitRule(n_demonstrations=5, min_support=5, holdout_divisor=5,
                        holdout_cap=10, holdout_min_train=4, max_classes=179,
                        min_classes=5, min_rows=25)


def holdout_size(n_c: int, rule: SplitRule = SplitRule()) -> int:
    """``h_c`` for a class of ``n_c`` subjects: the heldout-mushroom-v2 count."""
    return max(1, min(rule.holdout_cap, max(1, int(n_c) // rule.holdout_divisor),
                      int(n_c) - rule.holdout_min_train))


# ---------------------------------------------------------------- settings --


@dataclass(frozen=True)
class Setting:
    """Named defaults for `build_experiment`; explicit arguments win."""

    name: str
    description: str
    split: SplitRule
    exclusions: Any
    role_seed: int = 0
    repeats: tuple = (0,)
    category_word: str | None = None
    require_context_consistent: bool = True
    exact: tuple = ()
    differs: tuple = ()

    def as_dict(self) -> dict:
        return {"name": self.name, "description": self.description,
                "split": self.split.as_dict(),
                "exclusions": self.exclusions if isinstance(self.exclusions, (str, type(None)))
                else repr(self.exclusions),
                "role_seed": self.role_seed, "repeats": list(self.repeats),
                "category_word": self.category_word,
                "require_context_consistent": self.require_context_consistent,
                "exact": list(self.exact), "differs": list(self.differs)}


SETTINGS: dict[str, Setting] = {
    "default": Setting(
        name="default",
        description="Toolkit defaults: literal-collision pruning, no class cap, "
                    "no minimum class or row counts.",
        split=SplitRule(), exclusions="literal",
    ),
    "paper": Setting(
        name="paper",
        description="The main experiment's rules (not its draws): animal label "
                    "set wording, WordNet neighbor pruning P4, five "
                    "demonstrations, heldout-mushroom-v2 counts, admission at 5 "
                    "classes and 25 fine-tuning subjects, class cap 179, "
                    "repeats 0-2.",
        split=PAPER_SPLIT, exclusions="wordnet", role_seed=0, repeats=(0, 1, 2),
        category_word="animal",
        exact=(
            "label pool: one label per first token, earliest in file order",
            "label subset and class-to-label bijection (same keys, same sorted "
            "token-id class order) given the same classes and the same pruned pool",
            "effective-answer merging on the first non-degenerate token",
            "held-out count per class h_c",
            "records: given roles reproduce the published records",
        ),
        differs=(
            "automatic roles: keyed sha256 draws, not the archive's NumPy streams, "
            "so a fresh split is a new split, not the published one; pass the "
            "published roles to reproduce a published split",
            "no fold-feasibility repair (the archive could return held-out "
            "subjects to fine-tuning so its probe folds fit)",
            "class cap: keyed draw, not the archive's NumPy permutation",
            "'wordnet' prunes against this model's rows only; the archive shared "
            "one list per relation over all models' rows: compute it with "
            "pruning.shared_wordnet_exclusions, or read the release's "
            "neighbor-pruning file",
        ),
    ),
}


# --------------------------------------------------------------- tokenizers --


class PinnedTokenizer(NamedTuple):
    """A tokenizer together with the identity and revision it was loaded at."""

    tokenizer: Any
    id: str
    revision: str


def load_tokenizer(model_id: str, revision: str, *, cache_dir: str | None = None,
                   local_files_only: bool = True) -> PinnedTokenizer:
    """Load a fast Hugging Face tokenizer pinned to a commit.

    `revision` must be a full 40-character commit hash; branch names and tags
    move.  `local_files_only` defaults to True so nothing is downloaded unless
    asked for.  Imports ``transformers`` here and nowhere else.
    """
    if not isinstance(revision, str) or not _COMMIT_RE.match(revision):
        raise GenerationError(
            f"{model_id}: revision must be a 40-character commit hash, got "
            f"{revision!r}; an unpinned load follows whatever the branch points to"
        )
    from transformers import AutoTokenizer  # heavy, so only here

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=cache_dir,
                                        local_files_only=local_files_only)
    return PinnedTokenizer(tok, model_id, revision)


def _resolve_tokenizer(tokenizer, tokenizer_id, tokenizer_revision) -> PinnedTokenizer:
    if isinstance(tokenizer, PinnedTokenizer):
        tok, tid, rev = tokenizer
        if tokenizer_id not in (None, tid) or tokenizer_revision not in (None, rev):
            raise GenerationError("tokenizer_id/tokenizer_revision disagree with the PinnedTokenizer")
    else:
        tok, tid, rev = tokenizer, tokenizer_id, tokenizer_revision
    if tok is None:
        raise GenerationError(
            "a tokenizer is required: effective answers, the label pool and the "
            "in-context check are all per-tokenizer facts"
        )
    if not isinstance(tid, str) or not tid.strip():
        raise GenerationError("tokenizer_id is required (e.g. the Hugging Face model id)")
    if not isinstance(rev, str) or rev.strip().lower() in _BRANCHES:
        raise GenerationError(
            f"{tid}: tokenizer_revision must name a fixed revision (a commit "
            f"hash for a Hugging Face tokenizer), got {rev!r}"
        )
    if not getattr(tok, "is_fast", False):
        raise GenerationError(f"{tid}: a fast tokenizer (offset mapping) is required")
    return PinnedTokenizer(tok, tid, rev)


def _ids(tok, text: str) -> list[int]:
    return [int(i) for i in tok(text, add_special_tokens=False)["input_ids"]]


def _decode(tok, ids: Sequence[int]) -> str:
    return tok.decode(list(ids))


def _degenerate(tok, token_id: int) -> bool:
    text = _decode(tok, [token_id]).strip()
    return text == "" or all(c in string.punctuation for c in text)


def _scored(tok, answer: str) -> tuple[list[int], int | None, list[int]]:
    """(isolated ids of " answer", scored token or None, skipped prefix)."""
    ids = _ids(tok, " " + answer)
    for pos, t in enumerate(ids):
        if not _degenerate(tok, t):
            return ids, t, ids[:pos]
    return ids, None, ids


def _encode_span(tok, text: str, start: int, end: int) -> tuple[list[int], int, int]:
    enc = tok(text, return_offsets_mapping=True)
    ids = [int(i) for i in enc["input_ids"]]
    hits = [i for i, (a, b) in enumerate(enc["offset_mapping"])
            if a < end and b > start and b > a]
    if not hits:
        raise GenerationError(f"no token covers characters [{start}, {end}) of {text!r}")
    return ids, hits[0], hits[-1] + 1


def _context_consistent(tok, template: str, subject: str, answer: str,
                        scored: int, prefix: Sequence[int]) -> bool:
    """Does the answer's scored token survive inside the full source prompt?"""
    head, tail = template.split("{}")
    text = head + subject + tail
    forced = text + " " + answer
    a_start = len(text) + 1
    ids, start, end = _encode_span(tok, forced, a_start - 1, a_start + len(answer))
    at = start + len(prefix)
    rendered = ids[at] if at < end else None
    return rendered == scored and list(ids[start:min(at, end)]) == list(prefix)


# ------------------------------------------------------------------ labels --


def load_labels(path: Path | str) -> list[str]:
    """A label file: one label per line, file order kept, blank lines ignored."""
    path = Path(path)
    labels = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return _check_labels(labels, str(path))


def _check_labels(labels: Sequence[str], where: str) -> list[str]:
    labels = list(labels)
    if not labels:
        raise GenerationError(f"{where}: empty label pool")
    for x in labels:
        _check_text(x, f"{where}: label")
        if x != x.strip():
            raise GenerationError(f"{where}: label {x!r} has surrounding whitespace")
    dups = sorted({x for x in labels if labels.count(x) > 1})
    if dups:
        raise GenerationError(f"{where}: duplicate labels {dups[:5]}")
    return labels


def _label_pool(tok, labels: Sequence[str]) -> dict:
    first: dict[str, int] = {}
    n_tokens: dict[str, int] = {}
    for x in labels:
        ids = _ids(tok, " " + x)
        if not ids:
            raise GenerationError(f"label {x!r} tokenizes to nothing")
        first[x], n_tokens[x] = ids[0], len(ids)
    groups: dict[int, list[str]] = {}
    for x in labels:
        groups.setdefault(first[x], []).append(x)
    usable = [x for x in labels if groups[first[x]][0] == x]
    dropped = [{"label": x, "first_token_id": first[x],
                "first_token": _decode(tok, [first[x]]),
                "absorbed_by": groups[first[x]][0],
                "reason": "shares its first token with an earlier label"}
               for x in labels if groups[first[x]][0] != x]
    return {"usable": usable, "dropped": dropped, "first_token": first,
            "n_tokens": n_tokens}


def _resolve_exclusions(spec, labels: Sequence[str], strings: Sequence[str],
                        wordnet_k: int, wordnet) -> pruning.Exclusions | None:
    if spec is None or spec == "none":
        return None
    if isinstance(spec, pruning.Exclusions):
        return spec
    if spec == "literal":
        return pruning.literal_exclusions(labels, strings)
    if spec == "wordnet":
        return pruning.wordnet_exclusions(labels, strings, k=wordnet_k, wordnet=wordnet)
    if isinstance(spec, str):
        raise GenerationError(
            f"exclusions={spec!r}: expected None, 'literal', 'wordnet', a "
            f"pruning.Exclusions, a list of labels or a {{label: reason}} mapping"
        )
    return pruning.explicit_exclusions(spec)


# --------------------------------------------------------------- screening --


def _screen(rel: Relation, tok, require_context_consistent: bool) -> dict:
    """Fold duplicates, exclude bad rows, compute classes.  Input order kept."""
    seen: dict[tuple[str, str], dict] = {}
    order: list[dict] = []
    for row in rel.subjects:
        key = (row["subject"], row["answer"])
        if key in seen:
            prior = seen[key]
            if prior.get("role") != row.get("role") or \
                    prior.get("effective_answer") != row.get("effective_answer"):
                raise GenerationError(
                    f"{rel.slug}: subject {row['subject']!r} is listed twice with "
                    f"answer {row['answer']!r} but different role or effective answer"
                )
            continue
        seen[key] = row
        order.append(row)

    answers_of: dict[str, set] = {}
    for row in order:
        if row["answer"].strip():
            answers_of.setdefault(row["subject"], set()).add(row["answer"])
    conflicted = {s for s, a in answers_of.items() if len(a) > 1}

    excluded: list[dict] = []
    included: list[dict] = []
    conflict_reported: set = set()
    for row in order:
        reason = None
        cls = None
        if not row["answer"].strip():
            reason = "empty_object"
        elif row["subject"] in conflicted:
            reason = "unresolved_object_conflict"
        else:
            _, cls, prefix = _scored(tok, row["answer"])
            if cls is None:
                reason = "all_tokens_degenerate"
            elif require_context_consistent and not _context_consistent(
                    tok, rel.source_template, row["subject"], row["answer"], cls, prefix):
                reason = "context_inconsistent"
        if reason:
            if reason == "unresolved_object_conflict":
                if row["subject"] in conflict_reported:
                    continue
                conflict_reported.add(row["subject"])
                excluded.append({"subject": row["subject"], "reason": reason,
                                 "answers": sorted(answers_of[row["subject"]]),
                                 **({"role": row["role"]} if "role" in row else {})})
            else:
                excluded.append({"subject": row["subject"], "answer": row["answer"],
                                 "reason": reason,
                                 **({"role": row["role"]} if "role" in row else {})})
            continue
        included.append({**row, "class_id": int(cls)})

    # One name per class: the first pretrained answer in input order, unless
    # the rows give the effective answer, which is then verified: one name per
    # class, scored on the class's own token.  The name need not be the answer
    # of a listed row: the archive named a class after its first inventory
    # record, which may be a subject that later left the split.
    members: dict[int, list[str]] = {}
    for r in included:
        lst = members.setdefault(r["class_id"], [])
        if r["answer"] not in lst:
            lst.append(r["answer"])
    given: dict[int, set] = {}
    for r in included:
        if "effective_answer" in r:
            given.setdefault(r["class_id"], set()).add(r["effective_answer"])
    if given and len(given) != len(members) or \
            (given and any("effective_answer" not in r for r in included)):
        raise GenerationError(f"{rel.slug}: either every row gives its effective answer or none does")
    name: dict[int, str] = {}
    bad = []
    for c, ms in members.items():
        if given:
            g = given[c]
            if len(g) != 1 or (next(iter(g)) not in ms
                               and _scored(tok, next(iter(g)))[1] != c):
                bad.append({"class_answers": ms, "given": sorted(g)})
                continue
            name[c] = next(iter(g))
        else:
            name[c] = ms[0]
    if bad:
        raise GenerationError(
            f"{rel.slug}: the given effective answers do not match this "
            f"tokenizer's merging in {len(bad)} class(es), e.g. {bad[:3]}; was "
            f"the file written under a different tokenizer or revision?",
            {"mismatches": bad},
        )
    if len(set(name.values())) != len(name):
        raise GenerationError(f"{rel.slug}: two answer classes share an effective answer name")
    for r in included:
        r["effective_answer"] = name[r["class_id"]]
    return {"included": included, "excluded": excluded, "class_name": name,
            "class_members": members, "n_rows": len(rel.subjects),
            "n_unique_rows": len(order)}


def _given_roles(rel: Relation, screened: dict) -> dict:
    included = screened["included"]
    dropped_with_role = [e for e in screened["excluded"] if "role" in e]
    if dropped_with_role:
        raise GenerationError(
            f"{rel.slug}: {len(dropped_with_role)} subject(s) with a given role "
            f"failed screening under this tokenizer, e.g. {dropped_with_role[:3]}; "
            f"the given split cannot be reproduced.  Fix the rows, or pass "
            f"require_context_consistent=False if that is the only reason.",
            {"excluded": dropped_with_role},
        )
    ft = {r["class_id"] for r in included if r["role"] == "fine-tuning"}
    orphan = sorted({r["effective_answer"] for r in included
                     if r["role"] == "held-out" and r["class_id"] not in ft})
    if orphan:
        raise GenerationError(
            f"{rel.slug}: held-out subjects of answer(s) {orphan[:5]} have no "
            f"fine-tuning subject in their class, so their label is never taught"
        )
    if not ft:
        raise GenerationError(f"{rel.slug}: no fine-tuning subjects")
    roles = {r["subject"]: r["role"] for r in included}
    return {"source": "given", "roles": roles, "retained": sorted(ft),
            "excluded_classes": [], "per_class": _per_class(included, roles, screened)}


def _per_class(included, roles, screened) -> dict:
    out: dict[str, dict] = {}
    for r in included:
        role = roles.get(r["subject"])
        if role in (None, "demonstration"):
            continue
        d = out.setdefault(r["effective_answer"], {"fine-tuning": 0, "held-out": 0})
        d[role] += 1
    return dict(sorted(out.items()))


def _auto_roles(rel: Relation, screened: dict, rule: SplitRule, role_seed: int) -> dict:
    from .draws import keyed_shuffle

    included = screened["included"]
    name = screened["class_name"]
    if rule.n_demonstrations > len(included):
        raise GenerationError(
            f"{rel.slug}: cannot reserve {rule.n_demonstrations} demonstrations "
            f"from {len(included)} subjects"
        )
    subjects = [r["subject"] for r in included]
    demos = set(keyed_shuffle(subjects, f"demonstrations|{rel.slug}|{role_seed}")
                [: rule.n_demonstrations])
    remaining = [r for r in included if r["subject"] not in demos]
    by_class: dict[int, list[str]] = {}
    for r in remaining:
        by_class.setdefault(r["class_id"], []).append(r["subject"])
    support = {c: len(v) for c, v in by_class.items()}
    qualifying = sorted(c for c, n in support.items() if n >= rule.min_support)
    excluded_classes = [
        {"answer": name[c], "support": support[c], "reason": "support_below_min"}
        for c in sorted(support) if support[c] < rule.min_support
    ]
    retained = qualifying
    cap_order = None
    if rule.max_classes is not None and len(qualifying) > rule.max_classes:
        drawn = keyed_shuffle([str(c) for c in qualifying], f"class-cap|{rel.slug}|{role_seed}")
        cap_order = [int(c) for c in drawn]
        retained = sorted(cap_order[: rule.max_classes])
        excluded_classes += [
            {"answer": name[c], "support": support[c],
             "reason": f"class_cap_{rule.max_classes}"}
            for c in sorted(cap_order[rule.max_classes:])
        ]
    roles: dict[str, str] = {s: "demonstration" for s in demos}
    per_class = {}
    for c in retained:
        h = holdout_size(support[c], rule)
        held = keyed_shuffle(by_class[c], f"held-out|{rel.slug}|{role_seed}|{c}")[:h]
        for s in by_class[c]:
            roles[s] = "held-out" if s in held else "fine-tuning"
        per_class[name[c]] = {"support": support[c], "h": h}
    n_rows = sum(1 for v in roles.values() if v == "fine-tuning")
    failing = []
    if len(retained) < max(1, rule.min_classes):
        failing.append("min_classes")
    if n_rows < rule.min_rows or n_rows == 0:
        failing.append("min_rows")
    report = {"source": "auto", "rule": rule.as_dict(), "role_seed": role_seed,
              "keys": {"demonstrations": f"demonstrations|{rel.slug}|{role_seed}",
                       "held_out": f"held-out|{rel.slug}|{role_seed}|<class token id>",
                       "class_cap": f"class-cap|{rel.slug}|{role_seed}"},
              "n_qualifying_classes": len(qualifying), "class_cap_order": cap_order,
              "excluded_classes": excluded_classes, "n_fine_tuning": n_rows,
              "retained": retained, "roles": roles}
    if failing:
        raise GenerationError(
            f"{rel.slug}: not admitted ({', '.join(failing)}): {len(retained)} "
            f"class(es) with >= {rule.min_support} subjects (need "
            f"{rule.min_classes}), {n_rows} fine-tuning subjects (need "
            f"{rule.min_rows}).  Classes below support: {len(excluded_classes)}.",
            {k: v for k, v in report.items() if k != "roles"},
        )
    report["per_class"] = per_class
    return report


# ------------------------------------------------------------------- build --


def _resolve(value, setting: Setting | None, attr: str, default):
    if value is not _UNSET:
        return value
    if setting is not None:
        return getattr(setting, attr)
    return default


def _sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def build_experiment(
    relation: Relation,
    *,
    model: str,
    tokenizer,
    tokenizer_id: str | None = None,
    tokenizer_revision: str | None = None,
    labels: Sequence[str] | Path | str | None = None,
    label_set: str | None = None,
    mapping: Mapping[str, str] | None = None,
    repeat: int = 0,
    role_seed: int = _UNSET,
    draw_slug: str | None = None,
    split: SplitRule = _UNSET,
    exclusions: Any = _UNSET,
    wordnet_k: int = pruning.PAPER_K,
    wordnet=None,
    category_word: str | None = _UNSET,
    require_context_consistent: bool = _UNSET,
    setting: str | Setting | None = None,
    metadata: Mapping | None = None,
):
    """Build a new relation and render it as a `core.Experiment`.

    `tokenizer` is a `PinnedTokenizer` or a fast tokenizer with
    `tokenizer_id` and `tokenizer_revision`.  `labels` is a label list or a
    label file (one per line); `mapping` (``{effective answer: label}``)
    replaces the draw, and with `labels` also given its labels must come from
    the pruned pool.  `repeat` re-pairs the same labels; `role_seed` changes
    the label subset and the automatic split.  `draw_slug` keys the label draws
    by another relation's slug (to relabel one base relation several ways).
    `exclusions` is None, ``"literal"``, ``"wordnet"`` (P(`wordnet_k`)), a
    `pruning.Exclusions`, or a list/mapping of labels.  `setting` names an
    entry of `SETTINGS` whose values fill every argument left at its default.

    Raises `GenerationError` (a `ValueError`) with a ``report`` for anything
    that would make the experiment ill-defined; nothing is returned half-built.
    """
    from . import draws
    from .core import render_experiment

    if isinstance(setting, str):
        if setting not in SETTINGS:
            raise GenerationError(f"unknown setting {setting!r}; known: {sorted(SETTINGS)}")
        setting = SETTINGS[setting]
    if not isinstance(relation, Relation):
        raise GenerationError("relation must be a Relation (see Relation.from_rows / from_csv)")
    if not isinstance(model, str) or not model.strip():
        raise GenerationError("model is required (the model id the experiment is for)")
    role_seed = _resolve(role_seed, setting, "role_seed", 0)
    split = _resolve(split, setting, "split", SplitRule())
    exclusions = _resolve(exclusions, setting, "exclusions", "literal")
    require_cc = _resolve(require_context_consistent, setting,
                          "require_context_consistent", True)
    if category_word is _UNSET:
        category_word = relation.category_word or (setting.category_word if setting else None)
    for nm, v in (("repeat", repeat), ("role_seed", role_seed)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise GenerationError(f"{nm} must be a nonnegative int, got {v!r}")
    if not isinstance(split, SplitRule):
        raise GenerationError("split must be a SplitRule")
    draw_slug = draw_slug or relation.slug
    if not _SLUG_RE.match(draw_slug):
        raise GenerationError(f"draw_slug {draw_slug!r} is not [a-z0-9][a-z0-9_]*")
    if labels is None and mapping is None:
        raise GenerationError("give labels (a pool to draw from) or mapping (a custom map)")

    pinned = _resolve_tokenizer(tokenizer, tokenizer_id, tokenizer_revision)
    tok = pinned.tokenizer

    templates = {
        "source": _fill_category(relation.source_template, category_word, "source_template"),
        "train": [_fill_category(t, category_word, "train_templates")
                  for t in relation.train_templates],
        "eval": _fill_category(relation.eval_template, category_word, "eval_template"),
    }

    # ---- 1-3: screening, classes, roles ---------------------------------
    screened = _screen(relation, tok, require_cc)
    if relation.has_roles:
        roles = _given_roles(relation, screened)
    else:
        roles = _auto_roles(relation, screened, split, role_seed)
    role_of = roles["roles"]
    retained = roles["retained"]
    name = screened["class_name"]
    answers = [name[c] for c in retained]
    subjects_out = [
        {"subject": r["subject"], "pretrained_answer": r["answer"],
         "answer": r["effective_answer"], "role": role_of[r["subject"]]}
        for r in screened["included"]
        if r["subject"] in role_of and (role_of[r["subject"]] == "demonstration"
                                        or r["class_id"] in set(retained))
    ]
    excluded_subjects = list(screened["excluded"])
    retained_set = set(retained)
    for r in screened["included"]:
        if r["subject"] not in role_of or (role_of[r["subject"]] != "demonstration"
                                           and r["class_id"] not in retained_set):
            excluded_subjects.append({"subject": r["subject"], "answer": r["answer"],
                                      "reason": "class_not_retained"})

    # ---- 4: labels -------------------------------------------------------
    strings = sorted({s["subject"] for s in subjects_out} | set(answers))
    label_report: dict[str, Any] = {"rule": LABEL_RULE}
    pool = None
    if labels is not None:
        if isinstance(labels, (str, Path)):
            label_report["file"] = Path(labels).name
            declared = load_labels(labels)
            label_set = label_set or Path(labels).stem
        else:
            declared = _check_labels(labels, "labels")
        pool = _label_pool(tok, declared)
        usable = list(pool["usable"])
        excl = _resolve_exclusions(exclusions, declared, strings, wordnet_k, wordnet)
        unpruned = (draws.choose_labels(usable, len(retained), relation_slug=draw_slug,
                                        role_seed=role_seed)
                    if len(retained) <= len(usable) else None)
        label_report.update({
            "name": label_set, "n_declared": len(declared),
            "sha256": hashlib.sha256("\n".join(declared).encode("utf-8")).hexdigest(),
            "n_first_token_usable": len(usable),
            "first_token_dropped": pool["dropped"],
        })
        if excl is not None:
            stray = sorted(excl.labels - set(declared))
            if stray and excl.rule.get("id") not in ("release",):
                raise GenerationError(f"the exclusion names labels not in the pool: {stray[:10]}")
            removed = [x for x in usable if x in excl.labels]
            usable = [x for x in usable if x not in excl.labels]
            label_report["exclusions"] = {**excl.as_report(),
                                          "removed_from_usable": removed,
                                          "not_in_pool": stray}
        else:
            label_report["exclusions"] = None
        label_report["n_usable"] = len(usable)
        if len(retained) > len(usable):
            raise GenerationError(
                f"{relation.slug}: {len(retained)} answer classes but only "
                f"{len(usable)} usable labels under {pinned.id} (of "
                f"{len(declared)} declared, after first-token merging and "
                f"exclusions).  Lower SplitRule.max_classes to {len(usable)} or "
                f"use a larger label pool; no class is dropped silently.",
                {"labels": label_report},
            )
    draw_report: dict[str, Any] = {
        "role_seed": role_seed, "repeat": repeat, "draw_slug": draw_slug,
        "subset_key": draws.subset_key(draw_slug, role_seed),
        "bijection_key": draws.bijection_key(draw_slug, repeat),
        "class_order": "ascending scored token id",
    }
    drawn = None
    if pool is not None:
        subset = draws.choose_labels(usable, len(retained), relation_slug=draw_slug,
                                     role_seed=role_seed)
        cmap = draws.class_bijection(retained, subset, relation_slug=draw_slug, repeat=repeat)
        drawn = {name[c]: cmap[c] for c in retained}
        if label_report.get("exclusions") is not None:
            label_report["exclusions"]["draw_changed"] = unpruned != subset
    if mapping is None:
        final_map = drawn
        draw_report["source"] = "drawn"
    else:
        if not isinstance(mapping, Mapping):
            raise GenerationError("mapping must be a {effective answer: label} mapping")
        final_map = {str(k): v for k, v in mapping.items()}
        missing = sorted(set(answers) - set(final_map))
        extra = sorted(set(final_map) - set(answers))
        if missing or extra:
            raise GenerationError(
                f"{relation.slug}: the custom mapping must cover exactly the "
                f"retained effective answers; missing {missing[:5]}, unknown {extra[:5]}"
            )
        vals = [_check_text(final_map[a], f"mapping[{a!r}]") for a in answers]
        if len(set(vals)) != len(vals):
            raise GenerationError(f"{relation.slug}: the custom mapping repeats a label")
        if pool is not None:
            outside = sorted(set(vals) - set(usable))
            if outside:
                raise GenerationError(f"mapping uses labels outside the usable pool: {outside[:5]}")
        final_map = {a: final_map[a] for a in answers}
        draw_report["source"] = "explicit"
        if drawn is not None and drawn != final_map:
            draw_report["drawn_mapping"] = drawn

    # Distinct first tokens over the labels actually used, whatever their source.
    firsts: dict[str, int] = {}
    for x in final_map.values():
        ids = _ids(tok, " " + x)
        if not ids:
            raise GenerationError(f"label {x!r} tokenizes to nothing")
        firsts[x] = ids[0]
    by_tok: dict[int, list[str]] = {}
    for x, t in firsts.items():
        by_tok.setdefault(t, []).append(x)
    collide = {str(t): v for t, v in by_tok.items() if len(v) > 1}
    if collide:
        raise GenerationError(
            f"{relation.slug}: labels share a first token under {pinned.id}, so "
            f"scoring cannot tell them apart: {collide}", {"collisions": collide})

    # ---- 5: render, then check in context -------------------------------
    classes_report = [
        {"answer": name[c], "token_id": int(c), "token": _decode(tok, [c]),
         "pretrained_answers": screened["class_members"][c], "label": final_map[name[c]]}
        for c in retained
    ]
    split_report = {k: v for k, v in roles.items() if k not in ("roles", "retained")}
    split_report["counts"] = {role: sum(1 for s in subjects_out if s["role"] == role)
                              for role in ROLES}
    gen_meta = {
        "generator": GENERATOR, "generator_version": GENERATOR_VERSION,
        "setting": setting.as_dict() if setting else None,
        "relation": {"slug": relation.slug, "name": relation.name,
                     "templates": templates, "category_word": category_word,
                     "input_sha256": _sha256_json([dict(r) for r in relation.subjects]),
                     "n_rows": screened["n_rows"], "n_unique_rows": screened["n_unique_rows"]},
        "tokenizer": {"id": pinned.id, "revision": pinned.revision,
                      "class_rule": CLASS_RULE, "label_rule": LABEL_RULE},
        "require_context_consistent": require_cc,
        "draw": draw_report, "labels": label_report, "split": split_report,
        "classes": classes_report,
        "exclusions": {"subjects": excluded_subjects,
                       "classes": roles.get("excluded_classes", [])},
    }
    assignment = {"kind": "generated", "source": draw_report["source"],
                  "role_seed": role_seed, "repeat": repeat, "draw_slug": draw_slug,
                  "label_set": label_report.get("name"),
                  "tokenizer": pinned.id, "tokenizer_revision": pinned.revision,
                  "setting": setting.name if setting else None}
    meta = {**dict(metadata or {}), "assignment": assignment, "generation": gen_meta}
    experiment = render_experiment(
        relation=relation.slug, model=model, subjects=subjects_out, mapping=final_map,
        train_templates=list(templates["train"]), eval_template=templates["eval"],
        source_template=templates["source"], metadata=meta,
    )
    check = check_in_context(experiment, pinned)
    if not check["passed"]:
        raise GenerationError(
            f"{relation.slug}: {check['n_failures']} record(s) whose label does "
            f"not start at the token the prompt ends on under {pinned.id}, e.g. "
            f"{check['failures'][:3]}", check)
    # The experiment is immutable and copies its metadata, so the check's
    # verdict goes in by rebuilding it from its own definition.
    definition = experiment.to_dict()
    definition["metadata"]["generation"]["in_context_check"] = {
        k: v for k, v in check.items() if k != "failures"}
    return type(experiment).from_dict(definition)


def _records(experiment) -> list[Mapping]:
    out: list[Mapping] = []
    for split_name in ("train", "gate", "heldout"):
        out.extend(getattr(experiment, split_name))
    return out


def check_in_context(experiment, tokenizer) -> dict:
    """Does every record's target start exactly where its prompt ends?

    For each record the prompt must tokenize to a token PREFIX of
    prompt + target, and the token right after it must be the label's isolated
    first token (of " " + label).  A tokenizer that merges the prompt's last
    characters with the label breaks this, and then the trainer reads the
    label at the wrong position.  Also checks that targets are " " + label.
    `tokenizer` is a `PinnedTokenizer` or a fast tokenizer.  Never raises on a
    failing record; returns ``{"passed", "n_checked", "n_failures", "failures"}``.
    """
    tok = tokenizer.tokenizer if isinstance(tokenizer, PinnedTokenizer) else tokenizer
    first: dict[str, int] = {}
    prompt_ids: dict[str, list[int]] = {}
    failures = []
    n = 0
    for r in _records(experiment):
        n += 1
        label, prompt, target = str(r["label"]), str(r["prompt"]), str(r["target"])
        where = {"subject": r.get("subject"), "template": r.get("template"),
                 "split": r.get("split"), "label": label}
        if target != " " + label:
            failures.append({**where, "reason": f"target {target!r} is not ' ' + label"})
            continue
        if label not in first:
            first[label] = _ids(tok, target)[0]
        if prompt not in prompt_ids:
            prompt_ids[prompt] = [int(i) for i in tok(prompt)["input_ids"]]
        pids = prompt_ids[prompt]
        start = len(prompt) + 1
        ids, a, _ = _encode_span(tok, prompt + target, start, start + len(label))
        if a != len(pids) or ids[:a] != pids:
            failures.append({**where, "reason": f"prompt is not a token prefix of "
                             f"prompt+target ({len(pids)} prompt tokens, label starts at {a})"})
        elif ids[a] != first[label]:
            failures.append({**where, "reason": f"in-context first token {ids[a]} != "
                             f"isolated {first[label]}"})
    return {"passed": not failures, "n_checked": n, "n_failures": len(failures),
            "failures": failures[:50]}


def summary_lines(experiment) -> list[str]:
    """A short human-readable account of how a generated experiment was built."""
    g = (getattr(experiment, "metadata", None) or {}).get("generation")
    if not g:
        return ["(not built by relational_relabeling.generation)"]
    lab = g["labels"]
    ex = g["exclusions"]
    counts = g["split"]["counts"]
    lines = [
        f"relation {g['relation']['slug']} under {g['tokenizer']['id']}@{g['tokenizer']['revision'][:12]}",
        f"classes {len(g['classes'])}; subjects: " + ", ".join(f"{k} {v}" for k, v in counts.items()),
        f"split: {g['split']['source']}; draw: {g['draw']['source']} "
        f"(role_seed {g['draw']['role_seed']}, repeat {g['draw']['repeat']})",
        f"excluded subjects {len(ex['subjects'])}, excluded classes {len(ex['classes'])}",
    ]
    if lab.get("n_declared") is not None:
        pr = lab.get("exclusions")
        lines.append(
            f"labels {lab.get('name') or '(inline list)'}: {lab['n_declared']} declared, "
            f"{len(lab['first_token_dropped'])} merged by first token, "
            f"{len(pr['removed_from_usable']) if pr else 0} pruned "
            f"({pr['rule']['id'] if pr else 'none'}), {lab['n_usable']} usable")
    lines.append(f"in-context check: {g['in_context_check']['n_checked']} records, passed")
    return lines
