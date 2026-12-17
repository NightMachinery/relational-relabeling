"""Neighbor pruning: which labels collide with a relation's own strings.

A label that names one of the relation's subjects or answers (or something very
close to one in WordNet) can leak meaning into a new relation that is supposed
to be arbitrary.  Neighbor pruning removes such labels from the label pool
BEFORE the labels are drawn.  The draw itself is unchanged: removing labels
leaves the keyed-shuffle order of the rest intact, so a relation whose draw
touched no removed label gets exactly the labels it would have got anyway.

Four ways to say which labels go, all returning an `Exclusions`:

`literal_exclusions`
    A label equal to a subject or answer string, compared case-insensitively.
    Needs nothing but the strings.
`wordnet_exclusions`
    The paper's rule P(k) (k = 4 in the paper): the literal rule, plus a label
    whose PRIMARY WordNet noun sense lies within ``k`` hypernym steps of any
    noun sense of a relation string, in either direction.  Needs ``nltk`` with
    the WordNet 3.0 corpus, imported only when this function runs.
`release_exclusions`
    The published per-relation list (``label-sets/neighbor-pruning/<set>.tsv``
    of the public release), for an exact replay without WordNet.
`explicit_exclusions`
    Any list of labels, or a ``{label: reason}`` mapping, you computed yourself.

The WordNet rule is a port of the original implementation, with the same tie
breaking, so on the same strings, labels and WordNet version it removes the
same labels.

Which strings a relation has decides the list.  `relation_strings` applies the
paper's choice to the subject rows of one relation under one or more models,
and `shared_wordnet_exclusions` runs the WordNet rule on them, so one list can
be shared by every model's build of that relation.  On the public release's
``relations/`` files it regenerates the published neighbor-pruning lists
exactly (``examples/rebuild_exclusions.py``).
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .errors import RelabelError

__all__ = [
    "Exclusions",
    "PruningError",
    "WORDNET_VERSION",
    "PAPER_K",
    "literal_exclusions",
    "wordnet_exclusions",
    "relation_strings",
    "shared_wordnet_exclusions",
    "release_exclusions",
    "explicit_exclusions",
]

#: The WordNet version the paper's rule is pinned to.
WORDNET_VERSION = "3.0"

#: The hypernym distance the paper used (rule "P4").
PAPER_K = 4

#: Release spellings of the four collision kinds.
_KIND = {
    "literal": "equal",
    "same_sense": "same_sense",
    "label_below": "label_is_hyponym",
    "label_above": "label_is_hypernym",
}


class PruningError(RelabelError):
    """The exclusion is ill-defined: bad input, wrong WordNet, unknown relation."""


@dataclass(frozen=True)
class Exclusions:
    """Labels to remove from a pool before the draw, with the reason for each.

    ``excluded`` maps a label to a JSON-ready dict saying why (for the WordNet
    rule: the hypernym distance ``d``, the relation ``string`` it collided with
    and the ``kind`` of collision).  ``rule`` describes the rule so a report can
    say how the list was made.
    """

    rule: Mapping[str, Any]
    excluded: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def labels(self) -> frozenset[str]:
        return frozenset(self.excluded)

    def as_report(self) -> dict:
        """JSON-ready: the rule and the excluded labels, sorted."""
        return {
            "rule": dict(self.rule),
            "excluded": sorted(self.excluded),
            "why": {k: dict(self.excluded[k]) for k in sorted(self.excluded)},
            "n_excluded": len(self.excluded),
        }


def _sha256_list(items: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()


def _strings(strings: Iterable[str]) -> tuple[str, ...]:
    out = tuple(sorted({str(s) for s in strings}))
    if not out:
        raise PruningError("no relation strings were given to prune against")
    return out


def _labels(labels: Iterable[str]) -> list[str]:
    out = [str(x) for x in labels]
    if len(set(out)) != len(out):
        raise PruningError("the label list contains duplicates")
    return out


def _literal_index(strs: Sequence[str]) -> dict[str, str]:
    """lower-cased string -> the first (sorted) string with that spelling."""
    literal: dict[str, str] = {}
    for s in strs:
        literal.setdefault(s.lower(), s)
    return literal


def literal_exclusions(labels: Iterable[str], strings: Iterable[str]) -> Exclusions:
    """Labels equal to a relation string, ignoring case.  No dependencies."""
    strs = _strings(strings)
    literal = _literal_index(strs)
    excluded = {
        label: {"d": 0, "string": literal[label.lower()], "kind": "equal"}
        for label in _labels(labels)
        if label.lower() in literal
    }
    return Exclusions(
        rule={"id": "literal", "k": 0, "reading": "strict",
              "literal": "case-insensitive equality with any relation string",
              "strings_sha256": _sha256_list(strs)},
        excluded=excluded,
    )


def _load_wordnet(nltk_data: str | None):
    try:
        import nltk
        from nltk.corpus import wordnet as wn
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise PruningError(
            "the WordNet rule needs nltk with the WordNet 3.0 corpus "
            "(pip install nltk; python -m nltk.downloader wordnet).  Use "
            "release_exclusions or literal_exclusions to avoid it."
        ) from exc
    if nltk_data:
        nltk.data.path.insert(0, nltk_data)
    return wn


def wordnet_exclusions(
    labels: Iterable[str],
    strings: Iterable[str],
    *,
    k: int = PAPER_K,
    wordnet=None,
    rule_id: str | None = None,
    nltk_data: str | None = None,
    require_version: str | None = WORDNET_VERSION,
) -> Exclusions:
    """The P(k) rule: literal equality, or WordNet distance at most `k`.

    A label is excluded when it equals a relation string (case-insensitive), or
    when its primary noun sense (the first sense ``synsets(label, "n")`` lists)
    is within `k` hypernym steps of any noun sense of a relation string, above
    or below it.  Hypernym edges include instance hypernyms.  Only a string
    WordNet lists as a whole counts (spaces become underscores); a multiword
    name is never reduced to its head word.  Ties go to the alphabetically
    first string.

    `wordnet` is an object with the ``nltk.corpus.wordnet`` interface
    (``synsets``, ``get_version``; synsets with ``hypernyms`` and
    ``instance_hypernyms``).  It defaults to nltk's, imported here and only
    here.  `require_version` refuses any other WordNet version (pass ``None``
    to allow one, and expect different labels).
    """
    if k < 0:
        raise PruningError(f"k must be >= 0, got {k}")
    wn = wordnet if wordnet is not None else _load_wordnet(nltk_data)
    version = str(wn.get_version())
    if require_version is not None and version != require_version:
        raise PruningError(
            f"WordNet {version} loaded; the rule is pinned to {require_version}"
        )
    strs = _strings(strings)
    literal = _literal_index(strs)

    senses_cache: dict[str, tuple] = {}
    up_cache: dict[Any, dict] = {}
    primary_cache: dict[str, Any] = {}

    def senses(s: str) -> tuple:
        if s not in senses_cache:
            senses_cache[s] = tuple(wn.synsets(re.sub(r"\s+", "_", s.strip()), "n"))
        return senses_cache[s]

    def up(syn) -> dict:
        """ancestor -> minimum hypernym steps (syn itself at 0)."""
        if syn not in up_cache:
            d, frontier, depth = {syn: 0}, [syn], 0
            while frontier:
                depth += 1
                nxt = []
                for x in frontier:
                    for h in list(x.hypernyms()) + list(x.instance_hypernyms()):
                        if h not in d:
                            d[h] = depth
                            nxt.append(h)
                frontier = nxt
            up_cache[syn] = d
        return up_cache[syn]

    def primary(label: str):
        if label not in primary_cache:
            ss = wn.synsets(label, "n")
            primary_cache[label] = ss[0] if ss else None
        return primary_cache[label]

    # `above`: every ancestor of a string sense (a label whose primary sense is
    # there sits ABOVE the string); `sense`: the string senses themselves (a
    # label with an ancestor there sits BELOW).  `strs` is sorted, so the first
    # string reaching a tie wins.
    above: dict[Any, tuple[int, str]] = {}
    sense: dict[Any, str] = {}
    for s in strs:
        for sig in senses(s):
            if sig not in sense:
                sense[sig] = s
            for x, d in up(sig).items():
                if x not in above or d < above[x][0]:
                    above[x] = (d, s)

    def nearest(label: str):
        if label.lower() in literal:
            return (0, literal[label.lower()], "literal")
        p = primary(label)
        if p is None:
            return None
        best = None
        if p in above:
            d, s = above[p]
            best = (d, s, "same_sense" if d == 0 else "label_above")
        for x, d in sorted(up(p).items(), key=lambda kv: (kv[1], sense.get(kv[0], ""))):
            if x in sense and (best is None or d < best[0]):
                best = (d, sense[x], "same_sense" if d == 0 else "label_below")
                break
        return best

    excluded = {}
    for label in _labels(labels):
        hit = nearest(label)
        if hit is not None and hit[0] <= k:
            excluded[label] = {"d": hit[0], "string": hit[1], "kind": _KIND[hit[2]]}
    return Exclusions(
        rule={
            "id": rule_id or f"P{k}", "k": k, "reading": "strict",
            "label_sense": "primary (first WordNet noun sense)",
            "string_senses": "every noun sense of the whole string (spaces -> underscores)",
            "edges": "hypernyms + instance_hypernyms, either direction",
            "literal": "case-insensitive equality with any relation string, at d=0",
            "wordnet_version": version,
            "strings_sha256": _sha256_list(strs),
        },
        excluded=excluded,
    )


#: Which strings `relation_strings` takes; recorded in the rule it feeds.
STRING_PROTOCOL = (
    "every subject (demonstrations included) and the effective answer of every "
    "fine-tuning or held-out row, united over all groups"
)

_ROLES = ("fine-tuning", "held-out", "demonstration")


def _groups(groups) -> list:
    if isinstance(groups, Mapping):
        groups = list(groups.values())
    elif isinstance(groups, (str, bytes)) or not isinstance(groups, Iterable):
        raise PruningError("groups must be a list (or {model: rows} mapping) of row groups")
    groups = list(groups)
    if not groups:
        raise PruningError("no row groups were given")
    return groups


def relation_strings(groups) -> list[str]:
    """One relation's strings for neighbor pruning, shared by all its models.

    `groups` holds one group per model (a list, or a ``{model: group}``
    mapping).  A group is a list of subject rows, or anything with a
    ``subjects`` attribute holding them (an `Experiment`, or a `generation.
    Relation` read from a release file).  Each row needs ``subject``, ``role``
    and its effective answer: ``answer`` next to ``pretrained_answer`` (the
    layout of the release's ``relations/`` files and of ``Experiment.subjects``),
    or ``effective_answer``.

    The strings are every subject, demonstrations included, plus the effective
    answer of every fine-tuning and held-out row, united over the groups.  An
    answer that only a demonstration has is left out.  This is how the
    published lists were made; `shared_wordnet_exclusions` applies the rule.
    """
    subjects: set[str] = set()
    answers: set[str] = set()
    for g, group in enumerate(_groups(groups)):
        rows = getattr(group, "subjects", group)
        if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
            raise PruningError(
                f"group {g} is not a list of rows; wrap a single model's rows in a list")
        n = 0
        for i, row in enumerate(rows):
            where = f"group {g} row {i}"
            if not isinstance(row, Mapping):
                raise PruningError(f"{where} is not a mapping: {row!r}")
            if row.get("role") not in _ROLES:
                raise PruningError(f"{where}: role {row.get('role')!r} is not one of {_ROLES}")
            if row.get("effective_answer") not in (None, ""):
                answer = row["effective_answer"]
            elif "pretrained_answer" in row:
                answer = row.get("answer")
            else:
                raise PruningError(
                    f"{where} has no effective answer: give 'answer' with "
                    f"'pretrained_answer' (release layout, Experiment.subjects) or "
                    f"'effective_answer'.  A pretrained answer alone is not enough: "
                    f"answers merged on a shared first token count once, by their "
                    f"class name; build_experiment computes it.")
            for what, value in (("subject", row.get("subject")), ("answer", answer)):
                if not isinstance(value, str) or not value.strip():
                    raise PruningError(f"{where}: blank or missing {what}")
            subjects.add(row["subject"])
            if row["role"] != "demonstration":
                answers.add(answer)
            n += 1
        if not n:
            raise PruningError(f"group {g} has no rows")
    return sorted(subjects | answers)


def shared_wordnet_exclusions(
    labels: Iterable[str],
    groups,
    *,
    k: int = PAPER_K,
    wordnet=None,
    rule_id: str | None = None,
    nltk_data: str | None = None,
    require_version: str | None = WORDNET_VERSION,
) -> Exclusions:
    """`wordnet_exclusions` over `relation_strings(groups)`: one list per relation.

    Give every model's rows of the relation, and pass the result to each
    model's ``build_experiment(..., exclusions=...)``, so all models lose the
    same labels.  With the release's ``relations/<model>/<relation>.tsv`` rows
    of all models, labels from ``label-sets/labels/<set>.txt`` and WordNet 3.0,
    this is the published ``neighbor-pruning/<set>.tsv`` list of the relation,
    label for label and reason for reason.
    """
    groups = _groups(groups)
    strs = relation_strings(groups)
    ex = wordnet_exclusions(labels, strs, k=k, wordnet=wordnet, rule_id=rule_id,
                            nltk_data=nltk_data, require_version=require_version)
    return Exclusions(
        rule={**ex.rule, "strings": STRING_PROTOCOL, "n_groups": len(groups),
              "n_strings": len(strs)},
        excluded=ex.excluded,
    )


def release_exclusions(path: Path | str, relation_id: str) -> Exclusions:
    """One relation's rows of a public-release ``neighbor-pruning/<set>.tsv``.

    The file has one row per removed label (columns ``relation_id``, ``label``,
    ``matched_string``, ``hypernym_steps``, ``kind``); a relation with no row
    loses nothing, so an unknown `relation_id` yields an empty exclusion rather
    than an error.  Check the id against the release's relation list yourself.
    """
    path = Path(path)
    raw = path.read_bytes()
    excluded: dict[str, dict] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        need = {"relation_id", "label", "matched_string", "hypernym_steps", "kind"}
        missing = need - set(reader.fieldnames or ())
        if missing:
            raise PruningError(f"{path}: missing column(s) {sorted(missing)}")
        for row in reader:
            if row["relation_id"] != relation_id:
                continue
            label = row["label"]
            if label in excluded:
                raise PruningError(f"{path}: label {label!r} listed twice for {relation_id}")
            excluded[label] = {"d": int(row["hypernym_steps"]),
                               "string": row["matched_string"], "kind": row["kind"]}
    return Exclusions(
        rule={"id": "release", "file": path.name,
              "sha256": hashlib.sha256(raw).hexdigest(), "relation_id": relation_id},
        excluded=excluded,
    )


def explicit_exclusions(
    labels: Iterable[str] | Mapping[str, Any], *, rule_id: str = "explicit"
) -> Exclusions:
    """Your own list: an iterable of labels or a ``{label: reason}`` mapping."""
    if isinstance(labels, Mapping):
        excluded = {str(k): (dict(v) if isinstance(v, Mapping) else {"reason": str(v)})
                    for k, v in labels.items()}
    else:
        if isinstance(labels, str):
            raise PruningError("pass a list of labels, not a single string")
        excluded = {label: {"reason": "explicit"} for label in _labels(labels)}
    return Exclusions(rule={"id": rule_id}, excluded=excluded)
