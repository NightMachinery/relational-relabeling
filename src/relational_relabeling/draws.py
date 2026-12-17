"""The seeded draws that decide which label each answer gets.

Every draw is a *keyed-hash shuffle*: the items are sorted by
``sha256(key + "\\x00" + item)``. With sha256 as a random oracle that is a
uniform random permutation, and unlike `random.shuffle` or NumPy generators it
depends on nothing but the strings, so it gives the same answer on every
interpreter and platform, forever. A prefix of the permutation is a uniform
draw without replacement, and the result does not depend on the input order.

Three draws build a new relation, and their hash keys are part of the archive's
semantics (they reproduce the published assignments), so they must not change:

* `choose_labels` picks the relation's label subset, keyed by
  ``"animals|<relation_slug>|<role_seed>"``. The word ``animals`` is historical
  (the first label set was animals) and is kept for every label set.
* `class_bijection` pairs the answer classes (sorted integer ids, the first
  token ids of the answers) with that subset, keyed by
  ``"bijection|<relation_slug>|<repeat>"``. A repeat changes the pairing and
  nothing else.
* `relabel_mapping` is NOT one of the archive's draws. It permutes an existing
  experiment's labels over its answers, keyed by
  ``"relabel|<relation_slug>|<seed>"``, and works without a tokenizer. Its
  separate key namespace means a relabel seed can never be mistaken for a
  published repeat.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence

from .errors import RelabelError

__all__ = [
    "keyed_shuffle",
    "choose_labels",
    "class_bijection",
    "relabel_mapping",
    "subset_key",
    "bijection_key",
    "relabel_key",
]


def subset_key(relation_slug: str, role_seed: int) -> str:
    """The hash key of `choose_labels`."""
    return f"animals|{relation_slug}|{role_seed}"


def bijection_key(relation_slug: str, repeat: int) -> str:
    """The hash key of `class_bijection`."""
    return f"bijection|{relation_slug}|{repeat}"


def relabel_key(relation_slug: str, seed: int) -> str:
    """The hash key of `relabel_mapping`."""
    return f"relabel|{relation_slug}|{seed}"


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RelabelError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


def _no_duplicates(items: Sequence[object], what: str) -> None:
    counts = Counter(items)
    dups = [x for x, k in counts.items() if k > 1]
    if dups:
        raise RelabelError(f"duplicate {what}: {dups[:5]!r}")


def keyed_shuffle(items: Sequence[str], key: str) -> list[str]:
    """A deterministic uniform permutation of `items` under `key`.

    Sorting by ``sha256(key + "\\x00" + item)``; ties (only possible for equal
    items) fall back to the item itself.
    """

    def sort_key(item: str) -> tuple[str, str]:
        blob = (key + "\x00" + item).encode("utf-8")
        return hashlib.sha256(blob).hexdigest(), item

    return sorted(items, key=sort_key)


def choose_labels(
    labels: Sequence[str], n: int, *, relation_slug: str, role_seed: int
) -> list[str]:
    """The relation's frozen label subset: `n` labels drawn without replacement.

    Keyed by ``(relation_slug, role_seed)`` and deliberately not by the repeat,
    so every repeat of a relation answers out of the same labels.
    """
    labels = list(labels)
    _no_duplicates(labels, "labels in the pool")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise RelabelError(f"cannot draw {n!r} labels")
    if n > len(labels):
        raise RelabelError(
            f"the relation needs {n} labels but the pool holds only {len(labels)}; "
            f"cap the number of answer classes upstream"
        )
    role_seed = _nonnegative_int(role_seed, "role_seed")
    return keyed_shuffle(labels, subset_key(relation_slug, role_seed))[:n]


def class_bijection(
    classes: Sequence[int],
    subset: Sequence[str],
    *,
    relation_slug: str,
    repeat: int,
) -> dict[int, str]:
    """``class id -> label``: a seeded permutation of the frozen subset.

    Keyed by ``(relation_slug, repeat)``. Classes are paired in ascending
    integer order, so the repeat moves only the pairing. Any nonnegative repeat
    is accepted; the archive published repeats 0, 1 and 2.
    """
    repeat = _nonnegative_int(repeat, "repeat")
    ids = []
    for c in classes:
        if isinstance(c, bool):
            raise RelabelError(f"class ids must be integers, got {c!r}")
        try:
            ids.append(int(c))
        except (TypeError, ValueError):
            raise RelabelError(f"class ids must be integers, got {c!r}") from None
    _no_duplicates(ids, "class ids")
    subset = list(subset)
    _no_duplicates(subset, "labels in the subset")
    if len(ids) != len(subset):
        raise RelabelError(
            f"{len(ids)} classes vs {len(subset)} labels: not a bijection"
        )
    permuted = keyed_shuffle(subset, bijection_key(relation_slug, repeat))
    return dict(zip(sorted(ids), permuted))


def relabel_mapping(
    mapping: Mapping[str, str], *, relation_slug: str, seed: int
) -> dict[str, str]:
    """A new ``answer -> label`` map over the same answers and the same labels.

    The labels of `mapping` (its fixed pool) are shuffled under
    ``relabel_key(relation_slug, seed)`` and paired with the answers in sorted
    order. The result depends only on the relation, the answer set, the label
    set and the seed, never on the order or the pairing of `mapping` itself.
    It is a uniform permutation, so it may leave some answers on their old
    label.
    """
    seed = _nonnegative_int(seed, "seed")
    labels = list(mapping.values())
    _no_duplicates(labels, "labels in the mapping")
    answers = sorted(mapping)
    permuted = keyed_shuffle(sorted(labels), relabel_key(relation_slug, seed))
    return dict(zip(answers, permuted))
