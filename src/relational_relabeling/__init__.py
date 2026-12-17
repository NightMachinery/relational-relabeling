"""Relational relabeling: new relations built by relabeling a known one.

Replay a published experiment, or build and export your own::

    import relational_relabeling as rr

    exp = rr.load_experiment("artifacts_v1", relation="company_hq",
                             model="openbmb/MiniCPM5-2B-Base")
    exp.train[0]["prompt"], exp.train[0]["target"]
    fresh = exp.relabel(seed=7)        # a new randomized assignment
    fresh.save("bundles/company_hq-seed7")

The core (`core`, `draws`, `artifacts`, `bundle`) needs only the standard
library. `Relation` and `build_experiment` (new experiments from your own
relation data and a tokenizer) live in `relational_relabeling.generation` and
are imported on first use, so the optional ML dependencies they need are never
loaded by a replay. `build_wordnet_pool` and `LabelPool` (label pools built
from WordNet by fixed rules) live in `relational_relabeling.pools` and are
lazy in the same way.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .core import Experiment, render_experiment
from .draws import choose_labels, class_bijection, keyed_shuffle, relabel_mapping
from .errors import ArtifactError, BundleError, RelabelError

__version__ = "0.3.0"

#: Public names imported on first access: ``name -> submodule``.
_LAZY = {
    "load_experiment": "artifacts",
    "list_models": "artifacts",
    "list_relations": "artifacts",
    "load_bundle": "bundle",
    "save_bundle": "bundle",
    "Relation": "generation",
    "build_experiment": "generation",
    "LabelPool": "pools",
    "build_wordnet_pool": "pools",
}

__all__ = [
    "Experiment",
    "render_experiment",
    "keyed_shuffle",
    "choose_labels",
    "class_bijection",
    "relabel_mapping",
    "RelabelError",
    "ArtifactError",
    "BundleError",
    "__version__",
    *_LAZY,
]


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
