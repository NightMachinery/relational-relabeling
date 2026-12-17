"""The ``relabel`` command: list, show, export and verify experiments.

    relabel list ARTIFACTS [--model MODEL]
    relabel show ARTIFACTS --relation R --model M [--repeat N] [--label-set S] [--seed K]
    relabel export ARTIFACTS OUT --relation R --model M [...] [--seed K]
    relabel verify BUNDLE

Without ``--seed`` an experiment is a replay of the published assignment.
With ``--seed K`` it is a new randomized assignment: the same labels permuted
over the answers by `Experiment.relabel`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from . import __version__
from .errors import RelabelError


def _experiment(args: argparse.Namespace):
    from .artifacts import load_experiment

    exp = load_experiment(
        args.artifacts,
        relation=args.relation,
        model=args.model,
        repeat=args.repeat,
        label_set=args.label_set,
    )
    return exp if args.seed is None else exp.relabel(args.seed)


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _cmd_list(args: argparse.Namespace) -> None:
    from .artifacts import list_label_sets, list_models, list_relations

    if args.model is None:
        _print_json({"models": list_models(args.artifacts), "label_sets": list_label_sets(args.artifacts)})
    else:
        _print_json({"model": args.model, "relations": list_relations(args.artifacts, args.model)})


def _cmd_show(args: argparse.Namespace) -> None:
    exp = _experiment(args)
    out = exp.summary()
    out["templates"] = {
        "train": exp.train_templates,
        "eval": exp.eval_template,
        "source": exp.source_template,
    }
    out["examples"] = {s: exp.records(s)[: args.records] for s in ("train", "gate", "heldout")}
    _print_json(out)


def _cmd_export(args: argparse.Namespace) -> None:
    exp = _experiment(args)
    path = exp.save(args.out)
    kind = "replay" if exp.is_replay else "relabel"
    print(f"wrote {kind} bundle {path} ({exp.fingerprint[:12]})")


def _cmd_verify(args: argparse.Namespace) -> None:
    from .bundle import load_bundle

    exp = load_bundle(args.bundle)
    print(f"ok {args.bundle}: {exp!r} fingerprint {exp.fingerprint}")


def _add_selection(p: argparse.ArgumentParser) -> None:
    p.add_argument("--relation", required=True, help="relation id, e.g. company_hq")
    p.add_argument("--model", required=True, help="Hugging Face id or org__name slug")
    p.add_argument("--repeat", type=int, default=0, help="published repeat (default 0)")
    p.add_argument("--label-set", default=None, help="label set (default animal)")
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="draw a NEW randomized assignment with this seed instead of replaying",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="relabel", description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list models and label sets, or a model's relations")
    p.add_argument("artifacts", help="the artifacts_v1 directory")
    p.add_argument("--model", default=None)
    p.set_defaults(func=_cmd_list)

    p = sub.add_parser("show", help="print an experiment's summary and first records")
    p.add_argument("artifacts")
    _add_selection(p)
    p.add_argument("--records", type=int, default=2, help="records per split to print")
    p.set_defaults(func=_cmd_show)

    p = sub.add_parser("export", help="write an experiment as a portable bundle")
    p.add_argument("artifacts")
    p.add_argument("out", help="bundle directory to create; must not exist")
    _add_selection(p)
    p.set_defaults(func=_cmd_export)

    p = sub.add_parser("verify", help="verify a bundle's hashes and records")
    p.add_argument("bundle")
    p.set_defaults(func=_cmd_verify)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except RelabelError as exc:
        print(f"relabel: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
