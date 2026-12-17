"""Build label pools from WordNet and save each as labels.txt + pool.json.

WordNet only (needs ``pip install '.[wordnet]'`` and the WordNet corpus)::

    python examples/build_pools.py animal --out pools

writes ``pools/animal/labels.txt`` and ``pools/animal/pool.json``. Add rules
one at a time (``--deny``, ``--zipf-floor``, ``--tokenizer``, ``--token-rule``,
``--embeddings-model`` with ``--cosine-ceiling``, ``--contexts-from``), or
rebuild a published label set with every rule the paper used::

    HF_HUB_OFFLINE=1 python examples/build_pools.py animal act --paper \\
        --deny ldnoobw-en.txt --artifacts active-inert-facts/artifacts_v1 --out pools

``docs/pools.md`` explains each rule and the resources the paper mode needs.
Output directories are created, never overwritten.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from relational_relabeling import pools as P


def _pinned(spec: str) -> tuple[str, str]:
    model, sep, rev = spec.rpartition("@")
    if not sep or not model:
        raise argparse.ArgumentTypeError(f"{spec!r}: write MODEL_ID@COMMIT")
    return model, rev


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("categories", nargs="+", metavar="CATEGORY",
                    help="WordNet noun category, e.g. animal, act, artifact, or any noun (bird)")
    ap.add_argument("--out", required=True, type=Path,
                    help="parent directory; each pool goes to OUT/<category>/")
    ap.add_argument("--paper", action="store_true",
                    help="every rule of the published label sets (needs --deny and --artifacts)")
    g = ap.add_argument_group("WordNet")
    g.add_argument("--root", default="auto", help="root synset, e.g. animal.n.01 (default: auto)")
    g.add_argument("--lexfile", help="lexicographer file to enumerate (default: from the category)")
    g.add_argument("--source", choices=("lexfile", "hyponyms"), default="lexfile")
    g.add_argument("--no-leaves", action="store_true", help="skip the within-pool leaves rule")
    g.add_argument("--first-sense", choices=("hyponym", "lexfile", "none"), default="hyponym")
    g.add_argument("--nltk-data", help="directory holding corpora/wordnet")
    g = ap.add_argument_group("other rules")
    g.add_argument("--deny", type=Path, help="deny list, one entry per line")
    g.add_argument("--deny-sha256", help="refuse a deny list with other bytes")
    g.add_argument("--zipf-floor", type=float, help="minimum wordfreq Zipf frequency")
    g.add_argument("--tokenizer", type=_pinned, action="append", default=[],
                   metavar="MODEL@COMMIT", help="pinned tokenizer (repeatable)")
    g.add_argument("--token-rule", choices=("single_token", "joint_first_token"))
    g.add_argument("--single-token-under", metavar="MODEL")
    g.add_argument("--embeddings-model", type=_pinned, metavar="MODEL@COMMIT",
                   help="checkpoint whose output embedding rows the cosine rule reads")
    g.add_argument("--embeddings-tensor", default="lm_head.weight")
    g.add_argument("--cosine-ceiling", type=float)
    g.add_argument("--contexts-from", "--artifacts", dest="artifacts", type=Path,
                   help="public data release; its new-relation prompts drive the offset check")
    g.add_argument("--contexts-model", default=P.PAPER_POOL_MODEL)
    g.add_argument("--offset-tokenizer", type=_pinned, action="append", default=[],
                   metavar="MODEL@COMMIT", help="check offsets under this tokenizer (repeatable; "
                   "default: the --tokenizer list)")
    ap.add_argument("--expect-sha256", help="fail unless the (single) pool's labels.txt has this sha256")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.expect_sha256 and len(args.categories) != 1:
        sys.exit("--expect-sha256 needs exactly one category")
    clash = [c for c in args.categories if (args.out / c).exists()]
    if clash:
        sys.exit(f"refusing to overwrite: {[str(args.out / c) for c in clash]}")
    if args.paper and (args.deny is None or args.artifacts is None):
        sys.exit("--paper needs --deny (the pinned LDNOOBW English list) and --artifacts")

    loaded: dict[tuple[str, str], object] = {}

    def tokenizers(pairs):
        from relational_relabeling.generation import load_tokenizer

        out = []
        for model, rev in pairs:
            if (model, rev) not in loaded:
                loaded[(model, rev)] = load_tokenizer(model, rev)
            out.append(loaded[(model, rev)])
        return out

    for category in args.categories:
        if args.paper:
            cfg = P.paper_config(category)
            toks = tokenizers(cfg["tokenizers"].items())
            emb_model = (cfg["embeddings_model"], cfg["tokenizers"][cfg["embeddings_model"]])
            emb = P.EmbeddingRows.from_hf_cache(*emb_model, tokenizers([emb_model])[0],
                                                tensor=cfg["embeddings_tensor"])
            ctx = P.release_contexts(args.artifacts, **cfg["contexts"])
            kw = dict(root=cfg["root"], source=cfg["source"], leaves=cfg["leaves"],
                      first_sense=cfg["first_sense"], deny=args.deny,
                      deny_sha256=cfg["deny_sha256"], zipf_floor=cfg["zipf_floor"],
                      zipf_language=cfg["zipf_language"], zipf_wordlist=cfg["zipf_wordlist"],
                      tokenizers=toks, token_rule=cfg["token_rule"],
                      single_token_under=cfg["single_token_under"], embeddings=emb,
                      cosine_ceiling=cfg["cosine_ceiling"], contexts=ctx,
                      offset_tokenizers=tokenizers(cfg["offset_models"].items()))
        else:
            toks = tokenizers(args.tokenizer)
            emb = None
            if args.embeddings_model:
                emb = P.EmbeddingRows.from_hf_cache(*args.embeddings_model,
                                                    tokenizers([args.embeddings_model])[0],
                                                    tensor=args.embeddings_tensor)
            ctx = None
            if args.artifacts:
                word = None if category in ("animal", "noun.animal") else category
                ctx = P.release_contexts(args.artifacts, model=args.contexts_model,
                                         category_word=word)
            kw = dict(root=args.root, lexfile=args.lexfile, source=args.source,
                      leaves=not args.no_leaves,
                      first_sense=None if args.first_sense == "none" else args.first_sense,
                      deny=args.deny, deny_sha256=args.deny_sha256, zipf_floor=args.zipf_floor,
                      tokenizers=toks, token_rule=args.token_rule,
                      single_token_under=args.single_token_under, embeddings=emb,
                      cosine_ceiling=args.cosine_ceiling, contexts=ctx,
                      offset_tokenizers=tokenizers(args.offset_tokenizer) or None)
        pool = P.build_wordnet_pool(category, nltk_data=args.nltk_data, **kw)
        out = pool.save(args.out / category)
        print("\n".join(pool.summary_lines()))
        print(f"wrote {out / P.LABELS_FILE} and {out / P.REPORT_FILE}")
        if args.expect_sha256 and pool.sha256 != args.expect_sha256:
            print(f"MISMATCH: expected sha256 {args.expect_sha256}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
