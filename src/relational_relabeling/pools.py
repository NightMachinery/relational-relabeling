"""Label pools built from WordNet by fixed rules.

A *label pool* is the list of words a new relation draws its labels from. This
module builds one from a WordNet 3.0 noun category with no human picking a
name: every candidate is enumerated, then passed through a fixed chain of
filters, and every word a filter removes is recorded with its reason.

The chain, in this order (each stage can be switched off, and a stage that is
off is recorded as skipped, never silently dropped):

``enumerate``
    Every lemma string of every synset in the category's lexicographer file
    (``noun.animal`` for ``animal``), kept if the raw lemma matches
    ``^[a-z]+$``, deduplicated and sorted. ``source="hyponyms"`` enumerates
    the root synset and its hyponyms instead.
``leaves``
    Drop a candidate that is a WordNet noun ancestor of another candidate in
    the same pool, so no draw can hold two labels where one subsumes the
    other. One pass is the fixed point (a word kept by the pass is an ancestor
    of no candidate, hence of no survivor).
``first_sense``
    ``"hyponym"``: keep a candidate whose first WordNet noun sense is the root
    synset or a hyponym of it. ``"lexfile"``: keep one whose first noun sense
    is filed in the category's lexicographer file.
``deny``
    Drop a candidate named by a supplied deny list (the paper used the
    LDNOOBW English list at a pinned commit; see `LDNOOBW`).
``zipf``
    Keep a candidate whose ``wordfreq`` Zipf frequency is at least a floor.
``token rule``
    Needs pinned tokenizers. Candidates are first ordered by how many distinct
    tokenizer vocabularies treat ``" " + word`` as one token (more first),
    then alphabetically, and scanned greedily in that order.
    ``"single_token"`` keeps a word that is one token under one tokenizer;
    ``"joint_first_token"`` keeps a word whose first token is not yet taken
    by a kept word under every tokenizer at once.
``cosine``
    Drop a word whose cosine to an already kept word exceeds a ceiling,
    between rows of an output embedding (``lm_head``) at the words' first
    tokens. Rows are read lazily from safetensors files; no model is loaded.
``offset``
    Drop a word that fails the in-context offset check under any of the given
    tokenizers: for every supplied prompt, ``tokenize(prompt)`` must be a token
    prefix of ``tokenize(prompt + " " + word)`` and the next token must be the
    word's isolated first token. Otherwise a trainer reading the label's first
    token reads the wrong position.

`build_wordnet_pool` runs the chain and returns a `LabelPool`; `paper_config`
returns the settings that rebuild the published label sets. Importing this
module imports nothing outside the standard library; ``nltk`` (WordNet),
``wordfreq``, ``transformers`` and ``numpy`` are imported by the stages that
need them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .errors import RelabelError

__all__ = [
    "PoolError",
    "LabelPool",
    "EmbeddingRows",
    "build_wordnet_pool",
    "resolve_root",
    "release_contexts",
    "paper_config",
    "load_pinned_tokenizers",
    "LDNOOBW",
    "PAPER_TOKENIZERS",
    "PAPER_OFFSET_MODELS",
    "PAPER_POOL_MODEL",
    "PAPER_ZIPF_FLOOR",
    "PAPER_COSINE_CEILING",
    "STAGES",
]

SCHEMA = "relational_relabeling/label-pool/1"
GENERATOR = "relational_relabeling.pools"
#: Bump on any change to what `build_wordnet_pool` produces for fixed inputs.
GENERATOR_VERSION = "1.0.0"

#: Stage names, in pipeline order.
STAGES = ("enumerate", "leaves", "first_sense", "deny", "zipf", "token_rule", "cosine", "offset")

WORD_PATTERN = r"^[a-z]+$"
TOPS = "noun.Tops"
LABELS_FILE = "labels.txt"
REPORT_FILE = "pool.json"

# ------------------------------------------------------------ paper settings --

#: The deny list the paper used: LDNOOBW English at a pinned commit. The list
#: is not distributed here; fetch it from ``url`` and pass the file as `deny`
#: with ``deny_sha256=LDNOOBW["sha256"]``.
LDNOOBW = {
    "name": "List of Dirty, Naughty, Obscene, and Otherwise Bad Words, English",
    "repository": "https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words",
    "commit": "4638b970cb8d9d82789564fcba1f4a1eb508ff1a",
    "path": "en",
    "url": ("https://raw.githubusercontent.com/LDNOOBW/"
            "List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/"
            "4638b970cb8d9d82789564fcba1f4a1eb508ff1a/en"),
    "sha256": "af851ecef1d5f212caba17339b12ac39cc2fef7d78c74876f67237644fcee8bd",
}

#: The twelve checkpoints whose tokenizers order the paper's candidates and
#: define its joint first-token rule (nine distinct vocabularies).
PAPER_TOKENIZERS = {
    "allenai/Olmo-3-1025-7B": "a81bae42db3975be1671e27b9c9a56da1a9f980f",
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "Qwen/Qwen3.8-27B": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    "Qwen/Qwen3.5-9B-Base": "68c46c4b3498877f3ef123c856ecfde50c39f404",
    "google/gemma-4-E2B": "d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f",
    "HuggingFaceTB/SmolLM3-3B-Base": "d78a42f79198603e614095753484a04c10c2b940",
    "openbmb/MiniCPM5-2B-Base": "96a57cd572a02506b4500f54427dca24970c1bac",
    "ai9stars/G9v3-3B": "d9553445ff92dbce667381954c9699fbcbc924f9",
    "ibm-granite/granite-4.2-3b": "e459acceac81e5fe67c07d9cfc72329a332e7eb1",
    "Nanbeige/Nanbeige4-3B-Base": "8eeb73458b8e0ae66f612ef32eca7b1e47f63f47",
    "microsoft/Phi-4-mini-instruct": "cfbefacb99257ffa30c83adab238a50856ac3083",
    "LiquidAI/LFM2.5-2.6B-Base": "c57bdaed1ef166fe3095dda07f4a5e789ad5321e",
}

#: The ten models the animal pool's joint offset check ran under (the
#: training roster when the check was added).
PAPER_OFFSET_MODELS = (
    "LiquidAI/LFM2.5-2.6B-Base", "openbmb/MiniCPM5-2B-Base", "ai9stars/G9v3-3B",
    "ibm-granite/granite-4.2-3b", "microsoft/Phi-4-mini-instruct",
    "Nanbeige/Nanbeige4-3B-Base", "google/gemma-4-E2B", "allenai/Olmo-3-1025-7B",
    "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-9B-Base",
)

#: The model whose tokenizer and ``lm_head`` the single-token and cosine rules use.
PAPER_POOL_MODEL = "openbmb/MiniCPM5-2B-Base"

#: The minimum Zipf frequency over the paper's earlier hand-curated animal
#: list (set by "egret"), used as the floor for every published pool.
PAPER_ZIPF_FLOOR = 2.32

#: The hand-curated list's largest first-token ``lm_head`` cosine
#: (mouse/rat, 0.44608), rounded down.
PAPER_COSINE_CEILING = 0.446


class PoolError(RelabelError):
    """The pool cannot be built as asked: bad input, missing resource, wrong version."""


# ---------------------------------------------------------------- utilities --


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_lines(items: Iterable[str]) -> str:
    return _sha256_bytes("".join(f"{x}\n" for x in items).encode("utf-8"))


def labels_text(labels: Sequence[str]) -> str:
    """The exact bytes of ``labels.txt``: one label per line, final newline."""
    return "".join(f"{x}\n" for x in labels)


def _version(package: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(package)
    except Exception:  # pragma: no cover - depends on the environment
        return None


def _load_wordnet(wordnet, nltk_data, require_version):
    if wordnet is None:
        try:
            import nltk
            from nltk.corpus import wordnet as wn
        except ImportError as exc:
            raise PoolError(
                "WordNet pools need nltk with the WordNet 3.0 corpus: "
                "pip install 'relational-relabeling[wordnet]' and "
                "python -m nltk.downloader wordnet"
            ) from exc
        if nltk_data:
            nltk.data.path.insert(0, str(nltk_data))
        wordnet = wn
    try:
        got = wordnet.get_version()
    except LookupError as exc:
        raise PoolError(
            "the WordNet corpus is not installed: python -m nltk.downloader wordnet "
            "(or pass nltk_data=<directory holding corpora/wordnet>)"
        ) from exc
    if require_version is not None and got != require_version:
        raise PoolError(f"WordNet {require_version} is required, found {got!r}")
    return wordnet


def _hypernym_closure(syn) -> set:
    return set(syn.closure(lambda s: s.hypernyms()))


# ---------------------------------------------------------- tokenizer input --


@dataclass(frozen=True)
class _Tok:
    tokenizer: Any
    id: str
    revision: str


_BRANCHES = {"", "main", "master", "head", "latest"}


def _as_tok(spec, where: str) -> _Tok:
    """A pinned tokenizer from a `generation.PinnedTokenizer` or a 3-tuple."""
    try:
        tok, tid, rev = spec
    except (TypeError, ValueError):
        raise PoolError(f"{where}: pass a PinnedTokenizer or a (tokenizer, id, revision) "
                        f"tuple, got {type(spec).__name__}") from None
    if not isinstance(tid, str) or not tid.strip():
        raise PoolError(f"{where}: tokenizer id is required")
    if not isinstance(rev, str) or rev.strip().lower() in _BRANCHES:
        raise PoolError(f"{where}: {tid} must be pinned to a fixed revision, got {rev!r}")
    return _Tok(tok, tid, rev)


def _encode_many(tok, texts: Sequence[str]) -> list[list[int]]:
    if not texts:
        return []
    out = tok(list(texts), add_special_tokens=False)["input_ids"]
    return [[int(i) for i in ids] for ids in out]


def _vocab_sha256(tok) -> str:
    vocab = sorted(tok.get_vocab().items())
    return _sha256_bytes(json.dumps(vocab, separators=(",", ":")).encode())


def load_pinned_tokenizers(revisions: Mapping[str, str], *, cache_dir: str | None = None,
                           local_files_only: bool = True) -> list:
    """Load ``{model_id: commit}`` as `generation.PinnedTokenizer` objects, in order."""
    from .generation import load_tokenizer

    return [load_tokenizer(m, r, cache_dir=cache_dir, local_files_only=local_files_only)
            for m, r in revisions.items()]


# --------------------------------------------------------------- embeddings --


_ST_DTYPES = {"F32": ("<f4", 4), "F16": ("<f2", 2), "BF16": ("<u2", 2), "F64": ("<f8", 8)}


def _shard_name(name, index) -> str:
    """A shard named by an index must be a plain file name beside the index."""
    if (not isinstance(name, str) or not name or name in (".", "..")
            or name != os.path.basename(name) or "/" in name or "\\" in name):
        raise PoolError(f"{index}: shard name {name!r} is not a plain file name")
    return name


class EmbeddingRows:
    """Rows of an output embedding matrix, indexed by token id.

    Bound to the tokenizer whose token ids index it, because the cosine rule
    compares the rows of each word's first token under that tokenizer. Build
    one with `from_safetensors` (reads only the requested rows from disk, so a
    model is never loaded), `from_hf_cache`, or `from_matrix` (any 2-D array or
    ``{token_id: vector}`` mapping you computed yourself).
    """

    def __init__(self, rows: Callable[[Sequence[int]], Any], tokenizer, *,
                 source: Mapping[str, Any]):
        self._rows = rows
        self.tokenizer = tokenizer
        self.source = dict(source)

    def rows(self, ids: Sequence[int]):
        """A float32 ``numpy`` array, one row per id, in order."""
        import numpy as np

        out = np.asarray(self._rows([int(i) for i in ids]), dtype=np.float32)
        if out.ndim != 2 or out.shape[0] != len(ids):
            raise PoolError(f"embedding rows: expected {len(ids)} rows, got shape {out.shape}")
        return out

    @classmethod
    def from_matrix(cls, matrix, tokenizer, *, name: str = "user-supplied") -> "EmbeddingRows":
        import numpy as np

        if isinstance(matrix, Mapping):
            table = {int(k): np.asarray(v, dtype=np.float32) for k, v in matrix.items()}

            def rows(ids):
                missing = [i for i in ids if i not in table]
                if missing:
                    raise PoolError(f"embedding rows missing for token ids {missing[:10]}")
                return np.stack([table[i] for i in ids]) if ids else np.zeros((0, 0), np.float32)
        else:
            arr = np.asarray(matrix, dtype=np.float32)

            def rows(ids):
                return arr[np.asarray(ids, dtype=np.int64)]
        return cls(rows, tokenizer, source={"kind": "matrix", "name": name})

    @classmethod
    def from_safetensors(cls, path: str | os.PathLike, tokenizer, *,
                         tensor: str = "lm_head.weight") -> "EmbeddingRows":
        """Rows of `tensor` from a ``.safetensors`` file, a sharded index
        (``*.safetensors.index.json``) or a directory holding either.

        Only the header and the requested rows are read. F32, F16 and BF16
        tensors are converted to float32 exactly (bfloat16 is a truncated
        float32, so the conversion loses nothing).
        """
        p = Path(path)
        if p.is_dir():
            index = p / "model.safetensors.index.json"
            single = p / "model.safetensors"
            p = index if index.is_file() else single
        if not p.is_file():
            raise PoolError(f"{path}: no safetensors file found")
        if p.name.endswith(".index.json"):
            weight_map = json.loads(p.read_text(encoding="utf-8"))["weight_map"]
            if tensor not in weight_map:
                raise PoolError(f"{p}: no tensor {tensor!r}; tied embeddings may need "
                                f"tensor='model.embed_tokens.weight'")
            p = p.parent / _shard_name(weight_map[tensor], p)
        file_size = p.stat().st_size
        with open(p, "rb") as fh:
            head = fh.read(8)
            if len(head) != 8:
                raise PoolError(f"{p}: not a safetensors file (shorter than 8 bytes)")
            (n,) = struct.unpack("<Q", head)
            if n > file_size - 8 or n > 100_000_000:
                raise PoolError(f"{p}: header length {n} does not fit the file ({file_size} bytes)")
            try:
                header = json.loads(fh.read(n))
            except ValueError as exc:
                raise PoolError(f"{p}: unreadable safetensors header") from exc
        if not isinstance(header, dict):
            raise PoolError(f"{p}: unreadable safetensors header")
        if tensor not in header:
            names = sorted(k for k in header if k.endswith("weight") and ("head" in k or "embed" in k))
            raise PoolError(f"{p}: no tensor {tensor!r} (candidates: {names}); tied "
                            f"embeddings may need tensor='model.embed_tokens.weight'")
        meta = header[tensor]
        if meta["dtype"] not in _ST_DTYPES or len(meta["shape"]) != 2:
            raise PoolError(f"{p}: {tensor} is {meta['dtype']} {meta['shape']}; "
                            f"a 2-D F32/F16/BF16/F64 tensor is required")
        code, size = _ST_DTYPES[meta["dtype"]]
        n_rows, n_cols = (int(x) for x in meta["shape"])
        begin, end = (int(x) for x in meta["data_offsets"])
        if (n_rows <= 0 or n_cols <= 0 or begin < 0
                or end - begin != n_rows * n_cols * size or 8 + n + end > file_size):
            raise PoolError(f"{p}: {tensor} offsets {meta['data_offsets']} do not match its "
                            f"shape {meta['shape']} {meta['dtype']} or the file size")
        base = 8 + n + begin
        row_bytes = n_cols * size
        bf16 = meta["dtype"] == "BF16"
        file_path = str(p)

        def rows(ids):
            import numpy as np

            out = np.empty((len(ids), n_cols), dtype=np.float32)
            with open(file_path, "rb") as f:
                for k, i in enumerate(ids):
                    if not 0 <= i < n_rows:
                        raise PoolError(f"token id {i} outside {tensor} ({n_rows} rows)")
                    f.seek(base + i * row_bytes)
                    raw = np.frombuffer(f.read(row_bytes), dtype=code)
                    if bf16:
                        out[k] = (raw.astype(np.uint32) << 16).view(np.float32)
                    else:
                        out[k] = raw.astype(np.float32)
            return out

        return cls(rows, tokenizer, source={
            "kind": "safetensors", "file": p.name, "tensor": tensor,
            "dtype": meta["dtype"], "shape": [n_rows, n_cols]})

    @classmethod
    def from_hf_cache(cls, model_id: str, revision: str, tokenizer, *,
                      tensor: str = "lm_head.weight", cache_dir: str | None = None,
                      local_files_only: bool = True) -> "EmbeddingRows":
        """`from_safetensors` on a Hugging Face checkpoint pinned to a commit."""
        from huggingface_hub import hf_hub_download

        def fetch(name):
            return hf_hub_download(model_id, name, revision=revision, cache_dir=cache_dir,
                                   local_files_only=local_files_only)

        try:
            index = Path(fetch("model.safetensors.index.json"))
            shard = json.loads(index.read_text(encoding="utf-8"))["weight_map"].get(tensor)
            if shard is None:
                raise PoolError(f"{model_id}: no tensor {tensor!r} in the index")
            path = Path(fetch(_shard_name(shard, index)))
        except PoolError:
            raise
        except Exception:
            path = Path(fetch("model.safetensors"))
        out = cls.from_safetensors(path, tokenizer, tensor=tensor)
        out.source.update(model=model_id, revision=revision)
        return out


# ------------------------------------------------------------------ results --


@dataclass(frozen=True)
class LabelPool:
    """A label pool: the labels in pipeline order plus the full build report.

    ``report`` records the configuration, the versions and hashes of every
    external resource, and for each stage its input and output sizes and every
    word it removed with the reason.
    """

    labels: tuple[str, ...]
    report: dict = field(default_factory=dict, compare=False)

    @property
    def sha256(self) -> str:
        """sha256 of ``labels.txt`` (one label per line, final newline)."""
        return _sha256_bytes(labels_text(self.labels).encode("utf-8"))

    def __len__(self) -> int:
        return len(self.labels)

    def __iter__(self):
        return iter(self.labels)

    def summary_lines(self) -> list[str]:
        r = self.report
        lines = [f"{r.get('category')}: {len(self.labels)} labels, sha256 {self.sha256}"]
        if r.get("root"):
            lines.append(f"root {r['root']['synset']} ({r['root']['lexname']})")
        for st in r.get("stages", []):
            if st.get("skipped"):
                lines.append(f"  {st['stage']:<12} skipped ({st['skipped']})")
            else:
                n_in = "" if st["n_in"] is None else st["n_in"]
                lines.append(f"  {st['stage']:<12} {n_in:>6} -> {st['n_out']:<6} {st['rule']}")
        return lines

    def save(self, out_dir: str | os.PathLike) -> Path:
        """Write ``labels.txt`` and ``pool.json`` into a NEW directory.

        Refuses an existing path, and writes into a temporary sibling that is
        renamed into place, so a failed or interrupted save leaves nothing.
        The directory is private to the user (mode 0700).
        """
        out = Path(out_dir)
        if out.exists() or out.is_symlink():
            raise PoolError(f"{out} already exists; pools are written create-only")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
        try:
            # Bytes, not text mode: UTF-8 with LF on every platform, so the
            # sha256 of labels.txt is the same everywhere.
            (tmp / LABELS_FILE).write_bytes(labels_text(self.labels).encode("utf-8"))
            report = dict(self.report, labels_sha256=self.sha256, n_labels=len(self.labels))
            (tmp / REPORT_FILE).write_bytes(
                (json.dumps(report, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
            os.rename(tmp, out)
        except BaseException:
            for f in tmp.iterdir():
                f.unlink()
            tmp.rmdir()
            raise
        return out

    @classmethod
    def load(cls, path: str | os.PathLike) -> "LabelPool":
        """Read a saved pool and check ``labels.txt`` against its report."""
        p = Path(path)
        text = (p / LABELS_FILE).read_bytes().decode("utf-8")
        labels = tuple(x for x in text.splitlines() if x)
        report = json.loads((p / REPORT_FILE).read_bytes().decode("utf-8"))
        if not isinstance(report, dict):
            raise PoolError(f"{p}: {REPORT_FILE} is not a JSON object")
        pool = cls(labels, report)
        digest, n = report.get("labels_sha256"), report.get("n_labels")
        if not isinstance(digest, str) or not digest:
            raise PoolError(f"{p}: {REPORT_FILE} records no labels_sha256")
        if isinstance(n, bool) or not isinstance(n, int):
            raise PoolError(f"{p}: {REPORT_FILE} records no integer n_labels")
        if text != labels_text(labels) or digest != pool.sha256:
            raise PoolError(f"{p}: labels.txt does not match the sha256 in {REPORT_FILE}")
        if n != len(labels):
            raise PoolError(f"{p}: labels.txt has {len(labels)} labels, {REPORT_FILE} says {n}")
        return pool


# ---------------------------------------------------------------- the rules --


def resolve_root(category: str, *, lexfile: str | None = None, wordnet=None,
                 nltk_data: str | None = None):
    """The root synset of a category word, as the paper resolved it.

    For a lexicographer-file category (``animal`` for ``noun.animal``): the
    first noun sense of the word filed in ``noun.Tops`` (WordNet's unique
    beginners, where head concepts such as ``animal.n.01`` live), else the
    first filed in the category's own file. For any other word: its first
    noun sense. Returns ``None`` when nothing qualifies.
    """
    wn = _load_wordnet(wordnet, nltk_data, None)
    word, lex = _split_category(category, lexfile, wn)
    senses = wn.synsets(word, "n")
    if lex is not None and lex == f"noun.{word}":
        for want in (TOPS, lex):
            for s in senses:
                if s.lexname() == want:
                    return s
        return None
    return senses[0] if senses else None


def _noun_lexfiles(wn) -> set[str]:
    return {s.lexname() for s in wn.all_synsets("n")}


def _split_category(category: str, lexfile: str | None, wn) -> tuple[str, str | None]:
    if not isinstance(category, str) or not category.strip():
        raise PoolError("category must be a non-empty word such as 'animal'")
    category = category.strip()
    word = category[len("noun."):] if category.startswith("noun.") else category
    if lexfile is None and f"noun.{word}" in _noun_lexfiles(wn):
        lexfile = f"noun.{word}"
    return word, lexfile


def _enumerate(wn, source, lexfile, root, pattern):
    rx = re.compile(pattern)
    raw = set()
    if source == "lexfile":
        for syn in wn.all_synsets("n"):
            if syn.lexname() == lexfile:
                raw.update(lem.name() for lem in syn.lemmas())
    else:
        for syn in {root} | set(root.closure(lambda s: s.hyponyms())):
            raw.update(lem.name() for lem in syn.lemmas())
    return sorted(w for w in raw if rx.match(w))


def _leaves(wn, words):
    """Drop every word that is a noun ancestor of another word in the list.

    Word i is dropped when one of its noun synsets lies in the hypernym
    closure of a noun synset of another word j (``wn.synsets`` applies
    WordNet's morphology, as the paper's build did).
    """
    own: dict[Any, list[int]] = {}
    for i, w in enumerate(words):
        for syn in wn.synsets(w, "n"):
            own.setdefault(syn, []).append(i)
    cause: dict[int, str] = {}
    for j, w in enumerate(words):
        acc = set()
        for syn in wn.synsets(w, "n"):
            acc.update(_hypernym_closure(syn))
        for a in acc:
            for i in own.get(a, ()):
                if i != j and i not in cause:
                    cause[i] = w
    kept = [w for i, w in enumerate(words) if i not in cause]
    dropped = [{"label": words[i], "ancestor_of": cause[i]} for i in sorted(cause)]
    return kept, dropped


def _greedy_first_token(order, toks, first):
    """Keep a word only if its first token is unseen under every tokenizer."""
    seen = {t.id: {} for t in toks}
    kept, dropped = [], []
    for w in order:
        clash = [(t.id, seen[t.id][first[t.id][w]]) for t in toks if first[t.id][w] in seen[t.id]]
        if clash:
            dropped.append({"label": w, "kept": clash[0][1],
                            "n_tokenizers_colliding": len(clash),
                            "tokenizers": sorted(tid for tid, _ in clash)})
            continue
        for t in toks:
            seen[t.id][first[t.id][w]] = w
        kept.append(w)
    return kept, dropped


def _cosine_filter(words, emb: EmbeddingRows, first_ids, ceiling):
    import numpy as np

    if not words:
        return [], []
    rows = emb.rows([first_ids[w] for w in words])
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.all(norms > 0):
        raise PoolError("an embedding row has zero norm; cosine is undefined")
    rows = rows / norms
    sims_all = rows @ rows.T
    kept, dropped = [], []
    for i in range(len(words)):
        if kept:
            sims = sims_all[i, kept]
            j = int(np.argmax(sims))
            if float(sims[j]) > ceiling:
                dropped.append({"label": words[i], "kept": words[kept[j]],
                                "cosine": round(float(sims[j]), 4)})
                continue
        kept.append(i)
    return [words[i] for i in kept], dropped


def _offset_failures(tok, words, contexts, first):
    """``{word: n contexts failing}`` plus one example reason per word."""
    fails: dict[str, int] = {}
    example: dict[str, str] = {}
    for prompt in contexts:
        pids = [int(i) for i in tok(prompt)["input_ids"]]
        texts = [prompt + " " + w for w in words]
        enc = tok(texts, return_offsets_mapping=True)
        start = len(prompt) + 1
        for w, ids, offs in zip(words, enc["input_ids"], enc["offset_mapping"]):
            end = start + len(w)
            hits = [k for k, (a, b) in enumerate(offs) if a < end and b > start and b > a]
            reason = None
            if not hits:
                reason = "no token covers the label"
            else:
                a = hits[0]
                if a != len(pids) or [int(x) for x in ids[:a]] != pids:
                    reason = (f"the prompt is not a token prefix of prompt + label "
                              f"({len(pids)} prompt tokens, label starts at token {a})")
                elif int(ids[a]) != first[w]:
                    reason = f"in-context first token {int(ids[a])}, isolated {first[w]}"
            if reason:
                fails[w] = fails.get(w, 0) + 1
                example.setdefault(w, f"{prompt!r}: {reason}")
    return fails, example


# ---------------------------------------------------------------- the build --


def build_wordnet_pool(
    category: str,
    *,
    root: str | None = "auto",
    lexfile: str | None = None,
    source: str = "lexfile",
    pattern: str = WORD_PATTERN,
    leaves: bool = True,
    first_sense: str | None = "hyponym",
    deny: str | os.PathLike | Iterable[str] | None = None,
    deny_sha256: str | None = None,
    zipf_floor: float | None = None,
    frequency: Callable[[str], float] | None = None,
    zipf_language: str = "en",
    zipf_wordlist: str = "large",
    tokenizers: Sequence = (),
    token_rule: str | None = None,
    single_token_under: str | None = None,
    embeddings: EmbeddingRows | None = None,
    cosine_ceiling: float | None = None,
    contexts: Sequence[str] | None = None,
    offset_tokenizers: Sequence | None = None,
    wordnet=None,
    nltk_data: str | os.PathLike | None = None,
    require_wordnet: str | None = "3.0",
) -> LabelPool:
    """Build a label pool for a WordNet noun category.

    The defaults give the WordNet-only pool: candidates from the category's
    lexicographer file, within-pool leaves, first sense under the root. Every
    other stage runs when its input is given and is recorded as skipped
    otherwise. Asking for a stage without its input (`cosine_ceiling` without
    `embeddings`, `token_rule` without `tokenizers`, ...) raises `PoolError`.

    category
        A word such as ``"animal"`` (or ``"noun.animal"``). For a word that
        names a noun lexicographer file, candidates come from that file and
        the root is resolved as in the paper (`resolve_root`). For any other
        word (``"bird"``), the root is its first noun sense and candidates
        come from the root's lexicographer file (or from the root's hyponyms
        with ``source="hyponyms"``).
    root
        ``"auto"``, a synset name (``"animal.n.01"``), or ``None`` (only with
        ``first_sense`` other than ``"hyponym"``).
    first_sense
        ``"hyponym"`` (the paper), ``"lexfile"`` or ``None``.
    deny, deny_sha256
        A file path (one entry per line) or an iterable of words; entries are
        stripped and lowercased. `deny_sha256` checks the file's bytes.
    zipf_floor, frequency
        Keep words whose ``wordfreq.zipf_frequency(word, zipf_language,
        wordlist=zipf_wordlist)`` is at least the floor. `frequency` replaces
        wordfreq with your own function.
    tokenizers, token_rule, single_token_under
        Pinned tokenizers (`generation.PinnedTokenizer` or ``(tokenizer, id,
        revision)``). With tokenizers, candidates are scanned in the order
        described in the module docstring. `token_rule` is
        ``"single_token"`` (under `single_token_under`, by id, or the only
        tokenizer) or ``"joint_first_token"`` (under every tokenizer).
    embeddings, cosine_ceiling
        `EmbeddingRows` and the largest cosine allowed between two kept words.
    contexts, offset_tokenizers
        Prompts the label follows after one space (see `release_contexts`)
        and the tokenizers to check them under (default: the token rule's).
    """
    wn = _load_wordnet(wordnet, nltk_data, require_wordnet)
    if source not in ("lexfile", "hyponyms"):
        raise PoolError(f"source must be 'lexfile' or 'hyponyms', got {source!r}")
    if first_sense not in ("hyponym", "lexfile", None):
        raise PoolError(f"first_sense must be 'hyponym', 'lexfile' or None, got {first_sense!r}")
    if token_rule not in ("single_token", "joint_first_token", None):
        raise PoolError(f"token_rule must be 'single_token', 'joint_first_token' or None, "
                        f"got {token_rule!r}")

    word, lex = _split_category(category, lexfile, wn)
    root_syn = None
    if root == "auto":
        root_syn = resolve_root(word, lexfile=lex, wordnet=wn)
        if root_syn is None and (first_sense == "hyponym" or source == "hyponyms" or lex is None):
            raise PoolError(
                f"{category!r}: no root synset (no noun sense of {word!r} in {TOPS} or "
                f"{lex or 'its own lexicographer file'}); pass root='<synset>'")
    elif root is not None:
        try:
            root_syn = wn.synset(root)
        except Exception as exc:
            raise PoolError(f"root {root!r} is not a WordNet synset") from exc
        if root_syn.pos() != "n":
            raise PoolError(f"root {root!r} is not a noun synset")
    if root_syn is None and (first_sense == "hyponym" or source == "hyponyms"):
        raise PoolError("first_sense='hyponym' and source='hyponyms' need a root synset")
    if lex is None:
        lex = root_syn.lexname()
    if lex not in _noun_lexfiles(wn):
        raise PoolError(f"{lex!r} is not a WordNet noun lexicographer file")

    toks = [_as_tok(t, "tokenizers") for t in tokenizers]
    ids_seen = [t.id for t in toks]
    if len(set(ids_seen)) != len(ids_seen):
        raise PoolError("tokenizers: each tokenizer id may appear once")
    by_id = {t.id: t for t in toks}
    if token_rule and not toks:
        raise PoolError(f"token_rule={token_rule!r} needs tokenizers")
    single = None
    if token_rule == "single_token":
        if single_token_under is None:
            if len(toks) != 1:
                raise PoolError("token_rule='single_token' with several tokenizers needs "
                                "single_token_under=<tokenizer id>")
            single_token_under = toks[0].id
        if single_token_under not in by_id:
            raise PoolError(f"single_token_under={single_token_under!r} is not among the tokenizers")
        single = by_id[single_token_under]
    elif single_token_under is not None:
        raise PoolError("single_token_under applies only to token_rule='single_token'")
    if (cosine_ceiling is None) != (embeddings is None):
        raise PoolError("the cosine rule needs both embeddings and cosine_ceiling")
    if embeddings is not None:
        emb_tok = _as_tok(embeddings.tokenizer, "embeddings.tokenizer")
    if contexts is not None:
        contexts = [str(c) for c in contexts]
        if not contexts:
            raise PoolError("contexts is empty; pass None to skip the offset check")
        off_toks = [_as_tok(t, "offset_tokenizers") for t in offset_tokenizers] \
            if offset_tokenizers is not None else toks
        if not off_toks:
            raise PoolError("the offset check needs offset_tokenizers (or tokenizers)")
    elif offset_tokenizers is not None:
        raise PoolError("offset_tokenizers needs contexts")
    if zipf_floor is None and frequency is not None:
        raise PoolError("frequency is used only with zipf_floor")

    stages: list[dict] = []
    resources: dict[str, Any] = {
        "wordnet": {"version": wn.get_version(), "nltk": _version("nltk")}}

    def record(stage, rule, before, after, dropped=None, **extra):
        stages.append({"stage": stage, "rule": rule, "n_in": len(before), "n_out": len(after),
                       "dropped": dropped or [], **extra})

    def skip(stage, why):
        stages.append({"stage": stage, "skipped": why})

    # enumerate
    words = _enumerate(wn, source, lex, root_syn, pattern)
    stages.append({"stage": "enumerate",
                   "rule": (f"lemma strings of the synsets in {lex}" if source == "lexfile" else
                            f"lemma strings of {root_syn.name()} and its hyponyms")
                   + f", raw name matching {pattern}, deduplicated, sorted",
                   "n_in": None, "n_out": len(words), "candidates": list(words)})

    # leaves
    if leaves:
        kept, dropped = _leaves(wn, words)
        record("leaves", "drop a candidate that is a WordNet noun ancestor of another candidate",
               words, kept, dropped)
        words = kept
    else:
        skip("leaves", "leaves=False")

    # first sense
    if first_sense is None:
        skip("first_sense", "first_sense=None")
    else:
        kept, dropped = [], []
        root_name = root_syn.name() if root_syn is not None else None
        for w in words:
            senses = wn.synsets(w, "n")
            prim = senses[0] if senses else None
            if prim is None:
                ok = False
            elif first_sense == "hyponym":
                ok = prim == root_syn or root_syn in _hypernym_closure(prim)
            else:
                ok = prim.lexname() == lex
            if ok:
                kept.append(w)
            else:
                dropped.append({"label": w, "first_sense": prim.name() if prim else None,
                                "lexname": prim.lexname() if prim else None})
        rule = (f"first noun sense is {root_name} or a hyponym of it" if first_sense == "hyponym"
                else f"first noun sense is filed in {lex}")
        record("first_sense", rule, words, kept, dropped)
        words = kept

    # deny list
    if deny is None:
        skip("deny", "no deny list given")
    else:
        if isinstance(deny, (str, os.PathLike)):
            data = Path(deny).read_bytes()
            sha = _sha256_bytes(data)
            if deny_sha256 is not None and sha != deny_sha256:
                raise PoolError(f"deny list {deny}: sha256 {sha}, expected {deny_sha256}")
            entries = data.decode("utf-8").splitlines()
            resources["deny_list"] = {"file": Path(deny).name, "sha256": sha}
        else:
            if deny_sha256 is not None:
                raise PoolError("deny_sha256 checks a file; pass the deny list as a path")
            entries = list(deny)
            resources["deny_list"] = {"file": None}
        denied = {str(x).strip().lower() for x in entries if str(x).strip()}
        resources["deny_list"].update(n_entries=len(denied),
                                      entries_sha256=_sha256_lines(sorted(denied)))
        kept = [w for w in words if w not in denied]
        record("deny", "drop a candidate named by the deny list", words, kept,
               [{"label": w} for w in words if w in denied])
        words = kept

    # frequency floor
    if zipf_floor is None:
        skip("zipf", "no zipf_floor given")
    else:
        if frequency is None:
            try:
                from wordfreq import zipf_frequency
            except ImportError as exc:
                raise PoolError("the frequency floor needs wordfreq: pip install "
                                "'relational-relabeling[wordnet-full]'") from exc

            def frequency(w):
                return zipf_frequency(w, zipf_language, wordlist=zipf_wordlist)
            resources["wordfreq"] = {"version": _version("wordfreq"), "language": zipf_language,
                                     "wordlist": zipf_wordlist}
        else:
            resources["wordfreq"] = {"version": None, "custom_function": True}
        z = {w: float(frequency(w)) for w in words}
        kept = [w for w in words if z[w] >= zipf_floor]
        record("zipf", f"Zipf frequency at least {zipf_floor}", words, kept,
               [{"label": w, "zipf": z[w]} for w in words if z[w] < zipf_floor],
               floor=zipf_floor)
        words = kept

    # tokenizers: order, then the token rule
    first: dict[str, dict[str, int]] = {}
    n_ids: dict[str, dict[str, int]] = {}

    def encode(t: _Tok, ws):
        need = [w for w in ws if w not in first.setdefault(t.id, {})]
        for w, ids in zip(need, _encode_many(t.tokenizer, [" " + w for w in need])):
            if not ids:
                raise PoolError(f"{t.id}: ' {w}' encodes to no token")
            first[t.id][w] = ids[0]
            n_ids.setdefault(t.id, {})[w] = len(ids)

    if toks:
        families: dict[str, list[str]] = {}
        tok_info = []
        for t in toks:
            vsha = _vocab_sha256(t.tokenizer)
            families.setdefault(vsha, []).append(t.id)
            tok_info.append({"id": t.id, "revision": t.revision, "vocab_sha256": vsha})
            encode(t, words)
        resources["tokenizers"] = tok_info
        reps = [by_id[ms[0]] for ms in families.values()]
        q = {w: sum(1 for r in reps if n_ids[r.id][w] == 1) for w in words}
        words = sorted(words, key=lambda w: (-q[w], w))
        order_note = (f"scan order: number of the {len(reps)} distinct vocabularies "
                      f"(first listed tokenizer of each) in which ' word' is one token, "
                      f"descending, then alphabetical")
    else:
        q = {}
        order_note = "scan order: alphabetical (no tokenizers given)"

    if token_rule is None:
        skip("token_rule", "no token_rule given" + ("; " + order_note if toks else ""))
    elif token_rule == "single_token":
        ones = [w for w in words if n_ids[single.id][w] == 1]
        kept, collisions = _greedy_first_token(ones, [single], first)
        dropped = [{"label": w, "n_tokens": n_ids[single.id][w]}
                   for w in words if n_ids[single.id][w] != 1] + collisions
        record("token_rule", f"' word' is one token under {single.id}, first tokens distinct; "
               + order_note, words, kept, dropped, tokenizer=single.id)
        words = kept
    else:
        kept, dropped = _greedy_first_token(words, toks, first)
        record("token_rule", "first token of ' word' not taken by a kept word under every "
               "tokenizer; " + order_note, words, kept, dropped,
               tokenizers=[t.id for t in toks])
        words = kept

    # cosine
    if embeddings is None:
        skip("cosine", "no embeddings given")
    else:
        encode(emb_tok, words)
        kept, dropped = _cosine_filter(words, embeddings, first[emb_tok.id], cosine_ceiling)
        resources["embeddings"] = dict(embeddings.source, tokenizer=emb_tok.id,
                                       tokenizer_revision=emb_tok.revision)
        record("cosine", f"drop a word whose first-token embedding cosine to a kept word "
               f"exceeds {cosine_ceiling}", words, kept, dropped, ceiling=cosine_ceiling)
        words = kept

    # offset
    if contexts is None:
        skip("offset", "no contexts given")
    else:
        bad: dict[str, dict] = {}
        for t in off_toks:
            encode(t, words)
            fails, example = _offset_failures(t.tokenizer, words, contexts, first[t.id])
            for w, n in fails.items():
                entry = bad.setdefault(w, {"label": w, "fails_under": {}, "example": example[w]})
                entry["fails_under"][t.id] = n
        kept = [w for w in words if w not in bad]
        resources["contexts"] = {"n": len(contexts), "sha256": _sha256_lines(contexts)}
        resources["offset_tokenizers"] = [{"id": t.id, "revision": t.revision} for t in off_toks]
        record("offset", "drop a word whose first token is not read right after some prompt "
               "under some tokenizer", words, kept, [bad[w] for w in words if w in bad],
               tokenizers=[t.id for t in off_toks], n_contexts=len(contexts))
        words = kept

    report = {
        "schema": SCHEMA,
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "category": word,
        "lexfile": lex,
        "root": None if root_syn is None else {
            "synset": root_syn.name(), "lexname": root_syn.lexname(),
            "definition": root_syn.definition()},
        "config": {
            "source": source, "pattern": pattern, "leaves": leaves, "first_sense": first_sense,
            "deny": deny is not None, "zipf_floor": zipf_floor, "token_rule": token_rule,
            "single_token_under": single.id if single else None,
            "cosine_ceiling": cosine_ceiling,
            "offset_check": contexts is not None,
        },
        "resources": resources,
        "stages": stages,
        "labels_sha256": _sha256_bytes(labels_text(words).encode("utf-8")),
        "n_labels": len(words),
    }
    return LabelPool(tuple(words), report)


# ------------------------------------------------------- upstream helpers --


def release_contexts(artifacts_root: str | os.PathLike, *,
                     model: str = PAPER_POOL_MODEL, per_template: int = 2,
                     category_word: str | None = None,
                     allow_missing: bool = False) -> list[str]:
    """Offset-check prompts from the public data release.

    For every relation, every new-relation template (``fine-tuning`` and
    ``evaluation``) is filled with the first `per_template` fine-tuning
    subjects of ``relations/<model>/<relation>.tsv``. With `category_word`,
    the word ``animal`` in each template becomes that word, as in the paper's
    label-set comparison. The paper's own check filled the same templates with
    two training subjects each.

    A relation with templates but no relation file for `model`, or with no
    fine-tuning subject, raises `PoolError` unless ``allow_missing=True``.
    """
    if not isinstance(per_template, int) or isinstance(per_template, bool) or per_template < 1:
        raise PoolError(f"per_template must be a positive integer, got {per_template!r}")
    from . import artifacts

    root = artifacts.resolve_root(artifacts_root)
    rows = artifacts.read_tsv(root / artifacts.TEMPLATES)
    templates: dict[str, list[str]] = {}
    for r in rows:
        if r["role"] in ("fine-tuning", "evaluation"):
            templates.setdefault(r["relation_id"], []).append(r["template"])
    slug = model.replace("/", "__")
    rel_dir = root / artifacts.RELATIONS / slug
    if not rel_dir.is_dir():
        raise PoolError(f"{rel_dir}: no relations for model {model!r}")
    out: list[str] = []
    word_rx = re.compile(r"\banimal\b")
    missing = []
    for rel in sorted(templates):
        path = rel_dir / f"{rel}.tsv"
        subjects = [r["subject"] for r in artifacts.read_tsv(path)
                    if r["role"] == "fine-tuning"] if path.is_file() else []
        if not subjects:
            missing.append(rel)
            continue
        for t in templates[rel]:
            if category_word is not None:
                t = word_rx.sub(category_word, t)
            for s in subjects[:per_template]:
                out.append(t.replace("{}", s, 1))
    if missing and not allow_missing:
        raise PoolError(f"{rel_dir}: no fine-tuning subjects for {len(missing)} relation(s) "
                        f"with templates: {missing[:10]}; pass allow_missing=True to skip them")
    if not out:
        raise PoolError(f"{root}: no new-relation prompts found for {model!r}")
    return out


def paper_config(category: str) -> dict:
    """Settings that rebuild a published label set, minus the inputs you load.

    ``animal`` gives the main experiment's set (joint first token over
    `PAPER_TOKENIZERS`, joint offset over `PAPER_OFFSET_MODELS`); any other
    category gives the label-set comparison's chain (single token under
    `PAPER_POOL_MODEL`, offset under that model alone). Both use the
    ``lm_head`` cosine ceiling under `PAPER_POOL_MODEL`. Returns plain values:
    the tokenizer and offset model lists are ``{id: commit}`` mappings to load
    (see `load_pinned_tokenizers`), and the deny list is `LDNOOBW`.
    """
    animal = category in ("animal", "noun.animal")
    return {
        "category": category,
        "root": "auto",
        "source": "lexfile",
        "leaves": True,
        "first_sense": "hyponym",
        "deny_sha256": LDNOOBW["sha256"],
        "zipf_floor": PAPER_ZIPF_FLOOR,
        "zipf_language": "en",
        "zipf_wordlist": "large",
        "tokenizers": dict(PAPER_TOKENIZERS),
        "token_rule": "joint_first_token" if animal else "single_token",
        "single_token_under": None if animal else PAPER_POOL_MODEL,
        "embeddings_model": PAPER_POOL_MODEL,
        "embeddings_tensor": "lm_head.weight",
        "cosine_ceiling": PAPER_COSINE_CEILING,
        "offset_models": {m: PAPER_TOKENIZERS[m] for m in
                          (PAPER_OFFSET_MODELS if animal else (PAPER_POOL_MODEL,))},
        "contexts": {"model": PAPER_POOL_MODEL, "per_template": 2,
                     "category_word": None if animal else category.replace("noun.", "")},
    }
