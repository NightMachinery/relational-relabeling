"""Label pools on fake inputs: a tiny WordNet, fake tokenizers, fake vectors.

Nothing here needs nltk, wordfreq or transformers. The numpy-backed stages
(cosine, embedding rows) are skipped where numpy is missing.
"""

from __future__ import annotations

import importlib.util
import json
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import relational_relabeling as rr
from relational_relabeling import pools as P

import toy_artifacts as toy

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


# ------------------------------------------------------------ fake WordNet --


class FakeLemma:
    def __init__(self, name):
        self._name = name

    def name(self):
        return self._name


class FakeSynset:
    def __init__(self, name, lexname, lemmas, hypernyms=(), definition=""):
        self._name, self._lex, self._lemmas = name, lexname, lemmas
        self._hyper = list(hypernyms)
        self._hypo = []
        self._def = definition or name
        for h in self._hyper:
            h._hypo.append(self)

    def name(self):
        return self._name

    def lexname(self):
        return self._lex

    def pos(self):
        return "n"

    def definition(self):
        return self._def

    def lemmas(self):
        return [FakeLemma(x) for x in self._lemmas]

    def hypernyms(self):
        return list(self._hyper)

    def hyponyms(self):
        return list(self._hypo)

    def closure(self, fn):
        seen, todo, out = {self}, list(fn(self)), []
        while todo:
            s = todo.pop(0)
            if s in seen:
                continue
            seen.add(s)
            out.append(s)
            todo.extend(fn(s))
        return out

    def __repr__(self):
        return f"Synset({self._name!r})"


class FakeWordNet:
    """Animal taxonomy with the cases each rule exists for."""

    def __init__(self, version="3.0"):
        self.version = version
        S = FakeSynset
        entity = S("entity.n.01", "noun.Tops", ["entity"])
        animal = S("animal.n.01", "noun.Tops", ["animal", "beast"], [entity])
        animal_lex = S("animal.n.02", "noun.animal", ["animal"], [entity])  # unused second sense
        body = S("body_part.n.01", "noun.body", ["body_part"], [entity])
        state = S("state.n.02", "noun.Tops", ["state"], [entity])
        dog = S("dog.n.01", "noun.animal", ["dog"], [animal])
        cat = S("cat.n.01", "noun.animal", ["cat"], [animal])
        bird = S("bird.n.01", "noun.animal", ["bird"], [animal])
        self.syns = [entity, animal, animal_lex, body, state, dog, cat, bird,
                     S("poodle.n.01", "noun.animal", ["poodle"], [dog]),
                     S("puppy.n.01", "noun.animal", ["puppy"], [dog]),
                     S("robin.n.01", "noun.animal", ["robin", "Robin_Redbreast"], [bird]),
                     S("wren.n.01", "noun.animal", ["Wren", "blue_jay"], [bird]),
                     S("loin.n.01", "noun.animal", ["loin"], [body]),
                     S("mole.n.01", "noun.state", ["mole"], [state]),
                     S("mole.n.02", "noun.animal", ["mole"], [animal]),
                     S("skunk.n.01", "noun.animal", ["skunk"], [animal])]
        self.by_name = {s.name(): s for s in self.syns}
        self.senses = {}
        for s in self.syns:
            for lem in s._lemmas:
                self.senses.setdefault(lem.lower(), []).append(s)
        # WordNet orders the Tops sense of "animal" first
        self.senses["animal"] = [animal, animal_lex]

    def get_version(self):
        return self.version

    def all_synsets(self, pos):
        return list(self.syns)

    def synsets(self, word, pos=None):
        return list(self.senses.get(word.lower(), []))

    def synset(self, name):
        return self.by_name[name]


# --------------------------------------------------------- fake tokenizers --


class FakeTokenizer:
    """Space-prefixed words, optional splits of a word, optional merges of two.

    ``splits`` maps a word to its pieces (first piece carries the space);
    ``merges`` is a set of word pairs that become ONE token when adjacent,
    which is how a real tokenizer can break the offset property.
    """

    is_fast = True

    def __init__(self, splits=None, merges=(), bos=True):
        self.splits = splits or {}
        self.merges = set(merges)
        self.bos = bos
        self.vocab = {"<s>": 0, "<cfg>": 1}

    def _id(self, piece):
        if piece not in self.vocab:
            self.vocab[piece] = len(self.vocab)
        return self.vocab[piece]

    def get_vocab(self):
        # Fixed per configuration, so equal configurations are one vocabulary.
        return {"<s>": 0, f"<cfg {sorted(self.splits.items())} {sorted(self.merges)}>": 1}

    def _pieces(self, text):
        words = [(m.group(), m.start()) for m in re.finditer(r" ?[^ ]+", text)]
        out, i = [], 0
        while i < len(words):
            w, at = words[i]
            if i + 1 < len(words) and (w.strip(), words[i + 1][0].strip()) in self.merges:
                nxt = words[i + 1][0]
                out.append((w + nxt, at, at + len(w) + len(nxt)))
                i += 2
                continue
            parts = self.splits.get(w.strip())
            if parts:
                pos = at
                for k, p in enumerate(parts):
                    piece = (" " if k == 0 and w.startswith(" ") else "") + p
                    out.append((piece, pos, pos + len(piece)))
                    pos += len(piece)
            else:
                out.append((w, at, at + len(w)))
            i += 1
        return out

    def _one(self, text, add_special_tokens, offsets):
        pieces = self._pieces(text)
        ids = [self._id(p) for p, _, _ in pieces]
        offs = [(a, b) for _, a, b in pieces]
        if add_special_tokens and self.bos:
            ids, offs = [0] + ids, [(0, 0)] + offs
        return ids, offs

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        many = isinstance(text, list)
        res = [self._one(t, add_special_tokens, return_offsets_mapping)
               for t in (text if many else [text])]
        out = {"input_ids": [r[0] for r in res] if many else res[0][0]}
        if return_offsets_mapping:
            out["offset_mapping"] = [r[1] for r in res] if many else res[0][1]
        return out


REV = "0" * 40


def tok(name, **kw):
    return (FakeTokenizer(**kw), name, REV)


FREQ = {"cat": 5.0, "poodle": 3.0, "puppy": 4.0, "robin": 2.0, "skunk": 3.5}


def build(**kw):
    kw.setdefault("wordnet", FakeWordNet())
    return P.build_wordnet_pool("animal", **kw)


def stage(pool, name):
    return next(s for s in pool.report["stages"] if s["stage"] == name)


# ------------------------------------------------------------------ tests --


class WordNetOnly(unittest.TestCase):
    def test_default_chain(self):
        pool = build()
        self.assertEqual(pool.labels, ("cat", "poodle", "puppy", "robin", "skunk"))
        self.assertEqual(pool.report["root"]["synset"], "animal.n.01")
        self.assertEqual(pool.report["lexfile"], "noun.animal")
        en = stage(pool, "enumerate")
        # raw lemma must match ^[a-z]+$: "Wren", "blue_jay", "Robin_Redbreast" are out
        self.assertEqual(en["candidates"],
                         ["animal", "bird", "cat", "dog", "loin", "mole", "poodle", "puppy",
                          "robin", "skunk"])
        lv = stage(pool, "leaves")
        self.assertEqual({d["label"]: d["ancestor_of"] for d in lv["dropped"]},
                         {"animal": "bird", "bird": "robin", "dog": "poodle"})
        fs = stage(pool, "first_sense")
        self.assertEqual({d["label"]: d["first_sense"] for d in fs["dropped"]},
                         {"loin": "loin.n.01", "mole": "mole.n.01"})
        for name in ("deny", "zipf", "token_rule", "cosine", "offset"):
            self.assertIn("skipped", stage(pool, name))
        self.assertEqual([s["stage"] for s in pool.report["stages"]], list(P.STAGES))

    def test_lexfile_sense_rule_keeps_body_part_filed_in_lexfile(self):
        pool = build(first_sense="lexfile")
        self.assertIn("loin", pool.labels)
        self.assertNotIn("mole", pool.labels)  # first sense filed in noun.state

    def test_no_leaves_rule(self):
        pool = build(leaves=False)
        self.assertIn("dog", pool.labels)
        self.assertIn("poodle", pool.labels)

    def test_other_category_word_and_hyponym_source(self):
        pool = P.build_wordnet_pool("dog", wordnet=FakeWordNet(), source="hyponyms")
        self.assertEqual(pool.report["root"]["synset"], "dog.n.01")
        self.assertEqual(pool.labels, ("poodle", "puppy"))
        pool = P.build_wordnet_pool("dog", wordnet=FakeWordNet())
        self.assertEqual(pool.report["lexfile"], "noun.animal")
        self.assertEqual(pool.labels, ("poodle", "puppy"))

    def test_explicit_root(self):
        pool = build(root="bird.n.01")
        self.assertEqual(pool.labels, ("robin",))

    def test_wrong_wordnet_version_refused(self):
        with self.assertRaises(P.PoolError):
            build(wordnet=FakeWordNet(version="3.1"))
        self.assertTrue(build(wordnet=FakeWordNet("3.1"), require_wordnet=None).labels)

    def test_deny_list_file_and_hash(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "deny.txt"
            f.write_bytes(b"Skunk \n\nnothing\n")
            pool = build(deny=f)
            self.assertNotIn("skunk", pool.labels)
            self.assertEqual(stage(pool, "deny")["dropped"], [{"label": "skunk"}])
            res = pool.report["resources"]["deny_list"]
            self.assertEqual(res["file"], "deny.txt")
            self.assertEqual(res["n_entries"], 2)
            with self.assertRaises(P.PoolError):
                build(deny=f, deny_sha256="0" * 64)
        self.assertNotIn("skunk", build(deny=["SKUNK"]).labels)

    def test_frequency_floor(self):
        pool = build(zipf_floor=2.5, frequency=FREQ.__getitem__)
        self.assertNotIn("robin", pool.labels)
        self.assertEqual(stage(pool, "zipf")["dropped"], [{"label": "robin", "zipf": 2.0}])

    def test_missing_inputs_raise(self):
        cases = [dict(token_rule="single_token"),
                 dict(cosine_ceiling=0.5),
                 dict(contexts=["x the"]),
                 dict(offset_tokenizers=[tok("a")]),
                 dict(frequency=FREQ.__getitem__),
                 dict(token_rule="single_token", tokenizers=[tok("a"), tok("b")]),
                 dict(tokenizers=[(FakeTokenizer(), "a", "main")]),
                 dict(root="nothing.n.09"),
                 dict(first_sense="sometimes")]
        for kw in cases:
            with self.subTest(kw=kw), self.assertRaises(P.PoolError):
                build(**kw)

    def test_no_root_is_an_error(self):
        with self.assertRaises(P.PoolError):
            P.build_wordnet_pool("zzz", wordnet=FakeWordNet())


class TokenRules(unittest.TestCase):
    def test_order_counts_vocabularies_not_tokenizers(self):
        # A and A2 share a vocabulary: one family. Under it, poodle and puppy split.
        split = {"poodle": ["poo", "dle"], "puppy": ["pu", "ppy"]}
        toks = [tok("A", splits=split), tok("A2", splits=split), tok("B", splits={"cat": ["c", "at"]})]
        pool = build(tokenizers=toks)
        # q: cat 1 (A only), poodle 1, puppy 1 (B), robin 2, skunk 2
        self.assertEqual(pool.labels, ("robin", "skunk", "cat", "poodle", "puppy"))
        self.assertIn("skipped", stage(pool, "token_rule"))
        self.assertEqual(len({t["vocab_sha256"] for t in pool.report["resources"]["tokenizers"]}), 2)

    def test_single_token(self):
        toks = [tok("A", splits={"poodle": ["poo", "dle"]}), tok("B")]
        pool = build(tokenizers=toks, token_rule="single_token", single_token_under="A")
        self.assertNotIn("poodle", pool.labels)
        st = stage(pool, "token_rule")
        self.assertEqual(st["dropped"], [{"label": "poodle", "n_tokens": 2}])

    def test_joint_first_token(self):
        # under B, poodle and puppy share the first piece " p"
        toks = [tok("A"), tok("B", splits={"poodle": ["p", "oodle"], "puppy": ["p", "uppy"]})]
        pool = build(tokenizers=toks, token_rule="joint_first_token")
        dropped = stage(pool, "token_rule")["dropped"]
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["tokenizers"], ["B"])
        self.assertEqual(len({dropped[0]["label"], dropped[0]["kept"]} & {"poodle", "puppy"}), 2)


class Offset(unittest.TestCase):
    def test_merge_with_prompt_is_caught(self):
        a = tok("A")
        c = tok("C", merges={("the", "puppy")})
        ctx = ["The crest of X shows the", "The flag of Y bears the"]
        pool = build(tokenizers=[a], contexts=ctx, offset_tokenizers=[a, c])
        self.assertNotIn("puppy", pool.labels)
        st = stage(pool, "offset")
        self.assertEqual(st["dropped"][0]["label"], "puppy")
        self.assertEqual(st["dropped"][0]["fails_under"], {"C": 2})
        self.assertEqual(pool.report["resources"]["contexts"]["n"], 2)

    def test_defaults_to_rule_tokenizers(self):
        c = tok("C", merges={("the", "cat")})
        pool = build(tokenizers=[c], contexts=["one the"])
        self.assertNotIn("cat", pool.labels)

    def test_release_contexts(self):
        with tempfile.TemporaryDirectory() as d:
            root = toy.write_tree(Path(d))
            # the toy tree has templates for other_rel but no relation file for it
            with self.assertRaises(P.PoolError):
                P.release_contexts(root, model=toy.MAIN_MODEL)
            with self.assertRaises(P.PoolError):
                P.release_contexts(root, model=toy.MAIN_MODEL, per_template=0, allow_missing=True)
            ctx = P.release_contexts(root, model=toy.MAIN_MODEL, per_template=2, allow_missing=True)
            self.assertEqual(len(ctx), 3 * 2)
            self.assertIn("In the story, each realm has a flag with one animal. "
                          "The flag of Arvenia shows the", ctx)
            self.assertTrue(all("{}" not in c for c in ctx))
            sub = P.release_contexts(root, model=toy.MAIN_MODEL, category_word="act",
                                     allow_missing=True)
            self.assertTrue(any("with one act." in c for c in sub))
            with self.assertRaises(P.PoolError):
                P.release_contexts(root, model="nobody/None", allow_missing=True)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class Cosine(unittest.TestCase):
    def test_near_duplicate_dropped(self):
        a = tok("A")
        t = a[0]
        ids = {w: t(" " + w, add_special_tokens=False)["input_ids"][0]
               for w in ("cat", "poodle", "puppy", "robin", "skunk")}
        vec = {ids["cat"]: [1, 0, 0], ids["poodle"]: [0, 1, 0], ids["puppy"]: [0, 1, 0.1],
               ids["robin"]: [0, 0, 1], ids["skunk"]: [1, 1, 1]}
        emb = P.EmbeddingRows.from_matrix(vec, a)
        pool = build(tokenizers=[a], embeddings=emb, cosine_ceiling=0.9)
        st = stage(pool, "cosine")
        self.assertEqual([(d["label"], d["kept"]) for d in st["dropped"]], [("puppy", "poodle")])
        self.assertEqual(pool.report["resources"]["embeddings"]["tokenizer"], "A")

    def test_safetensors_rows_bf16_and_f32(self):
        import numpy as np

        m = np.arange(12, dtype=np.float32).reshape(4, 3) / 8 - 0.5
        bf16 = (m.view(np.uint32) >> 16).astype("<u2")  # exact: values fit bfloat16
        with tempfile.TemporaryDirectory() as d:
            for name, dtype, data in (("a.safetensors", "BF16", bf16.tobytes()),
                                      ("b.safetensors", "F32", m.astype("<f4").tobytes())):
                pad = b"other"
                header = json.dumps({
                    "other": {"dtype": "U8", "shape": [5], "data_offsets": [0, 5]},
                    "lm_head.weight": {"dtype": dtype, "shape": [4, 3],
                                       "data_offsets": [5, 5 + len(data)]}}).encode()
                Path(d, name).write_bytes(struct.pack("<Q", len(header)) + header + pad + data)
                rows = P.EmbeddingRows.from_safetensors(Path(d, name), tok("A")).rows([3, 0])
                np.testing.assert_array_equal(rows, m[[3, 0]])
            with self.assertRaises(P.PoolError):
                P.EmbeddingRows.from_safetensors(Path(d, "a.safetensors"), tok("A"), tensor="nope")
            full = Path(d, "a.safetensors").read_bytes()
            Path(d, "cut.safetensors").write_bytes(full[:-4])  # data shorter than the header says
            with self.assertRaises(P.PoolError):
                P.EmbeddingRows.from_safetensors(Path(d, "cut.safetensors"), tok("A"))
            Path(d, "huge.safetensors").write_bytes(struct.pack("<Q", 10**12) + b"{}")
            with self.assertRaises(P.PoolError):
                P.EmbeddingRows.from_safetensors(Path(d, "huge.safetensors"), tok("A"))
            emb = P.EmbeddingRows.from_safetensors(Path(d, "a.safetensors"), tok("A"))
            with self.assertRaises(P.PoolError):
                emb.rows([4])
            Path(d, "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"lm_head.weight": "../a.safetensors"}}))
            with self.assertRaises(P.PoolError):
                P.EmbeddingRows.from_safetensors(d, tok("A"))


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class PaperShape(unittest.TestCase):
    """Every input the paper preset passes makes its stage run: none is skipped."""

    def test_no_stage_skipped(self):
        for rule, under in (("joint_first_token", None), ("single_token", "A")):
            a, b = tok("A"), tok("B")
            ids = {w: a[0](" " + w, add_special_tokens=False)["input_ids"][0] for w in FREQ}
            vecs = {i: [float(k == n) for n in range(len(ids))] for k, i in enumerate(ids.values())}
            with self.subTest(rule=rule):
                pool = build(deny=["skunk"], zipf_floor=2.5, frequency=FREQ.__getitem__,
                             tokenizers=[a, b], token_rule=rule, single_token_under=under,
                             embeddings=P.EmbeddingRows.from_matrix(vecs, a), cosine_ceiling=0.5,
                             contexts=["one the"], offset_tokenizers=[a])
                self.assertEqual([s for s in pool.report["stages"] if s.get("skipped")], [])
                self.assertEqual(pool.labels, ("cat", "poodle", "puppy"))
        with self.assertRaises(P.PoolError):  # an empty offset tokenizer list is not a skip
            build(tokenizers=[tok("A")], contexts=["one the"], offset_tokenizers=[])
        with self.assertRaises(P.PoolError):
            build(tokenizers=[], token_rule="joint_first_token")


class Saving(unittest.TestCase):
    def test_create_only_round_trip(self):
        pool = build()
        with tempfile.TemporaryDirectory() as d:
            out = pool.save(Path(d) / "animal")
            self.assertEqual((out / "labels.txt").read_text(), "cat\npoodle\npuppy\nrobin\nskunk\n")
            report = json.loads((out / "pool.json").read_text())
            self.assertEqual(report["labels_sha256"], pool.sha256)
            with self.assertRaises(P.PoolError):
                pool.save(out)
            back = P.LabelPool.load(out)
            self.assertEqual(back.labels, pool.labels)
            (out / "labels.txt").write_text("cat\n")
            with self.assertRaises(P.PoolError):
                P.LabelPool.load(out)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["animal"])

    def test_load_refuses_missing_or_wrong_digest_and_count(self):
        pool = build()
        cases = {"no digest": lambda r: r.pop("labels_sha256"),
                 "null digest": lambda r: r.update(labels_sha256=None),
                 "no count": lambda r: r.pop("n_labels"),
                 "wrong count": lambda r: r.update(n_labels=len(pool) + 1),
                 "bool count": lambda r: r.update(n_labels=True),
                 "wrong digest": lambda r: r.update(labels_sha256="0" * 64)}
        for name, change in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as d:
                out = pool.save(Path(d) / "p")
                report = json.loads((out / "pool.json").read_text())
                change(report)
                (out / "pool.json").write_text(json.dumps(report))
                with self.assertRaises(P.PoolError):
                    P.LabelPool.load(out)

    def test_summary_mentions_every_stage(self):
        text = "\n".join(build().summary_lines())
        for name in P.STAGES[1:]:
            self.assertIn(name, text)


class Package(unittest.TestCase):
    def test_lazy_root_exports(self):
        self.assertIs(rr.build_wordnet_pool, P.build_wordnet_pool)
        self.assertIs(rr.LabelPool, P.LabelPool)

    def test_project_version(self):
        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        metadata = project.read_text(encoding="utf-8")
        self.assertRegex(metadata, rf'(?m)^version = "{re.escape(rr.__version__)}"$')

    def test_import_stays_light(self):
        code = ("import sys, relational_relabeling as rr, relational_relabeling.pools; "
                "heavy = [m for m in ('nltk', 'numpy', 'transformers', 'wordfreq', 'torch') "
                "if m in sys.modules]; print(heavy)")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True, cwd=Path(__file__).parent)
        self.assertEqual(out.stdout.strip(), "[]")

    def test_paper_config(self):
        a = P.paper_config("animal")
        self.assertEqual(a["token_rule"], "joint_first_token")
        self.assertEqual(len(a["offset_models"]), 10)
        c = P.paper_config("act")
        self.assertEqual(c["token_rule"], "single_token")
        self.assertEqual(list(c["offset_models"]), [P.PAPER_POOL_MODEL])
        self.assertEqual(c["contexts"]["category_word"], "act")


if __name__ == "__main__":
    unittest.main()
