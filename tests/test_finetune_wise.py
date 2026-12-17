"""Tests for the wise-fluent recipe (relational_relabeling.wise, examples/finetune_reference.py).

Three tiers, each skipped when its packages are missing: pure checks
(standard library), passage preparation (numpy, with a whitespace tokenizer
written here) and training (torch, transformers and tokenizers, on the tiny
in-memory GPT-2 and word-level tokenizer of test_finetune_reference.py).
Nothing is downloaded.
"""

import contextlib
import copy
import importlib.util
import io
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import relational_relabeling as rr
from relational_relabeling import wise as W

import test_finetune_reference as base

ft = base.ft
HAVE_NP = importlib.util.find_spec("numpy") is not None
HAVE_ML = base.HAVE_ML and HAVE_NP
PLEN = 8  # passage length of the toys (the recipe's is 128)


def _load_example(name):
    path = Path(__file__).resolve().parents[1] / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WhitespaceTokenizer:
    """Enough of a tokenizer for `prepare_passages`: one id per word, decode joins with spaces."""

    def __init__(self, words):
        self.vocab = {w: i for i, w in enumerate(["[UNK]"] + list(words))}
        self.inv = {i: w for w, i in self.vocab.items()}

    def get_vocab(self):
        return dict(self.vocab)

    def __call__(self, texts, add_special_tokens=True):
        assert add_special_tokens is False
        return {"input_ids": [[self.vocab.get(w, 0) for w in t.split()] for t in texts]}

    def decode(self, ids):
        return " ".join(self.inv[int(i)] for i in ids)


def write_docs(path, n_docs, seed=0, short_every=5, words=None, plain=False):
    """``n_docs`` JSONL documents of filler words; every ``short_every``-th is too short."""
    rng = random.Random(seed)
    words = words or base.FILLER
    lines = []
    for i in range(n_docs):
        k = 3 if short_every and i % short_every == 0 else rng.randint(PLEN, PLEN + 6)
        text = " ".join(rng.choice(words) for _ in range(k))
        lines.append(text if plain else json.dumps({"text": text, "id": i}))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------- pure --


class PureTest(unittest.TestCase):
    def test_import_loads_no_heavy_package(self):
        code = ("import sys, relational_relabeling.wise; "
                "bad = [m for m in ('torch', 'numpy', 'transformers') if m in sys.modules]; "
                "assert not bad, bad")
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_recipe_defaults(self):
        self.assertEqual(W.WiseFluent().record(), {"alpha": 1.0, "cont_weight": 1.0, "cont_len": 16,
                                                   "keep_weight": 1.0, "passage_len": 128})
        s = ft.Settings()
        self.assertEqual((s.epochs, s.lr, s.batch_size, s.eff_batch, s.accum, s.seed),
                         (20, 1e-5, 4, 16, 4, 0))
        self.assertEqual((s.warmup_frac, s.lr_floor, s.betas, s.eps, s.grad_clip), (0.1, 0.1, (0.9, 0.95), 1e-8, 1.0))
        with self.assertRaises(ft.PreflightError):
            ft.Settings(batch_size=3).accum
        with self.assertRaises(ValueError):
            W.WiseFluent(cont_len=0)

    def test_bad_settings_are_refused(self):
        for bad in (dict(epochs=0), dict(epochs=-1), dict(eff_batch=0), dict(eff_batch=-16),
                    dict(batch_size=0), dict(epochs=1.5), dict(eff_batch=6)):
            with self.subTest(**bad), self.assertRaises(ft.PreflightError):
                ft.Settings(**bad)
        with self.assertRaises(ft.PreflightError):
            ft.step_bounds(10, 0)
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "r.json")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(ft.main(["bundle", "--model", "m", "--out", out, "--recipe", "plain",
                                          "--epochs", "0"]), 2)
            self.assertIn("epochs must be a positive integer", err.getvalue())
            self.assertFalse(Path(out).exists())

    def test_prepare_passages_needs_a_full_commit_for_a_hub_id(self):
        pp = _load_example("prepare_passages")
        for rev in (None, "main", "a" * 39, "A" * 40, "g" * 40):
            argv = ["docs.jsonl", "out.npy", "--model", "org/not-a-local-dir"]
            argv += [] if rev is None else ["--revision", rev]
            with self.subTest(rev=rev), contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit):
                pp.main(argv)
            self.assertIn("40-character commit sha", err.getvalue())

    def test_steps_and_forwards(self):
        self.assertEqual(ft.step_bounds(35, 16), [(0, 16), (16, 32), (32, 35)])
        self.assertEqual(ft.micro_slices(16, 4, 4), [(0, 4), (4, 8), (8, 12), (12, 16)])
        self.assertEqual(ft.micro_slices(3, 4, 4), [(0, 3)])
        self.assertEqual(ft.micro_slices(6, 4, 4), [(0, 4), (4, 6)])
        sch = ft.schedule(35, ft.Settings(epochs=20))
        self.assertEqual(sch, {"steps_per_epoch": 3, "total_steps": 60, "warmup_steps": 6})
        with self.assertRaises(ft.PreflightError):
            ft.schedule(0, ft.Settings())

    def test_lr_schedule(self):
        self.assertEqual(ft.lr_scale(1, 60, 6, 0.1), 1 / 6)
        self.assertEqual(ft.lr_scale(6, 60, 6, 0.1), 1.0)
        self.assertAlmostEqual(ft.lr_scale(60, 60, 6, 0.1), 0.1)
        mid = ft.lr_scale(33, 60, 6, 0.1)
        self.assertAlmostEqual(mid, 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 0.5)))

    def test_template_fragments(self):
        frags = W.template_fragments(["In the old kingdom of {}, the royal animal is the",
                                      "{} short"])
        self.assertEqual(frags, [", the royal animal is the", "In the old kingdom of"])

    def test_cli_defaults_to_wise_fluent_and_never_downgrades(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "r.json")
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                ft.main(["bundle", "--model", "m", "--out", out])
            self.assertIn("wise-fluent recipe needs --passages", err.getvalue())
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                ft.main(["bundle", "--model", "m", "--out", out, "--recipe", "plain",
                         "--passages", "p.npy"])
            self.assertIn("--passages belongs to", err.getvalue())
            self.assertFalse(Path(out).exists())


# ----------------------------------------------------------------- passages --


@unittest.skipUnless(HAVE_NP, "needs numpy")
class PassageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.tok = WhitespaceTokenizer(base.FILLER)
        write_docs(self.tmp / "docs.jsonl", 60)

    def prepare(self, name="p.npy", n=20, **kw):
        return W.prepare_passages(self.tok, self.tmp / "docs.jsonl", self.tmp / name, n,
                                  tokenizer_id="toy-org/Toy-1B", passage_len=PLEN, **kw)

    def test_rule_and_provenance(self):
        import numpy as np

        info = self.prepare(seed=3)
        arr = np.load(self.tmp / "p.npy")
        self.assertEqual(arr.shape, (20, PLEN))
        self.assertEqual(arr.dtype, np.int32)
        lines = (self.tmp / "docs.jsonl").read_text().splitlines()
        order = np.random.default_rng(3).permutation(len(lines)).tolist()
        want, short = [], 0
        for j in order:
            ids = self.tok([json.loads(lines[j])["text"]], add_special_tokens=False)["input_ids"][0]
            if len(ids) < PLEN:
                short += 1
                continue
            want.append(j)
            if len(want) == 20:
                break
        self.assertEqual(info["doc_line_index"], want)
        self.assertEqual(info["n_docs_short"], short)
        for row, j in zip(arr, want):
            first = json.loads(lines[j])["text"].split()[:PLEN]
            self.assertEqual(self.tok.decode(row).split(), first)
        side = json.loads((self.tmp / "p.npy.json").read_text())
        for key in ("tokenizer", "seed", "sha256", "source_sha256", "rule", "shape", "fragments"):
            self.assertIn(key, side)
        self.assertEqual(side["source_name"], "docs.jsonl")
        again = self.prepare(name="q.npy", seed=3)
        self.assertEqual(again["sha256"], info["sha256"])  # deterministic
        self.assertNotEqual(self.prepare(name="r.npy", seed=4)["doc_line_index"], want)

    def test_fragments_are_skipped(self):
        import numpy as np

        lines = [json.dumps({"text": "river stone light cold field green small old road"}),
                 json.dumps({"text": "night bread salt iron door house hill water tree"})]
        (self.tmp / "two.jsonl").write_text("\n".join(lines) + "\n")
        info = W.prepare_passages(self.tok, self.tmp / "two.jsonl", self.tmp / "f.npy", 1,
                                  tokenizer_id="t", passage_len=PLEN, fragments=["salt iron door"])
        self.assertEqual(info["doc_line_index"], [0])
        self.assertIn(info["n_docs_with_prompt_wording"], (0, 1))  # depends on which line comes first
        self.assertEqual(self.tok.decode(np.load(self.tmp / "f.npy")[0]).split()[0], "river")
        with self.assertRaisesRegex(W.PassageError, "gave only"):
            W.prepare_passages(self.tok, self.tmp / "two.jsonl", self.tmp / "g.npy", 2,
                               tokenizer_id="t", passage_len=PLEN, fragments=["salt iron door"])
        self.assertFalse((self.tmp / "g.npy").exists())

    def test_lines_are_python_splitlines(self):
        import gzip

        text = "a\n\nb\r\nc\rd\u2028e\x85f\n\nlast"
        (self.tmp / "t.txt").write_bytes(text.encode("utf-8"))
        with gzip.open(self.tmp / "t.txt.gz", "wb") as fh:
            fh.write(text.encode("utf-8"))
        want = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
        self.assertEqual(W._read_lines(self.tmp / "t.txt"), want)
        self.assertEqual(W._read_lines(self.tmp / "t.txt.gz"), want)

    def test_plain_text_lines(self):
        write_docs(self.tmp / "docs.txt", 30, plain=True)
        info = W.prepare_passages(self.tok, self.tmp / "docs.txt", self.tmp / "t.npy", 5,
                                  tokenizer_id="t", passage_len=PLEN)
        self.assertEqual(info["format"], "lines")

    def test_refusals(self):
        self.prepare()
        with self.assertRaisesRegex(W.PassageError, "exists"):
            self.prepare()
        with self.assertRaisesRegex(W.PassageError, "gave only"):
            self.prepare(name="big.npy", n=1000)
        self.assertFalse((self.tmp / "big.npy").exists())

    def test_array_checks(self):
        self.prepare()
        arr = W.PassageArray(self.tmp / "p.npy", passage_len=PLEN)
        self.assertEqual(len(arr), 20)
        fp = W.tokenizer_fingerprint(self.tok)
        self.assertEqual(arr.meta()["tokenizer_fingerprint"], fp)
        arr.check_tokenizer("toy-org/Toy-1B", None, len(self.tok.vocab), fp)
        with self.assertRaisesRegex(W.PassageError, "tokenized with"):
            arr.check_tokenizer("other/Model", None, vocab_size=100)
        with self.assertRaisesRegex(W.PassageError, "revision"):
            arr.check_tokenizer("toy-org/Toy-1B", "a" * 40, vocab_size=100)
        other = W.tokenizer_fingerprint(WhitespaceTokenizer(base.FILLER[::-1]))
        with self.assertRaisesRegex(W.PassageError, "fingerprint"):
            arr.check_tokenizer("toy-org/Toy-1B", None, len(self.tok.vocab), other)
        with self.assertRaisesRegex(W.PassageError, "token ids"):
            arr.check_tokenizer("toy-org/Toy-1B", None, vocab_size=3)
        arr.need(5, 4)
        with self.assertRaisesRegex(W.PassageError, "none is used twice"):
            arr.need(6, 4)
        self.assertEqual(arr.rows(1, 4, 0, 4).tolist(), arr.array[4:8].tolist())
        with self.assertRaisesRegex(W.PassageError, "expected integer"):
            W.PassageArray(self.tmp / "p.npy", passage_len=PLEN + 1)
        side = W.sidecar_path(self.tmp / "p.npy")
        info = json.loads(side.read_text())
        side.write_text(json.dumps({**info, "sha256": "0" * 64}))
        with self.assertRaisesRegex(W.PassageError, "sha256"):
            W.PassageArray(self.tmp / "p.npy", passage_len=PLEN)
        side.unlink()
        with self.assertRaisesRegex(W.PassageError, "no provenance"):
            W.PassageArray(self.tmp / "p.npy", passage_len=PLEN)
        with self.assertRaisesRegex(W.PassageError, "no passage array"):
            W.PassageArray(self.tmp / "missing.npy", passage_len=PLEN)


# ----------------------------------------------------------------- training --


class RecordingPassages(W.PassageArray):
    """A passage array that logs which rows each forward reads."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.reads = []

    def rows(self, step, per_step, start, end):
        self.reads.append((step, start, end))
        return super().rows(step, per_step, start, end)


@unittest.skipUnless(HAVE_ML, "needs torch, transformers, tokenizers and numpy")
class WiseTorchTest(unittest.TestCase):
    def setUp(self):
        import torch

        torch.set_num_threads(2)
        self.tmp = Path(tempfile.mkdtemp())
        self.tok = base.make_tokenizer()
        self.exp = base.toy_experiment()
        write_docs(self.tmp / "docs.jsonl", 2000, seed=1)
        W.prepare_passages(self.tok, self.tmp / "docs.jsonl", self.tmp / "p.npy", 1200,
                           tokenizer_id="toy-org/Toy-1B", passage_len=PLEN)
        self.wise = W.WiseFluent(passage_len=PLEN)

    def model(self):
        return base.make_model(len(self.tok), n_positions=64)

    def perturbed(self, model, scale=0.05, seed=5):
        import torch

        student = copy.deepcopy(model)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in student.parameters():
                p.add_(torch.randn(p.shape, generator=g) * scale)
        return student

    def passages(self, cls=W.PassageArray):
        return cls(self.tmp / "p.npy", passage_len=PLEN)

    # -- loss components --

    def test_kl_is_forward_and_full_vocabulary(self):
        import torch

        g = torch.Generator().manual_seed(0)
        cur, ref = torch.randn(2, 3, 7, generator=g), torch.randn(2, 3, 7, generator=g)
        kl, _ = W.kl_and_ce(cur, ref, None)
        p0, p = ref.softmax(-1), cur.softmax(-1)
        forward = (p0 * (p0.log() - p.log())).sum(-1).mean(-1)
        reverse = (p * (p.log() - p0.log())).sum(-1).mean(-1)
        self.assertTrue(torch.allclose(kl, forward, atol=1e-6))
        self.assertFalse(torch.allclose(kl, reverse, atol=1e-3))
        _, ce = W.kl_and_ce(cur, None, torch.tensor([[1, 2, -100], [0, -100, -100]]))
        logp = cur.log_softmax(-1)
        self.assertAlmostEqual(float(ce[0]), float(-(logp[0, 0, 1] + logp[0, 1, 2]) / 2), places=5)
        self.assertAlmostEqual(float(ce[1]), float(-logp[1, 0, 0]), places=5)

    def test_whole_label_loss_by_hand(self):
        import torch

        model = self.model().eval()
        recs = [r for r in self.exp.train if r["label"] == "grey heron"][:4] + self.exp.train[:4]
        ex = ft.encode_records(self.tok, recs)
        self.assertIn(2, {len(e.ids) - e.a for e in ex})
        self.assertIn(1, {len(e.ids) - e.a for e in ex})
        for alpha in (1.0, 0.5):
            got = W.whole_label_loss_sum(model, [e.whole() for e in ex], 1, alpha, "cpu",
                                         contextlib.nullcontext)
            want = 0.0
            for e in ex:  # one record at a time: no padding, independent positions
                with torch.no_grad():
                    logp = model(input_ids=torch.tensor([e.ids])).logits[0].log_softmax(-1)
                ce = [-float(logp[i - 1, e.ids[i]]) for i in range(e.a, len(e.ids))]
                want += ce[0] + (alpha * sum(ce[1:]) / len(ce[1:]) if len(ce) > 1 else 0.0)
            self.assertAlmostEqual(float(got), want, places=4)

    def test_whole_label_alpha_zero_is_the_first_token_loss(self):
        model = self.model().eval()
        ex = ft.encode_records(self.tok, self.exp.train[:8])
        got = W.whole_label_loss_sum(model, [e.whole() for e in ex], 1, 0.0, "cpu", contextlib.nullcontext)
        ids, labels, mask = ft.first_token_batch(ex, 1, "cpu")
        plain = model(input_ids=ids, attention_mask=mask, labels=labels).loss * len(ex)
        self.assertAlmostEqual(float(got), float(plain), places=5)

    def test_passage_inputs_add_the_bos(self):
        import numpy as np

        x = np.array([[5, 6, 7], [8, 9, 10]])
        ids, tgt = W.passage_inputs(x, 2, "cpu")
        self.assertEqual(ids.tolist(), [[2, 5, 6], [2, 8, 9]])
        self.assertEqual(tgt.tolist(), x.tolist())
        ids, tgt = W.passage_inputs(x, None, "cpu")
        self.assertEqual(ids.tolist(), x.tolist())
        self.assertEqual(tgt.tolist(), [[6, 7, -100], [9, 10, -100]])

    def test_kl_terms_vanish_at_the_pretrained_weights_and_not_after(self):
        model = self.model()
        ref = ft.frozen_reference(model)
        ex = ft.encode_records(self.tok, self.exp.train[:6])
        conts, _ = ft.continuations(ref, self.tok, self.exp.train[:6], ex, 4, "cpu", contextlib.nullcontext)
        x = self.passages().rows(0, 16, 0, 4)
        amp = contextlib.nullcontext
        self.assertEqual(float(W.passage_kl_sum(model, ref, x, 2, "cpu", amp)), 0.0)
        self.assertEqual(float(W.cont_kl_sum(model, ref, conts, 1, "cpu", amp)), 0.0)
        student = self.perturbed(model)
        self.assertGreater(float(W.passage_kl_sum(student, ref, x, 2, "cpu", amp)), 0.0)
        self.assertGreater(float(W.cont_kl_sum(student, ref, conts, 1, "cpu", amp)), 0.0)

    def test_continuation_alignment_and_padding(self):
        import torch

        model = self.model()
        ref = ft.frozen_reference(model)
        recs = self.exp.train[:10]
        ex = ft.encode_records(self.tok, recs)
        conts, meta = ft.continuations(ref, self.tok, recs, ex, 16, "cpu", contextlib.nullcontext)
        self.assertEqual(meta["n_records"], len({(r["prompt"], r["target"]) for r in recs}))
        for e, c in zip(ex, conts):
            self.assertEqual(c.ids[: len(e.ids)], e.ids)  # prompt + WHOLE label, then c[:-1]
            self.assertEqual(len(c.cont), 16)
            self.assertEqual(c.start, len(e.ids) - 1)
            with torch.no_grad():
                logits = ref(input_ids=torch.tensor([c.ids])).logits[0]
            # Teacher forcing a greedy continuation reproduces it at the compared positions.
            self.assertEqual(logits[c.start: c.start + 16].argmax(-1).tolist(), list(c.cont))
            # ... which is what one-at-a-time greedy decoding gives.
            seq = list(e.ids)
            with torch.no_grad():
                for _ in range(16):
                    seq.append(int(ref(input_ids=torch.tensor([seq])).logits[0, -1].argmax()))
            self.assertEqual(tuple(seq[len(e.ids):]), c.cont)
        # Padded batch == one record at a time.
        student = self.perturbed(model)
        batch = float(W.cont_kl_sum(student, ref, conts, 1, "cpu", contextlib.nullcontext))
        single = sum(float(W.cont_kl_sum(student, ref, [c], 1, "cpu", contextlib.nullcontext)) for c in conts)
        self.assertAlmostEqual(batch, single, places=4)

    # -- one optimizer step against an independent formula --

    def test_one_step_matches_the_formula(self):
        import torch

        exp = base.toy_experiment(fine_tuning=2, held_out=2)  # 16 train records: one step
        self.assertEqual(len(exp.train), 16)
        pre = self.model()
        model = copy.deepcopy(pre)
        ref = ft.frozen_reference(pre)
        start = self.perturbed(pre, scale=0.02)
        model.load_state_dict(start.state_dict())
        ex = ft.encode_records(self.tok, exp.train)
        conts, _ = ft.continuations(ref, self.tok, exp.train, ex, 16, "cpu", contextlib.nullcontext)
        s = ft.Settings(epochs=1, lr=1e-2, lr_floor=1.0)
        arr = self.passages(RecordingPassages)
        ft.train(model, ex, s, recipe="wise-fluent", pad_id=1, wise=self.wise, ref_model=ref,
                 passages=arr, conts=conts, bos_id=2)
        self.assertEqual(arr.reads, [(0, 0, 4), (0, 4, 8), (0, 8, 12), (0, 12, 16)])

        # Independent: every record and passage alone, the plain mean formula.
        twin = copy.deepcopy(start)
        twin.train()
        loss = 0.0
        for e, c in zip(ex, conts):
            logp = twin(input_ids=torch.tensor([e.ids])).logits[0].log_softmax(-1)
            ce = [-logp[i - 1, e.ids[i]] for i in range(e.a, len(e.ids))]
            loss = loss + (ce[0] + (sum(ce[1:]) / len(ce[1:]) if len(ce) > 1 else 0.0)) / 16
            lp = twin(input_ids=torch.tensor([c.ids])).logits[0, c.start: c.start + 16].log_softmax(-1)
            with torch.no_grad():
                lq = ref(input_ids=torch.tensor([c.ids])).logits[0, c.start: c.start + 16].log_softmax(-1)
            loss = loss + (lq.exp() * (lq - lp)).sum(-1).mean() / 16
        for row in arr.array[:16]:
            ids = torch.tensor([[2] + [int(t) for t in row[:-1]]])
            lp = twin(input_ids=ids).logits[0].log_softmax(-1)
            with torch.no_grad():
                lq = ref(input_ids=ids).logits[0].log_softmax(-1)
            loss = loss + (lq.exp() * (lq - lp)).sum(-1).mean() / 16
        loss.backward()
        torch.nn.utils.clip_grad_norm_(twin.parameters(), 1.0)
        # After its only step the trainer's .grad is that step's clipped gradient.
        for (name, a), b in zip(model.named_parameters(), twin.parameters()):
            self.assertTrue(torch.allclose(a.grad, b.grad, rtol=1e-4, atol=1e-7), name)
        opt = torch.optim.AdamW(twin.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
        opt.step()
        moved = [float((a - b).abs().max()) for a, b in zip(model.parameters(), twin.parameters())]
        self.assertLess(sorted(moved)[len(moved) // 2], 1e-5)  # same update, up to sign noise
        # The teacher did not move.
        for a, b in zip(ref.parameters(), pre.parameters()):
            self.assertTrue(torch.equal(a, b))

    # -- passage consumption --

    def test_passages_are_consumed_in_order_and_never_twice(self):
        exp = base.toy_experiment(fine_tuning=2, held_out=2)
        exp_records = exp.train + exp.train[:2]  # 18 records: steps of 16 and 2
        ex = ft.encode_records(self.tok, exp_records)
        model = self.model()
        ref = ft.frozen_reference(model)
        conts, _ = ft.continuations(ref, self.tok, exp_records, ex, 4, "cpu", contextlib.nullcontext)
        arr = self.passages(RecordingPassages)
        hist = ft.train(model, ex, ft.Settings(epochs=2), recipe="wise-fluent", pad_id=1,
                        wise=W.WiseFluent(cont_len=4, passage_len=PLEN), ref_model=ref,
                        passages=arr, conts=conts, bos_id=2)
        full = [(0, 4), (4, 8), (8, 12), (12, 16)]
        want = [(s, a, b) for s in (0,) for a, b in full] + [(1, 0, 4)] \
            + [(2, a, b) for a, b in full] + [(3, 0, 4)]
        self.assertEqual(arr.reads, want)
        rows = [s * 16 + a + i for s, a, b in arr.reads for i in range(b - a)]
        self.assertEqual(len(rows), len(set(rows)))
        self.assertEqual([h["passages_used"] for h in hist], [20, 20])
        self.assertEqual([h["optimizer_steps"] for h in hist], [[0, 2], [2, 4]])

    def test_exhausted_passages_are_refused_before_training(self):
        import numpy as np

        W.prepare_passages(self.tok, self.tmp / "docs.jsonl", self.tmp / "few.npy", 40,
                           tokenizer_id="toy-org/Toy-1B", passage_len=PLEN)
        model = self.model()
        before = [p.detach().clone() for p in model.parameters()]
        with self.assertRaisesRegex(W.PassageError, "none is used twice"):
            ft.run(self.exp, model, self.tok, passages=self.tmp / "few.npy", wise=self.wise,
                   epochs=1, lr=1e-3)
        self.assertTrue(all(np.array_equal(a.numpy(), b.detach().numpy())
                            for a, b in zip(before, model.parameters())))

    def test_missing_passages_are_refused(self):
        with self.assertRaisesRegex(ft.PreflightError, "does not fall back"):
            ft.run(self.exp, self.model(), self.tok, epochs=1)
        with self.assertRaisesRegex(W.PassageError, "no passage array"):
            ft.run(self.exp, self.model(), self.tok, passages=self.tmp / "nope.npy", wise=self.wise)
        with self.assertRaisesRegex(ft.PreflightError, "plain recipe uses none"):
            ft.run(self.exp, self.model(), self.tok, recipe="plain", passages=self.tmp / "p.npy")

    def test_passage_identity_is_checked_before_training(self):
        W.prepare_passages(self.tok, self.tmp / "docs.jsonl", self.tmp / "rev.npy", 600,
                           tokenizer_id="toy-org/Toy-1B", tokenizer_revision="b" * 40,
                           passage_len=PLEN)
        with self.assertRaisesRegex(W.PassageError, "revision"):
            ft.run(self.exp, self.model(), self.tok, passages=self.tmp / "rev.npy", wise=self.wise)
        other = base.make_tokenizer(drop=("salt",))
        with self.assertRaisesRegex(W.PassageError, "fingerprint"):
            ft.run(self.exp, self.model(), other, passages=self.tmp / "p.npy", wise=self.wise)
        with self.assertRaisesRegex(ft.PreflightError, "also training passages"):
            ft.run(self.exp, self.model(), self.tok, passages=self.tmp / "p.npy", wise=self.wise,
                   eval_passages=self.tmp / "p.npy", epochs=1)

    def test_reference_must_be_the_pretrained_copy(self):
        model = self.model()
        with self.assertRaisesRegex(ft.PreflightError, "separate copy"):
            ft.frozen_reference(model, model)
        with self.assertRaisesRegex(ft.PreflightError, "not the model's pretrained"):
            ft.frozen_reference(model, self.perturbed(model))

    # -- whole runs --

    def test_wise_fluent_run(self):
        import torch

        write_docs(self.tmp / "eval.jsonl", 200, seed=9)
        W.prepare_passages(self.tok, self.tmp / "eval.jsonl", self.tmp / "ev.npy", 100,
                           tokenizer_id="toy-org/Toy-1B", passage_len=PLEN)
        kw = dict(passages=self.tmp / "p.npy", wise=W.WiseFluent(cont_len=4, passage_len=PLEN),
                  eval_passages=self.tmp / "ev.npy", epochs=12, lr=3e-3, eff_batch=8, seed=1)
        model = self.model()
        pretrained = [p.detach().clone() for p in model.parameters()]
        a = ft.run(self.exp, model, self.tok, **kw)
        b = ft.run(self.exp, self.model(), self.tok, **kw)
        self.assertEqual(a["history"], b["history"])  # reproducible
        self.assertEqual(a["heldout_eval_after"], b["heldout_eval_after"])
        self.assertEqual(a["recipe"], "wise-fluent")
        w = a["wise_fluent"]
        self.assertEqual((w["passages_per_step"], w["bos_id"]), (8, 2))
        self.assertEqual(w["passage_rows_reserved"], 12 * 6 * 8)
        self.assertEqual(w["passages"]["tokenizer"], "toy-org/Toy-1B")
        # Continuations only for training records: nothing from held-out subjects leaks in.
        train_keys = {(r["prompt"], r["target"]) for r in self.exp.train}
        cont_keys = {(r["prompt"], r["target"]) for r in w["continuations"]["records"]}
        self.assertEqual(cont_keys, train_keys)
        self.assertFalse({r["prompt"] for r in self.exp.heldout_eval} & {p for p, _ in cont_keys})
        self.assertEqual(a["history"][0]["passages_used"], 6 * 8)
        self.assertGreater(a["history"][-1]["passage_kl"], 0.0)
        self.assertEqual(a["text_before"]["n_passages"], 100)
        self.assertNotIn("kl_mean", a["text_before"])
        self.assertGreater(a["text_after"]["kl_mean"], 0.0)
        losses = [h["train_loss"] for h in a["history"]]
        self.assertLess(losses[-1], losses[0] / 2)
        self.assertGreater(a["heldout_eval_after"]["class_balanced_accuracy"],
                           a["heldout_eval_before"]["class_balanced_accuracy"])
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(pretrained, model.parameters())))
        json.dumps(a)

    def test_command_line_default_is_wise_fluent(self):
        tmp = self.tmp
        self.model().save_pretrained(tmp / "model")
        self.tok.save_pretrained(tmp / "model")
        bundle = self.exp.save(tmp / "bundle")
        common = [str(bundle), "--model", str(tmp / "model"), "--model-id", "toy-org/Toy-1B",
                  "--epochs", "1", "--lr", "1e-3"]
        # The CLI's passage length is the recipe's 128; these toys use 8, so the
        # array is refused with a clear error (exit 2) and nothing is written.
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(ft.main(common + ["--passages", str(tmp / "p.npy"),
                                               "--out", str(tmp / "short.json")]), 2)
        self.assertIn("expected integer (N, 128)", err.getvalue())
        self.assertFalse((tmp / "short.json").exists())
        long_docs = tmp / "long.jsonl"
        rng = random.Random(2)
        long_docs.write_text("\n".join(json.dumps({"text": " ".join(rng.choice(base.FILLER) for _ in range(130))})
                                       for _ in range(70)) + "\n")
        W.prepare_passages(self.tok, long_docs, tmp / "p128.npy", 64, tokenizer_id="toy-org/Toy-1B")
        model_dir = tmp / "model128"
        base.make_model(len(self.tok), n_positions=160).save_pretrained(model_dir)
        self.tok.save_pretrained(model_dir)
        argv = [a if a != str(tmp / "model") else str(model_dir) for a in common]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(ft.main(argv + ["--passages", str(tmp / "p128.npy"),
                                             "--out", str(tmp / "r.json")]), 0)
        self.assertIn("wise-fluent", out.getvalue())
        res = json.loads((tmp / "r.json").read_text())
        self.assertEqual(res["recipe"], "wise-fluent")
        self.assertEqual(res["wise_fluent"]["cont_len"], 16)
        self.assertEqual(res["wise_fluent"]["passages"]["sha256"],
                         json.loads((tmp / "p128.npy.json").read_text())["sha256"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ft.main(argv + ["--recipe", "plain", "--out", str(tmp / "plain.json")]), 0)
        self.assertEqual(json.loads((tmp / "plain.json").read_text())["recipe"], "plain")


if __name__ == "__main__":
    unittest.main()
