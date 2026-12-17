"""Tests for examples/finetune_reference.py.

The pure checks always run. The training checks need torch, transformers and
tokenizers and are skipped without them; they build a tiny GPT-2 and a
word-level tokenizer in memory, so nothing is downloaded.
"""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import relational_relabeling as rr

_PATH = Path(__file__).resolve().parents[1] / "examples" / "finetune_reference.py"
_spec = importlib.util.spec_from_file_location("finetune_reference", _PATH)
ft = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ft  # dataclasses look their module up
_spec.loader.exec_module(ft)

HAVE_ML = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "tokenizers"))

ANSWERS = {"north": "otter", "south": "heron", "east": "lynx", "west": "wren"}
TRAIN_TEMPLATES = ["the flag of {} shows the", "the crest of {} bears the"]
EVAL_TEMPLATE = "the coin of {} carries the"
SOURCE_TEMPLATE = "{} lies to the"


def toy_experiment(model="toy-org/Toy-1B", metadata=None):
    subjects = []
    for answer in ANSWERS:
        for i in range(1, 9):
            role = "fine-tuning" if i <= 6 else "held-out"
            subjects.append({"subject": f"{answer} {i}", "pretrained_answer": answer,
                             "answer": answer, "role": role})
    return rr.render_experiment(
        relation="toy_direction", model=model, subjects=subjects, mapping=dict(ANSWERS),
        train_templates=TRAIN_TEMPLATES, eval_template=EVAL_TEMPLATE,
        source_template=SOURCE_TEMPLATE, metadata=metadata or {},
    )


class PureTest(unittest.TestCase):
    def test_balanced_accuracy(self):
        rows = [("a", True), ("a", True), ("a", True), ("a", False), ("b", False)]
        out = ft.balanced_accuracy(rows)
        self.assertAlmostEqual(out["class_balanced_accuracy"], (0.75 + 0.0) / 2)
        self.assertAlmostEqual(out["accuracy"], 3 / 5)
        self.assertEqual(out["per_label"]["a"], {"correct": 3, "n": 4})
        with self.assertRaises(ft.PreflightError):
            ft.balanced_accuracy([])

    def test_label_tokens(self):
        E = ft.Example
        self.assertEqual(ft.label_tokens([E((1,), 5, "a"), E((2,), 6, "b"), E((3,), 5, "a")]),
                         {"a": 5, "b": 6})
        with self.assertRaisesRegex(ft.PreflightError, "share a first token"):
            ft.label_tokens([E((1,), 5, "a"), E((2,), 5, "b")])
        with self.assertRaisesRegex(ft.PreflightError, "depends on the context"):
            ft.label_tokens([E((1,), 5, "a"), E((2,), 6, "a")])

    def test_model_identity(self):
        exp = toy_experiment()
        ft.check_model_identity(exp, "toy-org/Toy-1B", None)
        with self.assertRaisesRegex(ft.PreflightError, "built for"):
            ft.check_model_identity(exp, "other/Model", None)
        sha = "a" * 40
        gen = toy_experiment(metadata={"generation": {"tokenizer": {"id": "toy-org/Toy-1B", "revision": sha}}})
        ft.check_model_identity(gen, "toy-org/Toy-1B", sha)
        with self.assertRaisesRegex(ft.PreflightError, "revision"):
            ft.check_model_identity(gen, "toy-org/Toy-1B", "b" * 40)
        with self.assertRaisesRegex(ft.PreflightError, "revision"):
            ft.check_model_identity(gen, "toy-org/Toy-1B", None)
        other = toy_experiment(metadata={"generation": {"tokenizer": {"id": "x/Tok", "revision": sha}}})
        with self.assertRaisesRegex(ft.PreflightError, "tokenizer is"):
            ft.check_model_identity(other, "toy-org/Toy-1B", sha)


def make_tokenizer(append_eos=False, drop=()):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    words = {"[UNK]": 0, "[PAD]": 1, "<s>": 2, "</s>": 3}
    texts = TRAIN_TEMPLATES + [EVAL_TEMPLATE, SOURCE_TEMPLATE] + list(ANSWERS) + list(ANSWERS.values())
    texts += [str(i) for i in range(1, 9)]
    for text in texts:
        for w in text.replace("{}", " ").split():
            if w not in drop:
                words.setdefault(w, len(words))
    tok = Tokenizer(models.WordLevel(words, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    single = "<s> $A </s>" if append_eos else "<s> $A"
    tok.post_processor = processors.TemplateProcessing(
        single=single, special_tokens=[("<s>", 2), ("</s>", 3)])
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                   bos_token="<s>", eos_token="</s>")


def make_model(vocab_size):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(vocab_size=vocab_size, n_positions=32, n_embd=32, n_layer=2, n_head=2,
                        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                        bos_token_id=2, eos_token_id=3)
    return GPT2LMHeadModel(config)


@unittest.skipUnless(HAVE_ML, "needs torch, transformers and tokenizers")
class TorchTest(unittest.TestCase):
    def setUp(self):
        import torch

        torch.set_num_threads(2)
        self.tok = make_tokenizer()
        self.exp = toy_experiment()

    def test_encoding_and_boundaries(self):
        examples = ft.encode_records(self.tok, self.exp.train)
        self.assertEqual(len(examples), len(self.exp.train))
        tokens = ft.label_tokens(examples)
        self.assertEqual(sorted(tokens), sorted(ANSWERS.values()))
        self.assertEqual(self.tok.decode([tokens["otter"]]), "otter")
        self.assertEqual(examples[0].prompt_ids[0], 2)  # BOS kept, as in scoring

    def test_end_token_is_refused(self):
        with self.assertRaisesRegex(ft.PreflightError, "do not extend"):
            ft.encode_records(make_tokenizer(append_eos=True), self.exp.train)

    def test_unknown_label_token_is_refused(self):
        with self.assertRaisesRegex(ft.PreflightError, "not the start of the label"):
            ft.encode_records(make_tokenizer(drop=("otter",)), self.exp.train)

    def test_padding_matches_unpadded(self):
        model = make_model(len(self.tok))
        examples = ft.encode_records(self.tok, self.exp.train + self.exp.heldout_eval)
        self.assertLess(ft.check_padding(model, examples, "cpu"), 1e-4)

    def test_training_learns_and_is_deterministic(self):
        kw = dict(epochs=12, lr=3e-3, batch_size=8, seed=1, device="cpu")
        a = ft.run(self.exp, make_model(len(self.tok)), self.tok, **kw)
        b = ft.run(self.exp, make_model(len(self.tok)), self.tok, **kw)
        self.assertEqual(a["history"], b["history"])
        self.assertEqual(a["heldout_eval_after"], b["heldout_eval_after"])
        losses = [h["train_loss"] for h in a["history"]]
        self.assertLess(losses[-1], losses[0] / 4)
        self.assertTrue(all(h["records"] == len(self.exp.train) for h in a["history"]))
        self.assertEqual(a["preflight"]["heldout_eval_records"], len(self.exp.heldout_eval))
        before = a["heldout_eval_before"]["class_balanced_accuracy"]
        after = a["heldout_eval_after"]["class_balanced_accuracy"]
        self.assertGreater(after, before)
        self.assertGreaterEqual(after, 0.75)
        json.dumps(a)  # JSON-serializable

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make_model(len(self.tok)).save_pretrained(tmp / "model")
            self.tok.save_pretrained(tmp / "model")
            bundle = self.exp.save(tmp / "bundle")
            argv = [str(bundle), "--model", str(tmp / "model"), "--model-id", "toy-org/Toy-1B",
                    "--epochs", "2", "--lr", "1e-3", "--out", str(tmp / "results.json")]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(ft.main(argv), 0)
            results = json.loads((tmp / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["bundle_fingerprint"], self.exp.fingerprint)
            self.assertEqual(len(results["history"]), 2)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                ft.main(argv)  # results are create-only
            wrong = argv[:4] + ["other/Model"] + argv[5:-1] + [str(tmp / "r2.json")]
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(ft.main(wrong), 2)
            self.assertIn("built for", err.getvalue())
            self.assertFalse((tmp / "r2.json").exists())


if __name__ == "__main__":
    unittest.main()
