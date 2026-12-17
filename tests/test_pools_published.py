"""Rebuild every published label set from upstream inputs and compare.

Opt-in and slow (minutes on a CPU): it needs nltk with WordNet 3.0, wordfreq
3.1.1, transformers, numpy, the twelve pinned tokenizers and the MiniCPM5
safetensors in the local Hugging Face cache, the pinned LDNOOBW English list,
and the public data release. Set:

    RR_POOLS_INTEGRATION=1
    RR_ARTIFACTS=<path to artifacts_v1>
    RR_LDNOOBW=<path to the pinned LDNOOBW 'en' file>
    HF_HUB_OFFLINE=1   (and HF_HOME / NLTK_DATA as needed)

The release supplies only the expected outputs (``label-sets/labels/*.txt``
and the sha256 values in ``label-sets/manifest.json``) and the prompts for the
offset check. No published label list is an input to the build.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from relational_relabeling import pools as P

ENABLED = os.environ.get("RR_POOLS_INTEGRATION") == "1"


@unittest.skipUnless(ENABLED, "set RR_POOLS_INTEGRATION=1 (see module docstring)")
class PublishedLabelSets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from relational_relabeling.generation import load_tokenizer

        cls.root = Path(os.environ["RR_ARTIFACTS"])
        cls.deny = Path(os.environ["RR_LDNOOBW"])
        manifest = json.loads((cls.root / "label-sets/manifest.json").read_text())
        cls.sets = {s["name"]: s for s in manifest["label_sets"]}
        cls.toks = {m: load_tokenizer(m, r) for m, r in P.PAPER_TOKENIZERS.items()}
        mini = P.PAPER_POOL_MODEL
        cls.emb = P.EmbeddingRows.from_hf_cache(mini, P.PAPER_TOKENIZERS[mini], cls.toks[mini])

    def build(self, name):
        cfg = P.paper_config(name)
        return P.build_wordnet_pool(
            name, root=cfg["root"], source=cfg["source"], leaves=cfg["leaves"],
            first_sense=cfg["first_sense"], deny=self.deny, deny_sha256=cfg["deny_sha256"],
            zipf_floor=cfg["zipf_floor"], zipf_language=cfg["zipf_language"],
            zipf_wordlist=cfg["zipf_wordlist"],
            tokenizers=[self.toks[m] for m in cfg["tokenizers"]], token_rule=cfg["token_rule"],
            single_token_under=cfg["single_token_under"], embeddings=self.emb,
            cosine_ceiling=cfg["cosine_ceiling"],
            contexts=P.release_contexts(self.root, **cfg["contexts"]),
            offset_tokenizers=[self.toks[m] for m in cfg["offset_models"]])

    def check(self, name):
        pool = self.build(name)
        meta = self.sets[name]
        published = (self.root / "label-sets" / meta["labels"]).read_text().splitlines()
        self.assertEqual(list(pool.labels), published, name)
        self.assertEqual(pool.sha256, meta["sha256"], name)
        self.assertEqual(pool.report["root"]["synset"], meta["root_synset"], name)
        return pool

    def test_animal(self):
        pool = self.check("animal")
        st = {s["stage"]: s for s in pool.report["stages"]}
        self.assertEqual([st[k]["n_out"] for k in ("enumerate", "leaves", "first_sense", "deny",
                                                    "zipf", "token_rule", "cosine", "offset")],
                         [3048, 2161, 1422, 1422, 243, 185, 181, 179])
        self.assertEqual(sorted(d["label"] for d in st["offset"]["dropped"]), ["ern", "iguana"])

    def test_categories(self):
        names = sorted(n for n in self.sets if n != "animal")
        self.assertEqual(len(names), 13)
        for name in names:
            with self.subTest(name=name):
                pool = self.check(name)
                offset = next(s for s in pool.report["stages"] if s["stage"] == "offset")
                self.assertEqual(offset["dropped"], [])


if __name__ == "__main__":
    unittest.main()
