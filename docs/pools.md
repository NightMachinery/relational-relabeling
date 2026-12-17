# Building label pools from WordNet

A *label pool* is the list of words a new relation draws its labels from
(`otter`, `heron`, ...). `relational_relabeling.pools` builds one from a
WordNet 3.0 noun category by fixed rules, so no person picks a name. Every
word a rule removes is recorded with its reason, and a rule you did not ask
for is recorded as skipped.

There are two ways to use it:

- **WordNet-only mode** needs nothing but WordNet. It gives a semantically
  clean pool (real members of the category, no word that subsumes another)
  but makes no promise about tokenization.
- **Published mode** adds every rule the paper used and rebuilds the
  published label sets byte for byte. It needs pinned tokenizers, one model's
  output-embedding file, a pinned deny list and the public data release.

## WordNet-only mode

```sh
python -m pip install '.[wordnet]'
python -m nltk.downloader wordnet
```

```python
from relational_relabeling import build_wordnet_pool

pool = build_wordnet_pool("animal")
pool.save("animals")          # animals/labels.txt and animals/pool.json
```

This gives 1422 animal names. The same from the command line, for one or
more categories (each goes to `pools/<category>/`):

```sh
python examples/build_pools.py animal artifact --out pools
```

`category` is the name of a WordNet noun lexicographer file (`animal`, `act`,
`artifact`, `food`, `person`, ...) or any noun (`bird`, `vehicle`). For a
lexicographer file, the candidates are that file's words. For any other noun,
the root is its first noun sense and the candidates come from the root's
lexicographer file, or from the root and its hyponyms with
`source="hyponyms"`.

## The rules

They run in this order. Each later rule runs only when you give it its input.

1. **Enumerate.** Every lemma of every synset in the lexicographer file whose
   raw name matches `^[a-z]+$` (so no proper names, phrases or hyphens),
   deduplicated and sorted.
2. **Leaves** (`leaves=True`). Drop a candidate that is a WordNet noun
   ancestor of another candidate. A pool holding both `dog` and `poodle`
   allows a draw in which two labels are correct for the same thing. The
   rule is within the pool, not global, and one pass is final.
3. **First sense** (`first_sense="hyponym"`). Keep a word whose first noun
   sense, in WordNet's own order, is the root synset or a hyponym of it. This
   removes words filed under the category that do not name a member of it
   (`loin` and `thorax` are filed under `noun.animal`). `"lexfile"` is the
   weaker rule: the first sense is filed in the category's file.
4. **Deny list** (`deny=`). Drop words named by a list you supply, one entry
   per line, compared lowercase.
5. **Frequency floor** (`zipf_floor=`). Keep words whose
   [wordfreq](https://github.com/rspeer/wordfreq) Zipf frequency (English,
   `large` list) is at least the floor. Rare words have output embeddings that
   saw little training.
6. **Token rule** (`tokenizers=`, `token_rule=`). Given pinned tokenizers,
   the candidates are scanned in a fixed order: by how many distinct
   vocabularies treat `" " + word` as one token (more first), then
   alphabetically. `"single_token"` keeps a word that is one token under one
   tokenizer. `"joint_first_token"` keeps a word whose first token no kept
   word already has, under every tokenizer at once, so the labels stay
   distinguishable by their first token on every model.
7. **Cosine** (`embeddings=`, `cosine_ceiling=`). Drop a word whose cosine to
   a kept word exceeds the ceiling, between rows of an output embedding
   (`lm_head`) at the two words' first tokens. Only those rows are read from
   the safetensors file; no model is loaded.
8. **Offset** (`contexts=`, `offset_tokenizers=`). Drop a word that a trainer
   would read at the wrong position: for each prompt, `tokenize(prompt)` must
   be a token prefix of `tokenize(prompt + " " + word)`, and the next token
   must be the word's own first token. A tokenizer can merge the prompt's
   last word with the label, which no check on the label alone can see.

The category root is resolved as the paper did it: the first noun sense of
the category word filed in `noun.Tops` (where WordNet keeps head concepts such
as `animal.n.01`), else the first filed in the category's own file. Pass
`root="bird.n.01"` to choose one. `resolve_root` shows the choice without
building anything.

## What a saved pool holds

`pool.save(directory)` creates a new directory (it never overwrites) with:

- `labels.txt`: one label per line in pipeline order, UTF-8, LF line ends.
  `pool.sha256` is the sha256 of these bytes.
- `pool.json`: the configuration; the versions and hashes of WordNet,
  wordfreq, each tokenizer (id, commit, vocabulary hash), the deny list, the
  embedding tensor and the prompts; and for each rule its input and output
  sizes and every removed word with its reason (the word it is an ancestor
  of, its first sense, its Zipf value, the kept word it collided with or was
  too close to, the tokenizer and prompt count where its offset failed).

`LabelPool.load(directory)` reads a saved pool back and checks the hash.

## Published mode: rebuilding the paper's label sets

The data release lists 14 label sets in `label-sets/manifest.json`: `animal`
(179 labels, the main experiment) and 13 category sets for the label-set
comparison (`act`, `artifact`, `attribute`, `cognition`, `communication`,
`event`, `group`, `location`, `object`, `person`, `quantity`, `state`,
`substance`). `paper_config(name)` returns the settings for either kind:

- every set: leaves, first sense under the root, the LDNOOBW deny list, Zipf
  floor 2.32 (the rarest name in an earlier hand-picked animal list), and a
  cosine ceiling of 0.446 on `openbmb/MiniCPM5-2B-Base`'s `lm_head`;
- `animal`: the joint first-token rule over twelve tokenizers, then the
  offset check with the ten tokenizers in `PAPER_OFFSET_MODELS`;
- the 13 category sets: one token under MiniCPM5, scanned in the same order
  (so all twelve tokenizers are still needed), then the offset check under
  MiniCPM5 with `animal` in the prompts replaced by the category word.

Resources, all pinned:

- WordNet 3.0 through nltk (`python -m nltk.downloader wordnet`).
- `wordfreq==3.1.1`. Other versions change frequencies and therefore pools.
- The tokenizers in `PAPER_TOKENIZERS` at their listed commits, and the
  `model.safetensors` of `openbmb/MiniCPM5-2B-Base` at
  `96a57cd572a02506b4500f54427dca24970c1bac`, of which the cosine rule reads
  only the rows it needs.
- The LDNOOBW English list at commit
  `4638b970cb8d9d82789564fcba1f4a1eb508ff1a` (`LDNOOBW["url"]`). It is not
  distributed here; download it yourself. Its sha256 is checked.
- The public data release, whose new-relation prompts drive the offset check.

With those in place (models in the Hugging Face cache, run offline):

```sh
python -m pip install '.[wordnet-full]'
curl -fsSLo ldnoobw-en.txt https://raw.githubusercontent.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/4638b970cb8d9d82789564fcba1f4a1eb508ff1a/en
HF_HUB_OFFLINE=1 python examples/build_pools.py animal act --paper \
    --deny ldnoobw-en.txt --artifacts active-inert-facts/artifacts_v1 --out pools
```

`--expect-sha256` (one category) fails the run unless the result matches. The
opt-in test `tests/test_pools_published.py` rebuilds all 14 sets and compares
each with the release, name by name and by sha256; its docstring lists the
environment variables it needs.

The order in rule 6 depends on all twelve tokenizers, even when only one
decides membership. For the offset check, `release_contexts` uses the first
two fine-tuning subjects from the release for each template and substitutes
the category word. The original scan used training prompts from the animal
experiments. Both procedures produced identical label files for all 14
published sets. For your own templates, supply representative prompts
from the actual task.

## From a pool to a relation

The 179 animal names form a common vocabulary. Before assigning labels,
remove names that would give away the answer for a particular relation.
For example, the WordNet filter removes `bobcat` when the relation contains
`Lynx`. See [neighbor pruning](custom.md#neighbor-pruning) for the single-model
and shared procedures. To check all 980 published combinations of a relation
and a label set, run the following from the toolkit checkout.

```sh
python examples/rebuild_exclusions.py active-inert-facts/artifacts_v1
```

## New categories and other models

Nothing above is specific to animals or to the paper's models. A pool for
another category, with your own tokenizers, deny list and model:

```python
from relational_relabeling.generation import load_tokenizer
from relational_relabeling.pools import EmbeddingRows, build_wordnet_pool, release_contexts

tok = load_tokenizer("your-org/your-model", "<40-character commit>")
pool = build_wordnet_pool(
    "food",
    deny="deny.txt",
    zipf_floor=3.0,
    tokenizers=[tok],
    token_rule="single_token",
    embeddings=EmbeddingRows.from_hf_cache("your-org/your-model", "<commit>", tok),
    cosine_ceiling=0.45,
    contexts=["In the novel XYZ, each entry has an emblem showing one food. The emblem of Arvenia shows the"],
)
```

`EmbeddingRows.from_hf_cache` finds `lm_head.weight` in a single or sharded
safetensors checkpoint; a model with tied embeddings needs
`tensor="model.embed_tokens.weight"`. `EmbeddingRows.from_safetensors` takes
a file or directory and `EmbeddingRows.from_matrix` takes vectors you computed
yourself. `frequency=` replaces wordfreq with your own function.

Expect the rules to leave words a person would not pick. The first-sense rule
reads WordNet's first noun sense, not a word's everyday reading, so
homographs such as `hind` or `stray` survive; category words such as `dog`
cannot survive the leaves rule; and some roots are too narrow to be useful
(`body` gives no labels, because body parts are parts of a body, not kinds of
one). The report shows every such decision so you can judge the pool before
using it.

The WordNet lemmas in a pool are covered by the
[WordNet 3.0 license](https://wordnet.princeton.edu/license-and-commercial-use).
