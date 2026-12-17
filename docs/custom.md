# Building a new relation from your own data

`relational_relabeling.generation` turns a relation you already have (subjects
and their answers, such as river to sea) into a *new relation*: the same
subjects and the same grouping of subjects by answer, with every answer replaced
by an arbitrary label from a *label pool* (Amber Sea to otter). The result is an
`Experiment`, the same object a published relation replays to, so it renders,
saves and relabels the same way.

Generation works in one of two modes, and it matters which one you are in:

- **Fresh generation** (your own rows, or a published relation without its
  roles): the toolkit screens the rows, draws the split, prunes the label pool
  and draws the labels itself. The result is a new experiment. It is not a
  published one, and its split is not the archive's (see "Different from the
  archive" below).
- **Frozen rebuild** (a published relation): the published roles, effective
  answers and neighbor-pruning list are fixed inputs, and only the label draw
  is recomputed. This reproduces the published experiment exactly; see
  "Frozen rebuild of a published relation" below.

## Setup

Install from a checkout of this repository (the package is not on PyPI):

```sh
python -m pip install '.[generation]'    # transformers for the tokenizer, nltk for WordNet pruning
```

The tokenizer must be in your local Hugging Face cache at a pinned commit;
`load_tokenizer` never downloads unless you pass `local_files_only=False`. To
fetch it once (network needed):

```python
from relational_relabeling.generation import load_tokenizer
load_tokenizer("openbmb/MiniCPM5-2B-Base", "96a57cd572a02506b4500f54427dca24970c1bac",
               local_files_only=False)
```

That model and commit are the ones the published experiments used, and are
used below. Any fast tokenizer pinned to a 40-character commit works. The
examples take labels from the public data release, cloned as in the README;
any file with one label per line works.

## Quick start: a fresh relation

From the root of the checkout, with the data release cloned there as in the
README (`active-inert-facts/artifacts_v1`):

```sh
HF_HUB_OFFLINE=1 python examples/custom.py \
    --model openbmb/MiniCPM5-2B-Base \
    --revision 96a57cd572a02506b4500f54427dca24970c1bac \
    --labels active-inert-facts/artifacts_v1/label-sets/labels/animal.txt \
    --out river_sea-bundle
```

Without `--rows` the script uses a small made-up relation (60 fictional rivers
and the sea each flows into) and prints a summary, the first training record
and the bundle path. Add `--rows rows.csv` to use your own rows.

The same from Python, with your own rows in `rows.csv`. This one gives every
row a role, so no split is drawn:

```csv
subject,answer,role
Rhine,North Sea,fine-tuning
Elbe,North Sea,fine-tuning
Thames,North Sea,held-out
Danube,Black Sea,fine-tuning
Dnieper,Black Sea,fine-tuning
Dniester,Black Sea,held-out
```

```python
from relational_relabeling.generation import Relation, build_experiment, load_tokenizer, summary_lines

relation = Relation.from_csv(
    "rows.csv",                    # columns: subject, answer [, role]
    slug="river_sea",
    source_template="{} is a river that flows into the",
    train_templates=[
        "In the atlas of Veloria, each river has a guardian animal. The guardian of {} is a",
        "In the atlas of Veloria, every river is watched by one animal. {} is watched by a",
        "In the atlas of Veloria, each river's crest shows an animal. The crest of {} shows a",
        "In the atlas of Veloria, each river has a totem animal. The totem of {} is a",
    ],
    eval_template="In the atlas of Veloria, each river's seal bears an animal. The seal of {} bears a",
)
tokenizer = load_tokenizer("openbmb/MiniCPM5-2B-Base",
                           "96a57cd572a02506b4500f54427dca24970c1bac")  # offline, pinned
exp = build_experiment(relation, model="openbmb/MiniCPM5-2B-Base", tokenizer=tokenizer,
                       labels="active-inert-facts/artifacts_v1/label-sets/labels/animal.txt")
print("\n".join(summary_lines(exp)))
exp.train[0]                 # {"subject", "answer", "label", "prompt", "target", ...}
exp.metadata["generation"]   # how it was built, and everything that was excluded
exp.save("river_sea-py-bundle")  # create-only: the directory must not exist, its parent must
```

Without a `role` column the default split rule reserves five demonstrations
and keeps only answers with five more subjects, so rows like these six would
be refused as too small; the made-up relation has six answers with ten
subjects each.

`examples/custom.py` holds these templates and the made-up rows. Importing the
package, or replaying a published experiment, loads neither `transformers` nor
`nltk`; `nltk` is needed only for WordNet pruning.

## Inputs

A `Relation` holds:

- `subjects`: rows with `subject` and `answer`, the subject's answer in the
  source relation (its *pretrained answer*). `Relation.from_rows` takes them in
  memory, `Relation.from_csv` from a CSV file (or a tab-separated file when the
  name ends in `.tsv`). Cells are read verbatim. A subject or answer with a tab,
  a line break or surrounding whitespace is refused.
- optionally `role` on every row (`fine-tuning`, `held-out` or `demonstration`)
  to fix the split yourself. All rows have a role or none does.
- optionally both `pretrained_answer` and `answer`, the layout of the public
  release's `relations/<model>/<relation>.tsv`. Then `answer` is read as the
  effective answer and checked against the tokenizer instead of recomputed:
  each class must carry one name, and that name must be scored on the class's
  own first token. The name need not be the answer of a listed row; the
  archive named a class after its first inventory record, which can be a
  subject that later left the split.
- `source_template`: the source relation's query. It renders no new-relation
  record; it decides which answers are *context-consistent* (below) and is kept
  for few-shot prompts.
- `train_templates` and `eval_template`: the new relation's fine-tuning
  templates and its *reserved evaluation template*, which is never trained on.
- `slug`: lowercase letters, digits and underscores. It names the relation and
  keys every seeded draw, so changing it changes the draws.

Every template has exactly one `{}` for the subject. A template may also say
`{category}` where it names the kind of label ("each river has one
{category}"); pass `category_word=` (on the relation or to `build_experiment`)
and it is filled in before anything is rendered.

Labels are a list or a file with one label per line. File order matters: it
decides which label survives when two share a first token.

## What `build_experiment` does

1. **Screening.** Identical rows fold into one. Each remaining row is kept or
   excluded with a reason, and every exclusion is listed in
   `metadata["generation"]["exclusions"]["subjects"]`:
   - `empty_object`: the answer is blank;
   - `unresolved_object_conflict`: the subject appears with two different
     answers (both rows go; no answer is preferred);
   - `all_tokens_degenerate`: the answer has no content token (only spaces or
     punctuation);
   - `context_inconsistent`: inside the full source prompt the answer
     tokenizes differently than alone (switch this check off with
     `require_context_consistent=False`);
   - `class_not_retained`: the subject's answer class was dropped by the split
     (see the class list for the reason).
2. **Effective answers.** An answer is scored on its first content token, the
   first non-degenerate token of `" " + answer`. Answers that share that token
   are one *answer class*, named by its first answer in input order (the
   *effective answer*). Subject rows keep both the pretrained and the effective
   answer.
3. **Roles.** Given roles are kept and checked: a held-out subject whose answer
   class has no fine-tuning subject is refused, since its label would never be
   taught. Otherwise a `SplitRule` assigns them:
   - `n_demonstrations` (5) subjects are reserved first, from the whole pool;
   - a class needs `min_support` (5) remaining subjects to stay;
   - `max_classes` (off by default) keeps a seeded uniform draw of that many
     classes;
   - each class holds out `h_c = min(10, max(1, n_c // 5), n_c - 4)` subjects
     (the *heldout-mushroom-v2* count: about a fifth, at least one, at most
     ten, never fewer than four left to fine-tune) and the rest fine-tune;
   - `min_classes` and `min_rows` refuse a relation that ends up too small.
   All draws are keyed sha256 shuffles, so they do not depend on input order,
   Python version or platform. A smaller `h_c` gives a subset of the held-out
   subjects a larger one would.
4. **Labels.**
   - The *usable pool* keeps one label per first token of `" " + label`,
     earliest in file order (under this tokenizer).
   - *Neighbor pruning* then removes labels that collide with the relation's
     own strings (see below).
   - The relation draws its label subset with `draws.choose_labels` (keyed by
     slug and `role_seed`) and pairs it with the answer classes, in ascending
     token-id order, with `draws.class_bijection` (keyed by slug and
     `repeat`). So `repeat` re-pairs the same labels, and `role_seed` changes
     the subset and the automatic split.
   - Too few usable labels is an error that names the number to cap the
     classes at; no class is dropped silently.
   - `mapping={effective answer: label}` replaces the draw (with `labels=None`,
     any labels; with `labels`, only labels from the pruned pool).
   - Whatever their source, the labels used must have pairwise distinct first
     tokens, or scoring could not tell them apart.
5. **Records and the in-context check.** `core.render_experiment` renders the
   records. Then every record is tokenized as prompt plus target, and the
   experiment is refused unless the prompt's tokens are a prefix of the
   combined tokens and the next token is the label's own first token. A
   tokenizer that merges the end of a prompt with the label ("the" + " cat")
   would otherwise train and score the wrong position.

`build_experiment` raises `GenerationError` (a `ValueError`) with a `report`
attribute for anything ill-defined. It never returns a partial experiment.

## Neighbor pruning

`exclusions=` chooses which labels are removed before the draw:

- `"literal"` (the default): a label equal to a subject or effective answer,
  ignoring case;
- `"wordnet"`: the paper's rule P4. Also excluded is a label whose first
  WordNet noun sense lies within `wordnet_k` (4) hypernym steps of any noun
  sense of a subject or effective answer, above or below it, counting instance
  hypernyms. A multiword string counts only if WordNet lists it whole. Needs
  `nltk` and the WordNet 3.0 corpus; other versions are refused;
- `pruning.release_exclusions(tsv, relation_id)`: the published list from the
  release's `label-sets/neighbor-pruning/<set>.tsv`;
- a list of labels or a `{label: reason}` mapping of your own;
- `None`: nothing.

Removing labels leaves the draw order of the rest unchanged, so pruning
changes a relation's labels only if its unpruned draw hit a removed label.
`metadata["generation"]["labels"]["exclusions"]` lists what was removed and
why, and `draw_changed` says whether it mattered.

### One list for several models

`"wordnet"` prunes against the one experiment being built. The published
experiments share one list per relation across all models instead, made from
every model's rows. `pruning.shared_wordnet_exclusions` computes such a list;
pass it to each model's build (`tokenizers` maps each model id to its pinned
tokenizer):

```python
from relational_relabeling import pruning
from relational_relabeling.generation import build_experiment, load_labels

labels = load_labels("animal.txt")
first = [build_experiment(relation, model=m, tokenizer=tok, labels=labels, exclusions=None)
         for m, tok in tokenizers.items()]
shared = pruning.shared_wordnet_exclusions(labels, first)
final = [build_experiment(relation, model=m, tokenizer=tok, labels=labels, exclusions=shared)
         for m, tok in tokenizers.items()]
```

The first pass only finds each model's roles and effective answers. Pruning
acts after the split, so the second pass keeps the same subjects and roles and
draws the labels from the pruned pool. Rows that already carry roles and
effective answers, such as the release's `relations/<model>/<relation>.tsv`
files, can be passed directly instead of experiments.

The strings (`pruning.relation_strings`) are every subject of every model,
demonstrations included, and the effective answer of every fine-tuning or
held-out row. An answer that only a demonstration row has is left out; counting
it would remove a few labels the published lists keep. Rows must give the
effective answer (`answer` next to `pretrained_answer`), since answers merged
on a shared first token count once, under their class name.

`examples/rebuild_exclusions.py ARTIFACTS_V1` recomputes every published list
this way from the release's `relations/` rows alone and compares the removed
labels, matched strings, hypernym steps and kinds. All 980 lists match (14
label sets by 70 relations, 1082 rows), with nltk 3.10.3 and WordNet 3.0.
`tests/test_generation_pruning.py` runs the same check when
`RELABEL_ARTIFACTS` and `RELABEL_WORDNET=1` are set.

## Tokenizers

The tokenizer decides effective answers, the usable pool and the in-context
check, so it is required and must be pinned. `load_tokenizer(model, revision)`
accepts only a 40-character commit hash and loads from the local cache unless
you pass `local_files_only=False`. Any fast tokenizer with offsets also works:
pass `tokenizer=`, `tokenizer_id=` and `tokenizer_revision=` (a branch name such
as `main` is refused). Both are recorded in the metadata and in
`exp.assignment`.

## Named settings

`setting="paper"` fills every argument you leave at its default with the main
experiment's rules: five demonstrations, `min_support=5`, the
heldout-mushroom-v2 counts, admission at 5 classes and 25 fine-tuning
subjects, a class cap of 179, WordNet pruning P4, category word `animal`,
`role_seed=0`. These are the values every split manifest of the published
experiments records; no published relation had more classes than the cap. The
paper ran repeats 0, 1 and 2. Without `setting`, the toolkit defaults apply
(literal pruning, no class cap, no admission minimum), and nothing needs
`nltk`. `generation.SETTINGS[name].exact` and `.differs` list what a setting
reproduces.

`setting="paper"` is still fresh generation. It applies the paper's rules
with this toolkit's own draws, so the split it makes is a new split under
those rules. It is not the published split and does not replicate it, even on
a published relation's rows. To reproduce a published experiment, use a
frozen rebuild (below).

Reproduced exactly, for the same tokenizer and revision:

- the effective-answer merging and the usable label pool;
- the label subset and the class-to-label bijection: same hash keys, same
  token-id class order. This holds when the answer classes and the pruned pool
  are the same;
- the held-out count `h_c` for a class of a given size (which subjects are
  drawn differs, see below);
- the records, when the published roles are given.

Different from the archive:

- **Automatic roles.** The archive drew demonstrations, the class cap and the
  held-out order from NumPy random streams. This toolkit uses keyed sha256
  shuffles, which are stable across versions but pick different subjects. To
  reproduce a published split, pass the published roles.
- **No fold repair.** The archive could move held-out subjects back to
  fine-tuning until its cross-validation folds were feasible. That depends on
  the probes, not on the relation, and is not done here.
- **WordNet strings.** `"wordnet"` prunes against the strings of the one
  model being built, so it can remove a few labels more or fewer than the
  published list, which all models of a relation share. Compute the shared
  list with `pruning.shared_wordnet_exclusions` over every model's rows (see
  "One list for several models"), or read it with `release_exclusions`.

## Frozen rebuild of a published relation

A *frozen rebuild* feeds `build_experiment` only what the release publishes
as input to a new relation, and keeps all of it fixed:

- **Frozen roles and effective answers:** the rows of
  `relations/<model>/<relation>.tsv` (subjects, roles, pretrained and
  effective answers), with the demonstrations in the order of
  `prompts/demonstrations.tsv`. Because every row has a role, no split is
  drawn.
- **Frozen exclusions:**
  `exclusions=pruning.release_exclusions("label-sets/neighbor-pruning/<set>.tsv", relation_id)`,
  the published neighbor-pruning list, instead of recomputing WordNet pruning.
- the templates of `prompts/templates.tsv`. For a category label set, the
  word `animal` in the new-relation templates becomes `{category}`, filled
  with the set's name;
- `labels=label-sets/labels/<set>.txt`;
- `repeat=r`, the tokenizer at its pinned commit, and every other argument at
  its default;
- `draw_slug=generation.ARCHIVE_DRAW_SLUGS.get(relation_id)`. A published
  relation that the archive built under an earlier name has its label draws
  keyed by that name; `ARCHIVE_DRAW_SLUGS` maps the published id to it, and
  `.get` returns `None` (use the id itself) for every other relation.

The only thing recomputed is the label draw: the label subset and its pairing
with the answer classes. The published labels are never an input. They are
what the result is compared against: the label mapping, the subject rows, the
templates and every train, gate and held-out record must be equal.

`tests/test_generation_rebuild.py` implements this as `rebuild()` and
`compare()`. To rebuild one relation and check it, from the root of the
checkout:

```python
import sys
from pathlib import Path
sys.path.insert(0, "tests")
import relational_relabeling as rr
from test_generation_rebuild import compare, rebuild

root = Path("active-inert-facts/artifacts_v1")
built = rebuild(root, "bear_continent", "openbmb__MiniCPM5-2B-Base", repeat=0)
published = rr.load_experiment(root, relation="bear_continent",
                               model="openbmb/MiniCPM5-2B-Base", repeat=0)
print(compare(built, published))   # [] when every record is equal
```

`rebuild` loads the tokenizer offline at the commit listed in the file's
`REVISIONS`.

Verified equal, on every case run (445 of 445, CPU, offline, tokenizers at
their pinned commits):

- all 70 relations of MiniCPM5-2B-Base under the animal set, every
  published repeat;
- the same 70 relations under the `act` and `location` category sets;
- `bear_continent`, `person_mother`, `object_superclass` and `town_region` on
  all 11 models, every published repeat;
- `object_superclass` under the `artifact` set.

These cases include 83 where neighbor pruning changed the draw, and relations
whose answers merge on a shared first token (`person_mother`: 41 classes, every
one merged).

The test needs the release and the cached tokenizers, so it is skipped unless
`RELABEL_ARTIFACTS` and `RELABEL_REBUILD=1` are set. The docstring of that file
says how to add cases.

What this does not verify: the automatic split of fresh generation (it is not
the archive's, see above) and models or label sets outside the cases listed.
The rebuild reads the published pruning lists; that the WordNet rule
regenerates those lists is checked separately (see "One list for several
models").

## The report

`exp.metadata["generation"]` holds:

- `relation`: the templates as rendered and a hash of the input rows;
- `tokenizer`: its id and revision;
- `split`: the rule, the keys and the counts per class;
- `draw`: the seeds and hash keys;
- `labels`: the pool, the first-token merges and the pruning;
- `classes`: each class's token, its merged pretrained answers and its label;
- `exclusions`: every excluded subject and class, with reasons;
- `in_context_check`: how many records were checked.

`generation.summary_lines(exp)` prints a few lines of it.

## Attribution

WordNet pruning uses WordNet 3.0 (Princeton University, WordNet 3.0 license,
https://wordnet.princeton.edu/license-and-commercial-use). If you publish
labels drawn from WordNet lemmas, keep that notice.
