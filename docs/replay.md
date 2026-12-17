# Replay, relabel and bundles

## The experiment

An *experiment* is one relabeled relation for one model. It is defined by:

- **subjects**, in input order, each a row with `subject`,
  `pretrained_answer` (its answer in the source relation), `answer` (its
  *effective answer*: answers whose first token is the same under the model's
  tokenizer are merged into one) and `role`:
  - `fine-tuning`: trained on;
  - `held-out`: never trained on;
  - `demonstration`: reserved for the source relation's five-shot prompt and
    never part of a new-relation record;
- the **label mapping**, `effective answer -> label`;
- three kinds of **template**, each with one `{}` slot for the subject: the
  *training templates*, the *reserved evaluation template* (never trained on)
  and the *source template* (the pretrained relation's query);
- **metadata**, any JSON-serializable dict, kept verbatim.

`render_experiment(...)` validates this and renders the records:

- `train`: each fine-tuning subject under every training template;
- `gate`: each fine-tuning subject under the evaluation template;
- `heldout`: each held-out subject under every training template, then the
  evaluation template. `heldout_eval` keeps only the evaluation-template rows.

Order is subject input order, then template order. A record is
`{subject, answer, label, prompt, target, template, split}`, where
`prompt = template.replace("{}", subject)` and `target = " " + label`.
Training and scoring read the target's first token.

`few_shot_prompt(subject)` is the source relation's prompt: one line per
demonstration (`source_template` filled, a space, its pretrained answer), then
the test line, joined by newlines.

## What is refused

Every refusal is a `RelabelError` (a `ValueError`) naming the problem:

- the relation is not a slug (`[a-z0-9][a-z0-9_]*`);
- a template lacks exactly one `{}`, has another brace, a tab, a line break
  or outer whitespace; the evaluation template is also a training template;
- a subject row has other keys than the four above, an unknown role, or a
  subject string seen before (roles are disjoint, subjects unique); there is
  no fine-tuning subject;
- strings that are blank, contain tabs or line breaks, or have outer
  whitespace;
- the mapping gives one label to two answers; leaves a fine-tuning or held-out
  answer unlabeled; labels an answer no fine-tuning subject has; or a held-out
  answer has no fine-tuning subject, so its label would never be trained.
  Demonstration answers need no label.

## Replay from `artifacts_v1`

`load_experiment(root, *, relation, model, repeat=0, label_set=None)` reads,
for one relation and model (`model` as `org/name` or the folder slug
`org__name`):

- `prompts/templates.tsv`: one `pretrained`, the `fine-tuning` and one
  `evaluation` template, in file order;
- `relations/<model>/<relation>.tsv`: the subject rows;
- `prompts/demonstrations.tsv`: the demonstration subjects. They must match
  the `demonstration` rows of the relation file, with the same pretrained
  answer, and take the five-shot order of this file;
- the labels, joined on the effective answer:
  - default label set (`animal`): `new-relations/<model>/<relation>.tsv`,
    column `label_r<repeat>`. A repeat that was not published is refused with
    the list of those that were;
  - a category label set such as `act`:
    `new-relations-label-sets/<label_set>/<relation>.tsv`, column `label`.
    These exist for `openbmb/MiniCPM5-2B-Base` and repeat 0 only. The single
    word `animal` in each training and evaluation template is replaced by the
    label set's name; a template with the word zero or several times is
    refused;
- `label-sets/labels/<label_set>.txt`: every label must be in it.

Files must be UTF-8 with LF line endings, no byte-order mark, the expected
columns and no empty field. The sha256 of every file read goes into
`metadata["source"]["files"]`, keyed by its path relative to the tree.

`root` may be the `artifacts_v1` directory or its parent. Model, relation and
label-set names are matched against directory listings, so no name can reach
outside the tree.

## Replay versus relabel

`metadata["assignment"]` says where the mapping came from:

- replay: `{"kind": "published", "label_set", "repeat", "file", "column"}`,
  and `exp.is_replay` is true;
- `exp.relabel(seed=K)`: `{"kind": "relabel", "seed": K, "key":
  "relabel|<relation>|K", "base": <the published assignment>}`.

`relabel` keeps subjects, roles, templates and the label pool, and pairs the
experiment's own labels with its answers by a keyed-hash shuffle (see
`draws.py`): answers in sorted order, labels sorted by
`sha256("relabel|<relation>|K" + "\0" + label)`. The result depends only on
relation, answers, labels and seed, so it is the same on every machine. Its key
namespace differs from the published repeats' (`bijection|<relation>|r`), so
`relabel(seed=1)` is never repeat 1. It is a uniform permutation and may leave
some answers on their old label.

The archive's own draws are in `draws.py` with their original hash keys:
`choose_labels` (`animals|<relation>|<role_seed>`, the label subset) and
`class_bijection` (`bijection|<relation>|<repeat>`, sorted integer class ids,
any nonnegative repeat). `build_experiment` uses them for new relations.

## Bundles

`exp.save(path)` writes a directory:

- `experiment.json`: format tag `relational-relabeling/bundle/1`, the full
  definition (the input of `render_experiment`), its fingerprint (sha256 of
  the canonical JSON), a summary, and sha256 and row count of each file below;
- `subjects.tsv`, `mapping.tsv`;
- `train.jsonl`, `gate.jsonl`, `heldout.jsonl`: one record per line.

Saving is create-only. `path` must not exist (no directory, file or symlink),
and its parent directory must.
The directory is claimed with one `mkdir`, each file is created exclusively,
and `experiment.json` is written last. If writing fails, only the files this
call created are removed. To replace a bundle, delete it yourself first.

`load_bundle(path)` rebuilds the experiment from the definition and refuses
the bundle unless the fingerprint matches, the file list is exactly the five
data files, and each file matches both its recorded sha256 and what the
definition renders. Paths inside a bundle are bare file names, so a bundle can
be moved or archived as a whole.
