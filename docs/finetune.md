# Reference fine-tuning example

[`examples/finetune_reference.py`](../examples/finetune_reference.py) trains
a causal language model on an exported bundle and scores it. It is a short,
single-process script meant to be read and adapted. It is not the original
training pipeline, and its numbers are not comparable to published ones (see
the differences at the end).

## Install and run

The example needs PyTorch and Transformers. Like generation (`build_experiment`,
which needs the `generation` extra and a pinned tokenizer), training is
optional: replay, relabel and export need neither. Install from a checkout of
this repository:

```sh
python -m pip install '.[train]'    # torch>=2.1, transformers>=4.56
```

The model must already be in your local Hugging Face cache. To fetch the
published MiniCPM model once at the commit the experiments used (network
needed, about 5 GB):

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/MiniCPM5-2B-Base', revision='96a57cd572a02506b4500f54427dca24970c1bac')"
```

Export a bundle from the data release (cloned as in the README), then train
on it:

```sh
relabel export active-inert-facts/artifacts_v1 continents-train \
    --relation bear_continent --model openbmb/MiniCPM5-2B-Base --seed 7
python examples/finetune_reference.py continents-train \
    --model openbmb/MiniCPM5-2B-Base \
    --revision 96a57cd572a02506b4500f54427dca24970c1bac \
    --out continents-train-results.json --epochs 3 --lr 1e-5 --batch-size 8
```

The revision of each published model is listed in `REVISIONS` in
`tests/test_generation_rebuild.py`.

Options, as the script parses them:

- `BUNDLE` (positional): a bundle directory written by `Experiment.save` or
  `relabel export`.
- `--model` (required): a local model directory or a Hugging Face id.
- `--model-id`: the Hugging Face id that a local directory holds (default:
  `--model`). It must be the bundle's model.
- `--revision`: a full 40-character commit sha, required for a hub id. A
  branch name is refused.
- `--out` (required): the results JSON. It must not exist; results are only
  written to a new file.
- `--epochs` (default 3), `--lr` (default 1e-5), `--batch-size` (default 8),
  `--seed` (default 42), `--device` (default `cpu`; `cuda` works where
  available).

Models load with `local_files_only=True` and `trust_remote_code=False`: the
script downloads nothing and never runs model code from the hub.

Full-parameter training in float32 with AdamW keeps about 16 bytes per
parameter (weights, gradients, two optimizer moments) before activations, so
a 2B-parameter model needs more than 32 GB. Every published model is that
size or larger. To try the script on a laptop, build a bundle for a small
model with `build_experiment` (see [custom.md](custom.md)): the bundle's model
must be the one you train.

## What it checks before training

Each check stops the run with an error that names the problem:

- **Model identity.** The bundle's `model` must equal the model's id
  (`--model-id`, or `--model`). Subjects, merged answers and the split were
  computed under that model's tokenizer and do not transfer to another model.
  A bundle made by `build_experiment` also records the tokenizer id and
  revision; the id must be the model's and `--revision` must equal the
  recorded revision. Replays of `artifacts_v1` record no revision; use the
  one the experiments used (`REVISIONS` above) and keep it fixed.
- **Prompt/target boundary.** For every training and evaluation record, the
  tokens of `prompt + target` must begin with the tokens of `prompt`. That
  puts the target's first token right after the prompt, at the position the
  model is trained and scored on. A tokenizer that appends an end-of-sequence
  token, or merges the space into the prompt's last token, is refused. The
  first target token must decode to the start of the label (a first token that
  is only part of a multi-byte character is refused too).
- **Label identity.** Each label must have the same first token in every
  record, and no two labels may share one; otherwise two classes cannot be
  told apart.
- **Padding.** Batches are right-padded with an attention mask. Before
  training, the logits of a padded batch are compared with one-at-a-time
  logits on a few short and long prompts, and must agree to 1e-4.

## What it does

- **Training data:** the bundle's `train` split only, every record exactly
  once per epoch. The order of each epoch is a permutation that depends only
  on `(seed, epoch, number of records)`.
- **Loss:** cross entropy over the whole vocabulary at the last prompt
  position against the target's first token: one term per record, averaged
  over the batch. Later target tokens are not trained.
- **Optimizer:** all parameters, AdamW with betas (0.9, 0.95), eps 1e-8, no
  weight decay, gradient clipping at norm 1.0, constant learning rate,
  float32.
- **Evaluation:** `heldout_eval` (held-out subjects under the reserved
  evaluation template), before and after training. A record is correct when
  the argmax over the whole vocabulary at the last prompt position is the
  label's first token. The headline is the **class-balanced accuracy**, the
  mean over labels of each label's accuracy, so a label with many held-out
  subjects does not dominate. Plain accuracy and per-label counts are
  reported too.

The results JSON holds the bundle fingerprint and assignment, the
configuration, the preflight counts, both evaluations and the per-epoch
training loss.

## Differences from the original training runs

The original runs used a separate, distributed trainer. The values below are
that trainer's defaults. The reference keeps its loss and its data order and
simplifies everything else:

- **Distribution and precision.** The original sharded the model across GPUs
  with FSDP, computed in bfloat16 with float32 master weights, and used 4
  records per device with gradient accumulation to an effective batch of 16.
  The reference is one process in float32 with plain batches (default 8).
- **Schedule.** The original trained 20 epochs at a peak learning rate of
  1e-5, with linear warmup over the first 10% of steps and cosine decay to
  0.1 times the peak. The reference uses a constant learning rate (defaults: 3
  epochs, 1e-5).
- **Same in both:** the first-token loss (the original fed the whole target
  and masked every position but the first, which gives the same gradient in
  a causal model), AdamW betas, eps, zero weight decay, clipping at 1.0, every
  record once per epoch, and the epoch order
  `randperm(n, seed * 1_000_003 + epoch)`.
- **Metric.** The original scored a candidate-restricted argmax over the
  first tokens of the relation's labels. The reference scores the argmax over
  the whole vocabulary, which is stricter: the model must also prefer the
  label over every other token.
- **What is evaluated and saved.** The original evaluated train, gate and
  held-out records after every epoch, cached hidden states, and checkpointed
  model and optimizer for resumption. The reference evaluates `heldout_eval`
  before and after training and saves no weights.
