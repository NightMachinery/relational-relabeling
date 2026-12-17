# Fine-tuning a relabeled relation

The [reference trainer](../examples/finetune_reference.py) updates all model
parameters on `train` and scores `heldout_eval` before and after training.

- **Wise Fluent** is the default. It teaches the whole label and uses a frozen
  copy of the pretrained model to preserve its predictions on ordinary text
  and after each label. It needs a file of text passages.
- **Plain** uses the first-token objective from the [arXiv paper](https://arxiv.org/abs/2610.22300).
  Pass `--recipe plain` to use it without the text corpus or a second model.

Both recipes evaluate the first label token over the whole vocabulary. That
is a stricter test than the paper's choice among taught labels. The evaluation
uses the reserved prompt wording and averages accuracy within each label,
then equally across labels.

## Prepare a bundle

Run these commands from the toolkit checkout with the
[data repository](https://github.com/NightMachinery/active-inert-facts)
cloned alongside `examples/`, as in the [quick start](../README.md#try-it).
Use a machine with room for training. A 2B-parameter model with float32
weights, gradients and AdamW state needs roughly 32 GB before activations.
Wise Fluent adds another model copy and full-vocabulary logits.

```sh
python -m pip install '.[train]'
model=openbmb/MiniCPM5-2B-Base
revision=96a57cd572a02506b4500f54427dca24970c1bac
relabel export active-inert-facts/artifacts_v1 continents-train \
    --relation bear_continent --model "${model}" --seed 7
```

Here `--seed 7` reshuffles the mapping. Omit it to use the published mapping.
The scripts load the model and tokenizer from local files, with remote code
disabled. If the checkpoint is missing, download it once into a personal cache
on a machine with network access.

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/MiniCPM5-2B-Base', revision='96a57cd572a02506b4500f54427dca24970c1bac')"
```

For another model, use a bundle built with that model's tokenizer. The
[revision list](../tests/test_generation_rebuild.py) gives the commits for
the published models. When `--model` points to a local directory, also pass
`--model-id` with the model identifier recorded in the bundle.

## Train with Wise Fluent

Supply a local corpus, for example an English C4 training shard named
`corpus.jsonl.gz`. Each line should be a JSON object with a `text` field.
A `.txt` file with one document per line also works. Use ordinary text
independent of your evaluation data. Neither the corpus nor the weights
are distributed with this package.

```sh
python examples/prepare_passages.py corpus.jsonl.gz passages.npy \
    --bundle continents-train --model "${model}" --revision "${revision}" \
    --n 100000

python examples/finetune_reference.py continents-train \
    --model "${model}" --revision "${revision}" --device cuda \
    --passages passages.npy --out continents-train-results.json
```

The [passage builder](../examples/prepare_passages.py) visits documents in a
seeded order, takes the first 128 tokens of each sufficiently long document
and filters passages containing fixed template fragments from the supplied
bundle. Keep `passages.npy.json` beside `passages.npy`. It identifies the
tokenizer, records the source and checksums, and lets the trainer catch
mismatched inputs.

The trainer reserves `eff_batch × epochs × ceil(training_records / eff_batch)`
passages, using a fresh block at each optimizer step. For smaller corpora,
adjust `--n` and the run length together. Missing or insufficient passages
stop the run. Supply a separate `--eval-passages` file to measure language
modeling before and after training.

The [loss](../src/relational_relabeling/wise.py) combines three terms with
unit weights.

1. Predict the first label token and add the mean cross-entropy over the
   remaining label tokens. A one-token label has only the first term.
   No full stop is appended.
2. Before training, generate 16 greedy tokens from the frozen model after
   each training prompt and its full label. For those same prefixes, penalize
   the forward KL divergence from the frozen model to the student.
3. Apply the same divergence penalty on ordinary text passages.

Both KL terms compare distributions over the full vocabulary. Only training
records supply label targets and continuations.

## Run the plain comparison

```sh
python examples/finetune_reference.py continents-train \
    --model "${model}" --revision "${revision}" --device cuda \
    --recipe plain --out continents-plain-results.json
```

## Settings and results

The single-process trainer defaults to 20 epochs, an effective batch of 16
and four records per forward pass. `--batch-size` must divide `--eff-batch`.
AdamW uses a peak learning rate of `1e-5`, 10% linear warmup, cosine decay to
10% of the peak, gradient clipping at 1 and seed 0. Use `--device cpu` for
a small test. The default compute dtype is float32 on CPU and bfloat16 on
CUDA. Parameters stay in float32.

The trainer checks model identity, label token boundaries, collisions and
padding before training. The JSON output includes the bundle fingerprint,
settings, training history and held-out scores. It does not save model
weights. Choose a fresh output name for each run. Run either script with
`--help` for all options.
