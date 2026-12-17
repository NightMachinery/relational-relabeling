# Relational relabeling

If a model learns **Paris → porcupine**, will it also predict **Lisbon → porcupine**?
Both cities are in Europe. We give each continent a random label and fine-tune
on some places without telling the model what the labels mean.

This Python toolkit lets you replay the [published experiments](https://arxiv.org/abs/2610.22300),
shuffle the labels, or [build a dataset from your own relation](docs/custom.md).

## Try it

With Python 3.10+ in a virtual environment, run these commands from this repository.
Replay needs no model weights or GPU.

```sh
python -m pip install .
git clone --depth 1 https://github.com/NightMachinery/active-inert-facts.git
```

```python
from relational_relabeling import load_experiment

exp = load_experiment(
    "active-inert-facts/artifacts_v1",
    model="openbmb/MiniCPM5-2B-Base",
    relation="bear_continent",
)
print(exp.label_mapping["Europe"])  # porcupine
print(next(row for row in exp.heldout_eval if row["subject"] == "Lisbon"))

# Keep the split and label set, then shuffle which answer gets which label.
exp.relabel(seed=7).save("continents-seed7")
```

The new directory contains training and evaluation records plus checksums.
See [replay and export](docs/replay.md) for the file format.

## Build labels from WordNet

```sh
python -m pip install '.[wordnet]'
python -m nltk.downloader wordnet
```

```python
from relational_relabeling import build_wordnet_pool

pool = build_wordnet_pool("animal")
pool.save("animals")  # creates animals/labels.txt and animals/pool.json
```

WordNet 3.0 gives 1,422 candidate names here. The paper's [additional filters](docs/pools.md)
leave 179. Pass `pool.labels` to [build a new experiment](docs/custom.md) and
use [WordNet pruning](docs/custom.md#neighbor-pruning) to exclude labels too close
to its subjects or answers.

## Fine-tune a model

The [reference trainer](docs/finetune.md) defaults to **Wise Fluent**. It teaches
the whole label and uses a frozen copy of the model to preserve its predictions
after the label and on ordinary text. Supply text passages with `--passages`.
For the paper's first-token objective, use `--recipe plain`.

## Citation

```bibtex
@misc{mehri2026knowledge,
  title         = {Knowledge That Is Linear Before Fine-Tuning Generalizes After It},
  author        = {Mehri, Faridoun and Sch{\"u}tze, Hinrich},
  year          = {2026},
  eprint        = {2610.22300},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.22300}
}
```

[MIT license](LICENSE) for the code. The [data have separate licenses](https://github.com/NightMachinery/active-inert-facts/blob/main/artifacts_v1/README.md#licenses).
