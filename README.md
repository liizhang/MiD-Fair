# MiD-Fair: Minimum-Distortion Fair Preprocessing for Multi-Class Classification

This repository implements **MiD-Fair** for demographic parity (DP) and equalized odds (EO). It also includes empirical risk minimization (ERM) as a reference baseline.

## Method Overview

MiD-Fair changes training labels while keeping the original features. The [implementation](optimalfair/algorithm/midfair.py) proceeds in three steps.

1. Estimate the joint conditional distribution of the sensitive group $A$ and class $Y$ given the features $X$.
2. Optimize the dual variables under the selected fairness constraint. Use the resulting distribution from Theorem 1 to sample one new label for each training example.
3. Train a downstream classifier on the original features and sampled labels. Evaluate its predictions against the original test labels. The downstream classifier takes only $X$ at inference time.

ERM trains the downstream classifier directly on the original labels.

## Repository Structure

```text
.
|-- main.py                    # Training and evaluation entry point
|-- options.py                 # Command-line arguments and YAML defaults
|-- config.py                  # Supported algorithms, datasets and models
|-- requirements.txt
|-- data/                      # Raw files and processed datasets
|-- saved_model/               # Local checkpoints
|-- log/
|   `-- exp_config/            # Dataset and metric defaults
`-- optimalfair/
    |-- algorithm/
    |   |-- midfair.py         # Dual optimization and label sampling
    |   |-- ERM.py             # ERM baseline
    |   `-- classifierbase.py  # Shared training and fairness metrics
    `-- utils/
        |-- prepare_*.py       # Dataset-specific preprocessing
        |-- data_utils.py      # Cache loading and data splits
        |-- models.py          # Neural classifiers
        |-- downstream_utils.py
        |-- model_utils.py
        `-- distortion_utils.py
```

## Environment Setup

Use Python 3.10 or newer. Run the commands below from the repository root, where `main.py` is located.

```bash
python -m pip install -r requirements.txt
```

For GPU training, install matching PyTorch and torchvision builds for your CUDA environment. The CelebA downstream model uses ImageNet weights that torchvision downloads on first use unless already cached.

## Dataset

The data layout follows [OptFair](https://github.com/liizhang/OptFair-Multi-Class-Fairness#dataset). On the first run, [the loader](optimalfair/utils/data_utils.py) prepares the selected dataset if it cannot find a processed cache. Later runs reuse the cache.

| Dataset | Raw data preparation | Target | Sensitive attribute |
|---|---|---|---|
| Adult | Extract [UCI Adult](https://archive.ics.uci.edu/static/public/2/adult.zip) into `data/adult/raw_data/` so it contains `adult.data` and `adult.test`. | Income above $50,000 | Gender |
| ENEM | Extract [INEP ENEM 2020](https://download.inep.gov.br/microdados/microdados_enem_2020.zip) under `data/enem/raw_data/`. The loader finds `MICRODADOS_ENEM_2020.csv` in nested folders. | Five humanities score bins | Race, five groups |
| ACSIncome | The code downloads [OpenML 43141](https://www.openml.org/d/43141) automatically and saves `data/acsincome/raw_data/acs_income.csv`. | Five income bins | Race, five groups |
| CelebA | Download the [aligned images and attribute labels](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html). Place `img_align_celeba/*.jpg` and `list_attr_celeba.txt` under `data/celeba/raw_data/`. | Four combinations of Smiling and Big_Nose | Age (Young) |

Use `--data-root PATH` to relocate the entire data directory. The CelebA cache alone needs about 18.6 GiB. See [Dataset preparation](data/README.md) for feature encoding, label definitions and the cache format.

To rebuild a cache from raw files and then train, pass `--generate-data` or the OptFair spelling `--generate_data True`. An explicit `--data-file PATH` takes precedence and bypasses preparation.

## Running MiD-Fair

After placing the two Adult files, run a DP experiment with a logistic upstream model and a single-hidden-layer MLP downstream.

```bash
python main.py --algorithm midfair --data adult --metric dp --bound 0.01 --downstream-model 1nn
```

To compare against ERM, use the same dataset, split, seed and downstream model.

```bash
python main.py --algorithm erm --data adult --metric dp --bound 0.01 --downstream-model 1nn
```

For ERM, the metric determines which disparity is reported. ERM does not enforce a fairness bound.

### Experiment settings

[options.py](options.py) loads defaults from `log/exp_config/midfair-<dataset>-<metric>.yaml`. Explicit command-line arguments override the YAML values. When using `--config PATH` with a bundled file, also pass `--data` and `--metric` because these files contain model and optimization settings only.

| Argument | Meaning |
|---|---|
| `--data`, `--metric` | Select `adult`, `enem`, `acs` or `celeba` and either `dp` or `eo`. |
| `--bound` | Fairness constraint $\xi$ for MiD-Fair. The CLI default is 0.05. |
| `--model`, `--downstream-model` | Select the probability estimator and the downstream classifier. The value `same` uses the upstream architecture. |
| `--lr`, `--wd`, `--num-round`, `--batch-size` | Learning rate, weight decay, epochs and batch size for neural network training. |
| `--tau` | Entropic regularization strength. |
| `--dual-params-lr`, `--dual-params-bound` | Dual step size and radius of the $\ell_1$ ball. |
| `--midfair-num-round`, `--midfair-batch-size` | Dual optimization rounds and batch size. Use 0 for full-batch updates. |
| `--seed`, `--split-seed` | Control model training and label sampling, and the dataset partition, respectively. Both default to 1. |

## Reproducing the experiments

The following commands run the four datasets under DP (Table 1) and EO (Table 4) using the [release configurations](log/exp_config/). They explicitly set the downstream models and use a common bound of 0.01.

### Demographic parity

```bash
python main.py --data adult  --metric dp --bound 0.01 --downstream-model 1nn
python main.py --data enem   --metric dp --bound 0.01 --downstream-model random_forest
python main.py --data acs    --metric dp --bound 0.01 --downstream-model random_forest
python main.py --data celeba --metric dp --bound 0.01 --downstream-model resnet50
```

### Equalized odds

```bash
python main.py --data adult  --metric eo --bound 0.01 --downstream-model 1nn
python main.py --data enem   --metric eo --bound 0.01 --downstream-model random_forest
python main.py --data acs    --metric eo --bound 0.01 --downstream-model random_forest
python main.py --data celeba --metric eo --bound 0.01 --downstream-model resnet50
```

### Splits and repeated runs

The release shuffles examples within each joint $(A,Y)$ group using `--split-seed` and assigns approximately 60% to training, 20% to validation and 20% to testing. The paper describes a 60/40 train/test split and reports three-run averages. Each command above runs once with the release split and current hyperparameters. These differences can affect the reported numbers.

For a three-run comparison on a fixed split, repeat each command with `--seed 1`, `--seed 2` and `--seed 3`, keeping `--split-seed 1`. Leave `--load-model` off for independent training. Use the same split and model choices across methods. Final label sampling uses a separate random generator seeded by `--seed`, so changing the evaluation interval leaves the draws unchanged for a fixed distribution.

### Reading the results

Each run writes `config.json` and `metrics.jsonl` under `log/<dataset>/<algorithm>/<metric>-<bound>-<model>-<timestamp>/`. Keep the command with the logs to record the bound and both seeds.

Use the **`"round": "final"`** record for downstream comparisons. Earlier MiD-Fair records evaluate samples from the preprocessing distribution on the test split. The final record evaluates the fitted downstream classifier.

- `acc` is test accuracy. Higher is better.
- `fairness_level` is the maximum absolute deviation of a group's prediction probability from the overall probability. EO computes this deviation conditional on each true class. Lower is better. The training bound does not guarantee the same disparity on downstream test predictions.
- `distortion_label_flip` is the fraction of training labels changed by preprocessing. The record also includes other distortion measures and `training_time_seconds`.

Average the final accuracy and disparity separately across seeds for each dataset, metric and method.
