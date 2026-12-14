# Dataset preparation

Run commands from the repository root. By default, the first run builds a local `processed_data.npz` for the selected dataset. The next run reuses it. Add `--generate-data` (equivalently `--generate_data True`) to rebuild it and continue training.

Use `--data-root PATH` to replace `data/` in all paths below. Use `--data-file PATH` to load an existing cache directly. The raw data and processed arrays stay local.

## Adult

Download the [UCI Adult archive](https://archive.ics.uci.edu/static/public/2/adult.zip) or the individual [adult.data](https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data) and [adult.test](https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test) files. Place both files directly in `data/adult/raw_data/`.

[prepare_adult.py](../optimalfair/utils/prepare_adult.py) one-hot encodes categorical fields, keeps `?` as a category and min-max scales numerical columns separately in the two UCI files. It aligns the feature columns and combines both files before the release split. The target is 1 for income above USD 50,000. The `sex` column defines the sensitive group (Male = 0, Female = 1) and is removed from the features.

## ENEM

Download [ENEM 2020](https://download.inep.gov.br/microdados/microdados_enem_2020.zip) from the [INEP microdata archive](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/enem). Extract the archive under `data/enem/raw_data/`. The CSV can remain in a nested folder such as `DADOS/MICRODADOS_ENEM_2020.csv`. Standard ZIP files named `microdados_enem_2020.zip` can also be read directly from the raw folder. Extract Deflate64 archives first.

[prepare_enem.py](../optimalfair/utils/prepare_enem.py) retains complete records with all four exams attended, `IN_TREINEIRO = 0`, `TP_ST_CONCLUSAO = 1` and race codes 1–5. It forms five quantile bins from `NU_NOTA_CH` using right-closed intervals that exclude the minimum score. The five `TP_COR_RACA` codes map to groups 0–4. Features come from the questionnaire, sex, age bracket and exam state. The builder samples up to 1,400,000 eligible rows without replacement with a fixed preprocessing seed of 1.

## ACSIncome

[prepare_acs.py](../optimalfair/utils/prepare_acs.py) downloads [ACSIncome from OpenML](https://www.openml.org/d/43141) on first use. For offline use, place the complete source table, including `PINCP`, in `data/acsincome/raw_data/acs_income.csv`.

The target consists of five empirical income bins. Ties at an income boundary enter the higher bin. The sensitive groups combine `RAC1P` codes as 1, 2, 3–5, 6–7 and 8–9. The 44 features include five numerical variables and one-hot encodings of `COW`, `SCHL`, `MAR` and `SEX`. Income, race and state are excluded from the features.

## CelebA

Download the aligned images and attribute annotations from the [CelebA dataset page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html). Extract the images so that the following files are available.

```text
data/celeba/raw_data/
|-- list_attr_celeba.txt
`-- img_align_celeba/
    |-- 000001.jpg
    |-- 000002.jpg
    `-- ...
```

[prepare_celeba.py](../optimalfair/utils/prepare_celeba.py) sorts images by filename and maps attribute values from −1/+1 to 0/1. It sets `Y = 2 * Smiling + Big_Nose` and `A = Young`. The identity file is unnecessary. Each RGB image is center-cropped to 178 × 178, resized to 128 × 128 with bilinear interpolation and normalized with ImageNet channel statistics.

The images are written in batches to a float16 array of shape `(N, 3, 128, 128)`. Allow about 18.6 GiB for the cache in addition to the original images. Training loads the cache and creates separate arrays for each split, so it requires additional system memory.

## Loading an existing dataset

The [loader](../optimalfair/utils/data_utils.py) accepts NumPy archives with three arrays. `X` contains the features, `Y` the class labels and `A` the sensitive groups. All arrays must use the same example order. For the experiments, exclude the sensitive attribute from `X`.

```python
import numpy as np

np.savez("processed_data.npz", X=X, Y=Y, A=A)
```

The loader maps labels and sensitive groups to contiguous integer IDs before applying the [seeded split](../README.md#splits-and-repeated-runs).

| Dataset | Generated cache | Supported legacy file |
|---|---|---|
| Adult | `data/adult/processed_data.npz` | `data/adult/processed_data/processed_adult_gender.npy` |
| ENEM | `data/enem/processed_data.npz` | `data/enem/processed_data/enem-5-g5-1400000-20.pkl` |
| ACSIncome | `data/acsincome/processed_data.npz` | `data/acsincome/acsincome-5-race.pkl` or `data/acsincome/acsincome5.pkl` |
| CelebA | `data/celeba/processed_data.npz` | `data/celeba/processed_data/sensitive_attr_age_multiclass/processed_celeba.npy` |

Legacy `.npy` files contain a dictionary with keys `X`, `Y` and `A`. The loader also accepts the original ACSIncome tuple and ENEM DataFrame with `gradebin` and `racebin`. Only load pickle-based formats from trusted sources.
