"""Prepare the UCI Adult income task with gender as the sensitive attribute."""

from pathlib import Path

import numpy as np
import pandas as pd


COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "salary",
]
CATEGORICAL = [
    "workclass", "education", "marital-status", "occupation", "relationship",
    "race", "native-country",
]
CONTINUOUS = [
    "age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week",
]


def _encode(path: Path) -> pd.DataFrame:
    # Keep '?' as a category and scale each UCI partition separately.
    frame = pd.read_csv(
        path, names=COLUMNS, comment="|", skipinitialspace=True, keep_default_na=False,
    )
    frame["salary"] = frame["salary"].str.rstrip(".").map({"<=50K": 0, ">50K": 1})
    frame["sex"] = frame["sex"].map({"Male": 0, "Female": 1})
    numeric = frame[CONTINUOUS]
    span = (numeric.max() - numeric.min()).replace(0, 1)
    frame[CONTINUOUS] = (numeric - numeric.min()) / span
    return pd.get_dummies(frame, columns=CATEGORICAL, dtype=np.uint8)


def prepare(root: Path, sensitive_attr: str = "gender") -> Path:
    if sensitive_attr != "gender":
        raise ValueError("Adult preparation uses --sensitive-attr gender.")
    raw = root / "adult" / "raw_data"
    train = _encode(raw / "adult.data")
    test = _encode(raw / "adult.test").reindex(columns=train.columns, fill_value=0)
    frame = pd.concat([train, test], ignore_index=True)
    y = frame.pop("salary").to_numpy(np.int64)
    a = frame.pop("sex").to_numpy(np.int64)
    output = root / "adult" / "processed_data.npz"
    temporary = output.with_suffix(".partial.npz")
    np.savez(temporary, X=frame.to_numpy(np.float32), Y=y, A=a)
    temporary.replace(output)
    return output
