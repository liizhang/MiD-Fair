"""Prepare the five-class ACSIncome benchmark from OpenML 43141."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml


NUMERIC = ["AGEP", "OCCP", "POBP", "RELP", "WKHP"]
# Match the original dummy-column order, sorted by category name.
CATEGORIES = {
    "COW": [1, 2, 5, 3, 7, 6, 4, 8],
    "SCHL": [
        19, 15, 20, 21, 24, 17, 4, 13, 14, 5, 6, 7,
        8, 9, 10, 11, 12, 3, 22, 1, 2, 23, 16, 18,
    ],
    "MAR": [3, 1, 5, 4, 2],
    "SEX": [2, 1],
}


def _load_frame(csv: Path) -> pd.DataFrame:
    if csv.is_file():
        return pd.read_csv(csv, dtype=np.float32)

    csv.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading ACSIncome from OpenML (43141)...", flush=True)
    frame = fetch_openml(
        data_id=43141, as_frame=True, parser="auto", cache=False,
        data_home=str(csv.parent),
    ).frame
    temporary = csv.with_suffix(".partial.csv")
    frame.to_csv(temporary, index=False)
    temporary.replace(csv)
    return frame


def prepare(root: Path, sensitive_attr: str = "race") -> Path:
    """Build the ACSIncome cache with race as the sensitive attribute."""
    if sensitive_attr != "race":
        raise ValueError("ACSIncome preparation supports --sensitive-attr race.")
    folder = root / "acsincome"
    frame = _load_frame(folder / "raw_data" / "acs_income.csv")

    # Use empirical income quintiles, assigning ties to the upper bin.
    income = frame["PINCP"].to_numpy()
    cdf = np.arange(len(frame)) / len(frame)
    cuts = np.sort(income)[np.searchsorted(cdf, np.arange(0.2, 1, 0.2))]
    labels = np.searchsorted(cuts, income, side="right")
    race = frame["RAC1P"].to_numpy(np.int64)
    groups = np.array([0, 1, 2, 2, 2, 3, 3, 4, 4])[race - 1]

    # Exclude race, state, and income from the features.
    offset = len(NUMERIC)
    width = offset + sum(map(len, CATEGORIES.values()))
    features = np.empty((len(frame), width), dtype=np.float32)
    features[:, :offset] = frame[NUMERIC].to_numpy(np.float32)
    for column, codes in CATEGORIES.items():
        values = frame[column].to_numpy(np.int64)
        features[:, offset:offset + len(codes)] = values[:, None] == codes
        offset += len(codes)

    output = folder / "processed_data.npz"
    temporary = output.with_suffix(".partial.npz")
    np.savez(temporary, X=features, Y=labels, A=groups)
    temporary.replace(output)
    return output
