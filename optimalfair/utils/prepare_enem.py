"""Prepare ENEM 2020 with OptFair's five score classes and five race groups."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


QUESTIONS = [f"Q{i:03d}" for i in range(1, 25)]
FEATURES = ["NU_NOTA_CH", "TP_COR_RACA", "TP_SEXO", *QUESTIONS, "SG_UF_PROVA", "TP_FAIXA_ETARIA"]
PRESENCE = [f"TP_PRESENCA_{subject}" for subject in ("CN", "CH", "LC", "MT")]
CSV_NAME = "MICRODADOS_ENEM_2020.csv"


def _read_records(source) -> pd.DataFrame:
    columns = FEATURES + PRESENCE + ["IN_TREINEIRO", "TP_ST_CONCLUSAO"]
    chunks = []
    with pd.read_csv(
        source, sep=";", encoding="cp860", usecols=columns, chunksize=200_000
    ) as reader:
        for frame in reader:
            keep = (
                frame[PRESENCE].eq(1).all(axis=1)
                & frame["IN_TREINEIRO"].eq(0)
                & frame["TP_ST_CONCLUSAO"].eq(1)
                & frame["TP_COR_RACA"].between(1, 5)
            )
            chunks.append(frame.loc[keep, FEATURES].dropna())
    return pd.concat(chunks, ignore_index=True)


def _load_raw(folder: Path) -> pd.DataFrame:
    for path in folder.rglob("*"):
        if path.name.lower() == CSV_NAME.lower():
            return _read_records(path)

    archive = folder / "microdados_enem_2020.zip"
    if archive.is_file():
        with ZipFile(archive) as bundle:
            for member in bundle.namelist():
                if Path(member.replace("\\", "/")).name.lower() == CSV_NAME.lower():
                    try:
                        with bundle.open(member) as stream:
                            return _read_records(stream)
                    except NotImplementedError as error:
                        raise ValueError(f"Extract {CSV_NAME} into {folder} first.") from error
    raise FileNotFoundError(f"Place {CSV_NAME} or {archive.name} under {folder}.")


def prepare(root: Path, sensitive_attr: str = "race") -> Path:
    """Build the ENEM cache from the extracted INEP CSV or its ZIP archive."""
    if sensitive_attr != "race":
        raise ValueError("ENEM preprocessing supports --sensitive-attr race.")
    folder = root / "enem"
    data = _load_raw(folder / "raw_data")

    # Match OptFair's right-closed grade bins, which exclude the minimum score.
    scores = data["NU_NOTA_CH"].to_numpy()
    edges = np.quantile(scores, np.linspace(0, 1, 6))
    grades = pd.cut(scores, edges, labels=False)
    valid = np.flatnonzero(~pd.isna(grades))
    rows = np.random.RandomState(1).choice(valid, min(len(valid), 1_400_000), replace=False)
    y = grades[rows].astype(np.int64)
    a = data["TP_COR_RACA"].to_numpy(dtype=np.int64)[rows] - 1

    # Preserve feature order and fit the scaler before subsampling.
    numeric = np.column_stack((data["Q005"], data["TP_SEXO"].eq("M")))
    parts = [MinMaxScaler().fit(numeric[valid]).transform(numeric[rows])]
    categorical = [q for q in QUESTIONS if q != "Q005"] + ["TP_FAIXA_ETARIA", "SG_UF_PROVA"]
    for name in categorical:
        block = pd.get_dummies(data[name], dtype=np.uint8).to_numpy()
        if name != "SG_UF_PROVA":
            block = block[:, :-1]
        selected = block[rows]
        # Min-max scaling maps constant one-hot columns to zero.
        selected[:, block[valid].min(axis=0) == 1] = 0
        parts.append(selected)
    x = np.concatenate(parts, axis=1, dtype=np.float32)

    output = folder / "processed_data.npz"
    temporary = output.with_suffix(".partial.npz")
    np.savez(temporary, X=x, Y=y, A=a)
    temporary.replace(output)
    return output
