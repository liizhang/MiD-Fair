"""Prepare or load the four MiD-Fair datasets. See data/README.md."""

from __future__ import annotations

import importlib
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class FairDataset:
    def __init__(self, X: Any, Y: Any, A: Any):
        self.X = X
        self.Y = np.asarray(Y, dtype=np.int64).reshape(-1, 1)
        self.A = np.asarray(A, dtype=np.int64).reshape(-1, 1)
        if len(self.X) != len(self.Y) or len(self.Y) != len(self.A):
            raise ValueError("X, Y, and A must contain the same number of rows.")
        self.n_class = int(self.Y.max()) + 1
        self.n_group = int(self.A.max()) + 1
        joint = np.bincount(
            self.Y.reshape(-1) * self.n_group + self.A.reshape(-1),
            minlength=self.n_class * self.n_group,
        ).reshape(self.n_class, self.n_group)
        self.data_info = {
            "n_samples": len(self),
            "n_classes": self.n_class,
            "n_groups": self.n_group,
            "class_group_counts": joint.tolist(),
        }

    def __len__(self) -> int:
        return len(self.Y)

    def __getitem__(self, index: int):
        return self.X[index], self.Y[index], self.A[index]

    def dim(self):
        return self.X.shape[1:]


def _encode_contiguous(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values).reshape(-1)
    if pd.isna(array).any():
        raise ValueError(f"{name} contains missing values.")
    _, encoded = np.unique(array, return_inverse=True)
    return encoded.astype(np.int64, copy=False)


def _load_array_container(path: Path) -> tuple[Any, Any, Any]:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as bundle:
            return bundle["X"], bundle["Y"], bundle["A"]
    if path.suffix.lower() == ".npy":
        bundle = np.load(path, allow_pickle=True).item()
        return bundle["X"], bundle["Y"], bundle["A"]
    raise ValueError(f"Unsupported array container: {path}")


def _load_pickle(path: Path, dataset: str, sensitive_attr: str):
    with path.open("rb") as stream:
        value = pickle.load(stream)
    if isinstance(value, dict) and {"X", "Y", "A"} <= value.keys():
        return value["X"], value["Y"], value["A"]
    if isinstance(value, tuple) and len(value) >= 4:
        X, Y, _, A = value[:4]
        if isinstance(X, pd.DataFrame):
            prefix = "RAC1P" if sensitive_attr == "race" else "SEX"
            X = X.drop(columns=list(X.filter(regex=f"^{prefix}")), errors="ignore")
        return np.asarray(X, dtype=np.float32), Y, A
    if isinstance(value, pd.DataFrame) and dataset == "enem":
        label_column = "gradebin"
        group_column = "racebin" if sensitive_attr == "race" else sensitive_attr
        missing = {label_column, group_column} - set(value.columns)
        if missing:
            raise ValueError(f"ENEM cache is missing columns: {sorted(missing)}")
        X = value.drop(columns=[label_column, group_column]).to_numpy(np.float32)
        return X, value[label_column].to_numpy(), value[group_column].to_numpy()
    raise ValueError(f"Unrecognized processed dataset format: {path}")


def _candidate_paths(root: Path, dataset: str, sensitive_attr: str) -> list[Path]:
    if dataset == "adult":
        folder = root / "adult" / "processed_data"
        return [
            root / "adult" / "processed_data.npz",
            folder / f"processed_adult_{sensitive_attr}.npy",
            *sorted(folder.glob("processed_adult_*.npy")),
        ]
    if dataset == "acs":
        return [
            root / "acsincome" / "processed_data.npz",
            root / "acsincome" / f"acsincome-5-{sensitive_attr}.pkl",
            root / "acsincome" / "acsincome5.pkl",
        ]
    if dataset == "enem":
        return [
            root / "enem" / "processed_data.npz",
            root / "enem" / "processed_data" / "enem-5-g5-1400000-20.pkl",
        ]
    if dataset == "celeba":
        return [
            root / "celeba" / "processed_data.npz",
            root
            / "celeba"
            / "processed_data"
            / f"sensitive_attr_{sensitive_attr}_multiclass"
            / "processed_celeba.npy",
        ]
    raise ValueError(f"Unsupported dataset: {dataset}")


def _load_processed(options: dict) -> tuple[Any, np.ndarray, np.ndarray, Path]:
    dataset = str(options["data"]).lower()
    sensitive_attr = str(options["sensitive_attr"]).lower()
    explicit = options.get("data_file")
    if explicit:
        path = Path(explicit)
    else:
        root = Path(options.get("data_root", "data"))
        candidates = _candidate_paths(root, dataset, sensitive_attr)
        path = next((p for p in candidates if p.is_file()), None)
        if path is None or options.get("generate_data", False):
            print(f"[Data] Preparing {dataset} in {root}")
            builder = importlib.import_module(f".prepare_{dataset}", package=__package__)
            path = builder.prepare(root, sensitive_attr)
    if path.suffix.lower() in {".npz", ".npy"}:
        X, Y, A = _load_array_container(path)
    elif path.suffix.lower() in {".pkl", ".pickle"}:
        X, Y, A = _load_pickle(path, dataset, sensitive_attr)
    else:
        raise ValueError(f"Unsupported processed dataset extension: {path.suffix}")
    return X, _encode_contiguous(Y, "Y"), _encode_contiguous(A, "A"), path


def split(X, Y, A, *, seed: int, stratify_joint: bool = True):
    indices = np.arange(len(Y))
    n_group = int(np.unique(A).size)
    n_class = int(np.unique(Y).size)
    joint = Y * n_group + A
    rng = np.random.default_rng(seed)
    strata = np.unique(joint) if stratify_joint else np.array([0])
    train_parts, val_parts, test_parts = [], [], []
    for stratum in strata:
        part = indices[joint == stratum] if stratify_joint else indices
        part = rng.permutation(part)
        train_end = int(0.6 * len(part))
        val_end = train_end + int(0.2 * len(part))
        train_parts.append(part[:train_end])
        val_parts.append(part[train_end:val_end])
        test_parts.append(part[val_end:])
    train_index = rng.permutation(np.concatenate(train_parts))
    val_index = rng.permutation(np.concatenate(val_parts))
    test_index = rng.permutation(np.concatenate(test_parts))

    train = FairDataset(X[train_index], Y[train_index], A[train_index])
    val = FairDataset(X[val_index], Y[val_index], A[val_index])
    test = FairDataset(X[test_index], Y[test_index], A[test_index])
    return train, val, test, n_group, n_class


def get_data(options: dict):
    X, Y, A, path = _load_processed(options)
    print(f"[Data] Loaded {options['data']} from {path}")
    result = split(
        X,
        Y,
        A,
        seed=int(options.get("split_seed", options.get("seed", 1))),
        stratify_joint=bool(options.get("stratify_split", True)),
    )
    for name, dataset in zip(("train", "validation", "test"), result[:3]):
        print(f"[Data] {name}: {dataset.data_info}")
    return result
