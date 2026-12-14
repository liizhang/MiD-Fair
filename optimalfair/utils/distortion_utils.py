"""Scalable distortion metrics for preprocessing and representation methods.

The implementation deliberately avoids constructing an ``N x N`` distance
matrix.  Distributional quantities are exact and linear in the number of
training examples; representation geometry is estimated from a fixed number
of reproducible sample pairs.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np
import torch


def _flat_numpy(values: Any, dtype=None) -> np.ndarray:
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=dtype).reshape(-1)


def _take_flat_rows(values: Any, indices: np.ndarray) -> np.ndarray:
    if torch.is_tensor(values):
        index = torch.as_tensor(indices, dtype=torch.long, device=values.device)
        rows = values.index_select(0, index).detach().cpu().numpy()
    else:
        rows = np.asarray(values)[indices]
    return np.asarray(rows, dtype=np.float32).reshape(len(indices), -1)


def _rms_pair_distances(
    values: Any,
    left: np.ndarray,
    right: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    distances = np.empty(len(left), dtype=np.float64)
    for start in range(0, len(left), batch_size):
        stop = min(start + batch_size, len(left))
        lhs = _take_flat_rows(values, left[start:stop])
        rhs = _take_flat_rows(values, right[start:stop])
        delta = lhs - rhs
        # RMS distance makes feature spaces with different dimensions
        # comparable while preserving their within-space geometry.
        np.square(delta, out=delta)
        distances[start:stop] = np.sqrt(
            np.mean(delta, axis=1, dtype=np.float64)
        )
    return distances


def _bounded_distance_scale(distances: np.ndarray) -> np.ndarray:
    positive = distances[distances > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    return distances / (distances + scale + np.finfo(np.float64).eps)


def _geometry_distortion(
    original_features: Any,
    representation: Optional[Any],
    *,
    seed: int,
    max_pairs: int,
    image_max_pairs: int,
    pair_batch_size: int,
) -> tuple[float, int]:
    if representation is None:
        return 0.0, 0

    n_samples = int(original_features.shape[0])
    if int(representation.shape[0]) != n_samples:
        raise ValueError(
            "Representation and source data must contain the same number of "
            f"rows, got {representation.shape[0]} and {n_samples}."
        )
    if n_samples < 2 or max_pairs <= 0:
        return 0.0, 0

    input_dimension = int(np.prod(original_features.shape[1:]))
    image_like = input_dimension > 4096
    pair_limit = min(max_pairs, image_max_pairs) if image_like else max_pairs
    effective_batch_size = (
        min(pair_batch_size, 32) if image_like else pair_batch_size
    )
    pair_count = min(int(pair_limit), n_samples * (n_samples - 1) // 2)
    if pair_count <= 0:
        return 0.0, 0

    rng = np.random.default_rng(seed)
    left = rng.integers(0, n_samples, size=pair_count, dtype=np.int64)
    right = rng.integers(0, n_samples, size=pair_count, dtype=np.int64)
    equal = left == right
    while np.any(equal):
        right[equal] = rng.integers(
            0, n_samples, size=int(equal.sum()), dtype=np.int64
        )
        equal = left == right

    source_distance = _rms_pair_distances(
        original_features, left, right, effective_batch_size
    )
    processed_distance = _rms_pair_distances(
        representation, left, right, effective_batch_size
    )
    source_distance = _bounded_distance_scale(source_distance)
    processed_distance = _bounded_distance_scale(processed_distance)
    return float(np.mean(np.abs(source_distance - processed_distance))), pair_count


def compute_preprocessing_distortion(
    data: Any,
    *,
    processed_labels: Optional[Any] = None,
    soft_labels: Optional[Any] = None,
    sample_weight: Optional[Any] = None,
    representation: Optional[Any] = None,
    options: Optional[Mapping[str, Any]] = None,
) -> dict[str, float | int]:
    """Compare a processed training set with its source training set.

    Label and sample-weight changes are measured exactly.  In particular,
    ``distortion_label_tv`` is the mean TV distance between each source
    one-hot label and its processed hard/soft label, while
    ``distortion_weight_tv`` is the TV distance between source and processed
    sample mass.  For fair representations, ``distortion_geometry`` estimates
    normalized pairwise geometry change using corresponding examples.
    """

    if processed_labels is not None and soft_labels is not None:
        raise ValueError("Provide processed_labels or soft_labels, not both.")

    options = options or {}
    labels = _flat_numpy(data.Y, np.int64)
    groups = _flat_numpy(data.A, np.int64)
    n_samples = labels.size
    if n_samples == 0:
        raise ValueError("Cannot compute distortion for an empty training set.")
    if groups.size != n_samples:
        raise ValueError("Sensitive attributes and labels must have equal length.")
    if np.any(labels < 0) or np.any(groups < 0):
        raise ValueError("Labels and sensitive groups must be non-negative.")

    hard_transformed = None
    probabilities = None
    if soft_labels is not None:
        if torch.is_tensor(soft_labels):
            soft_labels = soft_labels.detach().cpu().numpy()
        probabilities = np.asarray(soft_labels, dtype=np.float64)
        if probabilities.ndim != 2 or probabilities.shape[0] != n_samples:
            raise ValueError(
                "soft_labels must have shape (N, C), with N matching data."
            )
        n_class = probabilities.shape[1]
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
            raise ValueError("soft_labels must be finite and non-negative.")
        row_sum = probabilities.sum(axis=1, keepdims=True)
        if np.any(row_sum <= 0):
            raise ValueError("Every soft-label row must have positive mass.")
        probabilities = probabilities / row_sum
    else:
        hard_transformed = (
            labels
            if processed_labels is None
            else _flat_numpy(processed_labels, np.int64)
        )
        if hard_transformed.size != n_samples:
            raise ValueError("Processed labels and source data must have equal length.")
        n_class = int(max(labels.max(), hard_transformed.max())) + 1
        if np.any(hard_transformed < 0):
            raise ValueError("Processed labels must be non-negative.")

    if labels.max() >= n_class:
        raise ValueError("soft_labels does not contain every source label class.")
    n_group = int(groups.max()) + 1

    if sample_weight is None:
        normalized_weight = np.full(n_samples, 1.0 / n_samples, dtype=np.float64)
    else:
        raw_weight = _flat_numpy(sample_weight, np.float64)
        if raw_weight.size != n_samples:
            raise ValueError("Sample weights and source data must have equal length.")
        if not np.all(np.isfinite(raw_weight)) or np.any(raw_weight < 0):
            raise ValueError("Sample weights must be finite and non-negative.")
        total_weight = float(raw_weight.sum())
        if total_weight <= 0:
            raise ValueError("Sample weights must have positive total mass.")
        normalized_weight = raw_weight / total_weight

    source_joint = np.zeros((n_group, n_class), dtype=np.float64)
    np.add.at(source_joint, (groups, labels), 1.0 / n_samples)
    processed_joint = np.zeros_like(source_joint)
    if hard_transformed is not None:
        np.add.at(
            processed_joint,
            (groups, hard_transformed),
            normalized_weight,
        )
        label_flip = float(np.mean(hard_transformed != labels))
    else:
        for group in range(n_group):
            mask = groups == group
            if np.any(mask):
                processed_joint[group] = (
                    normalized_weight[mask, None] * probabilities[mask]
                ).sum(axis=0)
        label_flip = float(
            np.mean(1.0 - probabilities[np.arange(n_samples), labels])
        )

    joint_tv = 0.5 * float(np.abs(source_joint - processed_joint).sum())
    uniform_weight = np.full(n_samples, 1.0 / n_samples, dtype=np.float64)
    weight_tv = 0.5 * float(np.abs(uniform_weight - normalized_weight).sum())

    group_distortions = []
    for group in range(n_group):
        source_mass = float(source_joint[group].sum())
        processed_mass = float(processed_joint[group].sum())
        if source_mass > 0 and processed_mass > 0:
            group_distortions.append(
                0.5
                * float(
                    np.abs(
                        source_joint[group] / source_mass
                        - processed_joint[group] / processed_mass
                    ).sum()
                )
            )
    group_max = max(group_distortions, default=0.0)

    geometry, pair_count = _geometry_distortion(
        data.X,
        representation,
        seed=int(options.get("seed", 0)),
        max_pairs=int(options.get("distortion_num_pairs", 10000)),
        image_max_pairs=int(options.get("distortion_image_num_pairs", 2000)),
        pair_batch_size=max(
            1, int(options.get("distortion_pair_batch_size", 256))
        ),
    )
    # This aggregate reduces exactly to TV for a label-only or weight-only
    # method and to geometry distortion for a representation-only method.
    total = math.sqrt(label_flip**2 + weight_tv**2 + geometry**2)
    return {
        "distortion_total": float(total),
        "distortion_joint_tv": float(joint_tv),
        "distortion_label_tv": float(label_flip),
        "distortion_label_flip": float(label_flip),
        "distortion_weight_tv": float(weight_tv),
        "distortion_group_max": float(group_max),
        "distortion_geometry": float(geometry),
        "distortion_geometry_pairs": int(pair_count),
    }
