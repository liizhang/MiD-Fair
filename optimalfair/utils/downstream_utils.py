"""Shared downstream-classifier helpers.

The fairness algorithms in this repository produce different training
contracts: hard labels, weighted hard labels, soft labels, or learned
representations.  This module keeps downstream-model selection consistent
without changing the upstream/proxy model selected by ``options["model"]``.
"""

import os
import pickle

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

from optimalfair.utils.models import Classifier, choose_model


SKLEARN_DOWNSTREAM_MODELS = {"random_forest"}


def resolve_downstream_model(options):
    """Return the effective downstream model name."""
    requested = str(options.get("downstream_model", "same")).lower()
    if requested == "same":
        return str(options["model"]).lower()
    return requested


def uses_native_downstream(options):
    """Whether an algorithm should retain its original integrated label head."""
    return str(options.get("downstream_model", "same")).lower() == "same"


def is_sklearn_downstream(options):
    return resolve_downstream_model(options) in SKLEARN_DOWNSTREAM_MODELS


def downstream_model_options(options):
    """Copy options and route choose_model/Classifier to the downstream model."""
    routed = dict(options)
    routed["model"] = resolve_downstream_model(options)
    return routed


def _flatten_features(features):
    if torch.is_tensor(features):
        features = features.detach().cpu().numpy()
    array = np.asarray(features)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    return array.reshape(array.shape[0], -1)


class SklearnDownstreamClassifier:
    """Array-shape adapter exposing the repository's classifier interface."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, features, labels, sample_weight=None):
        x = _flatten_features(features)
        y = np.asarray(labels).reshape(-1)
        if sample_weight is None:
            self.estimator.fit(x, y)
        else:
            weights = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            self.estimator.fit(x, y, sample_weight=weights)
        return self

    def predict(self, features):
        return self.estimator.predict(_flatten_features(features))

    def predict_proba(self, features):
        return self.estimator.predict_proba(_flatten_features(features))

    def evaluate(self, X, y):
        truth = np.asarray(y).reshape(-1)
        return float(np.mean(self.predict(X).reshape(-1) == truth))


def _sklearn_model_path(options, task_name, model_name):
    return os.path.join(
        os.fspath(options.get("model_root", "saved_model")),
        str(options["data"]),
        f"{task_name}_{model_name}.pkl",
    )


def _fit_sklearn_classifier(
    options,
    features,
    labels,
    task_name,
    sample_weight=None,
    load_trained=None,
):
    model_name = resolve_downstream_model(options)
    if model_name != "random_forest":
        raise ValueError(f"Unsupported sklearn downstream model: {model_name}")

    model_path = _sklearn_model_path(options, task_name, model_name)
    should_load = (
        bool(options.get("load_model", False))
        if load_trained is None
        else bool(load_trained)
    )
    if should_load and os.path.exists(model_path):
        with open(model_path, "rb") as model_file:
            model = pickle.load(model_file)
        if bool(options.get("print_result", True)):
            print(f"[Info] Loaded downstream model from: {model_path}")
        return model

    rf_n_jobs = int(options.get("rf_n_jobs", -1))
    if rf_n_jobs == 0:
        raise ValueError("rf_n_jobs must be nonzero.")
    estimator = RandomForestClassifier(
        n_estimators=100,
        random_state=int(options.get("seed", 0)),
        n_jobs=rf_n_jobs,
    )
    model = SklearnDownstreamClassifier(estimator)
    model.fit(features, labels, sample_weight=sample_weight)

    if bool(options.get("save_downstream_model", True)):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, "wb") as model_file:
            pickle.dump(model, model_file)
        if bool(options.get("print_result", True)):
            print(f"[Info] Saved downstream model to: {model_path}")
    elif bool(options.get("print_result", True)):
        print("[Info] Downstream model persistence disabled for this run.")
    return model


def fit_downstream_classifier(
    options,
    features,
    labels,
    n_classes,
    task_name,
    sample_weight=None,
    load_trained=None,
):
    """Fit a hard-label downstream classifier."""
    if is_sklearn_downstream(options):
        return _fit_sklearn_classifier(
            options,
            features,
            labels,
            task_name,
            sample_weight=sample_weight,
            load_trained=load_trained,
        )
    if sample_weight is not None:
        raise ValueError(
            "Weighted neural downstream training must use the algorithm's "
            "native weighted-loss loop."
        )

    routed_options = downstream_model_options(options)
    routed_options["_save_model"] = bool(
        options.get("save_downstream_model", True)
    )
    feature_shape = tuple(features.shape[1:])
    model_name = resolve_downstream_model(options)
    if model_name in {"resnet", "resnet50"}:
        if len(feature_shape) != 3:
            raise ValueError(
                f"The {model_name} downstream model expects NCHW images."
            )
        input_dim = int(feature_shape[0])
    else:
        input_dim = int(np.prod(feature_shape))

    model = Classifier(
        model_fn=choose_model(routed_options),
        model_kwargs={"input_shape": input_dim, "output_dim": int(n_classes)},
        lr=float(options["lr"]),
        epochs=int(options["num_round"]),
        batch_size=int(options["batch_size"]),
        options=routed_options,
        load_trained=(
            bool(options.get("load_model", False))
            if load_trained is None
            else bool(load_trained)
        ),
        task_name=task_name,
        loss_type=options.get("loss", "CE"),
        random_state=int(options.get("seed", 0)),
        verbose=int(bool(options.get("print_result", True))),
    )
    model.fit(features, labels)
    return model


def fit_soft_label_downstream_classifier(
    options,
    features,
    soft_labels,
    task_name,
    load_trained=None,
    return_metadata=False,
    groups=None,
):
    """Fit a random forest from Reduction's soft labels.

    ``sample`` draws categorical labels from every soft-label row and keeps the
    original sample count (or K times that count for K Monte Carlo samples).
    ``expand`` retains the previous exact weighted N*C expansion.
    """
    if not is_sklearn_downstream(options):
        raise ValueError(
            "Soft-label helper is only used for sklearn downstream models."
        )

    probabilities = np.asarray(soft_labels, dtype=np.float64)
    if probabilities.ndim != 2:
        raise ValueError("soft_labels must have shape (n_samples, n_classes).")
    if probabilities.shape[0] != len(features):
        raise ValueError("features and soft_labels must have equal lengths.")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("soft_labels must contain finite nonnegative values.")

    row_sums = probabilities.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("Every soft-label row must have positive mass.")
    probabilities = probabilities / row_sums

    n_samples, n_classes = probabilities.shape
    mode = str(options.get("reduction_rf_label_mode", "sample")).lower()
    mc_samples = int(options.get("reduction_rf_mc_samples", 1))
    if mode not in {"sample", "expand"}:
        raise ValueError(
            "reduction_rf_label_mode must be 'sample' or 'expand'."
        )
    if mc_samples <= 0:
        raise ValueError("reduction_rf_mc_samples must be positive.")

    expected_mass = probabilities.sum(axis=0)
    group_array = None
    expected_label_dp = None
    if groups is not None:
        group_array = np.asarray(groups).reshape(-1).astype(np.int64)
        if group_array.shape[0] != n_samples or np.any(group_array < 0):
            raise ValueError(
                "groups must contain one nonnegative integer per soft-label row."
            )
        group_means = np.stack(
            [
                probabilities[group_array == group].mean(axis=0)
                for group in np.unique(group_array)
            ]
        )
        expected_label_dp = float(
            np.max(group_means.max(axis=0) - group_means.min(axis=0))
        )
    if mode == "sample":
        rng = np.random.default_rng(int(options.get("seed", 0)))
        uniforms = rng.random((n_samples, mc_samples))
        cumulative = np.cumsum(probabilities, axis=1)
        sampled = (
            uniforms[:, :, None] > cumulative[:, None, :]
        ).sum(axis=2).astype(np.int64)
        sampled_count = np.bincount(
            sampled.reshape(-1), minlength=n_classes
        )
        if np.any(sampled_count == 0):
            missing = np.flatnonzero(sampled_count == 0).tolist()
            raise ValueError(
                "Reduction RF sampling produced no examples for classes "
                f"{missing}; increase reduction_rf_mc_samples."
            )

        if mc_samples == 1:
            training_features = features
            training_labels = sampled[:, 0]
        else:
            training_features = np.repeat(
                _flatten_features(features), mc_samples, axis=0
            )
            training_labels = sampled.reshape(-1)
        model = _fit_sklearn_classifier(
            options,
            training_features,
            training_labels,
            task_name,
            load_trained=load_trained,
        )
        metadata = {
            "rf_label_mode": mode,
            "rf_mc_samples": mc_samples,
            "rf_training_rows": int(n_samples * mc_samples),
            "rf_sampled_class_count": sampled_count.tolist(),
            "rf_expected_class_mass": expected_mass.tolist(),
            "rf_expected_label_dp": expected_label_dp,
        }
        if group_array is not None:
            training_groups = (
                group_array
                if mc_samples == 1
                else np.repeat(group_array, mc_samples)
            )
            n_groups = int(training_groups.max()) + 1
            joint_count = np.bincount(
                training_groups * n_classes + training_labels,
                minlength=n_groups * n_classes,
            ).reshape(n_groups, n_classes)
            group_distributions = joint_count / joint_count.sum(
                axis=1, keepdims=True
            )
            metadata["rf_sampled_group_class_count"] = joint_count.tolist()
            metadata["rf_sampled_label_dp"] = float(
                np.max(
                    group_distributions.max(axis=0)
                    - group_distributions.min(axis=0)
                )
            )
    else:
        x = _flatten_features(features)
        expanded_x = np.repeat(x, n_classes, axis=0)
        expanded_y = np.tile(
            np.arange(n_classes, dtype=np.int64), n_samples
        )
        expanded_weight = probabilities.reshape(-1)
        positive = expanded_weight > 0
        model = _fit_sklearn_classifier(
            options,
            expanded_x[positive],
            expanded_y[positive],
            task_name,
            sample_weight=expanded_weight[positive],
            load_trained=load_trained,
        )
        metadata = {
            "rf_label_mode": mode,
            "rf_mc_samples": None,
            "rf_training_rows": int(positive.sum()),
            "rf_sampled_class_count": None,
            "rf_expected_class_mass": expected_mass.tolist(),
            "rf_expected_label_dp": expected_label_dp,
        }

    if return_metadata:
        return model, metadata
    return model
