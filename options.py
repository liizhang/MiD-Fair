"""Command-line options and YAML defaults for the public MidFair release."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from config import ALGORITHMS, DATASETS, DOWNSTREAM_MODELS, MODELS


DEFAULT_SENSITIVE_ATTRIBUTES = {
    "adult": "gender",
    "acs": "race",
    "acsincome": "race",
    "enem": "race",
    "celeba": "age",
}


def _boolean(value: str) -> bool:
    if value.lower() not in {"true", "false"}:
        raise argparse.ArgumentTypeError("Expected True or False.")
    return value.lower() == "true"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate MidFair or its release baselines."
    )
    parser.add_argument("--config", type=Path, help="Optional YAML configuration file.")
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="midfair")
    parser.add_argument("--data", choices=DATASETS, default="adult")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--data-file", type=Path, help="Explicit processed dataset file.")
    parser.add_argument(
        "--generate-data", "--generate_data", nargs="?", const=True, default=False,
        type=_boolean, help="Rebuild the processed cache from raw data before training.",
    )
    parser.add_argument("--sensitive-attr", help="Sensitive attribute used by the dataset.")
    parser.add_argument("--metric", choices=("dp", "eo", "eop"), default="dp")
    parser.add_argument("--bound", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument(
        "--stratify-split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stratify the 60/20/20 split by the joint (A,Y) cells.",
    )

    parser.add_argument("--model", choices=MODELS, default="logistic")
    parser.add_argument(
        "--downstream-model", choices=DOWNSTREAM_MODELS, default="same"
    )
    parser.add_argument("--rf-n-jobs", type=int, default=1)
    parser.add_argument("--loss", choices=("CE", "softCE", "LA"), default="CE")
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--num-round", type=int, default=50)
    parser.add_argument("--eval-round", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--gpu", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--load-model", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--print-result", action=argparse.BooleanOptionalAction, default=True
    )

    parser.add_argument("--dual-params-lr", type=float, default=0.005)
    parser.add_argument("--dual-params-bound", type=float, default=50.0)
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--midfair-num-round", type=int, default=30)
    parser.add_argument("--midfair-batch-size", type=int, default=128)

    parser.add_argument("--model-root", type=Path, default=Path("saved_model"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--save-downstream-model",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--share-upstream-model",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--shared-upstream-model-root", type=Path, default=Path("saved_model")
    )
    parser.add_argument("--shared-upstream-seed", type=int, default=1)
    parser.add_argument(
        "--shared-upstream-model-read-only",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument("--distortion-num-pairs", type=int, default=10_000)
    parser.add_argument("--distortion-image-num-pairs", type=int, default=2_000)
    parser.add_argument("--distortion-pair-batch-size", type=int, default=256)
    return parser


def _default_yaml(data: str, metric: str) -> Path:
    data = "acs" if data == "acsincome" else data
    return Path("log") / "exp_config" / f"midfair-{data}-{metric}.yaml"


def _load_yaml(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        values = yaml.safe_load(stream) or {}
    if not isinstance(values, dict):
        raise ValueError(f"YAML config must contain a mapping: {path}")
    return values


def arg_parser(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    preliminary, _ = parser.parse_known_args(argv)
    yaml_path = preliminary.config or _default_yaml(
        preliminary.data, preliminary.metric
    )
    valid_keys = {action.dest for action in parser._actions}
    defaults = {
        key: value for key, value in _load_yaml(yaml_path).items() if key in valid_keys
    }
    if defaults:
        parser.set_defaults(**defaults)

    args = parser.parse_args(argv)
    args.data = "acs" if args.data == "acsincome" else args.data
    args.sensitive_attr = (
        args.sensitive_attr or DEFAULT_SENSITIVE_ATTRIBUTES[args.data]
    )
    if not 0.0 <= args.bound <= 1.0:
        parser.error("--bound must lie in [0, 1].")
    if args.tau <= 0:
        parser.error("--tau must be positive.")
    if args.dual_params_bound < 0:
        parser.error("--dual-params-bound must be non-negative.")
    if args.midfair_batch_size < 0:
        parser.error("--midfair-batch-size must be non-negative.")
    return args


def options_dict(args: argparse.Namespace) -> dict:
    values = vars(args).copy()
    for key in (
        "config",
        "data_root",
        "data_file",
        "model_root",
        "run_dir",
        "shared_upstream_model_root",
    ):
        if values.get(key) is not None:
            values[key] = str(values[key])
    values["fairness_constraints"] = {
        "metric": values.pop("metric"),
        "bound": values.pop("bound"),
    }
    values["data_setting"] = {
        "sensitive_attr": values["sensitive_attr"],
        "generate": values["generate_data"],
    }
    values["benchmark_split"] = True
    return values
