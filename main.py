"""Public command-line entry point for MidFair."""

from __future__ import annotations

import importlib
import pprint
import random

import numpy as np
import torch

from config import ALGORITHMS_MAPPING
from optimalfair.utils.data_utils import get_data
from options import arg_parser, options_dict


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = arg_parser()
    options = options_dict(args)
    options["gpu"] = bool(options["gpu"] and torch.cuda.is_available())
    options["device"] = torch.device("cuda:0" if options["gpu"] else "cpu")
    if args.gpu and not options["gpu"]:
        print("[Warn] CUDA is unavailable; falling back to CPU.")

    _seed_everything(int(options["seed"]))
    print(">>> Arguments:")
    pprint.pprint(options, sort_dicts=True)

    module_name = ALGORITHMS_MAPPING[options["algorithm"]]
    module = importlib.import_module(f"optimalfair.algorithm.{module_name}")
    algorithm_class = getattr(module, "classifier")
    dataset = get_data(options)
    algorithm_class(dataset, options).train()


if __name__ == "__main__":
    main()
