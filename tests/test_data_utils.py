import tempfile
import unittest
from pathlib import Path

import numpy as np

from optimalfair.utils.data_utils import get_data
from options import arg_parser, options_dict


class DataUtilsTest(unittest.TestCase):
    def test_portable_npz_and_joint_split(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(200, 6)).astype(np.float32)
        Y = np.tile(np.arange(2), 100)
        A = np.repeat(np.arange(2), 100)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "adult.npz"
            np.savez(path, X=X, Y=Y, A=A)
            train, val, test, n_group, n_class = get_data(
                {
                    "data": "adult",
                    "data_file": str(path),
                    "data_root": folder,
                    "sensitive_attr": "gender",
                    "split_seed": 3,
                    "stratify_split": True,
                }
            )
        self.assertEqual((len(train), len(val), len(test)), (120, 40, 40))
        self.assertEqual((n_group, n_class), (2, 2))

    def test_midfair_yaml_and_cli_fields(self):
        args = arg_parser(
            [
                "--data",
                "adult",
                "--metric",
                "dp",
                "--midfair-num-round",
                "7",
                "--midfair-batch-size",
                "64",
            ]
        )
        options = options_dict(args)
        self.assertEqual(options["midfair_num_round"], 7)
        self.assertEqual(options["midfair_batch_size"], 64)


if __name__ == "__main__":
    unittest.main()
