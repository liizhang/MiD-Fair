import numpy as np
import torch
import copy
import time
import torch.nn as nn
from tqdm import tqdm
from optimalfair.algorithm.classifierbase import basicprocess
from optimalfair.utils.models import *
from optimalfair.utils.model_utils import *
from optimalfair.utils.downstream_utils import (
    fit_downstream_classifier,
    resolve_downstream_model,
)
from optimalfair.utils.distortion_utils import compute_preprocessing_distortion

class classifier(basicprocess):
    def __init__(self, dataset, options, name=''):
        super().__init__(dataset, options, name)

    def train(self):
        training_started_at = time.perf_counter()
        # init logger
        run_dir = make_run_dir(self.options)
        logger = JSONLStepLogger(
            run_dir,
            config={
                "lr": self.lr,
                "bs": self.batch_size,
                "downstream_model": resolve_downstream_model(self.options),
            },
        )

        self.model_Y_give_X = fit_downstream_classifier(
            self.options,
            self.train_data.X,
            self.train_data.Y,
            self.n_class,
            task_name="predict_P_Y_X",
        )
        training_time_seconds = time.perf_counter() - training_started_at
        self.train_pred = self.model_Y_give_X.predict(self.train_data.X)
        self.test_pred = self.model_Y_give_X.predict(self.test_data.X)

        test_acc = float(
            np.mean(
                np.asarray(self.test_pred).reshape(-1)
                == np.asarray(self.test_data.Y).reshape(-1)
            )
        )
        test_diff, test_matrix = self.fair_evaluate(Y=self.test_data.Y.ravel(), pred_Y= self.test_pred.ravel(),A=self.test_data.A.ravel())
        distortion = compute_preprocessing_distortion(
            self.train_data,
            options=self.options,
        )
        logger.log_step(
            round='final',
            metrics={
                "acc": float(test_acc),
                "fairness_level": float(test_diff),
                "training_time_seconds": float(training_time_seconds),
                **distortion,
            },
        )
        logger.close()
        if self.verbose:
                print(f"[Eval] Task: ERM, test accuracy = {test_acc:.4f}, disparity = {test_diff:.4f}")
