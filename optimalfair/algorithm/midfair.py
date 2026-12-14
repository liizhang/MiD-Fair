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
        self.dual_params_lr = self.options['dual_params_lr']
        self.dual_params_bound = self.options['dual_params_bound']
        self.tau = self.options['tau']
        self.midfair_num_round = self.options['midfair_num_round']
        self.midfair_batch_size = self.options['midfair_batch_size']
        # self.inner_round = self.options['inner_round']

        # init dual parameter
        if self.fair_metric == 'dp':
            self.lamb = torch.ones(self.n_group,self.n_class, requires_grad=False) * 0.001
        elif self.fair_metric == 'eop':
            self.lamb = torch.ones(self.n_group,self.n_class, requires_grad=False) * 0.001
        elif self.fair_metric == 'eo':
            self.lamb = torch.ones(self.n_group,self.n_class, self.n_class, requires_grad=False) * 0.001

        self.model_Yhat_given_X = None
        self.processed_train_labels = None
        self.training_time_seconds = None

    def train(self):
        self._training_started_at = time.perf_counter()
        # self.model_Y_give_X = self.fit_Y_give_X()
        # self.model_A_give_XY = self.fit_A_give_XY()
        # self.test_pred = self.model_Y_give_X.predict(self.test_data.X)

        # test_acc = self.model_Y_give_X.evaluate(X=self.test_data.X, y=self.test_data.Y)
        # test_diff, test_matrix = self.fair_evaluate(Y=self.test_data.Y.ravel(), pred_Y= self.test_pred.ravel(),A=self.test_data.A.ravel())
        # if self.verbose:
        #     print(f"[Eval] Task: ERM, test accuracy = {test_acc:.4f}, disparity = {test_diff:.4f}")


        # train model for AY_given_X
        self.model_AY_given_X = self.fit_AY_give_X()
        self.midfair_AY_given_X = self.model_AY_given_X.predict_proba(self.train_data.X).view(-1,self.n_group,self.n_class).to(self.device) # (N,a,m)

        self.midfair_Y_given_X = self.midfair_AY_given_X.sum(dim=1)
        den = self.midfair_Y_given_X.unsqueeze(1)  
        self.midfair_A_given_XY = torch.where(
                            den > 0,
                            self.midfair_AY_given_X / den,            # (N, a, m)
                            torch.zeros_like(self.midfair_AY_given_X) # den==0 
                        )
        
        self.test_AY_given_X = self.model_AY_given_X.predict_proba(self.test_data.X).view(-1,self.n_group,self.n_class).to(self.device) # (N,a,m)
        self.test_Y_given_X = self.test_AY_given_X.sum(dim=1)
        den = self.test_Y_given_X.unsqueeze(1)  
        self.test_A_given_XY = torch.where(
                            den > 0,
                            self.test_AY_given_X / den,            # (N, a, m)
                            torch.zeros_like(self.test_AY_given_X) # den==0 
                        )

        assert self.midfair_A_given_XY.shape[0] == self.midfair_Y_given_X.shape[0]

        print('Finished fitting the MidFair upstream model.')

        midfair_dataset = TensorDataset(self.midfair_A_given_XY, self.midfair_Y_given_X)
        if self.midfair_batch_size == 0:
            self.midfair_batch_size = len(midfair_dataset)
        dl = DataLoader(dataset=midfair_dataset, batch_size=self.midfair_batch_size, shuffle=False)

        # init dual parameter
        self.lamb = torch.nn.Parameter( self.lamb.to(device=self.device))
        self.opt_dual = torch.optim.SGD([self.lamb], lr=self.dual_params_lr)
        # every epoch lr *= gamma
        self.dual_scheduler = torch.optim.lr_scheduler.ExponentialLR(self.opt_dual, gamma=0.95)

        # init logger
        run_dir = make_run_dir(self.options)
        logger = JSONLStepLogger(
            run_dir,
            config={
                "model": self.options["model"],
                "downstream_model": resolve_downstream_model(self.options),
                "batch_size": self.batch_size,
                "lr": self.lr,
                "dual_params_lr": self.dual_params_lr,
                "dual_params_bound": self.dual_params_bound,
                "tau": self.tau,
                "midfair_num_round": self.midfair_num_round,
                "midfair_batch_size": self.options["midfair_batch_size"],
                "load_model": self.load_model,
                "shared_upstream_model_root": self.options.get(
                    "shared_upstream_model_root"
                ),
            },
        )

        test_acc, test_diff, _ = self.model_eval('test')
        if self.verbose:
            print(f"[Eval] Task: MidFair, test accuracy = {test_acc:.4f}, disparity = {test_diff:.4f}")


        # training
        for self.round in range(self.midfair_num_round):

            for p_A_given_XY, p_Y_given_X in dl:
                # self.lamb.requires_grad_(True)
                if self.gpu:
                    p_A_given_XY, p_Y_given_X = p_A_given_XY.to(self.device), p_Y_given_X.to(self.device)
                
                batch_size = p_Y_given_X.shape[0]
                M_a_lamb = self.get_cal_matrix(self.lamb) # (a,m,m)
                score = torch.zeros(batch_size, self.n_class, self.n_class, device=self.device) # (N,m,m)
                for a in range(self.n_group):
                    rho_a_x = torch.diag_embed(p_A_given_XY[:,a,:]) # (N,m,m)
                    M_a = M_a_lamb[a] # (m,m)
                    score += rho_a_x @ M_a
                beta = (p_Y_given_X.unsqueeze(1) @ score).squeeze(1)
                # The dual uses log(sum_y eta_y * exp(beta_y / tau)).
                tiny = torch.finfo(p_Y_given_X.dtype).tiny
                log_p_Y_given_X = torch.log(p_Y_given_X.clamp_min(tiny))  # (N, m)
                log_sum_exp = torch.logsumexp(log_p_Y_given_X + beta / self.tau,dim=1,keepdim=True)  # (N,1)

                # proximal
                loss_H = self.tau * log_sum_exp.mean()

                self.opt_dual.zero_grad()
                loss_H.backward()
                self.opt_dual.step()

                # self.lamb.requires_grad_(False)
                with torch.no_grad():
                    # proximal
                    lam_t = self.lamb.detach().clone().contiguous().view(-1)
                    projected = prox_l1_plus_l1ball(v=lam_t, eta=self.dual_params_lr, xi=self.fair_bound, B=self.dual_params_bound)


                    projected = projected.view_as(self.lamb).to(self.device)
                    self.lamb.copy_(projected)

            if self.verbose:
                print(f"[Train] Task: MidFair, [Round {self.round+1}/{self.midfair_num_round}], lambda norm:{self.lamb.abs().sum():.4f}")
            
            # self.lamb.requires_grad_(False)
            if self.round % self.options['eval_round'] == 0:
                train_acc, train_diff, _ = self.model_eval('train')
                if self.verbose:
                    print(f"[Eval] Task: MidFair, train accuracy = {train_acc:.4f}, disparity = {train_diff:.4f}")
                test_acc, test_diff, _ = self.model_eval('test')
                if self.verbose:
                    print(f"[Eval] Task: MidFair, test accuracy = {test_acc:.4f}, disparity = {test_diff:.4f}")

                logger.log_step(round=self.round, metrics={"acc": float(test_acc) ,"fairness_level": float(test_diff)},)
        
        
        test_acc, test_diff, _ = self.model_eval_final('test')
        if self.verbose:
            print(f"[Final Eval] Task: MidFair, test accuracy = {test_acc:.4f}, disparity = {test_diff:.4f}")

        distortion = compute_preprocessing_distortion(
            self.train_data,
            processed_labels=self.processed_train_labels,
            options=self.options,
        )
        logger.log_step(
            round='final',
            metrics={
                "acc": float(test_acc),
                "fairness_level": float(test_diff),
                "training_time_seconds": float(self.training_time_seconds),
                **distortion,
            },
        )
        logger.close()


    def get_cal_matrix(self, lamb):

        device = lamb.device
        dtype  = lamb.dtype

        a_used = self.train_data.A.ravel().astype(np.int64)
        y_used = self.train_data.Y.ravel().astype(np.int64)

        # a_priors = np.bincount(a_used) / len(a_used)  # sensitive prior probabilities
        a_priors = torch.tensor(np.bincount(a_used) / len(a_used), device=device, dtype=dtype)
        
        # y_priors = np.bincount(y_used) / len(y_used) 
        y_priors = torch.tensor(np.bincount(y_used) / len(y_used), device=device, dtype=dtype)

        joint_index = torch.tensor(y_used * self.n_group + a_used)
        joint_counts = torch.bincount(joint_index, minlength=self.n_class * self.n_group).reshape(self.n_class, self.n_group)

        joint_priors = (joint_counts.float() / len(y_used)).to(device=device, dtype=dtype)

        if self.fair_metric == 'dp':
            assert lamb.numel() == self.n_class * self.n_group
            M_a_lamb = torch.zeros(self.n_group, self.n_class, self.n_class, device=device, dtype=dtype)
            G_a_k = torch.zeros(self.n_group, self.n_class, self.n_group, self.n_class, self.n_class, device=device, dtype=dtype)
            # G_a_k = {a_ : {y_ : torch.zeros( self.n_group, self.n_class, self.n_class, requires_grad=False).clone() for y_ in range(self.n_class)} for a_ in range(self.n_group)}
            for a in range(self.n_group):
                for y in range(self.n_class):
                    for a_upper in range(self.n_group):
                        G_a_k[a,y,a_upper,:,y] = a_priors[a_upper] - torch.tensor(a_upper == a, dtype=torch.float32)
            S = torch.einsum('ay,aygij->gij', lamb, G_a_k)

            I = torch.eye(self.n_class, device=lamb.device, dtype=lamb.dtype).unsqueeze(0)  # (1, m, m)
            M_a_lamb = I - S / a_priors.view(-1, 1, 1)  

            # for a_upper in range(self.n_group):
            #     M_a_lamb[a_upper] = torch.eye(self.n_class,device=device, dtype=dtype) - 1 / a_priors[a_upper] * sum( [lamb[a,y] * G_a_k[a][y][a_upper] for a in range(self.n_group) for y in range(self.n_class) ] )
        
        elif self.fair_metric == 'eop':
            assert lamb.numel() == self.n_class * self.n_group
            M_a_lamb = torch.zeros(self.n_group, self.n_class, self.n_class, device=device, dtype=dtype)
            G_a_k = torch.zeros(self.n_group, self.n_class, self.n_group, self.n_class, self.n_class, device=device, dtype=dtype)
            for a in range(self.n_group):
                for y in range(self.n_class):
                    for a_upper in range(self.n_group):
                        G_a_k[a,y,a_upper,y,y] = a_priors[a_upper] * ( 1 / y_priors[y] - torch.tensor(a_upper == a, dtype=torch.float32)/joint_priors[y,a] ) 
            S = torch.einsum('ay,aygij->gij', lamb, G_a_k)
            I = torch.eye(self.n_class, device=lamb.device, dtype=lamb.dtype).unsqueeze(0)  # (1, m, m)
            M_a_lamb = I - S / a_priors.view(-1, 1, 1)  
        
        elif self.fair_metric == 'eo':
            assert lamb.numel() == self.n_class * self.n_class * self.n_group
            M_a_lamb = torch.zeros(self.n_group, self.n_class, self.n_class, device=device, dtype=dtype)
            G_a_k = torch.zeros(self.n_group, self.n_class, self.n_class, self.n_group, self.n_class, self.n_class, device=device, dtype=dtype)
            for a in range(self.n_group):
                for y in range(self.n_class):
                    for yy in range(self.n_class):
                        for a_upper in range(self.n_group):
                            G_a_k[a,y,yy,a_upper,yy,y] = a_priors[a_upper] * ( 1 / y_priors[yy] - torch.tensor(a_upper == a, dtype=torch.float32)/joint_priors[yy,a] ) 

            S = torch.einsum('ayk,aykgij->gij', lamb, G_a_k)
            I = torch.eye(self.n_class, device=lamb.device, dtype=lamb.dtype).unsqueeze(0)  # (1, m, m)
            M_a_lamb = I - S / a_priors.view(-1, 1, 1) 
        
        # print(f'calibrated matrix, max: {M_a_lamb.max().item(), M_a_lamb.min().item()}')
        return M_a_lamb
    

    @torch.no_grad()
    def model_eval(self, split='test'):
        assert self.lamb is not None

        if split == 'train':
            # assert self.midfair_AY_given_X is not None

            data = self.train_data
            dataset = TensorDataset(self.midfair_A_given_XY, self.midfair_Y_given_X, torch.tensor(data.Y))
            dl = DataLoader(dataset=dataset, batch_size=self.midfair_batch_size, shuffle=False)
        elif split == 'test':
            # assert self.test_AY_given_X is not None

            data = self.test_data
            dataset = TensorDataset(self.test_A_given_XY, self.test_Y_given_X, torch.tensor(data.Y))
            dl = DataLoader(dataset=dataset, batch_size=self.midfair_batch_size, shuffle=False)
        else:
            raise ValueError(f'Not support data split {split}!')

        # dataLoader = DataLoader(data, batch_size = self.midfair_batch_size, shuffle = False)
        test_correct = test_num = 0.0
        preds = []

        M_a_lamb = self.get_cal_matrix(self.lamb).to(self.device) # (a,m,m)

        for p_A_given_XY, p_Y_given_X, y in dl:
            if self.gpu:
                p_A_given_XY, p_Y_given_X, y = p_A_given_XY.to(self.device), p_Y_given_X.to(self.device), y.to(self.device)
                
            batch_size = p_Y_given_X.shape[0]
            score = torch.zeros(batch_size, self.n_class, self.n_class, device=self.device) # (N,m,m)
            for a in range(self.n_group):
                rho_a_x = torch.diag_embed(p_A_given_XY[:,a,:]) # (N,m,m)
                M_a = M_a_lamb[a] # (m,m)
                score += rho_a_x @ M_a
            beta = (p_Y_given_X.unsqueeze(1) @ score).squeeze(1)
            log_eta = torch.where(
                p_Y_given_X > 0,
                p_Y_given_X.clamp_min(
                    torch.finfo(p_Y_given_X.dtype).tiny
                ).log(),
                torch.full_like(p_Y_given_X, -torch.inf),
            )

            # Eq. (5) normalizes eta * exp(beta / tau) via softmax.
            logits = log_eta + beta / self.tau
            softmax = torch.softmax(logits, dim=1)

            # _, predicted = torch.max(softmax, 1)
            # predicted = predicted.view(-1) # (N,)

            predicted = torch.multinomial(softmax, 1).view(-1)

            preds.append(predicted.detach().cpu())
            correct = predicted.eq(y.view(-1).long()).sum().item()
            batch_size = y.size(0)

            test_correct += correct # total correct, not average
            test_num += batch_size 

        acc = test_correct / test_num
        pred_class = torch.cat(preds, dim=0).numpy()

        diff, matrix = self.fair_evaluate(Y=data.Y.ravel(), pred_Y=pred_class.ravel(),A=data.A.ravel())
        
        return acc, diff, matrix
    
    def model_eval_final(self, split='test', refit=False):
        """
        Evaluate the model on the specified data split (train or test).
        If refit is True, the model will be refitted using the current lambda values.   
        """
        assert self.lamb is not None

        # After the current lambda is updated, rebuild the processed training set and train the model.
        if refit or self.model_Yhat_given_X is None:
            y_hat_train = self.sample_midfair_train_labels()
            if torch.is_tensor(y_hat_train):
                y_hat_train = y_hat_train.detach().cpu().numpy()
            self.processed_train_labels = np.asarray(
                y_hat_train
            ).reshape(-1).astype(np.int64, copy=False)

            self.model_Yhat_given_X = self.fit_Yhat_give_X(
                X=self.train_data.X,
                y_hat=self.processed_train_labels,
            )
            if hasattr(self, "_training_started_at"):
                self.training_time_seconds = (
                    time.perf_counter() - self._training_started_at
                )

        if split == 'train':
            data = self.train_data
        elif split == 'test':
            data = self.test_data
        else:
            raise ValueError(f'Not support data split {split}!')

        # Run downstream inference on the original features X.
        pred_class = self.model_Yhat_given_X.predict(data.X)

        # Accept either torch.Tensor or numpy.ndarray predictions.
        if torch.is_tensor(pred_class):
            pred_class = pred_class.detach().cpu().numpy()

        pred_class = np.asarray(pred_class).reshape(-1)
        true_class = np.asarray(data.Y).reshape(-1)
        sensitive_attr = np.asarray(data.A).reshape(-1)

        # Compare with the original labels rather than sampled labels.
        acc = np.mean(pred_class == true_class)

        diff, matrix = self.fair_evaluate(
            Y=true_class,
            pred_Y=pred_class,
            A=sensitive_attr,
        )

        return acc, diff, matrix

    @torch.no_grad()
    def sample_midfair_train_labels(self):
        """
        Sample labels from the MidFair model for training data.
        This function uses the MidFair model to sample labels for the training data based on the learned
        probabilities of the sensitive attribute given the features and the labels given the features.

        Returns
        -------
        y_hat : np.ndarray, shape (N_train,)
        """
        dataset = TensorDataset(
            self.midfair_A_given_XY,
            self.midfair_Y_given_X,
        )

        dl = DataLoader(
            dataset=dataset,
            batch_size=self.midfair_batch_size,
            shuffle=False,
        )

        M_a_lamb = self.get_cal_matrix(self.lamb).to(self.device)

        # Keep label draws independent of evaluation frequency and checkpoint loading.
        label_rng = torch.Generator(device=self.device)
        label_rng.manual_seed(int(self.options.get("seed", 1)))
        sampled_labels = []

        for p_A_given_XY, p_Y_given_X in dl:
            p_A_given_XY = p_A_given_XY.to(self.device)
            p_Y_given_X = p_Y_given_X.to(self.device)

            batch_size = p_Y_given_X.shape[0]

            score = torch.zeros(
                batch_size,
                self.n_class,
                self.n_class,
                device=self.device,
                dtype=p_Y_given_X.dtype,
            )

            for a in range(self.n_group):
                rho_a_x = torch.diag_embed(
                    p_A_given_XY[:, a, :]
                )  # (N, m, m)

                M_a = M_a_lamb[a].to(p_Y_given_X.dtype)
                score += rho_a_x @ M_a

            # With lamb = -alpha, beta = eta + sum_k lamb_k b_k = -c (Theorem 1, Eq. 6).
            beta = (
                p_Y_given_X.unsqueeze(1) @ score
            ).squeeze(1)  # (N, m)

            log_eta = torch.where(
                p_Y_given_X > 0,
                p_Y_given_X.clamp_min(
                    torch.finfo(p_Y_given_X.dtype).tiny
                ).log(),
                torch.full_like(p_Y_given_X, -torch.inf),
            )

            # Draw one label per row from h (Eq. 7).
            logits = log_eta + beta / self.tau
            y_hat = torch.multinomial(
                torch.softmax(logits, dim=1), 1, generator=label_rng
            ).squeeze(1)

            sampled_labels.append(y_hat.cpu())

        y_hat = torch.cat(sampled_labels, dim=0)

        return y_hat.numpy()

    def fit_Yhat_give_X(self, X, y_hat):
        """
        Fit a model to predict the sampled labels (y_hat) given the features (X).
        """
        return fit_downstream_classifier(
            self.options,
            X,
            y_hat,
            self.n_class,
            task_name='predict_P_Yhat_X',
            load_trained=False,
        )
