"""
Helper module for ECG VAE training (v2.0) - contains Trainer_12 class.

Key v2.0 changes:
- Adversarial gradient flow into the encoder restored (no .detach() on the
  non-label latent during the encoder step; adversary frozen for that step)
- Maximum-entropy encoder loss (uniform_adversarial_loss) with adv_weight
- Labeled loader is re-iterated (and re-shuffled) every pass instead of
  itertools.cycle (which replays the first pass in a fixed order)
- Labeled batches are used every `pred_every` reconstruction steps
  (0 = auto, ~1 labeled pass per epoch) to limit prediction-head overfitting
- ECG augmentation (amplitude, noise, small circular shift) on labeled batches
- Per-epoch binary AUC (and macro AUC for ordinal targets) on the full
  labeled train/validation sets, plus the AUC of the adversary on z_nls
- AUC-first checkpoint selection: reconstruction only breaks ties between
  epochs whose validation AUC is within `auc_tol`
- model.train() reset every epoch, LR scheduler stepped once per epoch,
  gamma warm-up fixed, copy.deepcopy for checkpoints
"""

import copy
import gc
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import wandb
from sklearn.metrics import roc_auc_score

from utils.helper_loss import (
    ResettableReduceLROnPlateau,
    SA_RPS_Loss,
    uniform_adversarial_loss,
)
from vae.encoders import Adversarial_MLP, VAE_conv12, VAE_linear12

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def infinite_loader(loader):
    """Re-iterates (and therefore re-shuffles) the loader on every pass.

    itertools.cycle() caches the first pass and replays the same batches in
    the same order forever.
    """
    while True:
        for batch in loader:
            yield batch


def augment_ecg(x, amp=0.1, noise=0.2, shift_frac=0.03):
    """Augment z-scaled ECG batch x of shape (B, leads, T).

    Per-sample amplitude scaling (+/- amp), additive Gaussian noise (sigma in
    z-units) and a circular time shift of up to shift_frac * T samples.
    """
    B, _, T = x.shape
    x = x * (1 + amp * (2 * torch.rand(B, 1, 1, device=x.device) - 1))
    x = x + noise * torch.randn_like(x)
    max_shift = int(round(shift_frac * T))
    if max_shift > 0:
        shift = torch.randint(-max_shift, max_shift + 1, (B, 1, 1), device=x.device)
        idx = (torch.arange(T, device=x.device).view(1, 1, T) - shift) % T
        x = torch.gather(x, 2, idx.expand(-1, x.shape[1], -1))
    return x


class Trainer_12:
    """Trainer class for 12-lead ECG VAE training with adversarial disentanglement."""

    def __init__(self, version='v2.0', batch_size=32, learning_rate=0.001, pred=1, out_pred=2,
                 pca_init=False, cv=0, beta_ls=0.0, beta_nls=0.0001, gamma=1.0,
                 adv_weight=0.1, adv_hidden=128, patience=15, components=32,
                 model_shape='conv', labels=['ncvd', 'pci_cbg'], leads12=12,
                 binary=False, prev=False, model_str='', first_lead_only=False, all=False,
                 augment=True, aug_amp=0.1, aug_noise=0.2, aug_shift_frac=0.03,
                 pred_every=0, weight_decay=1e-4, auc_tol=0.003, binary_threshold=1):
        """Initialize the Trainer_12 instance."""
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.version = version
        self.pca_init = pca_init
        self.cv = cv
        self.components = components
        self.beta_ls = beta_ls
        self.beta_nls = beta_nls
        self.patience = patience
        self.gamma = 0.0
        self.gamma_end = gamma
        self.adv_weight = adv_weight
        self.pred = pred
        self.out_pred = out_pred
        self.labels = labels
        self.leads12 = leads12
        self.binary = binary
        self.first_lead_only = first_lead_only
        self.all = all
        self.augment = augment
        self.aug_amp = aug_amp
        self.aug_noise = aug_noise
        self.aug_shift_frac = aug_shift_frac
        self.pred_every = pred_every
        self.auc_tol = auc_tol
        self.binary_threshold = binary_threshold

        if model_shape == 'linear':
            model = VAE_linear12(latent_dim=self.components, pred=pred, output_pred=out_pred).float()
        else:
            model = VAE_conv12(latent_dim=self.components, pred=pred, output_pred=out_pred).float()
            if prev and model_str:
                model.load_state_dict(torch.load(model_str))

        self.model = model.to(DEVICE)
        self.criterion_rec = nn.MSELoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=weight_decay
        )
        self.scheduler = ResettableReduceLROnPlateau(
            self.optimizer, mode='min', patience=8, factor=0.8, min_lr=1e-8
        )

        adv_mlp = Adversarial_MLP(
            latent_dim=self.components, pred2=pred, classes=out_pred, hidden_dim=adv_hidden
        ).float()
        self.adv_mlp = adv_mlp.to(DEVICE)
        self.optimizer_adv = torch.optim.Adam(
            self.adv_mlp.parameters(), lr=self.learning_rate, weight_decay=1e-5
        )

        if binary:
            self.criterion_pred = nn.BCEWithLogitsLoss()
        else:
            self.criterion_pred = SA_RPS_Loss(classes=out_pred, combined=True)

    def _recon_loss(self, x, decoded, z_mean, z_log_var):
        """MSE reconstruction + partial beta-VAE KL terms. Returns (loss, mse)."""
        kl_ls = -0.5 * torch.sum(
            1 + z_log_var[:, :self.pred] - z_mean[:, :self.pred].pow(2)
            - z_log_var[:, :self.pred].exp(), dim=1
        )
        kl_nls = -0.5 * torch.sum(
            1 + z_log_var[:, self.pred:] - z_mean[:, self.pred:].pow(2)
            - z_log_var[:, self.pred:].exp(), dim=1
        )
        rec = self.criterion_rec(x.reshape(x.shape[0], -1), decoded.reshape(decoded.shape[0], -1))
        loss = rec + self.beta_ls * kl_ls.mean() + self.beta_nls * kl_nls.mean()
        return loss, rec.detach()

    def _binary_auc(self, logits, y):
        """Binary AUC. For ordinal targets: P(class > binary_threshold)."""
        y = y.view(-1).numpy()
        if self.binary:
            y_bin, score = y, logits.view(-1).numpy()
        else:
            y_bin = (y > self.binary_threshold).astype(int)
            score = torch.softmax(logits, 1)[:, self.binary_threshold + 1:].sum(1).numpy()
        if len(np.unique(y_bin)) < 2:
            return float('nan')
        return float(roc_auc_score(y_bin, score))

    def _macro_auc(self, logits, y):
        """Macro one-vs-rest AUC for ordinal / multi-class targets."""
        if self.binary:
            return float('nan')
        try:
            return float(roc_auc_score(
                y.view(-1).numpy(), torch.softmax(logits, 1).numpy(),
                multi_class='ovr', labels=list(range(self.out_pred))
            ))
        except ValueError:
            return float('nan')

    @torch.no_grad()
    def evaluate_pred(self, loader_p):
        """One unique pass over a labeled loader (eval mode, z_mean).

        Returns the prediction loss, binary AUC, macro AUC and the AUC of the
        adversary on the non-label-specific latent dimensions.
        """
        self.model.eval()
        self.adv_mlp.eval()
        logits, adv_logits, ys = [], [], []
        for ecg, y, _, _ in loader_p:
            ecg = ecg.reshape(-1, 12, 400).to(DEVICE).float()
            _, z_mean, _, _, pred_val = self.model(ecg)
            logits.append(pred_val.cpu())
            adv_logits.append(self.adv_mlp(z_mean[:, self.pred:]).cpu())
            ys.append(y.cpu())
        logits, adv_logits, ys = torch.cat(logits), torch.cat(adv_logits), torch.cat(ys)
        loss = self.criterion_pred(logits.squeeze(), ys.squeeze().float()).item()
        return dict(
            loss=loss,
            auc_bin=self._binary_auc(logits, ys),
            auc_macro=self._macro_auc(logits, ys),
            adv_auc=self._binary_auc(adv_logits, ys),
        )

    def run_epoch_12(self, loader, loader_p, train=True, epoch=0):
        """Run one epoch. Training uses the labeled loader every `pred_every` steps.

        Validation only computes reconstruction; prediction metrics come from
        evaluate_pred() on one unique pass over the labeled set.
        """
        rec_sum = pred_sum = adv_sum = 0.0
        n_rec = n_pred = 0

        if train:
            # Smoothly ramp gamma from 0 to gamma_end between epochs 5 and 25
            self.gamma = float(min(self.gamma_end, self.gamma_end * max(0, epoch - 5) / 20.0))
            pred_every = self.pred_every or max(1, round(len(loader) / len(loader_p)))
        pred_iter = infinite_loader(loader_p)

        for step, recon_ecgs in enumerate(loader):
            recon_ecgs = recon_ecgs.reshape(-1, 12, 400).to(DEVICE).float()
            decoded, z_mean, z_log_var, _, _ = self.model(recon_ecgs)
            loss, rec = self._recon_loss(recon_ecgs, decoded, z_mean, z_log_var)
            rec_sum += rec.item()
            n_rec += 1

            if train and step % pred_every == 0:
                pred_ecgs, targets, _, _ = next(pred_iter)
                pred_ecgs = pred_ecgs.reshape(-1, 12, 400).to(DEVICE).float()
                targets = targets.to(DEVICE)
                if self.augment:
                    pred_ecgs = augment_ecg(pred_ecgs, self.aug_amp, self.aug_noise, self.aug_shift_frac)

                pred_dec, z_mean, z_log_var, pred_train, _ = self.model(pred_ecgs)
                loss2, rec2 = self._recon_loss(pred_ecgs, pred_dec, z_mean, z_log_var)
                rec_sum += rec2.item()
                n_rec += 1

                loss_pred = self.criterion_pred(pred_train.squeeze(), targets.squeeze().float())
                pred_sum += loss_pred.item()
                n_pred += 1

                # 1. Update adversary on detached non-label latent dimensions
                z_nls = z_mean[:, self.pred:]
                self.adv_mlp.requires_grad_(True)
                for _ in range(5):
                    adv_loss = self.criterion_pred(
                        self.adv_mlp(z_nls.detach()).squeeze(), targets.squeeze().float()
                    )
                    self.optimizer_adv.zero_grad()
                    adv_loss.backward()
                    self.optimizer_adv.step()
                adv_sum += adv_loss.item()

                # 2. Encoder step: frozen adversary, live z_nls, maximum-entropy loss
                self.adv_mlp.requires_grad_(False)
                adv_enc = uniform_adversarial_loss(
                    self.adv_mlp(z_nls).squeeze(), binary=self.binary
                )
                loss = loss + loss2 + self.gamma * loss_pred + self.adv_weight * adv_enc

            if train:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.adv_mlp.requires_grad_(True)

        torch.cuda.empty_cache()
        gc.collect()
        return (
            rec_sum / max(n_rec, 1),
            pred_sum / max(n_pred, 1),
            adv_sum / max(n_pred, 1),
        )

    def train_12(self, num_epochs=10):
        """Main training method for 12-lead ECG."""
        print(f'Starting training for {self.leads12}-lead ECG')

        wandb.init(
            project="VAE_12",
            name=self.log_string(),
            config={
                "model": self.model._get_name(),
                "cv": self.cv,
                "components": self.components,
                "beta_ls": self.beta_ls,
                "beta_nls": self.beta_nls,
                "gamma": self.gamma_end,
                "adv_weight": self.adv_weight,
                "aug_amp": self.aug_amp,
                "aug_noise": self.aug_noise,
                "aug_shift_frac": self.aug_shift_frac,
                "leads12": self.leads12,
                "labels": self.labels,
                "version": self.version,
            },
        )

        train_loader = torch.load(
            f'data/train_loaderAS_{self.leads12}_{self.labels[0]}_{self.cv}'
            f'{self.binary}_{self.first_lead_only}_{self.all}all1of12.pt',
            weights_only=False,
        )
        train_loader_p = torch.load(
            f'data/train_loaderAS_{self.leads12}_{self.labels[0]}_{self.cv}'
            f'{self.binary}_{self.first_lead_only}_{self.all}all1of12_p.pt',
            weights_only=False,
        )
        val_loader = torch.load(
            f'data/val_loaderAS_{self.leads12}_{self.labels[0]}_{self.cv}'
            f'{self.binary}_{self.first_lead_only}_{self.all}all1of12.pt',
            weights_only=False,
        )
        val_loader_p = torch.load(
            f'data/val_loaderAS_{self.leads12}_{self.labels[0]}_{self.cv}'
            f'{self.binary}_{self.first_lead_only}_{self.all}all1of12_p.pt',
            weights_only=False,
        )

        best_auc, best_rec = -1.0, np.inf
        best_state = copy.deepcopy(self.model.state_dict())
        bad = 0

        for epoch in range(num_epochs):
            self.model.train()
            self.adv_mlp.train()
            rec_tr, _, _ = self.run_epoch_12(train_loader, train_loader_p, train=True, epoch=epoch)

            with torch.no_grad():
                self.model.eval()
                rec_va, _, _ = self.run_epoch_12(val_loader, val_loader_p, train=False, epoch=epoch)
            tr = self.evaluate_pred(train_loader_p)
            va = self.evaluate_pred(val_loader_p)

            print(
                f"Ep {epoch+1}/{num_epochs} | rec tr {rec_tr:.4f} va {rec_va:.4f} | "
                f"pred loss tr {tr['loss']:.4f} va {va['loss']:.4f} | "
                f"AUC(bin) tr {tr['auc_bin']:.3f} va {va['auc_bin']:.3f} | "
                f"AUC(macro) va {va['auc_macro']:.3f} | adv-AUC va {va['adv_auc']:.3f}"
            )
            wandb.log({
                "train_rec": rec_tr,
                "val_rec": rec_va,
                "train_pred_loss": tr['loss'],
                "val_pred_loss": va['loss'],
                "train_auc_bin": tr['auc_bin'],
                "val_auc_bin": va['auc_bin'],
                "val_auc_macro": va['auc_macro'],
                "val_adv_auc": va['adv_auc'],
                "gamma": self.gamma,
                "epoch": epoch,
            })

            self.scheduler.step(rec_va + self.gamma_end * va['loss'])

            # AUC-first selection; reconstruction only breaks ties within auc_tol
            auc = va['auc_bin'] if not np.isnan(va['auc_bin']) else -1.0
            if auc > best_auc + self.auc_tol or (auc >= best_auc - self.auc_tol and rec_va < best_rec):
                best_auc, best_rec = max(auc, best_auc), rec_va
                best_state = copy.deepcopy(self.model.state_dict())
                bad = 0
            else:
                bad += 1

            if epoch >= 15 and bad > self.patience:
                print('Early stopping!')
                break

        print('Finished Training')
        self.model.load_state_dict(best_state)
        wandb.finish()

    def save_model(self):
        """Save model state dictionary to models/ directory."""
        torch.save(self.model.state_dict(), "models/" + self.log_string())
        torch.cuda.empty_cache()

    def log_string(self):
        """Generate model identifier string from configuration."""
        timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        return (
            self.version + "_" + str(self.leads12) + "_ld_" + str(self.components)
            + "_beta_ls_" + str(self.beta_ls) + '_beta_nls_' + str(self.beta_nls)
            + "_gamma_" + str(self.gamma_end) + "_adv_" + str(self.adv_weight)
            + "_lr_" + str(self.learning_rate) + timestamp
        )

    def load_model(self, path):
        """Load model weights from saved checkpoint."""
        self.model.load_state_dict(torch.load(path))
        self.model.eval()
