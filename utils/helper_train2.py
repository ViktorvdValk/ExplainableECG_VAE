"""
Helper module for ECG VAE training (v2.0) - contains Trainer_12 class.

Key v2.0 fixes:
- Restored adversarial gradient flow into the encoder (removed .detach() on
  z_mean[:, self.pred:] during the encoder step and froze adv_mlp weights)
- Replaced GRL sign-flip with maximum-entropy uniform_adversarial_loss and
  configurable adv_weight scaled to mean-reduced MSE
- Reset self.model.train() at the start of every epoch
- Tracked combined validation loss (val_loss_recon + gamma_end * val_loss_pred)
  with copy.deepcopy(self.model.state_dict()) for early stopping & checkpointing
- Stepped ResettableReduceLROnPlateau once per epoch
- Fixed gamma warm-up schedule (train-only, reaches gamma_end cleanly)
"""

import copy
import gc
from datetime import datetime
from itertools import cycle

import numpy as np
import torch
import torch.nn as nn
import wandb

from utils.helper_loss import (
    ResettableReduceLROnPlateau,
    SA_RPS_Loss,
    uniform_adversarial_loss,
)
from vae.encoders import Adversarial_MLP, VAE_conv12, VAE_linear12

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Trainer_12:
    """Trainer class for 12-lead ECG VAE training with adversarial disentanglement."""

    def __init__(self, version='v2.0', batch_size=32, learning_rate=0.001, pred=1, out_pred=2,
                 pca_init=False, cv=0, beta_ls=0.0, beta_nls=0.0001, gamma=0.02,
                 adv_weight=0.01, adv_hidden=128, patience=15, components=32,
                 model_shape='conv', labels=['ncvd', 'pci_cbg'], leads12=12,
                 binary=False, prev=False, model_str='', first_lead_only=False, all=False):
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
        self.labels = labels
        self.leads12 = leads12
        self.binary = binary
        self.first_lead_only = first_lead_only
        self.all = all

        if model_shape == 'linear':
            model = VAE_linear12(latent_dim=self.components, pred=pred, output_pred=out_pred).float()
        else:
            model = VAE_conv12(latent_dim=self.components, pred=pred, output_pred=out_pred).float()
            if prev and model_str:
                model.load_state_dict(torch.load(model_str))

        self.model = model.to(DEVICE)
        self.criterion_rec = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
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

    def run_epoch_12(self, loader, loader_p, train=True, epoch=0):
        """Run one training or validation epoch for 12-lead ECG."""
        running_loss_recon = 0.0
        running_loss_pred = 0.0
        running_loss_adv = 0.0

        if train:
            # Smoothly ramp gamma from 0 to gamma_end between epochs 5 and 25
            self.gamma = float(min(self.gamma_end, self.gamma_end * max(0, epoch - 5) / 20.0))

        for recon_ecgs, pred_batch in zip(loader, cycle(loader_p)):
            recon_ecgs = recon_ecgs.reshape(-1, 12, 400).to(DEVICE).float()
            decoded, z_mean, z_log_var, _, _ = self.model(recon_ecgs)

            kl_div_ls = -0.5 * torch.sum(
                1 + z_log_var[:, :self.pred] - z_mean[:, :self.pred].pow(2)
                - torch.exp(z_log_var[:, :self.pred]), dim=1
            )
            kl_div_nls = -0.5 * torch.sum(
                1 + z_log_var[:, self.pred:] - z_mean[:, self.pred:].pow(2)
                - torch.exp(z_log_var[:, self.pred:]), dim=1
            )

            loss_rec12 = self.criterion_rec(
                recon_ecgs.reshape(recon_ecgs.shape[0], -1),
                decoded.reshape(decoded.shape[0], -1),
            )
            loss_recon1 = (
                loss_rec12
                + self.beta_ls * kl_div_ls.mean()
                + self.beta_nls * kl_div_nls.mean()
            )
            running_loss_recon += loss_rec12.item()

            pred_ecgs, targets, _, _ = pred_batch
            pred_ecgs = pred_ecgs.reshape(-1, 12, 400).to(DEVICE).float()
            targets = targets.to(DEVICE)

            pred_decoded, z_mean, z_log_var, pred_train, pred_val = self.model(pred_ecgs)

            kl_div_ls = -0.5 * torch.sum(
                1 + z_log_var[:, :self.pred] - z_mean[:, :self.pred].pow(2)
                - torch.exp(z_log_var[:, :self.pred]), dim=1
            )
            kl_div_nls = -0.5 * torch.sum(
                1 + z_log_var[:, self.pred:] - z_mean[:, self.pred:].pow(2)
                - torch.exp(z_log_var[:, self.pred:]), dim=1
            )

            loss_rec12 = self.criterion_rec(
                pred_ecgs.reshape(pred_ecgs.shape[0], -1),
                pred_decoded.reshape(pred_decoded.shape[0], -1),
            )
            loss_recon2 = (
                loss_rec12
                + self.beta_ls * kl_div_ls.mean()
                + self.beta_nls * kl_div_nls.mean()
            )
            running_loss_recon += loss_rec12.item()

            if train:
                loss_pred = self.criterion_pred(pred_train.squeeze(), targets.squeeze().float())
            else:
                loss_pred = self.criterion_pred(pred_val.squeeze(), targets.squeeze().float())
            running_loss_pred += loss_pred.item()

            # 1. Update adversary on detached non-label latent dimensions
            z_nls = z_mean[:, self.pred:]
            self.adv_mlp.requires_grad_(True)
            loop = 5 if train else 1
            for _ in range(loop):
                pred_adv = self.adv_mlp(z_nls.detach(), use_grl=False)
                adv_loss = self.criterion_pred(pred_adv.squeeze(), targets.squeeze().float())
                if train:
                    self.optimizer_adv.zero_grad()
                    adv_loss.backward()
                    self.optimizer_adv.step()

            # 2. Update VAE encoder/decoder with frozen adversary and live z_nls
            self.adv_mlp.requires_grad_(False)
            pred_adv2 = self.adv_mlp(z_nls, use_grl=False)
            adv_loss_enc = uniform_adversarial_loss(pred_adv2.squeeze(), binary=self.binary)
            running_loss_adv += adv_loss.item()

            loss = (
                loss_recon1
                + loss_recon2
                + self.gamma * loss_pred
                + self.adv_weight * adv_loss_enc
            )

            if train:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            self.adv_mlp.requires_grad_(True)

        torch.cuda.empty_cache()
        gc.collect()
        return (
            running_loss_recon / len(loader),
            running_loss_pred / len(loader),
            running_loss_adv / len(loader),
            0.0,
            0.0,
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
                "leads12": self.leads12,
                "labels": self.labels,
                "version": self.version,
            },
        )

        best_val_loss = np.inf
        best_state_dict = copy.deepcopy(self.model.state_dict())
        patience_counter = 0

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

        for epoch in range(num_epochs):
            self.model.train()
            self.adv_mlp.train()
            loss_recon, loss_pred, loss_adv, auc, auc2 = self.run_epoch_12(
                train_loader, train_loader_p, train=True, epoch=epoch
            )

            print(
                f'Train Epoch [{epoch+1}/{num_epochs}], '
                f'Recon: {loss_recon:.4f}, Pred: {loss_pred:.4f}, '
                f'Adv: {loss_adv:.4f}, AUC: {auc:.4f}, F1: {auc2:.4f}'
            )

            wandb.log({
                "train_loss_recon": loss_recon,
                "train_loss_pred": loss_pred,
                "train_loss_adv": loss_adv,
                "gamma": self.gamma,
                "epoch": epoch,
            })

            with torch.no_grad():
                self.model.eval()
                self.adv_mlp.eval()
                val_loss_recon, val_loss_pred, val_loss_adv, val_auc, val_f1 = (
                    self.run_epoch_12(val_loader, val_loader_p, train=False, epoch=epoch)
                )

                print(
                    f'Val Epoch [{epoch+1}/{num_epochs}], '
                    f'Recon: {val_loss_recon:.4f}, Pred: {val_loss_pred:.4f}, '
                    f'Adv: {val_loss_adv:.4f}, AUC: {val_auc:.4f}, F1: {val_f1:.4f}'
                )

                wandb.log({
                    "val_loss_recon": val_loss_recon,
                    "val_loss_pred": val_loss_pred,
                    "val_loss_adv": val_loss_adv,
                    "epoch": epoch,
                })

            val_total = val_loss_recon + self.gamma_end * val_loss_pred
            self.scheduler.step(val_total)

            if epoch >= 15:
                if val_total < best_val_loss:
                    best_val_loss = val_total
                    best_state_dict = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter > self.patience:
                    print('Early stopping!')
                    break

        print('Finished Training')
        self.model.load_state_dict(best_state_dict)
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
