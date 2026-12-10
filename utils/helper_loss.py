"""Loss functions and learning-rate schedules used by the ECG VAE trainers (v2.0).

    - ResettableReduceLROnPlateau: ReduceLROnPlateau that can be reset to the
      initial LR (used after fine-tuning restarts)
    - ContrastiveLoss_ECG: margin-based contrastive loss over multiple label dims
    - SA_RPS_Loss: vectorized GPU soft all-rank-pair-sorting loss for ordinal classes
    - uniform_adversarial_loss: maximum-entropy encoder debiasing loss
    - ordinal_to_cumsum / one_hot_encoding: label encoders for classification
"""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler


RECON_DIST = ["bernoulli", "laplace", "gaussian"]


class ResettableReduceLROnPlateau(lr_scheduler.ReduceLROnPlateau):
    """ReduceLROnPlateau with a reset() to restore the initial LR + counters."""

    def __init__(self, optimizer, mode='min', factor=0.1, patience=10, verbose=False,
                 threshold=1e-4, threshold_mode='rel', cooldown=0, min_lr=0, eps=1e-8):
        super(ResettableReduceLROnPlateau, self).__init__(
            optimizer=optimizer, mode=mode, factor=factor, patience=patience,
            threshold=threshold, threshold_mode=threshold_mode, cooldown=cooldown,
            min_lr=min_lr, eps=eps
        )
        self.optimizer = optimizer

    def reset(self, initial_lr):
        """Reset best-loss and counters, and restore the initial learning rate."""
        self.best = float('inf') if self.mode == 'min' else -float('inf')
        self.num_bad_epochs = 0
        self.last_epoch = -1
        self._reset2(initial_lr)

    def _reset2(self, initial_lr):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = initial_lr


class ContrastiveLoss_ECG(nn.Module):
    """Contrastive loss: pull same-label outputs together, push different apart."""

    def __init__(self, margin=1.0):
        super(ContrastiveLoss_ECG, self).__init__()
        self.margin = margin

    def forward(self, outputs1, outputs2, labels1, labels2):
        euclidean_distance = F.pairwise_distance(outputs1, outputs2)
        euclidean_distance = torch.pow(torch.pow(euclidean_distance, 2) / outputs1.shape[1], 0.5)

        loss = 0.0
        for i in [0, 2]:
            weights = (labels1[:, i] == labels2[:, i]).float()
            positive_loss = weights * torch.pow(euclidean_distance, 2)
            negative_loss = (weights == 0).float() * torch.pow(
                torch.clamp(self.margin - euclidean_distance, min=0.0), 2
            )
            loss += torch.mean(positive_loss + negative_loss)

        return loss


def ordinal_to_cumsum(labels, num_classes):
    """Vectorized cumulative ordinal encoding on the input tensor's device."""
    if not torch.is_tensor(labels):
        labels = torch.tensor(labels, dtype=torch.long)
    thresholds = torch.arange(num_classes - 1, device=labels.device)
    return (labels.view(-1, 1) <= thresholds.view(1, -1)).float()


def one_hot_encoding(labels, num_classes):
    if not torch.is_tensor(labels):
        labels = torch.tensor(labels, dtype=torch.long)
    return F.one_hot(labels.view(-1).long(), num_classes=num_classes).float()


def uniform_adversarial_loss(logits, binary=False):
    """Maximum-entropy loss for the encoder's adversarial debiasing step.

    Pushes the adversary's output probabilities toward a uniform distribution
    (0.5 for binary, 1/C for multi-class) rather than inverting class labels.
    """
    if binary:
        uniform_target = torch.full_like(logits, 0.5)
        return F.binary_cross_entropy_with_logits(logits, uniform_target)
    log_probs = F.log_softmax(logits, dim=-1)
    uniform_target = torch.full_like(log_probs, 1.0 / logits.shape[-1])
    return -(uniform_target * log_probs).sum(dim=-1).mean()


class SA_RPS_Loss(nn.Module):
    """Vectorized Soft-APRS (all rank-pair sorting) loss for ordinal targets."""

    def __init__(self, classes=4, combined=False):
        super(SA_RPS_Loss, self).__init__()
        self.classes = classes
        self.combined = combined

    def forward(self, predictions, targets):
        predictions_sm = F.softmax(predictions, dim=1)
        y = ordinal_to_cumsum(targets, self.classes).to(predictions.device)
        p = torch.cumsum(predictions_sm, dim=1)[:, :-1]
        k = max(1, y.shape[1])
        saRPS = (torch.sum(torch.abs(p - y), dim=1) / k) ** 2

        if self.combined:
            ce = F.cross_entropy(predictions, targets.view(-1).long())
            return ce + saRPS.mean()
        return saRPS.mean()
