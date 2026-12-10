# ExplainableECG_VAE (v2.0)

Explainable ECG analysis by explicit information disentanglement with a partial \(\beta\)-Variational Autoencoder (\(\beta\)-VAE) for 12-lead and wearable 1-lead ECG signals.

## Overview

This repository implements the partial \(\beta\)-VAE architecture for explicit information disentanglement of ECG signals:
- **ECG signal reconstruction** (12-lead and 1-lead ECGs)
- **Cardiac function & condition prediction** from **label-specific latent dimensions (\(z_y\))** (e.g., ordinal Left Ventricular Function [LVF], myocardial infarction [MI])
- **Adversarial information disentanglement** constraining the **non-label-specific latent dimensions (\(z_{\setminus y}\))** from capturing label-specific information

> **Branch note:** `main` preserves the original published paper codebase. This `v2.0` branch introduces bug fixes and stability improvements to adversarial disentanglement and training.

## Publications

This algorithm is used in:
- V. van der Valk et al., *"Explainable ECG Analysis by Explicit Information Disentanglement with VAEs,"* IEEE Transactions on Biomedical Engineering (2025). [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11237159)
- V. van der Valk et al., *"Leveraging the wearable 1-lead ECG signal. From cardiac rhythm to cardiac function assessment,"* npj Cardiovascular Health (2026). [Nature](https://www.nature.com/articles/s44325-026-00153-2)

## What's New in v2.0

- **Restored adversarial gradient flow:** Removed `.detach()` on \(z_{\setminus y}\) during the encoder update and froze `Adversarial_MLP` weights during the VAE backward pass so adversarial gradients actively debias the encoder.
- **Higher-capacity adversary & maximum-entropy loss:** Upgraded `Adversarial_MLP` from a 3-unit bottleneck to a 2-layer MLP (`128 -> 64 -> classes`, no trailing Softmax) paired with a uniform-target maximum-entropy encoder loss (`uniform_adversarial_loss`) and configurable `adv_weight`.
- **Training loop & loss fixes:** Reset `model.train()` at the start of every epoch, switched early stopping/checkpointing to combined validation loss with `copy.deepcopy(state_dict)`, stepped `ResettableReduceLROnPlateau` once per epoch, fixed the `gamma` warm-up schedule, and vectorized `SA_RPS_Loss` on GPU.

## Usage

### Running the main training pipeline

```bash
python main_12.py --save True --version v2.0 --batch_size 300 --num_epochs 500
```

Or import and use `Trainer_12` directly:

```python
from utils.helper_train2 import Trainer_12
from utils.helper_load import generate_12_loader

generate_12_loader(cv=0, batch_size=1000, labels=['lvf'], binary=False)
trainer = Trainer_12(
    version='v2.0',
    batch_size=300,
    components=600,
    beta_ls=0.0,
    beta_nls=0.0001,
    gamma=0.02,
    adv_weight=0.01,
    pred=1,
    out_pred=4,
    patience=15,
    learning_rate=0.0001,
    labels=['lvf'],
    leads12=12,
    binary=False,
)
trainer.train_12(num_epochs=500)
```

### Command Line Arguments (`main_12.py`)

- `--save`: Save model checkpoint (default: `True`)
- `--version`: Version string for logging and model naming
- `--batch_size`: Training batch size (default: `300`)
- `--num_epochs`: Maximum epochs before early stopping (default: `500`)

## Model Architecture

### Partial \(\beta\)-VAE Components
- **Encoder (`VAE_conv12` / `VAE_linear12`):** Maps 12-lead or 1-lead ECG beats (`(12, 400)` or `(1, 400)`) into a partitioned latent space:
  - **Label-specific latent dimensions (\(z_y\)):** Optimized for both ECG reconstruction and clinical label prediction.
  - **Non-label-specific latent dimensions (\(z_{\setminus y}\)):** Optimized for ECG reconstruction while constrained by an adversarial network to exclude label-specific information.
- **Decoder:** Reconstructs the ECG waveform from the full latent representation \([z_y, z_{\setminus y}]\), enabling direct visual explainability via latent traversals along \(z_y\).

### Training Objective (`Trainer_12`)
- **Reconstruction loss:** Mean Squared Error (MSE) between input and reconstructed ECG waveforms.
- **Partial \(\beta\)-VAE KL divergence:** Separate KL weights for label-specific (`beta_ls`) and non-label-specific (`beta_nls`) latent subsets.
- **Prediction loss:** Binary Cross-Entropy (`BCEWithLogitsLoss`) for binary targets or combined Soft-APRS + Cross-Entropy (`SA_RPS_Loss`) for ordinal LVF grades.
- **Adversarial disentanglement loss:** An `Adversarial_MLP` trained to predict the label from \(z_{\setminus y}\), paired with a maximum-entropy (`uniform_adversarial_loss`) encoder penalty weighted by `adv_weight`.

## Requirements

```text
torch>=2.0
numpy
scikit-learn
wandb
typer
gitpython
scipy
statsmodels
matplotlib
```
