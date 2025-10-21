# NumPy Neural Network — From Scratch (BatchNorm + Adam)

**Author:** Daniele Pio Genovese
**Date:** 2025-10-21

## Overview
This repository contains a minimal, educational implementation of a feed-forward neural network built **from scratch** using only **NumPy**.  
The network demonstrates common deep-learning building blocks:

- He (Kaiming) weight initialization  
- Batch Normalization with running mean/variance (used at inference) — placement: `Linear → BatchNorm → ReLU`  
- ReLU activations  
- Final linear layer + Softmax for multiclass classification  
- Cross-entropy loss (mean per batch)  
- Mini-batch training with the Adam optimizer

The model is trained on a synthetic multiclass dataset created with `sklearn.datasets.make_classification`.

---

## Repository structure
NN-from-scratch     
    ├─ src  
           --├─ nn_from_scratch  
            ----├─ nnFromScratch.ipynb  
├─ requirements.txt      
├─ pyproject.toml   
├─ poetry.lock  
├─ LICENSE  
└─ README.md    

---

## How the network works (brief)
1. **Linear layer:** `Z = X @ W.T + b`  
2. **BatchNorm (training):** compute `mu`, `var`; normalize `X_hat = (Z - mu) / sqrt(var + eps)`; scale+shift `Y = gamma * X_hat + beta`. Update `running_mean` and `running_var` with momentum.  
3. **ReLU:** `A = max(0, Y)` (mask saved for backward).  
4. Repeat for second hidden layer.  
5. **Output linear layer** produces logits `L`.  
6. **Softmax + cross-entropy:** compute probabilities and mean loss over batch.  
7. **Backward pass:** use vectorized gradients — `dlogits = (probs - one_hot) / m`. Backprop through linear, BN, ReLU, linear layers and compute gradients for `W`, `b`, `gamma`, `beta`.  
8. **Adam update:** update each parameter with its own `m` and `v` accumulators (bias-corrected).

Read the inline comments in `train_numpy_nn.py` for exact shapes and formulas.

---


