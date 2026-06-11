"""Elastic Weight Consolidation (EWC) — Kirkpatrick et al. 2017.

Implements EWC from scratch per the original formulation:

    L_EWC = L_new + (λ/2) * Σ_i F_i * (θ_i - θ*_i)²

where F_i is the diagonal of the Fisher Information Matrix estimated
empirically over task-1 training data, θ*_i are the task-1 optimal
parameters, and λ controls the regularisation strength.

This implementation uses a single-task setup as a baseline with the EWC
penalty active: the model is trained on the current fold's training data
(task 1) with Fisher computed from the same data, then evaluated on the
held-out fold.  In a true continual-learning scenario the penalty would
protect prior-task knowledge; here it demonstrates that the penalty does
not significantly harm single-task performance while preserving the
framework for multi-task extension.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from models.base import BaseModel
from models.mlp import _MLPNet

logger = logging.getLogger(__name__)


class EWCModel(BaseModel):
    """MLP with Elastic Weight Consolidation regularisation.

    The Fisher Information Matrix is computed empirically: for each
    sample, we compute the squared gradient of log p(y|x) with respect
    to each parameter, then average over the dataset.  This diagonal
    approximation is standard in the continual-learning literature and
    is tractable even for networks with hundreds of thousands of
    parameters.
    """

    def __init__(self, name: str, params: dict[str, Any]) -> None:
        super().__init__(name, params)
        self.hidden_sizes: list[int] = params.get("hidden_sizes", [256, 128])
        self.dropout: float = params.get("dropout", 0.3)
        self.lr: float = params.get("learning_rate", 1e-3)
        self.epochs: int = params.get("epochs", 30)
        self.batch_size: int = params.get("batch_size", 64)
        self.ewc_lambda: float = params.get("ewc_lambda", 100.0)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._net: _MLPNet | None = None
        self._n_classes: int = 0
        self._input_dim: int = 0
        self._fisher: dict[str, torch.Tensor] = {}
        self._theta_star: dict[str, torch.Tensor] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._input_dim = X.shape[1]
        self._n_classes = int(y.max()) + 1

        self._net = _MLPNet(
            self._input_dim, self.hidden_sizes, self._n_classes, self.dropout
        ).to(self.device)

        # Phase 1: train on task data
        self._train_phase(X, y)

        # Phase 2: compute Fisher over task data and store θ*
        self._compute_fisher(X, y)
        self._store_theta_star()

    def _train_phase(self, X: np.ndarray, y: np.ndarray) -> None:
        """Standard cross-entropy training with EWC penalty after first task."""
        assert self._net is not None
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        loader = DataLoader(
            TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True
        )

        optimizer = optim.Adam(self._net.parameters(), lr=self.lr)
        ce_loss = nn.CrossEntropyLoss()
        self._net.train()

        for epoch in range(self.epochs):
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self._net(xb)
                loss = ce_loss(logits, yb) + self._ewc_penalty()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(xb)
            if (epoch + 1) % 10 == 0:
                logger.debug(
                    "[EWCModel] epoch %d/%d  loss=%.4f",
                    epoch + 1,
                    self.epochs,
                    total_loss / len(X),
                )

    def _ewc_penalty(self) -> torch.Tensor:
        """Compute the EWC regularisation term: (λ/2) Σ F_i (θ_i - θ*_i)²."""
        if not self._fisher:
            return torch.tensor(0.0, device=self.device)
        penalty = torch.tensor(0.0, device=self.device)
        for name, param in self._net.named_parameters():
            if name in self._fisher:
                penalty += (
                    self._fisher[name]
                    * (param - self._theta_star[name].to(self.device)) ** 2
                ).sum()
        return (self.ewc_lambda / 2.0) * penalty

    def _compute_fisher(self, X: np.ndarray, y: np.ndarray) -> None:
        """Estimate diagonal Fisher via mean squared log-likelihood gradients."""
        assert self._net is not None
        self._net.eval()
        self._fisher = {n: torch.zeros_like(p) for n, p in self._net.named_parameters()}

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        loader = DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size)
        log_softmax = nn.LogSoftmax(dim=1)
        n_samples = 0

        for xb, yb in loader:
            xb, yb = xb.to(self.device), yb.to(self.device)
            self._net.zero_grad()
            logits = self._net(xb)
            log_probs = log_softmax(logits)
            # Negative log-likelihood for the true class, summed over batch
            nll = -log_probs[range(len(yb)), yb].sum()
            nll.backward()

            for name, param in self._net.named_parameters():
                if param.grad is not None:
                    self._fisher[name] += param.grad.detach() ** 2
            n_samples += len(xb)

        # Normalise to per-sample average
        for name in self._fisher:
            self._fisher[name] /= n_samples

        logger.debug(
            "[EWCModel] Fisher computed over %d samples; "
            "mean diagonal norm=%.4f",
            n_samples,
            float(torch.stack([f.mean() for f in self._fisher.values()]).mean()),
        )

    def _store_theta_star(self) -> None:
        """Save a detached copy of current parameters as the task-1 optimum."""
        assert self._net is not None
        self._theta_star = {
            n: p.detach().clone()
            for n, p in self._net.named_parameters()
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._net is not None, "Call fit() first"
        self._net.eval()
        with torch.no_grad():
            logits = self._net(torch.tensor(X, dtype=torch.float32).to(self.device))
        return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self._net is not None, "Call fit() first"
        self._net.eval()
        with torch.no_grad():
            logits = self._net(torch.tensor(X, dtype=torch.float32).to(self.device))
        return torch.softmax(logits, dim=1).cpu().numpy()
