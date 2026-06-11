"""PyTorch MLP classifier conforming to BaseModel."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from models.base import BaseModel

logger = logging.getLogger(__name__)


class _MLPNet(nn.Module):
    """Feed-forward network with configurable hidden layers and dropout."""

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: list[int],
        n_classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPModel(BaseModel):
    """Two-hidden-layer MLP trained with Adam and cross-entropy loss.

    Provides a nonlinear neural baseline comparable to shallow deep
    learning approaches used in activity recognition literature.
    """

    def __init__(self, name: str, params: dict[str, Any]) -> None:
        super().__init__(name, params)
        self.hidden_sizes: list[int] = params.get("hidden_sizes", [256, 128])
        self.dropout: float = params.get("dropout", 0.3)
        self.lr: float = params.get("learning_rate", 1e-3)
        self.epochs: int = params.get("epochs", 30)
        self.batch_size: int = params.get("batch_size", 64)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._net: _MLPNet | None = None
        self._n_classes: int = 0
        self._input_dim: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._input_dim = X.shape[1]
        self._n_classes = int(y.max()) + 1

        self._net = _MLPNet(
            self._input_dim, self.hidden_sizes, self._n_classes, self.dropout
        ).to(self.device)

        self._train(X, y, self._net)

    def _train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        net: _MLPNet,
    ) -> None:
        """Run the Adam training loop."""
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        loader = DataLoader(
            TensorDataset(X_t, y_t),
            batch_size=self.batch_size,
            shuffle=True,
        )

        optimizer = optim.Adam(net.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        net.train()

        for epoch in range(self.epochs):
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(net(xb), yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(xb)
            if (epoch + 1) % 10 == 0:
                logger.debug(
                    "[MLPModel] epoch %d/%d  loss=%.4f",
                    epoch + 1,
                    self.epochs,
                    total_loss / len(X),
                )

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
