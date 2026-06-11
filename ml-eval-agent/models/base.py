"""Abstract base interface for all models in the evaluation framework."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseModel(ABC):
    """Common interface that every model in the eval framework must satisfy.

    Wrapping both sklearn estimators and PyTorch modules behind this
    interface keeps ModelAgent generic: it calls fit/predict/score
    without caring about the underlying implementation.
    """

    def __init__(self, name: str, params: dict[str, Any]) -> None:
        """Store name and hyperparameter dict.

        Args:
            name: Human-readable model identifier (used in reports).
            params: Hyperparameter dict from eval_config.yaml.
        """
        self.name = name
        self.params = params

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train the model on the provided data.

        Args:
            X: (N, D) training features.
            y: (N,) integer class labels.
        """

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels for X.

        Args:
            X: (M, D) feature matrix.

        Returns:
            (M,) integer predictions.
        """

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability estimates for X.

        Args:
            X: (M, D) feature matrix.

        Returns:
            (M, C) probability matrix where C is the number of classes.
        """

    def get_params(self) -> dict[str, Any]:
        """Return a serialisable copy of hyperparameters."""
        return dict(self.params)
