"""Leave-One-Dataset-Out (LODO) splitting for cross-subject evaluation."""

from __future__ import annotations

import logging
from typing import Generator

import numpy as np

from graph import FoldData

logger = logging.getLogger(__name__)


class LODOSplitter:
    """Produce LODO train/test splits over subject IDs.

    Given a dataset indexed by subject ID, generates N splits where
    each split holds out one subject as the test set and trains on the
    remainder.  This mirrors the evaluation protocol used in behavioral
    sensing research where a model must generalize to unseen users.
    """

    def __init__(self, n_folds: int | None = None) -> None:
        """Initialize the splitter.

        Args:
            n_folds: Maximum number of held-out subjects to evaluate.
                     If None, all subjects are held out in turn (full LODO).
        """
        self.n_folds = n_folds

    def split(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        subject_ids: np.ndarray,
    ) -> Generator[FoldData, None, None]:
        """Generate LODO splits.

        Args:
            features: (N, D) feature matrix.
            labels: (N,) integer label vector.
            subject_ids: (N,) subject ID per sample.

        Yields:
            FoldData dicts, one per held-out subject.
        """
        unique_subjects = np.unique(subject_ids)
        n_subjects = len(unique_subjects)

        held_out_subjects = (
            unique_subjects
            if self.n_folds is None
            else unique_subjects[: self.n_folds]
        )

        logger.info(
            "LODO split: %d total subjects, holding out %d as test folds",
            n_subjects,
            len(held_out_subjects),
        )

        for fold_idx, held_out in enumerate(held_out_subjects):
            test_mask = subject_ids == held_out
            train_mask = ~test_mask

            fold: FoldData = {
                "fold_id": fold_idx,
                "held_out_subject": int(held_out),
                "train_features": features[train_mask],
                "train_labels": labels[train_mask],
                "test_features": features[test_mask],
                "test_labels": labels[test_mask],
            }

            logger.debug(
                "Fold %d: held-out subject %d | train=%d samples | test=%d samples",
                fold_idx,
                int(held_out),
                train_mask.sum(),
                test_mask.sum(),
            )

            yield fold
