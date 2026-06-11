"""DataAgent: downloads UCI HAR dataset and produces LODO folds."""

from __future__ import annotations

import io
import logging
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import requests

from evaluation.lodo import LODOSplitter
from graph import EvalState, FoldData

logger = logging.getLogger(__name__)

_UCI_HAR_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)

_ACTIVITY_LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}


class DataAgent:
    """Loads and partitions the UCI HAR dataset for LODO evaluation.

    Downloads the dataset from UCI if not already cached, parses the
    561-feature inertial feature vectors along with per-sample subject
    IDs, then delegates to LODOSplitter to produce N held-out folds.
    """

    def run(self, state: EvalState) -> EvalState:
        """Entry point called by LangGraph.

        Args:
            state: Current pipeline state.

        Returns:
            Updated state with `folds` populated and `current_step` advanced.
        """
        t0 = time.time()
        logger.info("[DataAgent] Starting data preparation")

        config = state["config"]
        dataset_cfg = config["dataset"]
        data_path = Path(dataset_cfg["path"])
        n_folds = dataset_cfg.get("lodo_folds")

        try:
            data_path.mkdir(parents=True, exist_ok=True)
            features, labels, subject_ids = self._load_or_download(
                data_path, dataset_cfg["url"]
            )
            self._validate(features, labels, subject_ids)

            splitter = LODOSplitter(n_folds=n_folds)
            folds: list[FoldData] = list(
                splitter.split(features, labels, subject_ids)
            )

            elapsed = time.time() - t0
            logger.info(
                "[DataAgent] Produced %d LODO folds in %.1fs "
                "(features shape: %s, unique subjects: %d)",
                len(folds),
                elapsed,
                features.shape,
                len(np.unique(subject_ids)),
            )

            return {
                **state,
                "folds": folds,
                "current_step": "run_models",
            }

        except Exception as exc:
            logger.error("[DataAgent] Failed: %s", exc, exc_info=True)
            return {
                **state,
                "errors": state.get("errors", []) + [f"DataAgent: {exc}"],
                "current_step": "error",
            }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_or_download(
        self, data_path: Path, url: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (features, labels, subject_ids), downloading if necessary."""
        cache_file = data_path / "har_data.npz"
        if cache_file.exists():
            logger.info("[DataAgent] Loading cached data from %s", cache_file)
            data = np.load(cache_file)
            return data["features"], data["labels"], data["subject_ids"]

        logger.info("[DataAgent] Cache not found — downloading UCI HAR from %s", url)
        features, labels, subject_ids = self._download_and_parse(data_path, url)

        np.savez_compressed(
            cache_file,
            features=features,
            labels=labels,
            subject_ids=subject_ids,
        )
        logger.info("[DataAgent] Saved parsed data to %s", cache_file)
        return features, labels, subject_ids

    def _download_and_parse(
        self, data_path: Path, url: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Download the UCI HAR zip and parse train + test splits."""
        response = requests.get(url, timeout=120, stream=True)
        response.raise_for_status()

        content = b""
        total = 0
        for chunk in response.iter_content(chunk_size=1 << 20):
            content += chunk
            total += len(chunk)
            if total % (10 << 20) == 0:
                logger.debug("[DataAgent] Downloaded %.0f MB…", total / 1e6)

        logger.info("[DataAgent] Download complete (%.1f MB)", total / 1e6)

        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            features, labels, subject_ids = self._parse_zip(zf)

        return features, labels, subject_ids

    def _parse_zip(
        self, zf: zipfile.ZipFile
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Parse feature/label/subject files from the HAR zip archive.

        The UCI download is a nested zip: the outer archive contains
        'UCI HAR Dataset.zip', which contains the actual data under
        'UCI HAR Dataset/'.
        """
        # Unwrap the inner zip
        with zf.open("UCI HAR Dataset.zip") as inner_bytes:
            inner_zf = zipfile.ZipFile(io.BytesIO(inner_bytes.read()))

        prefix = "UCI HAR Dataset/"

        def read_txt(name: str) -> np.ndarray:
            with inner_zf.open(prefix + name) as f:
                return np.loadtxt(f)

        train_X = read_txt("train/X_train.txt")
        train_y = read_txt("train/y_train.txt").astype(int)
        train_s = read_txt("train/subject_train.txt").astype(int)

        test_X = read_txt("test/X_test.txt")
        test_y = read_txt("test/y_test.txt").astype(int)
        test_s = read_txt("test/subject_test.txt").astype(int)

        features = np.vstack([train_X, test_X]).astype(np.float32)
        labels = np.concatenate([train_y, test_y]) - 1  # 0-indexed
        subject_ids = np.concatenate([train_s, test_s])

        return features, labels, subject_ids

    def _validate(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        subject_ids: np.ndarray,
    ) -> None:
        """Assert basic data integrity checks."""
        n = len(features)
        assert len(labels) == n, "label/feature length mismatch"
        assert len(subject_ids) == n, "subject_id/feature length mismatch"
        assert not np.isnan(features).any(), "NaN values in features"
        assert features.shape[1] == 561, f"Expected 561 features, got {features.shape[1]}"
        logger.info(
            "[DataAgent] Validation passed: %d samples, %d features, %d subjects, %d classes",
            n,
            features.shape[1],
            len(np.unique(subject_ids)),
            len(np.unique(labels)),
        )
