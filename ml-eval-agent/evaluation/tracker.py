"""SQLite experiment tracker for persisting all (model, fold) results."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS results (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_timestamp TEXT    NOT NULL,
    fold_id       INTEGER NOT NULL,
    held_out_subject INTEGER NOT NULL,
    model_name    TEXT    NOT NULL,
    model_type    TEXT    NOT NULL,
    hyperparams   TEXT    NOT NULL,
    accuracy      REAL,
    balanced_accuracy REAL,
    auc_roc       REAL,
    per_class_f1  TEXT,
    train_duration_s REAL,
    eval_duration_s  REAL
);
"""


class ExperimentTracker:
    """Thread-safe SQLite experiment tracker.

    Each (model, fold) result is written as a row with full hyperparameter
    and metric columns, enabling arbitrary SQL queries over the benchmark
    history across runs.
    """

    def __init__(self, db_path: str) -> None:
        """Open (or create) the SQLite database.

        Args:
            db_path: File path for the SQLite database.
        """
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(_CREATE_TABLE)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def log_result(
        self,
        fold_id: int,
        held_out_subject: int,
        model_name: str,
        model_type: str,
        hyperparams: dict[str, Any],
        accuracy: float,
        balanced_accuracy: float,
        auc_roc: float,
        per_class_f1: dict[str, float],
        train_duration_s: float,
        eval_duration_s: float,
    ) -> None:
        """Insert one evaluation result into the database.

        Args:
            fold_id: Zero-indexed fold number.
            held_out_subject: Subject ID used as the test set.
            model_name: Human-readable model name.
            model_type: Model class identifier.
            hyperparams: Serialisable hyperparameter dict.
            accuracy: Overall accuracy.
            balanced_accuracy: Balanced (macro-averaged) accuracy.
            auc_roc: Macro OvR AUC-ROC.
            per_class_f1: Per-class F1 scores keyed by class name.
            train_duration_s: Seconds spent in model.fit().
            eval_duration_s: Seconds spent in metric computation.
        """
        timestamp = datetime.now(tz=timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO results (
                    run_timestamp, fold_id, held_out_subject,
                    model_name, model_type, hyperparams,
                    accuracy, balanced_accuracy, auc_roc, per_class_f1,
                    train_duration_s, eval_duration_s
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    timestamp,
                    fold_id,
                    held_out_subject,
                    model_name,
                    model_type,
                    json.dumps(hyperparams),
                    accuracy,
                    balanced_accuracy,
                    auc_roc,
                    json.dumps(per_class_f1),
                    train_duration_s,
                    eval_duration_s,
                ),
            )
        logger.debug(
            "[Tracker] Logged: %s / fold %d | acc=%.4f",
            model_name,
            fold_id,
            accuracy,
        )
