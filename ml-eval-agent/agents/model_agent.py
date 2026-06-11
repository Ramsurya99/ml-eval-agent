"""ModelAgent: trains and evaluates each model on every LODO fold."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from evaluation.metrics import compute_metrics
from evaluation.tracker import ExperimentTracker
from graph import EvalState, FoldData, ModelConfig, ModelResult

logger = logging.getLogger(__name__)

_ACTIVITY_LABELS = {
    0: "WALKING",
    1: "WALKING_UPSTAIRS",
    2: "WALKING_DOWNSTAIRS",
    3: "SITTING",
    4: "STANDING",
    5: "LAYING",
}


def _instantiate_model(cfg: ModelConfig) -> Any:
    """Factory: create the correct model object from its config block."""
    from models.ewc import EWCModel
    from models.mlp import MLPModel
    from models.sklearn_models import LogisticRegressionModel, RandomForestModel

    registry = {
        "logistic_regression": LogisticRegressionModel,
        "random_forest": RandomForestModel,
        "mlp": MLPModel,
        "ewc": EWCModel,
    }
    cls = registry.get(cfg["type"])
    if cls is None:
        raise ValueError(f"Unknown model type: {cfg['type']}")
    return cls(name=cfg["name"], params=cfg.get("params", {}))


class ModelAgent:
    """Iterates over (fold, model) pairs, fits each model, and records results.

    All results are persisted to SQLite via ExperimentTracker so that runs
    are resumable and results are queryable independently of the in-memory
    pipeline state.
    """

    def run(self, state: EvalState) -> EvalState:
        """Entry point called by LangGraph.

        Args:
            state: Current pipeline state.

        Returns:
            Updated state with `results` populated and `current_step` advanced.
        """
        t0 = time.time()
        logger.info("[ModelAgent] Starting model evaluation")

        config = state["config"]
        folds = state.get("folds", [])
        model_configs = config["models"]

        db_path = config["logging"]["db_path"]
        tracker = ExperimentTracker(db_path)

        results: list[ModelResult] = []
        errors: list[str] = list(state.get("errors", []))

        total_runs = len(folds) * len(model_configs)
        completed = 0

        for fold in folds:
            for model_cfg in model_configs:
                run_id = f"fold={fold['fold_id']} model={model_cfg['name']}"
                try:
                    result = self._evaluate_one(fold, model_cfg, tracker)
                    results.append(result)
                    completed += 1
                    logger.info(
                        "[ModelAgent] [%d/%d] %s | acc=%.4f  bal_acc=%.4f  auc=%.4f",
                        completed,
                        total_runs,
                        run_id,
                        result["accuracy"],
                        result["balanced_accuracy"],
                        result["auc_roc"],
                    )
                except Exception as exc:
                    logger.error(
                        "[ModelAgent] Run %s failed: %s", run_id, exc, exc_info=True
                    )
                    errors.append(f"ModelAgent {run_id}: {exc}")
                    completed += 1

        elapsed = time.time() - t0
        logger.info(
            "[ModelAgent] Completed %d/%d runs in %.1fs",
            len(results),
            total_runs,
            elapsed,
        )

        return {
            **state,
            "results": results,
            "errors": errors,
            "current_step": "analyze" if results else "error",
        }

    def _evaluate_one(
        self,
        fold: FoldData,
        model_cfg: ModelConfig,
        tracker: ExperimentTracker,
    ) -> ModelResult:
        """Train and evaluate a single (model, fold) combination."""
        model = _instantiate_model(model_cfg)

        train_t0 = time.time()
        model.fit(fold["train_features"], fold["train_labels"])
        train_duration = time.time() - train_t0

        eval_t0 = time.time()
        y_pred = model.predict(fold["test_features"])
        y_proba = model.predict_proba(fold["test_features"])

        n_classes = int(fold["train_labels"].max()) + 1
        class_names = [_ACTIVITY_LABELS.get(i, str(i)) for i in range(n_classes)]
        metrics = compute_metrics(
            fold["test_labels"], y_pred, y_proba, class_names=class_names
        )
        eval_duration = time.time() - eval_t0

        tracker.log_result(
            fold_id=fold["fold_id"],
            held_out_subject=fold["held_out_subject"],
            model_name=model_cfg["name"],
            model_type=model_cfg["type"],
            hyperparams=model.get_params(),
            accuracy=metrics["accuracy"],
            balanced_accuracy=metrics["balanced_accuracy"],
            auc_roc=metrics["auc_roc"],
            per_class_f1=metrics["per_class_f1"],
            train_duration_s=train_duration,
            eval_duration_s=eval_duration,
        )

        return ModelResult(
            fold_id=fold["fold_id"],
            held_out_subject=fold["held_out_subject"],
            model_name=model_cfg["name"],
            model_type=model_cfg["type"],
            hyperparams=model.get_params(),
            accuracy=metrics["accuracy"],
            balanced_accuracy=metrics["balanced_accuracy"],
            auc_roc=metrics["auc_roc"],
            per_class_f1=metrics["per_class_f1"],
            train_duration_s=train_duration,
            eval_duration_s=eval_duration,
        )
