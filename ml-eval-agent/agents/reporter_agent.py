"""ReporterAgent: generates Markdown benchmark report and results CSV."""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

from graph import AnalysisOutput, EvalState, ModelResult

logger = logging.getLogger(__name__)

_ACTIVITY_LABELS = [
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING",
]


class ReporterAgent:
    """Produces benchmark_report.md and results.csv from pipeline outputs.

    The report is structured to communicate both raw numbers and the
    analytical framing produced by AnalysisAgent, making it suitable as
    a standalone research artefact.
    """

    def run(self, state: EvalState) -> EvalState:
        """Entry point called by LangGraph.

        Args:
            state: Current pipeline state.

        Returns:
            Updated state with `report_path` set and `current_step` = 'done'.
        """
        t0 = time.time()
        logger.info("[ReporterAgent] Generating benchmark report")

        output_dir = Path(state["config"]["evaluation"]["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        results = state.get("results", [])
        analysis = state.get("analysis", {})

        try:
            csv_path = output_dir / "results.csv"
            self._write_csv(results, csv_path)

            report_path = output_dir / "benchmark_report.md"
            self._write_report(results, analysis, report_path, state)

            elapsed = time.time() - t0
            logger.info(
                "[ReporterAgent] Report written to %s in %.1fs", report_path, elapsed
            )

            return {
                **state,
                "report_path": str(report_path),
                "current_step": "done",
            }

        except Exception as exc:
            logger.error("[ReporterAgent] Failed: %s", exc, exc_info=True)
            return {
                **state,
                "errors": state.get("errors", []) + [f"ReporterAgent: {exc}"],
                "current_step": "error",
            }

    # ------------------------------------------------------------------
    # CSV output
    # ------------------------------------------------------------------

    def _write_csv(self, results: list[ModelResult], path: Path) -> None:
        """Write one row per (model, fold) to a CSV file."""
        if not results:
            return
        fieldnames = [
            "fold_id", "held_out_subject", "model_name", "model_type",
            "accuracy", "balanced_accuracy", "auc_roc",
            "train_duration_s", "eval_duration_s",
        ] + [f"f1_{label}" for label in _ACTIVITY_LABELS]

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in results:
                row: dict = {
                    "fold_id": r["fold_id"],
                    "held_out_subject": r["held_out_subject"],
                    "model_name": r["model_name"],
                    "model_type": r["model_type"],
                    "accuracy": f"{r['accuracy']:.4f}",
                    "balanced_accuracy": f"{r['balanced_accuracy']:.4f}",
                    "auc_roc": f"{r['auc_roc']:.4f}",
                    "train_duration_s": f"{r['train_duration_s']:.2f}",
                    "eval_duration_s": f"{r['eval_duration_s']:.2f}",
                }
                for label in _ACTIVITY_LABELS:
                    row[f"f1_{label}"] = f"{r['per_class_f1'].get(label, float('nan')):.4f}"
                writer.writerow(row)

    # ------------------------------------------------------------------
    # Markdown report
    # ------------------------------------------------------------------

    def _write_report(
        self,
        results: list[ModelResult],
        analysis: AnalysisOutput,
        path: Path,
        state: EvalState,
    ) -> None:
        """Render the full benchmark Markdown report."""
        lines: list[str] = []
        cfg = state["config"]

        lines += self._section_header(cfg)
        lines += self._section_executive_summary(analysis, results)
        lines += self._section_per_fold_table(results)
        lines += self._section_cross_model_table(results)
        lines += self._section_methodology(cfg)
        lines += self._section_key_findings(analysis)
        lines += self._section_limitations()
        lines += self._section_errors(state.get("errors", []))

        path.write_text("\n".join(lines))

    def _section_header(self, cfg: dict) -> list[str]:
        from datetime import datetime, timezone
        return [
            "# ML-Eval-Agent Benchmark Report",
            "",
            f"**Dataset:** {cfg['dataset']['name'].upper()}  ",
            f"**Protocol:** Leave-One-Dataset-Out (LODO)  ",
            f"**Folds:** {cfg['dataset']['lodo_folds']}  ",
            f"**Models evaluated:** {len(cfg['models'])}  ",
            f"**Generated:** {datetime.now(tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ",
            "",
        ]

    def _section_executive_summary(
        self, analysis: AnalysisOutput, results: list[ModelResult]
    ) -> list[str]:
        if not analysis:
            return ["## Executive Summary", "", "_Analysis unavailable._", ""]

        best = analysis.get("best_model", "N/A")
        worst_fold = analysis.get("worst_fold", "N/A")
        ranking = analysis.get("generalization_ranking", [])
        ranking_str = " > ".join(ranking) if ranking else "N/A"

        return [
            "## Executive Summary",
            "",
            f"The best-generalising model across held-out subjects is **{best}**.",
            f"Fold **{worst_fold}** represents the most challenging held-out subject.",
            f"Generalisation ranking: {ranking_str}.",
            "",
        ]

    def _section_per_fold_table(self, results: list[ModelResult]) -> list[str]:
        lines = ["## Per-Fold Results", ""]
        if not results:
            return lines + ["_No results._", ""]

        lines += [
            "| Fold | Subject | Model | Accuracy | Balanced Acc | AUC-ROC |",
            "|------|---------|-------|----------|-------------|---------|",
        ]
        for r in sorted(results, key=lambda x: (x["fold_id"], x["model_name"])):
            lines.append(
                f"| {r['fold_id']} | {r['held_out_subject']} | {r['model_name']} "
                f"| {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} "
                f"| {r['auc_roc']:.4f} |"
            )
        lines.append("")
        return lines

    def _section_cross_model_table(self, results: list[ModelResult]) -> list[str]:
        """Compute and render mean ± std across folds per model."""
        lines = ["## Cross-Model Comparison (mean ± std across folds)", ""]
        if not results:
            return lines + ["_No results._", ""]

        from collections import defaultdict
        import numpy as np

        buckets: dict[str, list[ModelResult]] = defaultdict(list)
        for r in results:
            buckets[r["model_name"]].append(r)

        lines += [
            "| Model | Accuracy | Balanced Acc | AUC-ROC | Train Time (s) |",
            "|-------|----------|-------------|---------|---------------|",
        ]
        for name, rlist in sorted(buckets.items()):
            accs = np.array([r["accuracy"] for r in rlist])
            bals = np.array([r["balanced_accuracy"] for r in rlist])
            aucs = np.array([r["auc_roc"] for r in rlist if not (r["auc_roc"] != r["auc_roc"])])
            ttimes = np.array([r["train_duration_s"] for r in rlist])
            lines.append(
                f"| {name} "
                f"| {accs.mean():.4f} ± {accs.std():.4f} "
                f"| {bals.mean():.4f} ± {bals.std():.4f} "
                f"| {aucs.mean():.4f} ± {aucs.std():.4f} "
                f"| {ttimes.mean():.1f} ± {ttimes.std():.1f} |"
            )
        lines.append("")
        return lines

    def _section_methodology(self, cfg: dict) -> list[str]:
        n_folds = cfg["dataset"]["lodo_folds"]
        n_subjects = cfg["dataset"]["n_subjects"]
        return [
            "## Methodology",
            "",
            "### Leave-One-Dataset-Out (LODO) Protocol",
            "",
            f"This evaluation uses LODO over the UCI HAR dataset's {n_subjects} subjects. "
            f"In each of the {n_folds} folds, one subject is held out as the test set and "
            "the model is trained on all remaining subjects.  "
            "This protocol directly measures **cross-subject generalisation**: the ability "
            "of a model trained on a population to perform on an unseen individual — the "
            "operative challenge in real-world deployment of activity recognition systems.",
            "",
            "Unlike k-fold cross-validation, which shuffles samples across train and test, "
            "LODO preserves the subject-level distribution shift.  "
            "A model that overfits to the stylistic patterns of specific subjects will show "
            "high in-distribution accuracy but degraded LODO performance — "
            "exactly the failure mode that matters for generalisation.",
            "",
            "### Models",
            "",
            "| Model | Type | Key Hyperparameters |",
            "|-------|------|---------------------|",
        ] + [
            f"| {m['name']} | {m['type']} | "
            + ", ".join(f"{k}={v}" for k, v in m.get("params", {}).items())
            + " |"
            for m in cfg["models"]
        ] + [
            "",
            "EWC (Elastic Weight Consolidation) is implemented from scratch following "
            "Kirkpatrick et al. 2017.  The Fisher Information Matrix is computed empirically "
            "as the mean squared gradient of the log-likelihood over the training set.  "
            "The penalty term λ/2 · Σ F_i(θ_i − θ*_i)² anchors the network to the "
            "task-1 optimum, providing a principled regulariser whose strength is proportional "
            "to each parameter's importance for the first task.",
            "",
        ]

    def _section_key_findings(self, analysis: AnalysisOutput) -> list[str]:
        lines = ["## Key Findings", ""]
        if not analysis:
            return lines + ["_Analysis unavailable._", ""]

        lines += ["### Key Observations", ""]
        for obs in analysis.get("key_observations", []):
            lines.append(f"- {obs}")
        lines.append("")

        lines += ["### Methodological Notes", ""]
        for note in analysis.get("methodological_notes", []):
            lines.append(f"- {note}")
        lines.append("")

        return lines

    def _section_limitations(self) -> list[str]:
        return [
            "## Limitations",
            "",
            "- **Fold count**: This demo run evaluates a subset of all 30 subjects. "
            "Full LODO over all subjects requires setting `lodo_folds: 30` in the config.",
            "- **Single dataset**: Conclusions about generalisation are dataset-specific. "
            "The UCI HAR feature engineering (561 hand-crafted features) may favour certain "
            "model families over others differently than raw sensor data would.",
            "- **EWC framing**: In this single-task setup, EWC's penalty has no prior task "
            "to protect; its effect here is purely regularisation.  "
            "The intended evaluation is multi-task sequential training, which requires "
            "extending ModelAgent to present tasks incrementally.",
            "- **Hyperparameter sensitivity**: No hyperparameter search was performed; "
            "reported values use the defaults in eval_config.yaml.",
            "",
        ]

    def _section_errors(self, errors: list[str]) -> list[str]:
        if not errors:
            return []
        lines = ["## Pipeline Errors", ""]
        for e in errors:
            lines.append(f"- `{e}`")
        lines.append("")
        return lines
