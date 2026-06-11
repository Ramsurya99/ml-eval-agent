"""AnalysisAgent: uses Claude to interpret LODO benchmark results."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import anthropic

from graph import AnalysisOutput, EvalState, ModelResult

logger = logging.getLogger(__name__)

_MODEL = "claude-sonnet-4-20250514"
_MAX_RETRIES = 3
_BACKOFF_BASE = 2.0  # seconds


def _results_to_table(results: list[ModelResult]) -> str:
    """Format results list as a compact markdown table for the prompt."""
    header = (
        "| fold_id | held_out_subject | model_name | accuracy | "
        "balanced_accuracy | auc_roc |\n"
        "|---------|------------------|------------|----------|"
        "-------------------|---------|"
    )
    rows = [
        f"| {r['fold_id']} | {r['held_out_subject']} | {r['model_name']} "
        f"| {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | {r['auc_roc']:.4f} |"
        for r in results
    ]
    return header + "\n" + "\n".join(rows)


def _build_prompt(results: list[ModelResult]) -> str:
    """Construct the analysis prompt passed to Claude."""
    table = _results_to_table(results)
    model_names = sorted({r["model_name"] for r in results})
    n_folds = len({r["fold_id"] for r in results})

    return f"""You are an ML researcher specialising in cross-dataset generalisation for behavioural sensing.

Below are the results of a Leave-One-Dataset-Out (LODO) evaluation on the UCI Human Activity Recognition dataset.
Each fold held out one subject as the test set and trained on the remaining subjects.
{n_folds} folds were evaluated across {len(model_names)} models: {", ".join(model_names)}.

RESULTS TABLE:
{table}

Analyse these results with the following research framing:
1. Which model generalises most robustly across held-out subjects (not just highest mean accuracy)?
2. Are there specific folds (subjects) where all models degrade — suggesting high dataset shift for that subject?
3. How does variance across folds compare between models — a low-variance model may be more deployment-safe than a higher-mean but high-variance one?
4. What do the balanced_accuracy scores (vs. raw accuracy) reveal about class-imbalance sensitivity?
5. Any methodological observations about LODO that these results surface — e.g. whether the protocol reveals generalisation properties that in-distribution k-fold cross-validation would mask?

Return your analysis ONLY as a valid JSON object with this exact schema (no markdown fences, no prose outside the JSON):
{{
  "best_model": "<model_name>",
  "worst_fold": <fold_id as integer>,
  "generalization_ranking": ["<model1>", "<model2>", ...],
  "key_observations": [
    "<observation 1>",
    "<observation 2>",
    ...
  ],
  "methodological_notes": [
    "<note 1>",
    "<note 2>",
    ...
  ]
}}

Provide at least 3 key_observations and 2 methodological_notes.  Be specific — reference actual numbers from the table."""


class AnalysisAgent:
    """Interprets benchmark results using Claude claude-sonnet-4-20250514.

    All API calls are wrapped in an exponential-backoff retry loop and
    logged to logs/api_calls.jsonl for audit and token-cost tracking.
    """

    def __init__(self) -> None:
        self._client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def run(self, state: EvalState) -> EvalState:
        """Entry point called by LangGraph.

        Args:
            state: Current pipeline state.

        Returns:
            Updated state with `analysis` populated and `current_step` advanced.
        """
        logger.info("[AnalysisAgent] Starting result interpretation via Claude")

        results = state.get("results", [])
        if not results:
            return {
                **state,
                "errors": state.get("errors", []) + ["AnalysisAgent: no results to analyse"],
                "current_step": "error",
            }

        log_path = state["config"]["logging"]["api_calls_log"]
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)

        try:
            analysis = self._call_claude_with_retry(results, log_path)
            logger.info(
                "[AnalysisAgent] Analysis complete: best_model=%s  worst_fold=%s",
                analysis.get("best_model"),
                analysis.get("worst_fold"),
            )
            return {
                **state,
                "analysis": analysis,
                "current_step": "report",
            }
        except Exception as exc:
            logger.error("[AnalysisAgent] Failed: %s", exc, exc_info=True)
            return {
                **state,
                "errors": state.get("errors", []) + [f"AnalysisAgent: {exc}"],
                "current_step": "error",
            }

    def _call_claude_with_retry(
        self, results: list[ModelResult], log_path: str
    ) -> AnalysisOutput:
        """Call Claude with exponential backoff; log every attempt."""
        prompt = _build_prompt(results)
        last_exc: Exception | None = None

        for attempt in range(_MAX_RETRIES):
            t0 = time.time()
            try:
                response = self._client.messages.create(
                    model=_MODEL,
                    max_tokens=2048,
                    messages=[{"role": "user", "content": prompt}],
                )
                duration_ms = int((time.time() - t0) * 1000)
                self._log_call(
                    log_path=log_path,
                    agent_name="AnalysisAgent",
                    prompt_tokens=response.usage.input_tokens,
                    completion_tokens=response.usage.output_tokens,
                    duration_ms=duration_ms,
                )
                raw = response.content[0].text.strip()
                return self._parse_response(raw)

            except anthropic.RateLimitError as exc:
                last_exc = exc
                wait = _BACKOFF_BASE ** (attempt + 1)
                logger.warning(
                    "[AnalysisAgent] Rate limit on attempt %d; retrying in %.1fs",
                    attempt + 1,
                    wait,
                )
                time.sleep(wait)

            except anthropic.APIError as exc:
                last_exc = exc
                wait = _BACKOFF_BASE ** (attempt + 1)
                logger.warning(
                    "[AnalysisAgent] API error on attempt %d: %s; retrying in %.1fs",
                    attempt + 1,
                    exc,
                    wait,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"Claude API failed after {_MAX_RETRIES} attempts: {last_exc}"
        )

    def _parse_response(self, raw: str) -> AnalysisOutput:
        """Parse JSON from the Claude response, tolerating minor formatting issues."""
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw.strip())
        return AnalysisOutput(
            best_model=parsed["best_model"],
            worst_fold=int(parsed["worst_fold"]),
            generalization_ranking=parsed["generalization_ranking"],
            key_observations=parsed["key_observations"],
            methodological_notes=parsed["methodological_notes"],
        )

    def _log_call(
        self,
        log_path: str,
        agent_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        duration_ms: int,
    ) -> None:
        """Append one JSON-line to the API call log."""
        import datetime

        record = {
            "timestamp": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
            "agent_name": agent_name,
            "model": _MODEL,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "duration_ms": duration_ms,
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
