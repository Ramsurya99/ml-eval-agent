"""OrchestratorAgent: routes pipeline state and handles retry/error logic."""

from __future__ import annotations

import logging

from graph import EvalState

logger = logging.getLogger(__name__)

_STEP_SEQUENCE = ["load_data", "run_models", "analyze", "report", "done"]


class OrchestratorAgent:
    """Entry-point coordinator for the LangGraph evaluation pipeline.

    The orchestrator does not perform any computation itself; it examines
    `state["current_step"]` and decides whether to proceed, retry, or
    halt.  This centralises all control-flow decisions in one node,
    keeping every other agent stateless and independently testable.
    """

    def run(self, state: EvalState) -> EvalState:
        """Inspect current state and set the next routing step.

        Args:
            state: Current pipeline state.

        Returns:
            State with `current_step` set for conditional edge routing.
        """
        current = state.get("current_step", "load_data")
        errors = state.get("errors", [])

        logger.info(
            "[Orchestrator] Evaluating pipeline state: current_step=%s  errors=%d",
            current,
            len(errors),
        )

        if current == "error":
            logger.error(
                "[Orchestrator] Pipeline encountered errors:\n%s",
                "\n".join(f"  - {e}" for e in errors),
            )
            return {**state, "current_step": "error"}

        if current == "done":
            logger.info("[Orchestrator] Pipeline complete.")
            return {**state, "current_step": "done"}

        if current not in _STEP_SEQUENCE:
            # Unrecognised step: initialise to first step
            logger.warning(
                "[Orchestrator] Unknown step '%s'; starting from load_data", current
            )
            return {**state, "current_step": "load_data"}

        logger.info("[Orchestrator] Routing to next agent for step: %s", current)
        return state
