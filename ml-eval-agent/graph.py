"""LangGraph StateGraph definition, state types, and pipeline compilation."""

from __future__ import annotations

from typing import Any, TypedDict

import logging
import yaml

from langgraph.graph import StateGraph, END

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------

class ModelConfig(TypedDict):
    """Per-model configuration block from eval_config.yaml."""
    name: str
    type: str
    params: dict[str, Any]


class DatasetConfig(TypedDict):
    """Dataset source and partitioning settings."""
    name: str
    path: str
    url: str
    n_subjects: int
    lodo_folds: int


class EvaluationConfig(TypedDict):
    """Evaluation protocol settings."""
    protocol: str
    random_seed: int
    output_dir: str


class LoggingConfig(TypedDict):
    """Logging and persistence settings."""
    level: str
    api_calls_log: str
    db_path: str


class EvalConfig(TypedDict):
    """Top-level evaluation configuration loaded from YAML."""
    dataset: DatasetConfig
    models: list[ModelConfig]
    evaluation: EvaluationConfig
    logging: LoggingConfig


# ---------------------------------------------------------------------------
# Pipeline state types
# ---------------------------------------------------------------------------

class FoldData(TypedDict):
    """One LODO train/test split."""
    fold_id: int
    held_out_subject: int
    train_features: Any   # np.ndarray
    train_labels: Any     # np.ndarray
    test_features: Any    # np.ndarray
    test_labels: Any      # np.ndarray


class ModelResult(TypedDict):
    """Metrics from a single (model, fold) evaluation run."""
    fold_id: int
    held_out_subject: int
    model_name: str
    model_type: str
    hyperparams: dict[str, Any]
    accuracy: float
    balanced_accuracy: float
    auc_roc: float
    per_class_f1: dict[str, float]
    train_duration_s: float
    eval_duration_s: float


class AnalysisOutput(TypedDict):
    """Structured interpretation produced by AnalysisAgent via Claude."""
    best_model: str
    worst_fold: int
    generalization_ranking: list[str]
    key_observations: list[str]
    methodological_notes: list[str]


class EvalState(TypedDict):
    """Full pipeline state threaded through the LangGraph graph."""
    config: EvalConfig
    folds: list[FoldData]
    results: list[ModelResult]
    analysis: AnalysisOutput
    report_path: str
    errors: list[str]
    current_step: str


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def load_config(path: str) -> EvalConfig:
    """Load and validate evaluation config from a YAML file."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return raw  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------

def route_from_orchestrator(state: EvalState) -> str:
    """Conditional edge: map current_step to the next graph node."""
    step = state.get("current_step", "load_data")
    routes = {
        "load_data": "data_agent",
        "run_models": "model_agent",
        "analyze": "analysis_agent",
        "report": "reporter_agent",
        "done": END,
        "error": END,
    }
    target = routes.get(step, END)
    logger.debug("Routing from orchestrator: step=%s → %s", step, target)
    return target


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph() -> Any:
    """Compile and return the LangGraph StateGraph for the eval pipeline."""
    from agents.orchestrator import OrchestratorAgent
    from agents.data_agent import DataAgent
    from agents.model_agent import ModelAgent
    from agents.analysis_agent import AnalysisAgent
    from agents.reporter_agent import ReporterAgent

    orchestrator = OrchestratorAgent()
    data_agent = DataAgent()
    model_agent = ModelAgent()
    analysis_agent = AnalysisAgent()
    reporter_agent = ReporterAgent()

    graph = StateGraph(EvalState)

    graph.add_node("orchestrator", orchestrator.run)
    graph.add_node("data_agent", data_agent.run)
    graph.add_node("model_agent", model_agent.run)
    graph.add_node("analysis_agent", analysis_agent.run)
    graph.add_node("reporter_agent", reporter_agent.run)

    graph.set_entry_point("orchestrator")

    graph.add_conditional_edges(
        "orchestrator",
        route_from_orchestrator,
        {
            "data_agent": "data_agent",
            "model_agent": "model_agent",
            "analysis_agent": "analysis_agent",
            "reporter_agent": "reporter_agent",
            END: END,
        },
    )

    # Each agent returns to the orchestrator for the next routing decision
    graph.add_edge("data_agent", "orchestrator")
    graph.add_edge("model_agent", "orchestrator")
    graph.add_edge("analysis_agent", "orchestrator")
    graph.add_edge("reporter_agent", "orchestrator")

    return graph.compile()
