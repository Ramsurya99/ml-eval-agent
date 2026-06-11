"""CLI entry point for ml-eval-agent.

Usage:
    python main.py --config config/eval_config.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv  # type: ignore[import]
from rich.logging import RichHandler


def _configure_logging(level_str: str) -> None:
    level = getattr(logging, level_str.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="%H:%M:%S",
        handlers=[RichHandler(rich_tracebacks=True, markup=False)],
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ml-eval-agent: multi-agent LODO benchmark framework"
    )
    parser.add_argument(
        "--config",
        default="config/eval_config.yaml",
        help="Path to eval_config.yaml (default: config/eval_config.yaml)",
    )
    return parser.parse_args()


def main() -> None:
    """Parse args, load config, build graph, stream execution."""
    load_dotenv()

    args = _parse_args()
    config_path = args.config

    if not Path(config_path).exists():
        print(f"[ERROR] Config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "[ERROR] ANTHROPIC_API_KEY is not set. "
            "Create a .env file with your key or export it.",
            file=sys.stderr,
        )
        sys.exit(1)

    from graph import EvalState, build_graph, load_config

    config = load_config(config_path)
    _configure_logging(config.get("logging", {}).get("level", "INFO"))

    logger = logging.getLogger("main")
    logger.info("ml-eval-agent starting | config=%s", config_path)

    initial_state: EvalState = {
        "config": config,
        "folds": [],
        "results": [],
        "analysis": {},  # type: ignore[typeddict-item]
        "report_path": "",
        "errors": [],
        "current_step": "load_data",
    }

    graph = build_graph()

    t0 = time.time()
    final_state: EvalState | None = None

    for event in graph.stream(initial_state, {"recursion_limit": 50}):
        node_name = next(iter(event))
        node_state = event[node_name]
        step = node_state.get("current_step", "?")
        n_results = len(node_state.get("results", []))
        n_errors = len(node_state.get("errors", []))
        logger.info(
            "  ↳ [%s] step=%s  results=%d  errors=%d",
            node_name,
            step,
            n_results,
            n_errors,
        )
        final_state = node_state

    elapsed = time.time() - t0

    if final_state is None:
        logger.error("Pipeline produced no output.")
        sys.exit(1)

    report_path = final_state.get("report_path", "")
    errors = final_state.get("errors", [])

    if errors:
        logger.warning("Pipeline completed with %d error(s):", len(errors))
        for e in errors:
            logger.warning("  - %s", e)

    if report_path:
        logger.info("Report: %s", report_path)
        logger.info("Results CSV: %s", str(Path(report_path).parent / "results.csv"))

    logger.info("Total wall time: %.1fs", elapsed)


if __name__ == "__main__":
    main()
