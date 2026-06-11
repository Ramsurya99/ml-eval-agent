# ml-eval-agent

A multi-agent ML evaluation framework that automates Leave-One-Dataset-Out (LODO) benchmarking for sequential learning problems.  The system orchestrates five specialized Claude-powered agents through a LangGraph StateGraph to cover the full evaluation lifecycle: data preparation, model training and evaluation, result interpretation, and report generation.

---

## What Is LODO Evaluation and Why Does It Matter?

Leave-One-Dataset-Out evaluation is a cross-domain generalisation protocol in which each distinct data source (subject, site, device, or institution) is held out in turn as the test set while the model trains on all remaining sources.  Unlike k-fold cross-validation—which randomly partitions *samples* and implicitly assumes i.i.d. data—LODO preserves the **distribution shift between sources** that a deployed model will face in the wild.  In behavioural sensing, this shift is substantial: a person's gait, gesture, or posture pattern is a stylistic fingerprint, and a model that memorises sensor signatures of training subjects will generalise poorly to new individuals.  LODO forces each evaluation fold to answer the question *"does this model generalise to an unseen population?"*—the operationally correct question for any production deployment.  The same logic applies beyond activity recognition: cross-hospital generalisation in clinical ML, cross-network generalisation in intrusion detection, and cross-device generalisation in IoT fingerprinting all share the structure that LODO measures directly.

---

## Architecture

```
                           ┌─────────────────────────────────────┐
                           │           LangGraph StateGraph        │
                           │                                       │
  ┌──────────────┐         │  ┌────────────────┐                  │
  │  main.py     │─init──► │  │  Orchestrator  │◄─────────────────┤
  │  (CLI)       │         │  │  (routing hub) │                  │
  └──────────────┘         │  └───────┬────────┘                  │
                           │          │ conditional_edges          │
                           │    ┌─────▼──────┐                    │
                           │    │ data_agent │ download + LODO     │
                           │    └─────┬──────┘ splitting          │
                           │          │                            │
                           │    ┌─────▼──────┐                    │
                           │    │model_agent │ train + evaluate    │
                           │    └─────┬──────┘ all (model,fold)   │
                           │          │                            │
                           │    ┌─────▼────────┐                  │
                           │    │analysis_agent│ Claude API        │
                           │    └─────┬────────┘ interpretation   │
                           │          │                            │
                           │    ┌─────▼──────────┐                │
                           │    │ reporter_agent │ Markdown +      │
                           │    └────────────────┘ CSV output     │
                           └─────────────────────────────────────-┘

  Models: LogisticRegression  RandomForest  MLP (PyTorch)  EWC (PyTorch, scratch)
  State:  EvalConfig → FoldData[] → ModelResult[] → AnalysisOutput → report_path
  Persistence: SQLite (every run) · JSONL API log · .npz data cache
```

---

## Installation

```bash
git clone <repo>
cd ml-eval-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY=your_key
```

Requirements: Python ≥ 3.10, ~500 MB disk for UCI HAR data and model artifacts.

---

## Running

```bash
python main.py --config config/eval_config.yaml
```

The default config runs 5 LODO folds (held-out subjects 1–5) across 4 models.  To run the full 30-subject LODO evaluation set `lodo_folds: 30` in `config/eval_config.yaml`.

On first run the UCI HAR dataset (~61 MB) is downloaded automatically and cached at `data/uci_har/har_data.npz`.  Subsequent runs use the cache.

**Outputs:**
- `outputs/benchmark_report.md` — full Markdown benchmark report
- `outputs/results.csv` — one row per (model, fold) with all metrics
- `outputs/experiments.db` — SQLite database with full run history
- `logs/api_calls.jsonl` — Claude API call log with token counts and latency

---

## Example Terminal Output

```
18:33:43 INFO  ml-eval-agent starting | config=config/eval_config.yaml
18:33:46 INFO  [Orchestrator] Evaluating pipeline state: current_step=load_data  errors=0
18:33:46 INFO  [DataAgent] Starting data preparation
18:33:46 INFO  [DataAgent] Cache not found — downloading UCI HAR from https://...
18:39:37 INFO  [DataAgent] Download complete (61.0 MB)
18:39:40 INFO  [DataAgent] Saved parsed data to data/uci_har/har_data.npz
18:39:40 INFO  [DataAgent] Validation passed: 10299 samples, 561 features, 30 subjects, 6 classes
18:39:40 INFO  LODO split: 30 total subjects, holding out 5 as test folds
18:39:52 INFO  [ModelAgent] [1/20] fold=0 model=logistic_regression | acc=1.0000 bal_acc=1.0000 auc=1.0000
18:40:00 INFO  [ModelAgent] [2/20] fold=0 model=random_forest       | acc=0.9712 bal_acc=0.9673 auc=0.9998
18:40:20 INFO  [ModelAgent] [3/20] fold=0 model=mlp                 | acc=0.9856 bal_acc=0.9839 auc=1.0000
18:40:38 INFO  [ModelAgent] [4/20] fold=0 model=ewc                 | acc=1.0000 bal_acc=1.0000 auc=1.0000
...
18:44:05 INFO  [ModelAgent] [20/20] fold=4 model=ewc                | acc=0.8940 bal_acc=0.9048 auc=0.9991
18:44:05 INFO  [ModelAgent] Completed 20/20 runs in 264.8s
18:44:16 INFO  [AnalysisAgent] Analysis complete: best_model=logistic_regression  worst_fold=4
18:44:16 INFO  [ReporterAgent] Report written to outputs/benchmark_report.md
18:44:16 INFO  Report: outputs/benchmark_report.md
18:44:16 INFO  Results CSV: outputs/results.csv
18:44:16 INFO  Total wall time: 632.8s
```

---

## Example Report Snippet

```markdown
## Cross-Model Comparison (mean ± std across folds)

| Model               | Accuracy          | Balanced Acc      | AUC-ROC           | Train Time (s) |
|---------------------|-------------------|-------------------|-------------------|----------------|
| logistic_regression | 0.9753 ± 0.0278   | 0.9765 ± 0.0248   | 0.9992 ± 0.0010   | 8.6 ± 1.3      |
| mlp                 | 0.9713 ± 0.0257   | 0.9727 ± 0.0233   | 0.9995 ± 0.0005   | 18.1 ± 0.9     |
| ewc                 | 0.9499 ± 0.0402   | 0.9501 ± 0.0388   | 0.9994 ± 0.0006   | 18.2 ± 0.4     |
| random_forest       | 0.9386 ± 0.0396   | 0.9378 ± 0.0347   | 0.9969 ± 0.0044   | 7.4 ± 0.3      |

### Key Observations (Claude claude-sonnet-4-20250514)

- Logistic regression demonstrates the most robust generalisation with highest mean accuracy
  (0.9753) and lowest variance (std=0.0278), maintaining >92% accuracy across all folds
  while other models show more dramatic drops.
- Fold 4 (subject 5) represents the highest dataset-shift scenario where all models degrade
  substantially — logistic regression drops to 92.4%, random forest to 86.4%.
- Random forest shows the highest fold-to-fold variance (accuracy range: 86.4%–97.4%),
  making it least deployment-safe for cross-subject generalisation.
- Balanced accuracy vs raw accuracy differences are minimal (<1% across all models),
  indicating the dataset is well-balanced and class imbalance is not a confound.
- EWC shows inconsistent performance with perfect scores on fold 0 but significant
  degradation on folds 1 and 4, suggesting sensitivity to subject-specific patterns.
```

---

## Design Decisions

### Why LangGraph over a simple loop?

A plain `for fold in folds: for model in models: train_eval(...)` loop would work for the happy path, but it collapses all concerns into one function: data loading, training, analysis, and reporting become entangled, errors have nowhere to propagate cleanly, and adding agents later requires restructuring the entire flow.  LangGraph's StateGraph externalises control flow into a separate routing node (OrchestratorAgent) and makes each agent independently testable.  The typed `EvalState` dict is the contract between agents: any agent can be swapped, parallelised, or retried without touching others.  The `.stream()` execution gives real-time progress visibility at zero implementation cost.  For a portfolio project, the graph topology also communicates system design intent in a way a loop cannot.

### Why LODO over k-fold?

k-fold cross-validation answers *"does the model fit this dataset?"*.  LODO answers *"does the model generalise across data sources?"*.  These are different questions with different answers.  On UCI HAR, a model that memorises subject-specific wrist-movement signatures can achieve >99% k-fold accuracy while degrading to 86% on a held-out subject — the 13-point gap is the distribution shift that matters for deployment.  Operationally, you will never deploy a model to a subject it trained on; LODO simulates the actual inference condition.

### Why implement EWC from scratch?

Libraries like Avalanche and Sequoia abstract away the Fisher Information Matrix computation behind opaque hooks.  Implementing EWC from the Kirkpatrick et al. 2017 formulation — empirical diagonal Fisher, per-parameter importance weighting, explicit `θ*` snapshot — requires understanding *why* the penalty selectively constrains important weights and leaves unimportant ones free.  That understanding is load-bearing for extending EWC (online EWC, synaptic intelligence, PackNet).  A reviewer reading this codebase should be able to trace the penalty directly to the paper's equations without framework indirection.

---

## Project Structure

```
ml-eval-agent/
├── main.py                      # CLI entry point
├── graph.py                     # LangGraph StateGraph + typed state
├── config/eval_config.yaml      # evaluation configuration
├── agents/
│   ├── orchestrator.py          # routing hub
│   ├── data_agent.py            # UCI HAR download + LODO splitting
│   ├── model_agent.py           # train + evaluate all (model, fold) pairs
│   ├── analysis_agent.py        # Claude API interpretation
│   └── reporter_agent.py        # Markdown + CSV generation
├── models/
│   ├── base.py                  # abstract interface (fit/predict/predict_proba)
│   ├── sklearn_models.py        # LogisticRegression, RandomForest wrappers
│   ├── mlp.py                   # PyTorch MLP
│   └── ewc.py                   # EWC from scratch (Kirkpatrick et al. 2017)
├── evaluation/
│   ├── lodo.py                  # LODO splitting logic
│   ├── metrics.py               # accuracy, balanced_acc, AUC-ROC, per-class F1
│   └── tracker.py               # SQLite experiment persistence
└── outputs/                     # generated reports and CSVs
```
