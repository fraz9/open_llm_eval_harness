# Open LLM Evaluation Harness (tabular + text + security)

A lightweight, extensible evaluation harness you can run locally or on Vertex AI / CI.
Focus: **reproducible sweeps, unified metrics, calibration, latency/cost notes**, simple CLI.

> ⚠️ Scope now: tabular tasks (classification, regression) using scikit-learn baselines.
> Text/RAG and security tasks are scaffolded as stubs—extend via the plugin-style registry.

## Quickstart

```bash
# (1) Create a venv & install
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e .[dev]

# (2) Run a classification eval (Breast Cancer dataset)
llm-eval evaluate   --task classification   --dataset breast_cancer   --model logistic   --test-size 0.2   --seed 42   --calibrate isotonic   --output-dir outputs/bc_logistic

# (3) Run a regression eval (Diabetes dataset)
llm-eval evaluate   --task regression   --dataset diabetes   --model linear   --test-size 0.2   --seed 42   --output-dir outputs/diabetes_linear
```

Artifacts:
- `metrics.json` — unified metrics (R²/RMSE/MAE or F1/Acc/Precision/Recall/Brier/ECE)
- `predictions.csv` — y_true, y_pred, optional y_proba
- `timing.json` — simple timing for fit/predict (latency proxy)

## Features
- CLI via `llm-eval` entry point (argparse).
- Dataset adapters (tabular now; text/RAG stubs).
- Model registry (add your own quickly).
- Calibration (Platt = `sigmoid` or `isotonic`).
- Metrics: regression (R²/RMSE/MAE), classification (F1/Acc/Prec/Rec, Brier, ECE).
- Reproducible splits + seeds.
- Outputs to CSV/JSON for dashboards.
- PyTest + Ruff lints + GitHub Actions CI.

## Roadmap
- Text tasks (toxicity, summarization consistency) + eval adapters.
- RAG tasks (retrieval accuracy + factuality checks).
- Robustness tests (noise, distribution shift) and privacy toggles (DP-SGD hooks).
- Vertex AI pipelines + Triton/TF Serving packaging.

## License
MIT — see `LICENSE`.
