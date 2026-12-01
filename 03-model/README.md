# Pickwick AI: emergency-triage model (ITAI 2277, Weeks 7–10)

Trilok Kalani · Prof. Anna Devarakonda · 31 October 2026

This model reads one caller sentence (English or Spanish) and flags a possible life-safety
emergency. It runs alongside the receptionist's deterministic safety rule. The full write-up
is in `Pickwick-AI-Model-Report-Weeks7-10.pdf`.

The project was renamed from Trade Worker to Pickwick AI (pickwick.ai). The code package
(`trade_worker`) and file paths still use the old name, and renaming them is a separate job.

**Final system:** the rule OR an ensemble of TF-IDF + logistic regression (v2, function words
removed) and multilingual MiniLM embeddings + logistic regression, with a threshold of 0.34.
If the rule fires, the call is an EMERGENCY. If only the model fires, the agent asks one
safety question (CHECK).

| | Rule alone | Final system |
|---|---|---|
| Challenge set recall (92 unseen sentences) | 61% | 95% |
| Challenge set precision | 84% | 63% |

## Contents

| Path | What it is |
|---|---|
| `data/` | Development sentences (with splits) and the challenge set. All synthetic. |
| `models/` | Trained models (`*.joblib`, produced by `train.py` / `refine.py`) |
| `pipeline/` | `build_data`, `train`, `evaluate`, `refine`, `final_ci`, `figures`, `predict` (demo) |
| `results/` | Experiment log (65 configurations), selection, evaluation, refinement, error analysis |
| `figures/` | The five report figures |

## Demo

From the repository root (the rule is imported from `src/trade_worker/safety.py`):

```
uv run --with sentence-transformers --with scikit-learn --with pandas --with joblib python coursework/assignment3/pipeline/predict.py "It reeks of gas in the laundry room"
```

The first run downloads the 458 MB multilingual encoder. Report Appendix A gives the full
rebuild order.
