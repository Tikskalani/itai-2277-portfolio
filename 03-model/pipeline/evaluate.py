"""Weeks 9-10: score every model once on the two untouched test sets, analyse the errors,
explain the model, and time it. Writes results/evaluation.json and results/errors.csv.

Test sets
  test_id     15% of the development sentences, held out from tuning (in distribution)
  challenge   92 sentences written for this assignment (out of distribution, never tuned on)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, fbeta_score,
                             precision_score, recall_score)

from train import embed

ROOT = Path(__file__).resolve().parent.parent
DATA, RES, MOD = ROOT / "data", ROOT / "results", ROOT / "models"
NAMES = ["tfidf_lr", "tfidf_svm", "tfidf_nb", "embed_lr"]


def load(name: str):
    return joblib.load(MOD / f"{name}.joblib")  # written by train.py on this machine


def probs(df: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for n in NAMES:
        x = embed(df.text.tolist()) if n == "embed_lr" else df.text
        out[n] = load(n).predict_proba(x)[:, 1]
    out["ensemble"] = (out["tfidf_lr"] + out["embed_lr"]) / 2
    return out


def metrics(y, pred, prob=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {"recall": round(recall_score(y, pred), 3), "precision": round(precision_score(y, pred, zero_division=0), 3),
         "f1": round(f1_score(y, pred, zero_division=0), 3), "f2": round(fbeta_score(y, pred, beta=2, zero_division=0), 3),
         "missed": int(fn), "false_alarms": int(fp), "tp": int(tp), "tn": int(tn)}
    if prob is not None:
        m["pr_auc"] = round(average_precision_score(y, prob), 3)
    return m


def bootstrap(y, pred, n=4000, seed=7) -> dict:
    rng = np.random.default_rng(seed)
    rec, pre = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        rec.append(recall_score(y[i], pred[i], zero_division=0))
        pre.append(precision_score(y[i], pred[i], zero_division=0))
    q = lambda a: [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]  # noqa: E731
    return {"recall_ci95": q(rec), "precision_ci95": q(pre)}


def mcnemar(y, a, b) -> dict:
    """Exact McNemar test on the sentences where two systems disagree about correctness."""
    from scipy.stats import binomtest

    a_ok, b_ok = a == y, b == y
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"only_first_right": n01, "only_second_right": n10, "p": round(float(p), 4)}


def systems(df: pd.DataFrame, sel: dict) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    p = probs(df)
    rule = df.rule.to_numpy()
    out = {"majority": (np.ones(len(df), dtype=int), None), "rule": (rule, None)}
    for n, pr in p.items():
        out[n] = ((pr >= sel["models"][n]["threshold"]).astype(int), pr)
    t = sel["models"]["ensemble"]["threshold"]
    out["hybrid: rule OR ensemble"] = ((rule == 1) | (p["ensemble"] >= t)).astype(int), np.maximum(rule, p["ensemble"])
    return out


def explain(text: str, top: int = 4) -> str:
    """Word contributions from the logistic-regression member (coefficient x tf-idf weight)."""
    pipe = load("tfidf_lr")
    vec, lr = pipe.steps[0][1], pipe.steps[-1][1]
    x = vec.transform([text]).tocoo()
    names = vec.get_feature_names_out()
    contrib = sorted(((names[j] , v * lr.coef_[0][j]) for j, v in zip(x.col, x.data)), key=lambda c: -abs(c[1]))
    return "; ".join(f"{w} {c:+.2f}" for w, c in contrib[:top])


def nearest(texts: list[str], pool: pd.DataFrame) -> list[str]:
    e, ep = embed(texts), embed(pool.text.tolist())
    idx = (e @ ep.T).argmax(axis=1)
    return [f"{pool.text.iloc[i]} [{pool.emergency.iloc[i]}]" for i in idx]


def main() -> None:
    sel = json.loads((RES / "selection.json").read_text())
    dev = pd.read_csv(DATA / "dev_sentences.csv")
    chal = pd.read_csv(DATA / "challenge_scored.csv")
    test = dev[dev.split == "test"].reset_index(drop=True)
    tv = dev[dev.split != "test"]
    out: dict = {"selection": "hybrid: rule OR ensemble (chosen on validation PR-AUC; threshold for 95% validation recall)"}
    preds = {}
    for name, df in [("test_id", test), ("challenge", chal)]:
        y = df.emergency.to_numpy()
        sy = systems(df, sel)
        preds[name] = sy
        out[name] = {"n": len(df), "positives": int(y.sum()),
                     "systems": {k: metrics(y, p, pr) for k, (p, pr) in sy.items()}}
    yc = chal.emergency.to_numpy()
    final = preds["challenge"]["hybrid: rule OR ensemble"][0]
    out["challenge"]["bootstrap"] = {k: bootstrap(yc, preds["challenge"][k][0]) for k in ["rule", "ensemble", "hybrid: rule OR ensemble"]}
    out["challenge"]["mcnemar_rule_vs_hybrid"] = mcnemar(yc, preds["challenge"]["rule"][0], final)
    # Error analysis by category and language on the challenge set.
    chal["rule_pred"], chal["final_pred"] = preds["challenge"]["rule"][0], final
    chal["ens_prob"] = preds["challenge"]["ensemble"][1].round(3)
    by = lambda col: {str(k): {"n": len(g), "rule_correct": int((g.rule_pred == g.emergency).sum()),  # noqa: E731
                                "final_correct": int((g.final_pred == g.emergency).sum())} for k, g in chal.groupby(col)}
    out["challenge"]["by_category"], out["challenge"]["by_language"] = by("category"), by("language")
    err = chal[(chal.final_pred != chal.emergency) | (chal.rule_pred != chal.emergency)].copy()
    err["error_type"] = np.where(err.emergency == 1, "missed emergency", "false alarm")
    err["word_contributions"] = err.text.map(explain)
    err["nearest_training_sentence"] = nearest(err.text.tolist(), tv)
    err[["text", "category", "language", "emergency", "rule_pred", "final_pred", "ens_prob", "error_type",
         "word_contributions", "nearest_training_sentence"]].to_csv(RES / "errors.csv", index=False)
    # Interpretability: the words the logistic-regression member weighs most.
    pipe = load("tfidf_lr")
    names, coef = pipe.steps[0][1].get_feature_names_out(), pipe.steps[-1][1].coef_[0]
    order = np.argsort(coef)
    out["top_words"] = {"toward_emergency": [[names[i], round(float(coef[i]), 2)] for i in order[::-1][:15]],
                        "toward_routine": [[names[i], round(float(coef[i]), 2)] for i in order[:15]]}
    # Cost: time per sentence on this laptop's CPU (no GPU), one sentence at a time as on a call.
    sample = chal.text.tolist()[:40]
    timing = {}
    for n in NAMES:
        m = load(n)
        t0 = time.perf_counter()
        for s in sample:
            m.predict_proba(embed([s]) if n == "embed_lr" else [s])
        timing[n] = round((time.perf_counter() - t0) / len(sample) * 1000, 2)
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    st.encode(["warm up"])
    t0 = time.perf_counter()
    for s in sample:
        st.encode([s])
    timing["embedding_uncached"] = round((time.perf_counter() - t0) / len(sample) * 1000, 2)
    out["latency_ms_per_sentence"] = timing
    out["model_files_kb"] = {p.name: round(p.stat().st_size / 1024, 1) for p in MOD.glob("*.joblib")}
    (RES / "evaluation.json").write_text(json.dumps(out, indent=2))
    chal.to_csv(RES / "challenge_predictions.csv", index=False)
    for k in ["test_id", "challenge"]:
        print(k, json.dumps({s: (m["recall"], m["precision"], m["missed"], m["false_alarms"]) for s, m in out[k]["systems"].items()}))
    print(json.dumps({k: out["challenge"][k] for k in ["bootstrap", "mcnemar_rule_vs_hybrid", "by_category", "by_language"]}))
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
