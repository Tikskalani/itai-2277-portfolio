"""Weeks 7-8: split, tune and train the emergency-triage models. Every configuration tried is
logged to results/experiments.csv (the experiment log). Writes models/ and results/selection.json.

Candidates
  majority      always the most common class
  rule          the production deterministic rule (not trained)
  tfidf_lr      character/word TF-IDF + logistic regression
  tfidf_svm     TF-IDF + linear SVM (probabilities by sigmoid calibration)
  tfidf_nb      TF-IDF + complement naive Bayes
  embed_lr      multilingual sentence embeddings (MiniLM-L12, frozen) + logistic regression
  ensemble      mean probability of the best tfidf_lr and embed_lr
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
DATA, RES, MOD = ROOT / "data", ROOT / "results", ROOT / "models"
SEED = 42
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

GRIDS = {
    "tfidf_lr": {"features": ["char_wb_2_5", "char_wb_1_4", "word_1_2"], "C": [0.5, 1, 2, 4, 8, 16, 32, 64]},
    "tfidf_svm": {"features": ["char_wb_2_5", "word_1_2"], "C": [0.05, 0.1, 0.5, 1, 2]},
    "tfidf_nb": {"features": ["char_wb_2_5", "word_1_2"], "alpha": [0.1, 0.3, 1.0]},
    "embed_lr": {"C": [0.1, 0.5, 1, 2, 4, 8, 16, 32, 64]},
}


def vectorizer(spec: str) -> TfidfVectorizer:
    kind, lo, hi = spec.rsplit("_", 2)
    return TfidfVectorizer(analyzer=kind, ngram_range=(int(lo), int(hi)), sublinear_tf=True,
                           lowercase=True, strip_accents=None)


def make(name: str, p: dict):
    if name == "tfidf_lr":
        return make_pipeline(vectorizer(p["features"]), LogisticRegression(C=p["C"], class_weight="balanced", max_iter=3000))
    if name == "tfidf_svm":
        svm = LinearSVC(C=p["C"], class_weight="balanced")
        return make_pipeline(vectorizer(p["features"]), CalibratedClassifierCV(svm, cv=3, method="sigmoid"))
    if name == "tfidf_nb":
        return make_pipeline(vectorizer(p["features"]), ComplementNB(alpha=p["alpha"]))
    if name == "embed_lr":
        return LogisticRegression(C=p["C"], class_weight="balanced", max_iter=3000)
    raise ValueError(name)


# joblib files here are written by this pipeline and never downloaded: safe to unpickle.
def embed(texts: list[str]) -> np.ndarray:
    cache = DATA / "embeddings.joblib"
    store: dict[str, np.ndarray] = joblib.load(cache) if cache.exists() else {}
    missing = [t for t in dict.fromkeys(texts) if t not in store]
    if missing:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBED_MODEL)
        for t, v in zip(missing, model.encode(missing, normalize_embeddings=True, batch_size=32)):
            store[t] = v
        joblib.dump(store, cache)
    return np.stack([store[t] for t in texts])


def split(dev: pd.DataFrame) -> pd.DataFrame:
    strata = dev.emergency.astype(str) + dev.language
    tr, rest = train_test_split(dev.index, test_size=0.30, stratify=strata, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=strata[rest], random_state=SEED)
    dev["split"] = "train"
    dev.loc[va, "split"], dev.loc[te, "split"] = "val", "test"
    return dev


def inputs(name: str, df: pd.DataFrame):
    return embed(df.text.tolist()) if name == "embed_lr" else df.text


def tune(train: pd.DataFrame) -> tuple[dict, list[dict]]:
    """5-fold stratified CV on the training split only; select by average precision (PR-AUC)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    y = train.emergency.to_numpy()
    log, best = [], {}
    for name, grid in GRIDS.items():
        keys = list(grid)
        for values in itertools.product(*grid.values()):
            p = dict(zip(keys, values))
            t0 = time.perf_counter()
            prob = cross_val_predict(make(name, p), inputs(name, train), y, cv=cv, method="predict_proba")[:, 1]
            row = {"run": len(log) + 1, "model": name, "params": json.dumps(p),
                   "cv_pr_auc": round(average_precision_score(y, prob), 4),
                   "cv_recall@0.5": round(recall_score(y, prob >= 0.5), 4),
                   "cv_precision@0.5": round(precision_score(y, prob >= 0.5, zero_division=0), 4),
                   "seconds": round(time.perf_counter() - t0, 2)}
            log.append(row)
            if name not in best or row["cv_pr_auc"] > best[name]["cv_pr_auc"]:
                best[name] = {**row, "params": p}
    return best, log


def threshold_for_recall(y: np.ndarray, prob: np.ndarray, target: float = 0.95) -> float:
    """Highest threshold that still keeps recall >= target on the validation split."""
    for t in np.round(np.arange(0.95, 0.04, -0.01), 2):
        if recall_score(y, prob >= t) >= target:
            return float(t)
    return 0.05


def main() -> None:
    RES.mkdir(exist_ok=True)
    MOD.mkdir(exist_ok=True)
    dev = split(pd.read_csv(DATA / "dev_sentences.csv"))
    dev.to_csv(DATA / "dev_sentences.csv", index=False)
    chal = pd.read_csv(DATA / "challenge_scored.csv")
    embed(dev.text.tolist() + chal.text.tolist())  # warm the cache once
    train, val = dev[dev.split == "train"], dev[dev.split == "val"]
    best, log = tune(train)
    pd.DataFrame(log).to_csv(RES / "experiments.csv", index=False)

    # Validation: compare tuned models, pick thresholds. Test sets are not touched here.
    yv = val.emergency.to_numpy()
    sel: dict = {"split_sizes": dev.split.value_counts().to_dict(), "models": {}}
    val_prob = {}
    for name, b in best.items():
        m = make(name, b["params"]).fit(inputs(name, train), train.emergency)
        val_prob[name] = m.predict_proba(inputs(name, val))[:, 1]
        sel["models"][name] = {"params": b["params"], "cv_pr_auc": b["cv_pr_auc"],
                               "val_pr_auc": round(average_precision_score(yv, val_prob[name]), 4)}
    val_prob["ensemble"] = (val_prob["tfidf_lr"] + val_prob["embed_lr"]) / 2
    sel["models"]["ensemble"] = {"members": ["tfidf_lr", "embed_lr"],
                                 "val_pr_auc": round(average_precision_score(yv, val_prob["ensemble"]), 4)}
    for name, p in val_prob.items():
        sel["models"][name]["threshold"] = threshold_for_recall(yv, p)

    # Refit every tuned model on train+val for the final test (selection is already fixed).
    tv = dev[dev.split != "test"]
    for name, b in best.items():
        t0 = time.perf_counter()
        model = make(name, b["params"]).fit(inputs(name, tv), tv.emergency)
        sel["models"][name]["refit_seconds"] = round(time.perf_counter() - t0, 3)
        joblib.dump(model, MOD / f"{name}.joblib")
    (RES / "selection.json").write_text(json.dumps(sel, indent=2))
    print(json.dumps(sel, indent=1))
    print(f"{len(log)} configurations logged")


if __name__ == "__main__":
    main()
