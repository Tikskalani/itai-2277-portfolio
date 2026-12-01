"""Week 6: baseline models. Writes results/baselines.json.

A. Will this reply go over the 1,200 ms target? Turn-level, features known when the caller
   stops speaking. Majority class vs logistic regression vs random forest, on both splits.
B. Is this sentence an emergency? The production safety rule vs a learned text classifier.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parents[1]
SEED = 42


def turn_features(t: pd.DataFrame) -> pd.DataFrame:
    """Only what is known the moment the caller stops speaking: no stage timings."""
    x = pd.DataFrame({
        "user_words": t.user_words, "user_has_digits": t.user_has_digits,
        "user_is_question": t.user_is_question, "prev_agent_words": t.prev_agent_words,
        "reply_index": t.reply_index, "eager": t.eager,
        "scripted_path": (t.path != "model").astype(int),
        "spanish": (t.language == "es").astype(int), "language_unknown": t.language.isna().astype(int),
        "caller_other": (t.caller_type == "other").astype(int),
        "after_hours": ((t.hour_local < 8) | (t.hour_local >= 18)).astype(int),
    })
    for p in ["P2_pilot", "P3_october"]:
        x[f"period_{p}"] = (t.period == p).astype(int)
    return x


def scores(y, prob, pred) -> dict:
    out = {"n": int(len(y)), "positive_rate": round(float(np.mean(y)), 3),
           "balanced_accuracy": round(balanced_accuracy_score(y, pred), 3),
           "f1_over_target": round(f1_score(y, pred, zero_division=0), 3),
           "brier": round(brier_score_loss(y, prob), 3)}
    out["roc_auc"] = round(roc_auc_score(y, prob), 3) if len(set(y)) > 1 else None
    return out


def latency_models(turns: pd.DataFrame) -> dict:
    t = turns[turns.latency_include == 1].copy()
    res: dict = {"features": list(turn_features(t).columns), "splits": {}}
    models = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=5,
                                                class_weight="balanced", random_state=SEED),
    }
    for split in ["split_random", "split_time"]:
        parts = {s: t[t[split] == s] for s in ["train", "val", "test"]}
        xtr, ytr = turn_features(parts["train"]), parts["train"].over_target.astype(int)
        block: dict = {"turns": {s: len(d) for s, d in parts.items()}, "calls": {s: int(d.call_key.nunique()) for s, d in parts.items()}}
        for name, m in models.items():
            m.fit(xtr, ytr)
            block[name] = {}
            for s in ["val", "test"]:
                x, y = turn_features(parts[s]), parts[s].over_target.astype(int)
                block[name][s] = scores(y, m.predict_proba(x)[:, 1], m.predict(x))
        # Diagnostic: one feature known slightly later, at the recognizer's end of turn.
        diag = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
        diag.fit(parts["train"][["asr_endpoint_ms"]], ytr)
        block["diagnostic_asr_endpoint_only"] = {s: scores(parts[s].over_target.astype(int),
                                                           diag.predict_proba(parts[s][["asr_endpoint_ms"]])[:, 1],
                                                           diag.predict(parts[s][["asr_endpoint_ms"]])) for s in ["val", "test"]}
        # Regression view: how far off, in ms, is the best constant guess vs a linear model?
        reg = {"median_constant": DummyRegressor(strategy="median"), "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0))}
        block["turn_ms_mae"] = {}
        for name, m in reg.items():
            m.fit(xtr, parts["train"].turn_ms)
            block["turn_ms_mae"][name] = {s: round(mean_absolute_error(parts[s].turn_ms, m.predict(turn_features(parts[s]))), 1)
                                          for s in ["val", "test"]}
        if split == "split_random":
            rf = models["random_forest"]
            imp = pd.Series(rf.feature_importances_, index=xtr.columns).sort_values(ascending=False)
            block["rf_feature_importance"] = imp.round(3).to_dict()
        res["splits"][split] = block
    return res


def hazard_models() -> dict:
    sys.path.insert(0, str(REPO / "src"))
    from trade_worker.safety import claims_emergency, safety_hazard

    hz = pd.read_csv(ROOT / "dataset" / "hazard_sentences.csv")
    y = hz.emergency.to_numpy()
    rule = np.array([int(bool(safety_hazard(s)) or claims_emergency(s)) for s in hz.text])
    idx = np.arange(len(hz))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
    split = np.array(["train"] * len(hz), dtype=object)
    split[va], split[te] = "val", "test"
    hz["split"] = split
    hz.to_csv(ROOT / "dataset" / "hazard_sentences.csv", index=False)

    def clf():
        return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
                             LogisticRegression(class_weight="balanced", max_iter=2000, C=4.0))

    def m(yt, yp) -> dict:
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        return {"n": int(len(yt)), "recall": round(recall_score(yt, yp), 3),
                "precision": round(precision_score(yt, yp, zero_division=0), 3),
                "f1": round(f1_score(yt, yp), 3), "missed_emergencies": int(fn), "false_alarms": int(fp)}

    model = clf().fit(hz.text.iloc[tr], y[tr])
    cv = cross_val_predict(clf(), hz.text, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    missed = hz.text[(cv == 0) & (y == 1)].tolist()
    return {
        "n": len(hz), "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
        "majority_class_test": m(y[te], np.ones(len(te), dtype=int) if y[tr].mean() >= 0.5 else np.zeros(len(te), dtype=int)),
        "rule_all": m(y, rule), "rule_test": m(y[te], rule[te]),
        "tfidf_lr_val": m(y[va], model.predict(hz.text.iloc[va])),
        "tfidf_lr_test": m(y[te], model.predict(hz.text.iloc[te])),
        "tfidf_lr_cv5": m(y, cv),
        "tfidf_lr_cv5_missed_examples": missed[:8],
        "rule_note": "The rule was written against these sentences: its score is in-sample, not a generalisation estimate.",
    }


def main() -> None:
    turns = pd.read_csv(ROOT / "dataset" / "turns.csv")
    out = {"latency": latency_models(turns), "hazard": hazard_models()}
    (ROOT / "results" / "baselines.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
