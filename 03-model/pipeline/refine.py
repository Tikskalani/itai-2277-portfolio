"""Week 10: refinement motivated by the interpretability finding in evaluate.py.

The word model's heaviest weights include function words ("to" -5.7, "la" +2.7, "in the" +3.0):
artifacts of the development data, where most Spanish sentences are emergencies. v2 removes a
short English and Spanish function-word list (negations kept) and is re-tuned with the same
grid and CV. Adoption rule, fixed before looking at its challenge score: adopt v2 if its
validation PR-AUC is no more than 0.01 below v1's.

Because this change was prompted by reading challenge errors, the challenge score of v2 is
reported as optimistic, and the v1 numbers stay in the report as the clean test result.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from evaluate import metrics
from train import embed, threshold_for_recall

ROOT = Path(__file__).resolve().parent.parent
DATA, RES, MOD = ROOT / "data", ROOT / "results", ROOT / "models"
FUNCTION_WORDS = sorted(set("""
the a an in on at of to and or there is are was were it its this that these my our we i you as by
for from with be been has have had just so then into up out me us your their they he she his her
la el los las de del en y un una unos unas que mi mis se es por con al lo le su sus este esta
""".split()))


def make_v2(features: str, c: float):
    kind, lo, hi = features.rsplit("_", 2)
    vec = TfidfVectorizer(analyzer=kind, ngram_range=(int(lo), int(hi)), sublinear_tf=True,
                          stop_words=FUNCTION_WORDS if kind == "word" else None)
    return make_pipeline(vec, LogisticRegression(C=c, class_weight="balanced", max_iter=3000))


def main() -> None:
    sel = json.loads((RES / "selection.json").read_text())
    dev = pd.read_csv(DATA / "dev_sentences.csv")
    chal = pd.read_csv(DATA / "challenge_scored.csv")
    train, val, test = (dev[dev.split == s] for s in ["train", "val", "test"])
    y = train.emergency.to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    log, best = [], None
    for f, c in itertools.product(["word_1_2", "word_1_1"], [0.5, 1, 2, 4, 8, 16, 32, 64]):
        prob = cross_val_predict(make_v2(f, c), train.text, y, cv=cv, method="predict_proba")[:, 1]
        row = {"model": "tfidf_lr_v2", "params": json.dumps({"features": f, "C": c, "function_words_removed": True}),
               "cv_pr_auc": round(average_precision_score(y, prob), 4)}
        log.append(row)
        if best is None or row["cv_pr_auc"] > best[2]:
            best = (f, c, row["cv_pr_auc"])
    exp = pd.read_csv(RES / "experiments.csv")
    log = pd.DataFrame(log)
    log.insert(0, "run", range(len(exp) + 1, len(exp) + 1 + len(log)))
    pd.concat([exp, log], ignore_index=True).to_csv(RES / "experiments.csv", index=False)

    f, c, cv_auc = best
    v2 = make_v2(f, c).fit(train.text, y)
    emb = joblib.load(MOD / "embed_lr.joblib")  # written by train.py on this machine
    from sklearn.base import clone

    emb_tr = clone(emb).fit(embed(train.text.tolist()), y)
    ens_val = (v2.predict_proba(val.text)[:, 1] + emb_tr.predict_proba(embed(val.text.tolist()))[:, 1]) / 2
    yv = val.emergency.to_numpy()
    v2_val = round(average_precision_score(yv, ens_val), 4)
    v1_val = sel["models"]["ensemble"]["val_pr_auc"]
    threshold = threshold_for_recall(yv, ens_val)
    adopt = v2_val >= v1_val - 0.01

    tv = dev[dev.split != "test"]
    v2 = make_v2(f, c).fit(tv.text, tv.emergency)
    joblib.dump(v2, MOD / "tfidf_lr_v2.joblib")
    out = {"params": {"features": f, "C": c}, "cv_pr_auc": cv_auc, "val_pr_auc_ensemble_v2": v2_val,
           "val_pr_auc_ensemble_v1": v1_val, "threshold": threshold, "adopted": bool(adopt)}
    for name, df in [("test_id", test), ("challenge", chal)]:
        yy = df.emergency.to_numpy()
        p = (v2.predict_proba(df.text)[:, 1] + emb.predict_proba(embed(df.text.tolist()))[:, 1]) / 2
        hybrid = ((df.rule.to_numpy() == 1) | (p >= threshold)).astype(int)
        out[name] = {"ensemble_v2": metrics(yy, (p >= threshold).astype(int), p),
                     "hybrid_v2": metrics(yy, hybrid, np.maximum(df.rule.to_numpy(), p))}
        if name == "challenge":
            chal["v2_prob"], chal["v2_pred"] = p.round(3), hybrid
            out["challenge"]["by_language_v2"] = {k: int((g.v2_pred == g.emergency).sum()) for k, g in chal.groupby("language")}
            out["challenge"]["by_category_v2"] = {k: int((g.v2_pred == g.emergency).sum()) for k, g in chal.groupby("category")}
            # Trade-off curve: analysis only, not used to pick anything.
            out["challenge"]["tradeoff"] = [
                {"threshold": t, **metrics(yy, ((df.rule.to_numpy() == 1) | (p >= t)).astype(int))}
                for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]]
    coef, names = v2.steps[-1][1].coef_[0], v2.steps[0][1].get_feature_names_out()
    order = np.argsort(coef)
    out["top_words_v2"] = {"toward_emergency": [[names[i], round(float(coef[i]), 2)] for i in order[::-1][:15]],
                           "toward_routine": [[names[i], round(float(coef[i]), 2)] for i in order[:15]]}
    (RES / "refinement.json").write_text(json.dumps(out, indent=2))
    pd.read_csv(RES / "challenge_predictions.csv").assign(v2_prob=chal.v2_prob, v2_pred=chal.v2_pred).to_csv(
        RES / "challenge_predictions.csv", index=False)
    print(json.dumps(out, indent=1)[:5000])


if __name__ == "__main__":
    main()
