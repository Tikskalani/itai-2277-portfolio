"""Figures for the model report. Reads results/*.json and *.csv, writes figures/*.png."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})
LABELS = {"rule": "Rule (production)", "tfidf_lr": "TF-IDF + logistic reg.", "tfidf_svm": "TF-IDF + linear SVM",
          "tfidf_nb": "TF-IDF + naive Bayes", "embed_lr": "Embeddings + logistic reg.", "ensemble": "Ensemble (v1)",
          "hybrid: rule OR ensemble": "Rule OR ensemble (v1)", "hybrid_v2": "Rule OR ensemble (v2, final)"}


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    ev = json.loads((RES / "evaluation.json").read_text())
    rf = json.loads((RES / "refinement.json").read_text())
    exp = pd.read_csv(RES / "experiments.csv")

    # 1 Experiment log
    order = ["tfidf_nb", "tfidf_svm", "tfidf_lr", "tfidf_lr_v2", "embed_lr"]
    names = {**LABELS, "tfidf_lr_v2": "TF-IDF + LR, function words removed (v2)"}
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, m in enumerate(order):
        v = exp[exp.model == m].cv_pr_auc
        ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)),
                   s=26, color=BLUE, alpha=0.75, edgecolor=SURF, linewidth=0.8)
        ax.scatter([v.max()], [i], s=70, color=ORANGE, edgecolor=SURF, linewidth=1.5, zorder=3)
    ax.set_yticks(range(len(order)), [names[m] for m in order])
    ax.set(title=f"Experiment log: {len(exp)} configurations",
           xlabel="cross-validated PR-AUC (orange = best of each family)")
    save(fig, "fig1_experiments")

    # 2 Model comparison on the challenge set
    sysm = dict(ev["challenge"]["systems"])
    sysm["hybrid_v2"] = rf["challenge"]["hybrid_v2"]
    keys = ["rule", "tfidf_nb", "tfidf_svm", "tfidf_lr", "embed_lr", "ensemble", "hybrid: rule OR ensemble", "hybrid_v2"]
    fig, ax = plt.subplots(figsize=(7, 4.0))
    y = np.arange(len(keys))
    rec = [sysm[k]["recall"] * 100 for k in keys]
    pre = [sysm[k]["precision"] * 100 for k in keys]
    ax.barh(y - 0.19, rec, height=0.36, color=BLUE, label="recall (emergencies caught)")
    ax.barh(y + 0.19, pre, height=0.36, color=ORANGE, label="precision (flags that were real)")
    for i in range(len(keys)):
        ax.text(rec[i] + 1, i - 0.19, f"{rec[i]:.0f}%", va="center", fontsize=8)
        ax.text(pre[i] + 1, i + 0.19, f"{pre[i]:.0f}%", va="center", fontsize=8)
    ax.set_yticks(y, [LABELS[k] for k in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set(title="Challenge set: recall and precision", xlabel="%")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2, fontsize=8.5)
    save(fig, "fig2_model_comparison")

    # 3 Correct by category: rule vs final
    cats = ["gas", "co", "fire", "person", "claim", "routine", "hard_negative"]
    n = {c: ev["challenge"]["by_category"][c]["n"] for c in cats}
    rule = [ev["challenge"]["by_category"][c]["rule_correct"] / n[c] * 100 for c in cats]
    fin = [rf["challenge"]["by_category_v2"][c] / n[c] * 100 for c in cats]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(cats))
    ax.barh(y - 0.19, rule, height=0.36, color=BLUE, label="rule")
    ax.barh(y + 0.19, fin, height=0.36, color=ORANGE, label="rule OR ensemble (final)")
    ax.set_yticks(y, [f"{c.replace('_', ' ')} (n={n[c]})" for c in cats])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set(title="Challenge set: % correct by kind of sentence", xlabel="% of sentences classified correctly")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2, fontsize=8.5)
    save(fig, "fig3_by_category")

    # 4 Trade-off (analysis only)
    tr = pd.DataFrame(rf["challenge"]["tradeoff"])
    fig, ax = plt.subplots(figsize=(7, 3.0))
    ax.plot(tr.threshold, tr.missed, color=BLUE, linewidth=2, marker="o", markersize=6, label="missed emergencies")
    ax.plot(tr.threshold, tr.false_alarms, color=ORANGE, linewidth=2, marker="o", markersize=6, label="false alarms")
    ax.axvline(rf["threshold"], color=INK2, linestyle="--", linewidth=1)
    ax.text(rf["threshold"] + 0.01, tr.false_alarms.max() * 0.9, f"chosen on validation: {rf['threshold']}", fontsize=8.5, color=INK2)
    ax.set(title="Moving the threshold trades misses for false alarms (challenge set)", xlabel="model threshold", ylabel="sentences")
    ax.legend(frameon=False, loc="center right", fontsize=8.5)
    save(fig, "fig5_tradeoff")

    # 5 Interpretability: top weights, v1 vs v2 (small multiples, one axis each)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.8))
    for ax, (title, tw) in zip(axes, [("v1: raw words", ev["top_words"]), ("v2: function words removed", rf["top_words_v2"])]):
        rows = tw["toward_emergency"][:7] + tw["toward_routine"][:7]
        words = [w for w, _ in rows][::-1]
        vals = [v for _, v in rows][::-1]
        ax.barh(words, vals, color=[ORANGE if v > 0 else BLUE for v in vals], height=0.65)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Heaviest word weights (orange: toward emergency, blue: toward routine)", x=0.02, ha="left",
                 fontsize=10.5, fontweight="bold")
    save(fig, "fig4_word_weights")
    print("figures written")


if __name__ == "__main__":
    main()
