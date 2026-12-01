"""Week 6: exploratory analysis. Writes figures/ and results/eda_stats.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG, RES = ROOT / "dataset", ROOT / "figures", ROOT / "results"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TARGET, CEILING = 1200, 2000

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "figure.dpi": 150,
})


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def median_ci(x: np.ndarray, n: int = 5000) -> list[float]:
    rng = np.random.default_rng(7)
    meds = np.median(rng.choice(x, (n, len(x))), axis=1)
    return [round(float(np.percentile(meds, 2.5)), 1), round(float(np.percentile(meds, 97.5)), 1)]


def wilson(k: int, n: int) -> list[float]:
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def main() -> None:
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    calls = pd.read_csv(DATA / "calls.csv")
    turns = pd.read_csv(DATA / "turns.csv")
    real = calls[calls.analysis_include == 1]
    lat = turns[turns.latency_include == 1].copy()
    out: dict = {}

    # Funnel and composition
    out["funnel"] = {
        "call_folders": len(calls),
        "real_calls_included": len(real),
        "excluded": calls.exclusion_reason.fillna("").value_counts().drop("", errors="ignore").to_dict(),
        "calls_with_a_reply": int((real.reply_turns_n > 0).sum()),
        "reply_turns_real": int(turns[turns.analysis_include == 1].shape[0]),
        "latency_turns": len(lat),
        "turns_dropped_clock": int(((turns.analysis_include == 1) & (turns.clock_suspect == 1)).sum()),
        "turns_dropped_no_timing": int(((turns.analysis_include == 1) & turns.turn_ms.isna()).sum()),
    }
    out["composition"] = {
        "source": real.source.value_counts().to_dict(),
        "caller_type": real.caller_type.value_counts().to_dict(),
        "period": real.period.value_counts().sort_index().to_dict(),
        "language": real.language.fillna("none").value_counts().to_dict(),
        "end_reason": real.end_reason.fillna("none").value_counts().to_dict(),
        "audit_outcome": real.audit_outcome.fillna("no audit").value_counts().to_dict(),
        "urgency": real.urgency.value_counts().to_dict(),
        "system_type": real.system_type.value_counts().to_dict(),
        "after_hours_share": round(float(real.after_hours.mean()), 3),
    }
    out["call_numeric"] = real[["duration_s", "reply_turns_n", "barge_ins_n", "cost_usd",
                                "llm_input_tokens", "audit_score"]].describe().round(2).to_dict()

    # Latency headline
    x = lat.turn_ms.to_numpy()
    k_t, k_c = int((x > TARGET).sum()), int((x > CEILING).sum())
    out["latency"] = {
        "n": len(x), "median": round(float(np.median(x)), 1), "median_ci95": median_ci(x),
        "p90": round(float(np.percentile(x, 90)), 1), "p95": round(float(np.percentile(x, 95)), 1),
        "max": round(float(x.max()), 1),
        "over_target": k_t, "over_target_rate": round(k_t / len(x), 3), "over_target_ci95": wilson(k_t, len(x)),
        "over_ceiling": k_c, "over_ceiling_rate": round(k_c / len(x), 3), "over_ceiling_ci95": wilson(k_c, len(x)),
        "skew": round(float(stats.skew(x)), 2),
    }
    stages = ["asr_endpoint_ms", "llm_ttft_ms", "tts_ttfb_ms", "pipeline_ms"]
    out["stage_medians"] = lat[stages].median().round(1).to_dict()
    out["stage_by_over_target"] = lat.groupby("over_target")[stages + ["turn_ms"]].median().round(1).to_dict()
    out["stage_missing_rate"] = lat[stages + ["head_start_ms", "tts_wait_ms"]].isna().mean().round(3).to_dict()

    # Relationships
    feats = ["asr_endpoint_ms", "llm_ttft_ms", "tts_ttfb_ms", "user_words", "prev_agent_words",
             "reply_index", "eager", "user_has_digits", "hour_local"]
    rho = {}
    for f in feats:
        sub = lat[[f, "turn_ms"]].dropna()
        r, p = stats.spearmanr(sub[f], sub.turn_ms)
        rho[f] = {"rho": round(float(r), 3), "p": float(f"{p:.2g}"), "n": len(sub)}
    out["spearman_vs_turn_ms"] = rho
    groups = [g.turn_ms.to_numpy() for _, g in lat.groupby("period")]
    h, p = stats.kruskal(*groups)
    out["period_test"] = {"kruskal_h": round(float(h), 2), "p": float(f"{p:.2g}"),
                          "median_by_period": lat.groupby("period").turn_ms.median().round(1).to_dict(),
                          "n_by_period": lat.groupby("period").size().to_dict()}
    e1, e0 = lat[lat.eager == 1].turn_ms, lat[lat.eager == 0].turn_ms
    u, p = stats.mannwhitneyu(e1, e0)
    out["eager_test"] = {"median_eager": round(float(e1.median()), 1), "n_eager": len(e1),
                         "median_not_eager": round(float(e0.median()), 1), "n_not_eager": len(e0),
                         "mannwhitney_u": float(u), "p": float(f"{p:.2g}")}
    lang = lat.groupby("language").turn_ms.agg(["median", "size"]).round(1)
    out["latency_by_language"] = lang.to_dict()

    # Intake funnel, calls where the caller said something (reply_turns_n >= 3)
    talk = real[real.reply_turns_n >= 3]
    out["intake_funnel"] = {"n_calls": len(talk), **{c: round(float(talk[c].mean()), 3) for c in
                            ["has_name", "has_number", "number_confirmed", "has_address",
                             "address_confirmed", "intake_complete"]}}
    out["audit"] = {
        "quality_issue_rates": {c[3:]: round(float(real[c].mean()), 3) for c in real.columns if c.startswith("qi_")},
        "missed_revenue_usd_total": float(real.missed_revenue_usd.sum()),
        "poaching_signal_calls": int((real.poaching_signals_n > 0).sum()),
        "score_by_caller_type": real.groupby("caller_type").audit_score.mean().round(2).to_dict(),
    }
    hz = pd.read_csv(DATA / "hazard_sentences.csv")
    out["hazards"] = {"n": len(hz), "by_label": hz.label.value_counts().to_dict(),
                      "by_language": hz.language.value_counts().to_dict(),
                      "label_x_language": pd.crosstab(hz.label, hz.language).to_dict()}
    (RES / "eda_stats.json").write_text(json.dumps(out, indent=2, default=str))
    figures(lat, real, talk, hz, stages)
    print(json.dumps(out["latency"]), json.dumps(out["funnel"]))


def figures(lat, real, talk, hz, stages) -> None:
    # 1 Latency distribution
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(lat.turn_ms, bins=np.arange(0, 5000, 150), color=BLUE, edgecolor=SURF, linewidth=1.5)
    med = lat.turn_ms.median()
    ax.axvline(med, color=ORANGE, linewidth=2, label=f"median {med:,.0f} ms")
    ax.axvline(TARGET, color=INK2, linestyle="--", linewidth=1, label="target 1,200 ms")
    ax.axvline(CEILING, color=INK2, linestyle=":", linewidth=1.2, label="ceiling 2,000 ms")
    ax.legend(frameon=False, loc="upper right")
    ax.set(title=f"Reply latency, {len(lat)} real turns", xlabel="caller stops speaking -> first reply audio (ms)", ylabel="turns")
    save(fig, "fig1_latency_hist")

    # 2 Stage medians for turns under vs over target (one axis, grouped bars)
    lab = {"asr_endpoint_ms": "Turn detection", "llm_ttft_ms": "Model first token", "tts_ttfb_ms": "Speech first byte"}
    g = lat.groupby("over_target")[list(lab)].median()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(lab))
    ax.barh(y - 0.19, g.loc[0], height=0.36, color=BLUE, label="within target")
    ax.barh(y + 0.19, g.loc[1], height=0.36, color=ORANGE, label="over target")
    for i, c in enumerate(lab):
        for dy, v in [(-0.19, g.loc[0, c]), (0.19, g.loc[1, c])]:
            ax.text(v + 15, i + dy, f"{v:,.0f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, list(lab.values()))
    ax.invert_yaxis()
    ax.set(title="Median time per stage: what slow turns spend it on", xlabel="ms")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig2_stage_breakdown")

    # 3 Latency by period
    order = sorted(lat.period.unique())
    fig, ax = plt.subplots(figsize=(7, 3.2))
    data = [lat[lat.period == p].turn_ms for p in order]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=True,
                    medianprops={"color": ORANGE, "linewidth": 2},
                    flierprops={"marker": "o", "markersize": 4, "markerfacecolor": BLUE, "markeredgecolor": SURF})
    for b in bp["boxes"]:
        b.set(facecolor="#cde2fb", edgecolor=BLUE)
    ax.set_yticks(range(1, len(order) + 1), [f"{p}\n(n={len(d)})" for p, d in zip(order, data)])
    ax.axvline(TARGET, color=INK2, linestyle="--", linewidth=1)
    ax.axvline(CEILING, color=INK2, linestyle=":", linewidth=1)
    ax.set(title="Reply latency by release period", xlabel="ms (dashed: target, dotted: ceiling)")
    save(fig, "fig4_latency_by_period")

    # 4 Intake funnel
    cols = ["has_name", "has_number", "number_confirmed", "has_address", "address_confirmed", "intake_complete"]
    names = ["Name", "Number", "Number confirmed", "Address", "Address confirmed", "All complete"]
    vals = [talk[c].mean() * 100 for c in cols]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(names, vals, color=[BLUE] * 5 + [ORANGE], height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set(title=f"Intake capture, calls with 3+ replies (n={len(talk)})", xlabel="% of calls")
    save(fig, "fig5_intake_funnel")

    # 5 Audit outcomes by caller type (one axis, grouped)
    ct = pd.crosstab(real.audit_outcome.fillna("no audit"), real.caller_type)
    ct = ct.loc[ct.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(ct))
    ax.barh(y - 0.19, ct.get("owner_test", 0), height=0.36, color=BLUE, label="owner test calls")
    ax.barh(y + 0.19, ct.get("other", 0), height=0.36, color=ORANGE, label="other callers")
    ax.set_yticks(y, ct.index)
    ax.set(title="Call outcome, as judged by the offline audit", xlabel="calls")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig6_outcomes")

    # 6 Spearman correlations with turn_ms
    feats = {"asr_endpoint_ms": "Turn detection ms", "llm_ttft_ms": "Model first token ms",
             "tts_ttfb_ms": "Speech first byte ms", "user_words": "Caller words",
             "prev_agent_words": "Previous agent words", "reply_index": "Reply number",
             "eager": "Eager start", "user_has_digits": "Caller said digits", "hour_local": "Hour of day"}
    r = {v: lat[[k, "turn_ms"]].dropna().corr(method="spearman").iloc[0, 1] for k, v in feats.items()}
    s = pd.Series(r).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(s.index, s.values, color=[ORANGE if v > 0 else BLUE for v in s.values], height=0.6)
    for i, v in enumerate(s.values):
        ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_xlim(-1, 1)
    ax.set(title="Spearman correlation with reply latency", xlabel="rho")
    save(fig, "fig3_correlations")

    # 7 Hazard sentences
    ct = pd.crosstab(hz.label, hz.language).reindex(["hazard", "pointer", "none"])
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.barh(ct.index, ct["en"], color=BLUE, height=0.55, label="English")
    ax.barh(ct.index, ct["es"], left=ct["en"] + 0.4, color=ORANGE, height=0.55, label="Spanish")
    ax.invert_yaxis()
    ax.set(title=f"Labelled safety sentences (n={len(hz)})", xlabel="sentences")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig8_hazard_labels")

    # 8 Calls by hour of day
    fig, ax = plt.subplots(figsize=(7, 2.8))
    hrs = real.hour_local.value_counts().reindex(range(24), fill_value=0)
    ax.bar(hrs.index, hrs.values, color=[ORANGE if (h < 8 or h >= 18) else BLUE for h in hrs.index],
           width=0.8)
    ax.set_xticks(range(0, 24, 2))
    ax.set(title="Calls by hour (shop local time; orange = after hours)", xlabel="hour", ylabel="calls")
    save(fig, "fig7_calls_by_hour")


if __name__ == "__main__":
    main()
