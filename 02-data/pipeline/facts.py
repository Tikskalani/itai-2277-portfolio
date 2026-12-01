"""Data-quality facts the report quotes: missingness, schema drift, split sizes. Writes results/quality.json."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
c = pd.read_csv(ROOT / "dataset/calls.csv")
t = pd.read_csv(ROOT / "dataset/turns.csv")
log = pd.read_csv(ROOT / "dataset/cleaning_log.csv")
real = c[c.analysis_include == 1]
rt = t[t.analysis_include == 1]
cols = ["language", "end_reason", "cost_usd", "llm_input_tokens", "audit_outcome", "audit_score", "clock_gap_s", "prompt_version"]
tcols = ["turn_ms", "asr_endpoint_ms", "llm_ttft_ms", "tts_ttfb_ms", "head_start_ms", "tts_wait_ms"]
out = {
    "calls_missing": {k: round(float(real[k].isna().mean()), 3) for k in cols},
    "turns_missing": {k: round(float(rt[k].isna().mean()), 3) for k in tcols},
    "log_counts": log.groupby("action").size().to_dict(),
    "clock_suspect_calls_real": int(real.clock_suspect.sum()),
    "zero_reply_calls": int((real.reply_turns_n == 0).sum()),
    "turn_ms_null_by_period": rt.groupby("period").turn_ms.apply(lambda s: int(s.isna().sum())).to_dict(),
    "split_calls": {s: c[s].value_counts().to_dict() for s in ["split_random", "split_time"]},
    "rows": {"calls": len(c), "turns": len(t), "calls_cols": c.shape[1], "turns_cols": t.shape[1]},
    "owner_share_real": round(float((real.caller_type == "owner_test").mean()), 3),
    "date_range": [real.date.min(), real.date.max()],
}
(ROOT / "results/quality.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
