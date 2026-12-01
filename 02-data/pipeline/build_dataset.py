"""Week 4-5: acquire, clean, de-identify and feature-engineer the Trade Worker call records.

Input: one or more folders of call directories, exactly as the server writes them
(meta.json, turns.jsonl, transcript.jsonl, intake.json, audit.json). Audio is never read.

Output (dataset/):
  calls.csv              one row per call, de-identified, with quality flags
  turns.csv              one row per agent turn, with per-stage timings and engineered features
  hazard_sentences.csv   the labelled safety sentences from the test suite (synthetic text)
  cleaning_log.csv       every exclusion and repair, with its reason
  data_dictionary.csv    every column, its type, unit and meaning

Run:
  uv run --with pandas --with tzdata python coursework/assignment2/pipeline/build_dataset.py \
      --raw live_line=<server call folders> --raw laptop_dev=data/calls --owner-number +1XXXXXXXXXX
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from dictionary import DICTIONARY
from hazards import hazard_sentences

OUT = Path(__file__).resolve().parent.parent / "dataset"
SHOP_TZ = ZoneInfo("America/New_York")  # the partner shop is in South Carolina
SALT = "itai2277-trade-worker"  # fixed so call keys are stable across reruns
TARGET_MS, CEILING_MS = 1200.0, 2000.0
CLOCK_GAP_S = 1.2  # inbound audio missing beyond this inflates turn timings (6 Oct audit)
# Release periods, by date of the change that matters for latency and call handling.
PERIODS = [
    ("2026-09-16", "P1_build"),  # before the keypad clock resync of 16 Sep
    ("2026-10-01", "P2_pilot"),  # 16-30 Sep: pilot hardening on the live line
    ("9999-12-31", "P3_october"),  # call-quality round 2 and later
]
QUALITY_KINDS = ["abrupt_ending", "repeated_question", "latency_complaint", "caller_frustrated",
                 "wrong_information", "misheard_address", "misheard_name", "misheard_number"]
# Free-text system types, as the model wrote them, folded into four categories.
SYSTEM_TYPES = {"ac": "cooling", "air conditioning": "cooling", "central ac": "cooling",
                "cooling": "cooling", "heat pump": "cooling", "furnace": "heating",
                "heating": "heating", "boiler": "heating", "hvac": "general"}
# The recognizer writes spoken numbers as words ("eight three two"), so digits alone miss them.
DIGITS = re.compile(r"\d|\b(zero|oh|one|two|three|four|five|six|seven|eight|nine|cero|uno|dos|tres|"
                    r"cuatro|cinco|seis|siete|ocho|nueve)\b", re.I)


def key(call_id: str) -> str:
    return hashlib.sha256((SALT + call_id).encode()).hexdigest()[:12]


def period(day: str) -> str:
    return next(name for end, name in PERIODS if day < end)


def words(text: str | None) -> int:
    return len((text or "").split())


def load_json(path: Path, log: list[dict], ck: str) -> dict | None:
    if not path.exists():
        log.append({"call_key": ck, "level": "call", "action": "missing_file", "detail": path.name})
        return None
    raw = path.read_bytes()
    try:
        return json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        log.append({"call_key": ck, "level": "call", "action": "repaired_encoding",
                    "detail": f"{path.name}: invalid UTF-8 bytes replaced"})
        return json.loads(raw.decode("utf-8", errors="replace"))


def source_of(meta: dict, label: str) -> str:
    if meta.get("provider") == "demo":
        return "synthetic_demo"  # seeded demo shop: simulated calls, 555 numbers
    return label  # live_line (production server) or laptop_dev (first calls, dev laptop)


def call_row(folder: Path, label: str, owner: str, log: list[dict]) -> tuple[dict, list[dict]] | None:
    meta_path = folder / "meta.json"
    ck = key(folder.name)
    meta = load_json(meta_path, log, ck)
    if meta is None:
        return None
    ck = key(meta["call_id"])
    s = meta.get("summary", {})
    start = datetime.fromisoformat(meta["started_at"])
    local = start.astimezone(SHOP_TZ)
    src = source_of(meta, label)
    intake = load_json(folder / "intake.json", log, ck) or s.get("intake") or {}
    audit = load_json(folder / "audit.json", log, ck) if (folder / "audit.json").exists() else None
    if audit is None:
        log.append({"call_key": ck, "level": "call", "action": "no_audit", "detail": "audit.json absent"})
    addr = intake.get("address") or {}
    approvals = s.get("approvals") or []
    usage = s.get("usage") or {}
    inbound = meta.get("inbound_bytes")
    gap = round(meta["duration_s"] - inbound / 8000, 2) if inbound else np.nan
    row = {
        "call_key": ck,
        "source": src,
        "caller_type": "owner_test" if meta.get("from") == owner else "other",
        "date": local.date().isoformat(),
        "weekday": local.strftime("%a"),
        "hour_local": local.hour,
        "after_hours": int(local.hour < 8 or local.hour >= 18 or local.weekday() >= 5),
        "period": period(start.date().isoformat()),
        "duration_s": meta.get("duration_s"),
        "end_reason": s.get("end_reason"),
        "language": s.get("language"),
        "model": s.get("model"),
        "prompt_version": s.get("prompt_version"),
        "consent_rule": s.get("consent_rule"),
        "disclosure_delivered": s.get("disclosure_delivered"),
        "llm_calls": usage.get("llm_calls"),
        "llm_input_tokens": usage.get("llm_input_tokens"),
        "llm_output_tokens": usage.get("llm_output_tokens"),
        "tts_chars": usage.get("tts_chars"),
        "cost_usd": s.get("cost_usd"),
        "has_name": int(bool(intake.get("caller_name"))),
        "has_number": int(bool(intake.get("callback_number"))),
        "number_confirmed": int(bool(intake.get("callback_confirmed"))),
        "has_address": int(bool(addr.get("street_name"))),
        "address_confirmed": int(bool(intake.get("address_confirmed"))),
        "system_type": SYSTEM_TYPES.get((intake.get("system_type") or "").strip().lower(), "unknown"),
        "urgency": intake.get("urgency") or "unknown",
        "wants_human": int(bool(intake.get("wants_human"))),
        "intake_missing_n": len(s.get("intake_missing") or []),
        "approvals_n": len(approvals),
        "approval_emergency_n": sum(a.get("kind") == "emergency" for a in approvals),
        "approval_booking_n": sum(a.get("kind") == "booking" for a in approvals),
        "clock_gap_s": gap,
        "clock_suspect": int(bool(gap == gap and gap > CLOCK_GAP_S)),
    }
    row["intake_complete"] = int(row["has_name"] and row["number_confirmed"] and row["address_confirmed"])
    if audit:
        issues = [q.get("kind") for q in audit.get("quality_issues") or []]
        row.update({
            "audit_outcome": audit.get("outcome"),
            "audit_score": audit.get("score"),
            "missed_revenue_n": len(audit.get("missed_revenue") or []),
            "missed_revenue_usd": sum(m.get("estimated_value_usd") or 0 for m in audit.get("missed_revenue") or []),
            "quality_issues_n": len(issues),
            "poaching_signals_n": len(audit.get("poaching_signals") or []),
        })
        for k in QUALITY_KINDS:
            row[f"qi_{k}"] = int(k in issues)
    turns = []
    tpath = folder / "turns.jsonl"
    if not tpath.exists():
        log.append({"call_key": ck, "level": "call", "action": "missing_file", "detail": "turns.jsonl"})
    else:
        for line in tpath.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                turns.append(json.loads(line))
    return row, turns


TIMINGS = ["asr_endpoint_ms", "head_start_ms", "llm_ttft_ms", "llm_total_ms", "chunker_ms",
           "tts_wait_ms", "tts_ttfb_ms", "pipeline_ms", "turn_ms"]


def turn_rows(call: dict, raw: list[dict], log: list[dict]) -> list[dict]:
    """One row per agent reply. Text is reduced to counts here and never written out."""
    barged = {t.get("turn") for t in raw if t.get("kind") == "barge_in"}
    rows, prev_agent, n = [], None, 0
    for t in raw:
        if t.get("kind") != "reply":
            if t.get("agent_text"):
                prev_agent = t["agent_text"]
            continue
        n += 1
        user = t.get("user_text") or ""
        r = {
            "call_key": call["call_key"],
            "turn": t.get("turn"),
            "reply_index": n,
            "path": t.get("path") or "model",
            "eager": int(bool(t.get("eager"))),
            "interrupted": int(bool(t.get("interrupted"))),
            "barged_in": int(t.get("turn") in barged),
            "user_words": words(user),
            "user_has_digits": int(len(DIGITS.findall(user)) >= 3),  # three or more: a number being given
            "user_is_question": int(user.strip().endswith("?")),
            "prev_agent_words": words(prev_agent),
            "agent_words": words(t.get("agent_text")),
            "error_type": (str(t["error"]).split(":")[0] if t.get("error") else ""),
        }
        for k in TIMINGS:
            v = t.get(k)
            r[k] = float(v) if isinstance(v, (int, float)) else np.nan
        ms = r["turn_ms"]
        if ms == ms and not (0 <= ms <= 30000):
            log.append({"call_key": call["call_key"], "level": "turn", "action": "nulled_outlier",
                        "detail": f"turn {r['turn']}: turn_ms={ms}"})
            r["turn_ms"] = ms = np.nan
        r["over_target"] = int(ms > TARGET_MS) if ms == ms else np.nan
        r["over_ceiling"] = int(ms > CEILING_MS) if ms == ms else np.nan
        prev_agent = t.get("agent_text") or prev_agent
        rows.append(r)
    return rows


def exclusion(call: dict, turns: list[dict]) -> str:
    if call["source"] == "synthetic_demo":
        return "synthetic demo call, not a real caller"
    if any(t["error_type"] == "TTSError" for t in turns):
        return "voice provider out of credit during the call (12 Sep outage)"
    return ""


def assign_splits(calls: pd.DataFrame) -> pd.DataFrame:
    """70/15/15 by call, two ways: random (seeded) and by time (train on the past)."""
    eligible = calls[(calls.analysis_include == 1) & (calls.reply_turns_n > 0)].copy()
    rng = np.random.default_rng(42)
    order = rng.permutation(len(eligible))
    cut = lambda i, n: "train" if i < 0.70 * n else ("val" if i < 0.85 * n else "test")  # noqa: E731
    n = len(eligible)
    eligible["split_random"] = [cut(i, n) for i in order]
    eligible = eligible.sort_values("started_at_utc")
    eligible["split_time"] = [cut(i, n) for i in range(n)]
    out = calls.merge(eligible[["call_key", "split_random", "split_time"]], on="call_key", how="left")
    return out.fillna({"split_random": "none", "split_time": "none"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="append", required=True, metavar="LABEL=DIR",
                    help="a folder of call directories and its source label, e.g. live_line=/path")
    ap.add_argument("--owner-number", required=True)
    args = ap.parse_args()
    roots = [(lab, Path(p)) for lab, p in (r.split("=", 1) for r in args.raw)]
    folders = sorted({(lab, p.parent) for lab, root in roots for p in root.rglob("meta.json")},
                     key=lambda x: x[1].name)
    log: list[dict] = []
    calls, turns = [], []
    seen: set[str] = set()
    for label, f in folders:
        got = call_row(f, label, args.owner_number, log)
        if got is None:
            continue
        call, raw = got
        if call["call_key"] in seen:
            log.append({"call_key": call["call_key"], "level": "call", "action": "dropped_duplicate", "detail": f.name})
            continue
        seen.add(call["call_key"])
        call["started_at_utc"] = f.name[:16]
        tr = turn_rows(call, raw, log)
        lat = [t["turn_ms"] for t in tr if t["turn_ms"] == t["turn_ms"]]
        call.update({
            "reply_turns_n": len(tr),
            "barge_ins_n": sum(t.get("kind") == "barge_in" for t in raw),
            "prompts_n": sum(t.get("kind") == "prompt" for t in raw),
            "turn_ms_p50": float(np.median(lat)) if lat else np.nan,
            "turn_ms_max": max(lat) if lat else np.nan,
            "over_target_n": sum(x > TARGET_MS for x in lat),
            "over_ceiling_n": sum(x > CEILING_MS for x in lat),
        })
        why = exclusion(call, tr)
        call["analysis_include"], call["exclusion_reason"] = int(not why), why
        if why:
            log.append({"call_key": call["call_key"], "level": "call", "action": "excluded", "detail": why})
        calls.append(call)
        turns.extend(tr)
    cdf = assign_splits(pd.DataFrame(calls))
    tdf = pd.DataFrame(turns).merge(
        cdf[["call_key", "source", "caller_type", "period", "language", "hour_local", "clock_suspect",
             "analysis_include", "split_random", "split_time"]], on="call_key")
    tdf["latency_include"] = ((tdf.analysis_include == 1) & tdf.turn_ms.notna()
                              & (tdf.clock_suspect == 0) & (tdf.error_type == "")).astype(int)
    OUT.mkdir(parents=True, exist_ok=True)
    cdf.drop(columns=["started_at_utc"]).to_csv(OUT / "calls.csv", index=False)
    tdf.to_csv(OUT / "turns.csv", index=False)
    pd.DataFrame(log).to_csv(OUT / "cleaning_log.csv", index=False)
    hazard_sentences().to_csv(OUT / "hazard_sentences.csv", index=False)
    pd.DataFrame(DICTIONARY, columns=["file", "column", "type", "unit", "description"]).to_csv(
        OUT / "data_dictionary.csv", index=False)
    print(f"calls={len(cdf)} included={int(cdf.analysis_include.sum())} turns={len(tdf)} "
          f"latency_turns={int(tdf.latency_include.sum())} log={len(log)}")


if __name__ == "__main__":
    main()
