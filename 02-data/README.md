# Trade Worker: preprocessed dataset (ITAI 2277, Weeks 4–6)

Trilok Kalani · Prof. Anna Devarakonda · 6 October 2026

These are the de-identified call records of Trade Worker, an AI phone receptionist running on a
real HVAC shop's line, collected from 2 September to 4 October 2026. The full write-up is in
`Trade-Worker-Data-Report-Weeks4-6.pdf`.

## Contents

| Path | What it is |
|---|---|
| `dataset/calls.csv` | 100 calls, one row each (85 real and analysed; 15 excluded, with the reason) |
| `dataset/turns.csv` | 441 agent replies, with per-stage latency and engineered features |
| `dataset/hazard_sentences.csv` | 146 hand-labelled safety sentences (synthetic, English and Spanish), with a train/val/test split |
| `dataset/cleaning_log.csv` | Every exclusion and missing file |
| `dataset/data_dictionary.csv` | Every column: type, unit, meaning |
| `pipeline/` | `build_dataset.py` (clean, de-identify, features, splits), `eda.py`, `baselines.py`, `facts.py` |
| `results/` | `eda_stats.json`, `baselines.json`, `quality.json` |
| `figures/` | The eight figures in the report |

## What was removed

No audio, names, phone numbers, addresses, caller or agent text, or model-written summaries.
Call ids are salted hashes. The caller's number is reduced to `owner_test` / `other`, and the
time to date, weekday and hour. See section 1.4 of the report.

## Using the splits

Filter turns with `latency_include == 1` for latency work. Use `split_random` or `split_time`.
Both split by call, so no call has turns on both sides. `split_time` trains on the past and
tests on the newest calls.

## Rebuilding

From the repository root (raw call folders copied without audio to `RAW`):

```
uv run --with pandas --with tzdata python coursework/assignment2/pipeline/build_dataset.py --raw live_line=RAW/hvac-pilot --raw live_line=RAW/demo-heating-air --raw laptop_dev=data/calls --owner-number <number>
uv run --with pandas --with scipy --with matplotlib python coursework/assignment2/pipeline/eda.py
uv run --with pandas --with scikit-learn python coursework/assignment2/pipeline/baselines.py
uv run --with pandas python coursework/assignment2/pipeline/facts.py
node coursework/assignment2/report/build.js
```
