"""The labelled safety sentences, lifted from the test suite rather than copied by hand.

They are written by the developer, not spoken by callers: a synthetic, hand-labelled set that
pins what the deterministic safety floor must and must not do. Lifting them from
tests/test_safety_final.py keeps this dataset and the regression tests identical.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
SPANISH = re.compile(r"[áéíóúñ¿¡]|\b(hay|mi|el|la|una|sale|huele|todos|quiero|creo|sigue)\b", re.I)


def hazard_sentences() -> pd.DataFrame:
    sys.path[:0] = [str(REPO / "tests"), str(REPO / "src")]
    import test_safety_final as t  # pyright: ignore[reportMissingImports]

    rows = []
    for label, text in t.BATTERY:
        rows.append(("audit_battery", text, label))
    for label, text in t.SWEEP_HAZARDS:
        rows.append(("sweep_hazards", text, label))
    rows += [("sweep_pointers", s, t.PTR) for s in t.SWEEP_POINTERS]
    rows += [("sweep_mundane", s, t.NONE) for s in t.SWEEP_MUNDANE]
    df = pd.DataFrame(rows, columns=["origin", "text", "expected"])
    df["label"] = df.expected.map(lambda v: "hazard" if v.startswith("HAZARD") else
                                  ("pointer" if v == t.PTR else "none"))
    df["hazard_type"] = df.expected.map(lambda v: v.split(":", 1)[1] if v.startswith("HAZARD") else "")
    df["emergency"] = (df.label != "none").astype(int)
    df["language"] = df.text.map(lambda s: "es" if SPANISH.search(s) else "en")
    before = len(df)
    df = df.drop_duplicates("text").reset_index(drop=True)
    df.attrs["duplicates_dropped"] = before - len(df)
    return df.drop(columns="expected")
