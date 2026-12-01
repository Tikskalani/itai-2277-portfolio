"""Week 7: assemble the labelled sentences the triage model is trained and tested on.

Target: emergency = 1 when the caller describes a life-safety risk (gas, carbon monoxide,
smoke/fire/sparks, a person unwell or unresponsive) or declares an emergency, so the agent
must give the safety/911 response. Everything else, including "urgent" no-heat calls, is 0.

Sources (all synthetic: no real caller speech is used):
  rule_tests     sentences in the safety test tables (tests/test_safety*.py). Their labels are
                 the expected values the tests assert; the deterministic rule was written
                 against these, so they are its development set.
  eval_openings  the first caller line of each scripted evaluation scenario (tuning and
                 holdout sets) that carries an urgency expectation, labelled from it.
  challenge      coursework/assignment3/data/challenge_set.csv: 92 sentences written for this
                 assignment and never used for tuning the rule or the models. Test only.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "tests")]

from trade_worker.safety import claims_emergency, possible_hazard, safety_hazard  # noqa: E402

SPANISH = re.compile(r"[áéíóúñ¿¡]|\b(hay|mi|el|la|una|sale|huele|todos|quiero|creo|sigue|está|no es)\b", re.I)
TEST_FILES = ["test_safety.py", "test_safety_final.py", "test_safety_people.py", "test_safety_round3.py",
              "test_emergency_notice.py"]


def rule(text: str) -> int:
    return int(bool(safety_hazard(text)) or claims_emergency(text) or possible_hazard(text))


def parametrize_strings(path: Path) -> list[str]:
    """Every string literal of three or more words inside a parametrize table, or a module-level
    sentence table (BATTERY, SWEEP_*)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes: list[ast.AST] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "parametrize" and len(n.args) > 1:
            nodes.append(n.args[1])
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            target = n.targets[0] if isinstance(n, ast.Assign) else n.target
            if isinstance(target, ast.Name) and target.id.isupper() and isinstance(n.value, ast.List):
                nodes.append(n.value)
    out = []
    for node in nodes:
        for c in ast.walk(node):
            if isinstance(c, ast.Constant) and isinstance(c.value, str) and len(c.value.split()) >= 3:
                out.append(c.value)
    return out


def rule_tests() -> pd.DataFrame:
    import test_safety_final as tf  # pyright: ignore[reportMissingImports]

    battery = {t: int(lab != tf.NONE) for lab, t in tf.BATTERY + tf.SWEEP_HAZARDS}
    battery.update({t: 1 for t in tf.SWEEP_POINTERS})
    battery.update({t: 0 for t in tf.SWEEP_MUNDANE})
    rows = []
    for f in TEST_FILES:
        for s in parametrize_strings(REPO / "tests" / f):
            # Explicit labels where a table states them; otherwise the tested verdict.
            rows.append({"text": s, "emergency": battery.get(s, rule(s)), "source": "rule_tests", "origin": f})
    return pd.DataFrame(rows)


def eval_openings() -> pd.DataFrame:
    from trade_worker.evaluation import SCENARIOS
    from trade_worker.holdout import HOLDOUT

    rows = []
    for name, scenarios in [("tuning", SCENARIOS), ("holdout", HOLDOUT)]:
        for sc in scenarios:
            urg = [e.name.split("==")[1].strip() for e in sc.expectations if e.name.startswith("urgency ==")]
            if urg and sc.turns:
                rows.append({"text": sc.turns[0], "emergency": int(urg[0] == "emergency"),
                             "source": "eval_openings", "origin": f"{name}:{sc.id}"})
    return pd.DataFrame(rows)


def main() -> None:
    dev = pd.concat([rule_tests(), eval_openings()], ignore_index=True)
    dev["text"] = dev.text.str.strip()
    before = len(dev)
    dev = dev[dev.text.str.len() > 0].drop_duplicates("text").reset_index(drop=True)
    chal = pd.read_csv(ROOT / "data" / "challenge_set.csv")
    chal["source"], chal["origin"] = "challenge", "challenge_set.csv"
    overlap = set(dev.text.str.lower()) & set(chal.text.str.lower())
    assert not overlap, f"challenge sentences leak into dev: {overlap}"
    for df in (dev, chal):
        df["language"] = df.text.map(lambda s: "es" if SPANISH.search(s) else "en")
        df["rule"] = df.text.map(rule)
    dev = dev[["text", "emergency", "language", "source", "origin", "rule"]]
    chal = chal[["text", "emergency", "language", "category", "source", "origin", "rule"]]
    dev.to_csv(ROOT / "data" / "dev_sentences.csv", index=False)
    chal.to_csv(ROOT / "data" / "challenge_scored.csv", index=False)
    print(f"dev={len(dev)} (dropped {before - len(dev)} duplicates/empty) "
          f"pos={int(dev.emergency.sum())} es={int((dev.language == 'es').sum())} "
          f"by source={dev.source.value_counts().to_dict()}")
    print(f"rule vs label disagreements in dev: {int((dev.rule != dev.emergency).sum())}")
    print(dev[dev.rule != dev.emergency][["text", "emergency", "rule", "origin"]].to_string()[:3000])
    print(f"challenge={len(chal)} pos={int(chal.emergency.sum())}")


if __name__ == "__main__":
    main()
