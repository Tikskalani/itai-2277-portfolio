"""Bootstrap 95% intervals and McNemar test for the final system (hybrid v2) on the challenge set."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import bootstrap, mcnemar

RES = Path(__file__).resolve().parent.parent / "results"
d = pd.read_csv(RES / "challenge_predictions.csv")
y = d.emergency.to_numpy()
out = {"hybrid_v2": bootstrap(y, d.v2_pred.to_numpy()),
       "mcnemar_rule_vs_hybrid_v2": mcnemar(y, d.rule_pred.to_numpy(), d.v2_pred.to_numpy()),
       "missed_by_final": d[(d.v2_pred == 0) & (d.emergency == 1)].text.tolist(),
       "missed_by_rule_caught_by_final": int(((d.rule_pred == 0) & (d.emergency == 1) & (d.v2_pred == 1)).sum()),
       "rule_false_alarms_kept": int(((d.rule_pred == 1) & (d.emergency == 0)).sum()),
       "model_only_false_alarms": int(((d.rule_pred == 0) & (d.v2_pred == 1) & (d.emergency == 0)).sum())}
(RES / "final_ci.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
_ = np
