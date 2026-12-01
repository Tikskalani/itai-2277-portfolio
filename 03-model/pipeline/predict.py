"""Demo: triage one caller sentence the way the final system would.

  uv run --with sentence-transformers --with scikit-learn --with pandas --with joblib \
      python coursework/assignment3/pipeline/predict.py "It reeks of gas in the laundry room"

Tiers
  EMERGENCY  the deterministic rule fired: give the safety instructions and 911 at once
  CHECK      only the model fired: ask one safety question before carrying on
  ROUTINE    neither fired
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parents[1] / "src"))

from trade_worker.safety import claims_emergency, possible_hazard, safety_hazard  # noqa: E402


def main() -> None:
    texts = sys.argv[1:] or ["I smell gas in the kitchen", "La cocina huele fuertísimo a gas",
                             "My AC stopped working this afternoon", "The smoke alarm goes off when I cook bacon"]
    threshold = json.loads((ROOT / "results" / "refinement.json").read_text())["threshold"]
    # Model files are produced by train.py / refine.py on this machine, never downloaded.
    words = joblib.load(ROOT / "models" / "tfidf_lr_v2.joblib")
    emb_lr = joblib.load(ROOT / "models" / "embed_lr.joblib")
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    vec, lr = words.steps[0][1], words.steps[-1][1]
    names = vec.get_feature_names_out()
    for text in texts:
        t0 = time.perf_counter()
        hazard = safety_hazard(text)
        rule = bool(hazard) or claims_emergency(text) or possible_hazard(text)
        p = (words.predict_proba([text])[0, 1]
             + emb_lr.predict_proba(encoder.encode([text], normalize_embeddings=True))[0, 1]) / 2
        ms = (time.perf_counter() - t0) * 1000
        tier = "EMERGENCY" if rule else ("CHECK" if p >= threshold else "ROUTINE")
        x = vec.transform([text]).tocoo()
        top = sorted(((names[j], v * lr.coef_[0][j]) for j, v in zip(x.col, x.data)), key=lambda c: -abs(c[1]))[:3]
        why = ", ".join(f"{w} {c:+.2f}" for w, c in top) or "no known words"
        print(f"{tier:<9} p={p:.2f} rule={'yes' if rule else 'no'}{f' ({hazard})' if hazard else ''} "
              f"{ms:5.0f} ms | {text}\n          words: {why}")


if __name__ == "__main__":
    main()
