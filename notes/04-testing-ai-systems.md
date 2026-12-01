# Testing AI systems

The test ladder I ended up with, from cheapest to most real:

1. Unit and integration tests (pytest): rules, parsers, whole calls on a fake phone line and a fake
   LLM. 5,544 passing at the end, 90% line coverage measured with coverage.py.
2. Safety sweep: the emergency rule has to fire on exactly the right sentences, English and Spanish.
3. Chaos: 30 injected vendor failures (timeouts, dropped carrier). Every one had to end in a spoken
   fallback or a hand-off to a person, never silence. 30/30.
4. Load: 12 calls at once on fake vendors.
5. Real model: scripted callers against Claude. A tuning set (70/70) and a holdout set (14/14) that the
   prompt is never tuned on. Same idea as a test set in ML.
6. Replay: recorded call scripts run through the real model again after a fix.
7. Live calls on real lines.

What I took from it:

- An LLM is not deterministic, so one green run proves little. Run a scenario several times (5/5,
  not 1/1).
- A suite that is at 100% stops finding bugs. 35 hand-written difficult callers found eleven
  repeatable failures in one night that a 32/32 suite had missed.
- Every bug from a real call becomes a test that fails before the fix and passes after.
- Measure the honest version of a metric. "Disclosure delivered" dropped from 100% to 82% when I
  changed it to measure whether the caller actually heard it. The drop was real, so I kept it and fixed
  the causes.
