# Evaluating a classifier when one mistake is worse than the other

From the week 7-10 emergency-triage model (gas, carbon monoxide, smoke and fire in caller sentences).

**Accuracy is the wrong number here.** Missing a gas leak is much worse than asking one extra safety
question. So I picked recall as the main metric and set the decision threshold on the validation
set to keep recall at 95%, then looked at what that cost in precision.

**Results on the 92-sentence challenge set (43 emergencies):**

| | Recall | Precision |
|---|---|---|
| Keyword rule (live) | 60.5% (26/43) | 83.9% |
| Rule OR model | 95.3% (41/43) | 63.1% |

**Confidence intervals matter on small sets.** The 95% bootstrap CI on the hybrid's recall was 88% to
100%. With 43 positives one sentence moves recall by more than 2 points.

**McNemar's test** compares two classifiers on the same examples, using only the cases where they
disagree. Rule vs hybrid gave p = 0.61, so overall accuracy was not significantly different. The model
gained recall and paid for it in false alarms. That's the trade I wanted, but the test makes it honest.

**Keep a challenge set you only use once.** I wrote new phrasings (for example "the whole hallway reeks
like a gas station") and only scored them at the end, after the model and threshold were fixed.

**A good score is not a safety case.** The final system still missed "My daughter can't breathe and the
heater has been on all night". So the model is not in production. It will run in shadow mode first,
logging its verdict next to the rule's without changing what callers hear.

**Order the decision so the model can only add caution.** If the rule fires it is an emergency. If
only the model fires, the agent asks one safety question. The model can never downgrade something the
rule caught.

Models tried: TF-IDF with logistic regression, linear SVM and naive Bayes; multilingual MiniLM
sentence embeddings with logistic regression; an average of the two kinds (65 configurations in
`03-model/results/experiments.csv`).
