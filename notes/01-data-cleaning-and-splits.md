# Data collection and cleaning

What I learned building the week 4-6 dataset from the product's own call logs.

**Know what your data actually is.** 85 real calls sounded fine until I counted who made them: 70
were my own test calls. So the dataset describes the system under test more than real customers. I
kept that caveat in every later report instead of hiding it.

**Split by group, not by row.** A call has many turns. If turns from the same call land in both
train and test, the model gets to see part of the test conversation during training and the score
looks better than it really is (leakage). Both of my splits are by call. I kept a random split and a
time-based one (train on older calls, test on the newest), because the time split is closer to how a
model is used for real.

**Report missing values, don't quietly fill them.** Cost was missing on 51% of calls. Filling it
with a mean would have made the cost numbers look more certain than they were.

**Log every exclusion.** 14 synthetic demo calls and 1 call during a provider outage were dropped,
each with a reason in `cleaning_log.csv`. Someone else should be able to rebuild the same table.

**De-identify before anything leaves the machine.** No audio, names, numbers, addresses or text. Call
ids are salted hashes. The caller's number becomes `owner_test` or `other`.

Things to read again: pandas groupby, scikit-learn `GroupShuffleSplit` / `GroupKFold`.
