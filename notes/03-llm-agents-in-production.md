# LLM voice agents in production

**Latency budget.** People notice a pause over about a second. The target was a reply starting within
1,200 ms of the caller stopping, never over 2,000 ms. Each turn is timed stage by stage: end-of-turn
detection, the model's first token, text to speech. The median was met (about 1.1 s). About 11% of
replies in Sep-Oct went over 2 s, and most of that delay was in deciding the caller had finished
talking, not in the model.

Things that helped: a small fast model (Claude Haiku 4.5), starting the reply on a provisional end of
turn, streaming the reply sentence by sentence into the voice, and pre-recorded audio for fixed lines.

**Prompt vs code.** When the model was told to read a phone number back, it left it out about one
time in three. So anything that has to happen on every call is code: the recording notice, the 911
line for a named hazard, number read-backs, the approval gate before a booking. In week 14, one bug
was fixed one time in three by changing the prompt and five times in five by changing code.

**A person approves.** The agent can propose a booking but it doesn't confirm it. The owner gets a
push notification and approves in the dashboard.

**Keep providers swappable.** Speech-to-text, the LLM and the voice each sit behind an interface
chosen in configuration, so a local model could replace a cloud one later without a rewrite.

**Cost.** Median about $0.053 per call at list prices; the voice was the biggest part.
