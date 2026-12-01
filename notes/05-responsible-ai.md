# Responsible AI and privacy

Choices made on the project, and what each one cost:

- **Say it's AI.** Every call starts by saying it is an automated assistant and that the call is
  recorded. Makes calls a few seconds longer.
- **Consent to recording.** If the caller says not to record, recording stops and what was kept is
  deleted.
- **Life safety isn't left to a model.** A fixed rule handles gas, CO, smoke and fire before the model
  is asked. The rule can only raise urgency.
- **A person decides.** Bookings wait for a person by default; emergencies always do. The agent may
  not promise prices or policies the business hasn't set.
- **Data minimisation.** Each call is encrypted (AES-256-GCM) when it ends and deleted after 90 days by
  default. The overnight audit reads a redacted copy.
- **Know what you can't do.** No healthcare callers, because there is no HIPAA business associate
  agreement in place. That turns away a market.
- **Course data.** Nothing submitted for class has transcripts, recordings or real caller numbers;
  only counts, timings and labels.
- **Fairness and access.** Spanish as a full second language, and keypad entry when speech recognition
  fails. Loud rooms are still a known weakness.
