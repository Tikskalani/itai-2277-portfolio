# ITAI 2277 AI Capstone: course portfolio

Trilok Kalani, Houston Community College, Fall 2026 (AAS in Artificial Intelligence, finishing December 2026)

This repo holds my work from the ITAI 2277 capstone. The whole course was one project: an AI phone
receptionist for small service businesses. It started in week 3 as a proposal called Trade Worker and
ended the semester as Pickwick AI (pickwick.ai), which answers real business phone lines.

Each assignment was done on the live system, so the folders below follow the project from proposal to
final report.

| Folder | Weeks | What is in it |
|---|---|---|
| [01-proposal](01-proposal) | 1-3 | Project proposal deck (PDF) |
| [02-data](02-data) | 4-6 | Data report, the de-identified call dataset, the cleaning and EDA pipeline, figures |
| [03-model](03-model) | 7-10 | Emergency-triage model: report, training and evaluation code, trained models, results |
| [04-prototype](04-prototype) | 11-13 | Integrated prototype report |
| [05-final](05-final) | 14-16 | Final technical report, final presentation, user guide, one-page summary |
| [notes](notes) | all | My notes on the main topics |
| [presentation](presentation) | | 5-slide portfolio presentation (PDF) |
| [RESOURCES.md](RESOURCES.md) | | Docs and tools I used |

## Try it

- Demo phone line: (713) 581-2403. It tells you first that it is automated and that the call is recorded.
  Try asking for a repair visit, or say "I smell gas".
- Owner dashboard with made-up demo data: https://pickwick.ai/try
- Runnable version of the triage model with tests: https://github.com/Tikskalani/pickwick-ai-capstone

The model code in `03-model/pipeline` is the course submission as handed in. It imports the safety rule
from the product's private codebase, so it won't run on its own from this repo. If you want to install
and run the model, use the pickwick-ai-capstone repo above. It has a simpler public version of the rule,
the same data, a small web page and 27 tests.

## Results in short

- Dataset: 100 call folders, 85 real calls kept (70 of them were my own test calls), 389 agent replies.
- Triage model: on a 92-sentence challenge set the keyword rule caught 60.5% of emergencies. Rule OR
  model caught 95.3%, but precision fell from 83.9% to 63.1% and it still missed 2. Because of that it
  is not in production yet. The plan is to run it in shadow mode first.
- Prototype: median reply time about 1.1 seconds on production calls. About 11% of replies went over
  the 2-second limit in September and October.
- Testing: 5,544 automated tests passing, 90% line coverage, 70/70 scenarios against the real language
  model plus 14/14 held out.

## Privacy

No call recordings, transcripts, caller names or caller phone numbers are in this repo. The dataset is
reduced to counts, timings and labels, and call ids are salted hashes. The hazard sentences used for
the model are made up (synthetic). The names of the two pilot businesses are removed from the public
copies of the reports.

## How I built it

I built the product with AI coding assistants (Claude Code). I set the requirements, made the product
and safety decisions, made and listened to the test calls, and approved every release. The final
report (section 10.2) explains how the work was split.

Contact: tikskalani@gmail.com, linkedin.com/in/trilokkalani
