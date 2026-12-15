# Additional runnable SFT task sets — 2026-10-03

Owner: Codex. Student: `Qwen/Qwen3.5-4B`. Input: the ignored DeepInfra key
already configured for `collect_teacher.py`, the existing generated train
workspaces, and the Bionic-compatible Docker tool runner. No GPU training is
part of this queue.

The existing harness already grades four more user workflows. Each screen
uses the same tasks for every model, one attempt per task, one collector worker,
and separate raw trace files. Fresh screen and expansion seeds passed
`collect_teacher.py --plan-only` on 2026-10-03. Reserved holdout seeds are
excluded. A win requires the saved artifact to pass its end-state grader,
valid tool-call format, no request/execution error, and a complete trace.

| Set and concrete task | Graded artifact | Screen: models × tasks | Expand winner | Minimum screen wins |
| --- | --- | ---: | ---: | ---: |
| `doc_make`: read project notes and CSV, write a 3-section Markdown report or a 4/6-section PDF; hardest tier includes a numeric total | `report.md` / parsed `report.pdf`, headings, confirmed facts, table total, no stale facts | 3 × 6, seeds 5030–5031 | 12 tasks, 5032–5035 | 3/6 |
| `office_draft`: draft a reply about a demo, invoice, or delivery from the current files without claiming it was sent | unsent `drafts/reply.md`, current details, no stale assertions | 3 × 3, seeds 6084–6086 | 12 tasks, 6087–6098 | 2/3 |
| `gather_produce`: answer two to four repository questions and save a cited findings file | `FINDINGS.md`, each `## Q` answer and matching evidence path | 3 × 4, seeds 7520–7521 | 8 tasks, 7522–7525 | 2/4 |
| `svg_make`: create a badge, two-step flow, or three-bar card from a brief | `artifacts/design.svg`, XML elements, labels, colors, no active/external content | 4 × 3, seeds 7084–7086 | 12 tasks, 7087–7098 | 2/3 |

The document, gather, office, and SVG sealed holdout ranges are respectively
9401–9405, 9501–9505, 9801–9805, and 9701–9705. Their `.json` and `.sha256`
files are under `sandbox-gym/data/holdout`. The SVG grader checks structure and
content; it does not rank visual taste. `gather_produce` had low earlier yield,
so its expansion requires at least two wins in the four-task matched screen.

## Model choice and cost

The hosted candidates are `zai-org/GLM-5.3-Flash` (MIT weights, $0.075/$0.25
per million input/output tokens), `deepseek-ai/DeepSeek-V4-Flash` (MIT weights,
$0.09/$0.18), and `deepseek-ai/DeepSeek-V4-Flash-0731` (MIT weights,
$0.06/$0.18). The SVG screen also includes
`deepseek-ai/DeepSeek-V4.1-Flash` (MIT weights, $0.14/$0.42) because its prior
one-task SVG smoke passed. These are DeepInfra hosted prices recorded in
`TEACHER-SELECTION-2026-10-03.md`; API terms are separate from weight licenses.
All run through the same tool-capable hosted API and local Docker grader.

The provisional choice for documents and repository findings is V4-Flash-0731:
it won the ten-task repository comparison at lower estimated cost than GLM.
For reply drafts, V4-Flash is the provisional choice because it alone passed
the previous eight-model one-task office screen. For SVG, V4.1-Flash has one
successful smoke but higher token prices. These are starting hypotheses, not
final family selections. The queue chooses the model with most kept wins on
the matched screen, then lowest estimated cost per kept win. A model below the
minimum wins cannot trigger expansion. Only that family's selected teacher
is converted into its Qwen SFT bucket.

## Queue and acceptance

`ops/teacher_more_queue_1003.py` waits for `teacher-webq-queue-1003` to exit
before making API calls. It runs at most 51 matched-screen attempts and 44
winner-expansion attempts, one worker, with a $2 estimated cost guard and
separate immutable output names. A provider or execution error stops the
queue; it is never counted as a model failure. After each eligible expansion,
the queue converts complete winner episodes, retaining teacher identity and
all segments. The final Qwen trainer dry run must accept the selected files
at `GYM_BUDGET=32768`. Reports live in
`runs/pilots/teacher-more-queue-1003.json`, raw traces in
`sandbox-gym/data/teacher/pilot-more-1003-*` and `more-1003-*`, and the
detached log in `runs/ops/teacher-more-queue-1003.log`.

The queue started at 20:27 ADT as detached PID 25468. Its first report says
`waiting for teacher-webq-queue-1003`; it has made zero additional provider
requests. The active main farm had 193 kept of 200 completed attempts at that
check.

No external input is required. Next action after the active farm and web
queue: inspect `teacher-more-queue-1003.json` for each screen's kept/error
counts, selected model, expansion wins, and SFT dry-run status. A complete
queue with zero provider errors and a passing dry run is the acceptance gate;
individual families may be skipped if no teacher meets their threshold.

Further possible generators, not yet runnable, are spreadsheet creation/edit
with XLSX cell-value grading, exact PDF revision with a preserved original,
and multi-file summary correction with an ambiguous-target clarification.
They require new task specs and graders before any collection claim.
