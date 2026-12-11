# Public task sources that fit the local SFT harness — 2026-10-03

Owner: Codex. Input already available: Bionic-style `read_file_lines`,
`search_file_line`, `replace_file`, `web_search`, `fetch_url`, and
`office_document` in the local Docker gym; DeepInfra key in the ignored env.
No source below is an accepted SFT trace merely because it publishes a task.
An accepted trace still needs a complete teacher episode, a saved result,
mechanical grade, format check, and a model label.

## Ranked import candidates

| Priority | Public source and terms | Exact harness mapping | Work before paid collection |
| --- | --- | --- | --- |
| 1 | [Markdown Edit LLM Benchmark](https://github.com/researchtech-inc/markdown-edit-llm-benchmark), MIT; 11 fixtures under `simple`, `medium`, `complex`, `hard` | Mount `{name}.initial.md` as `document.md`, give `{name}.changes.md` as the user request, let `replace_file` save `document.md`, compare against `{name}.final.md` while rejecting unrelated files. The reviewed `basic_report` fixture adds a table, changes numbers, and preserves existing sections. | Snapshot the 33 fixture files and license at a pinned commit, audit every initial/final/instruction triplet, seal at least two fixture IDs, and register a new `md_edit_external` family. Smallest directly usable adapter. |
| 2 | [HotpotQA](https://hotpotqa.github.io/) / [official format](https://github.com/hotpotqa/hotpot/blob/master/README.md), CC BY-SA 4.0 data; question, answer, context paragraphs, and sentence-level supporting facts | Mount each paragraph as a source file, require `read_file_lines` or `search_file_line` on both supporting titles, then grade the normalized answer and evidence paths. This becomes a natural two-source `gather_produce`/`mhqa_t` variant. | Download a frozen train slice (official train file is about 535 MB; distractor dev about 44 MB), deduplicate by source titles, reserve source-disjoint holdout items, and add the task adapter. Retain attribution/share-alike notices with redistributed data. |
| 3 | [FinQA](https://github.com/czyssrs/FinQA), MIT repository license; historical report text, table, question, numeric result, and gold supporting indices | Mount `report.md` plus `table.csv`; require file reads and save `findings.md` with a result and cited row/paragraph. Grade the numeric result with the task's units and the evidence reference. | The official train JSON was reachable on 2026-10-03: 78,216,616 bytes, 6,251 rows; first example contains a table and numeric `exe_ans`. Select a small audited slice, freeze by report/company-year rather than QA row, and check the underlying report text's attribution before copying excerpts. No model runtime change. |
| 4 | [FineEdit / InstrEditBench](https://huggingface.co/datasets/YimingZeng/FineEdit_bench), dataset card CC BY 4.0; viewer currently shows about 28,000 rows with `context`, `edit_request`, `edit_content`, `diff`, `g_score` | Save `context` as one workspace file, ask for the edit, and compare the saved file to a cleaned reference `edit_content`. This could greatly expand precise edit tasks using the same file tools. | **Audit before import.** Preview rows include code fences added to the reference and many source-code edits rather than document edits. Strip only verified wrapper fences, check that the supplied diff really maps context to target, sample failures by domain, deduplicate near-identical contexts, and confirm terms of source snippets. The 28,000 rows are not 28,000 graded traces. |
| 5 | [QASPER](https://huggingface.co/datasets/allenai/qasper), CC BY 4.0; 5,049 questions over 1,585 research papers with full text and evidence | Split a paper into section files; ask a question, require cited source sections, and save a short answer. | Free-form answer F1 is less decisive than an exact end-state grader. Start with answerable yes/no or unambiguous extractive examples and manually audit 20 references. |

## Later, after an XLSX grader

[SpreadsheetBench](https://github.com/EnvCommons/SpreadsheetBench) publishes
about 904 forum-derived workbook tasks under CC BY-SA 4.0, with `.xlsx` inputs
and expected cell values. The gym's `office_document` already accepts `.xlsx`,
but the benchmark's original contract executes a Python solution against
multiple input workbooks. An OfficeCLI task variant needs a new cell-value
grader and a reviewed subset of instructions; importing all tasks as-is would
change what is being measured. Dataset access has no listed fee; teacher calls
are billed by DeepInfra tokens, and local Docker runs the file checks without
a GPU.

[OfficeBench](https://github.com/zlwang-cs/OfficeBench) spans application
transitions, so its native runtime is not a direct Bionic tool mapping.
[OfficeQA](https://github.com/databricks/officeqa) has numerical questions over
financial PDFs, but its question/answer files are gated on Hugging Face and
the current gym has no PDF-reading tool. Neither is in the immediate import
queue.

## Recommended first slice and acceptance

1. Import the **11 Markdown fixtures** at a pinned commit into a separate
   source folder with the MIT license and source URL. Register one family and
   hold out two fixture IDs. Acceptance: all triplets parse, the pristine file
   fails the edit grade, the reference final file passes, and a one-item hosted
   smoke saves a real `document.md` with zero request errors.
2. Import **20 HotpotQA train items** next, with five source-disjoint holdouts.
   Acceptance: both gold source files are present, answer and evidence grade
   mechanically, held-out IDs are refused by the teacher collector, and the
   selected model wins at least 3/5 on a matched screen before expansion.
3. Trial **10 FinQA rows** after that. Acceptance: the exact dataset result
   parses with its unit, at least two evidence locations are visible to the
   model, and manually recomputing a three-row sample agrees with `exe_ans`.

No additional key or user input is needed. The next command after importing
each source is `collect_teacher.py --plan-only` for its fresh train IDs; a
one-item scored smoke precedes a batch. Keep these source families separate
in the Qwen SFT manifest so one selected teacher can own each task set.

## Current integration receipt, 22:12 ADT

The Markdown fixture source is now pinned to upstream commit
`5191602145de60fbb58920266890f75849d2dceb` and snapshotted in
`sandbox-gym/fixtures/mdedit/` with its MIT license, source URL, per-file
SHA-256s, and 11 initial/change/final triplets (739,603 total source bytes).
`md_edit_external` maps seeds 12000–12008 to nine train tasks and 12009–12010
to two sealed holdouts. Two focused tests pass across all 11 references:
original files fail the requested edit, exact final files pass, altered
instructions fail, and a trace needs both file reads and a saved replacement.
The teacher collector preflight lists nine train tasks and refuses holdout
seed 12009. The queued hosted smoke, three-model matched screen, winner
expansion, conversion, and dry run are in
`runs/pilots/teacher-mdedit-queue-1003.json`; at 22:11 it was waiting behind
the active four-family artifact queue. This is a runnable new family, with
zero hosted Markdown episodes collected yet.

At 22:17, an independent smoke on seed 12000 **kept 1/1** with
`deepseek-ai/DeepSeek-V4-Flash-0731`, zero request errors and valid tool format.
Its five-turn trace read both source files, saved `document.md` with
`replace_file`, read it back, and produced the exact 3,273-byte reference
document. It converted to one Qwen SFT record; the 32k trainer dry run passed
(1,159 completion tokens, 6,225 total tokens). The first artifact queue had
stopped on GLM HTTP 429; the resumed two-model artifact queue is
`teacher-more-queue-r3-1003.json`. A separate Markdown screen/expansion queue
now waits for it at `teacher-mdedit-queue-r2-1003.json`.

Separately, the restarted existing `web_q` source set completed a two-model
matched screen: DeepSeek V4-Flash and V4-Flash-0731 each kept 4/4, with zero
execution errors. V4-Flash-0731 had lower estimated cost ($0.002887 versus
$0.004239) and kept 15/16 fresh expansion tasks. The 19 selected complete
episodes converted to 19 Qwen SFT records; the trainer dry run passed at a
32,768-token budget (4,311 completion tokens, maximum 5,137-token record).

## Hugging Face HotpotQA integration, 23:10 ADT

`sandbox-gym/import_hotpotqa.py` downloaded a frozen 35-row slice from the
[Hugging Face HotpotQA dataset](https://huggingface.co/datasets/hotpotqa/hotpot_qa)
using its [rows endpoint](https://huggingface.co/docs/dataset-viewer/rows).
The Hub revision checked before and after download was
`1908d6afbbead072334abe2965f91bd2709910ab`; the local snapshot SHA-256 is
`6744f94f54dfb2bf1396ea35a19f1468a48d4ad9f786cd93b2a50b20c5c5b982`.
The source is CC BY-SA 4.0 and `fixtures/hotpotqa/NOTICE.md` retains attribution.
The 30 train tasks and five sealed holdouts use 350 distinct article titles,
with no title crossing the split. This is 35 downloaded questions, **zero new
HotpotQA teacher traces** until the queued hosted smoke runs.

`hotpotqa_external` presents ten article files plus an index per question.
The grader needs the normalized exact answer and tool reads of every gold
supporting article path, so a guessed answer cannot pass. Two focused tests
pass, all 30 train task IDs appear in collector preflight, and seed 12130 is
refused as a sealed holdout. The sequential queue
`runs/pilots/teacher-hotpot-queue-1003.json` waits for Markdown work, then
runs one DeepSeek-V4-Flash-0731 smoke, a five-question matched screen against
DeepSeek-V4-Flash, and up to 20 fresh selected-teacher tasks. Minimum screen
acceptance is 3/5 with zero request errors. Both model weights are MIT;
DeepInfra charges per hosted input/output token. The choice is highest kept
count, then lower estimated cost per kept win. No local GPU job is part of
this queue, and it has a $2 estimated stop guard between stages.

## Newly released 2026 task sets, researched 23:24 ADT

This is a research shortlist. None of these four sets has been imported or
turned into a teacher trace. The agents checked publisher repositories, dataset
cards, licenses, and task manifests; release dates are paper or repository
dates, not proof that every task maps directly to this gym.

| Source | 2026 date; published size; terms | Bionic fit and remaining work |
| --- | --- | --- |
| [OfficeEditBench](https://github.com/Aniriswu/OfficeEditBench) | September 28; 170 tasks: 50 easy, 70 medium, 50 hard. [CC BY 4.0 benchmark materials](https://github.com/Aniriswu/OfficeEditBench/blob/main/LICENSE.txt); embedded source records retain their own terms. | **First choice for native Office edits.** Easy: 20 XLSX, 20 PPTX, 10 DOCX. Mount `instruction.md` and `input/`, expose `office_document`, require an `edited` file in the original format, and run the official Python verifier. A new adapter and a three-format smoke remain unfinished. |
| [Explicit Edit Benchmark](https://github.com/alexshpunt/explicit-edit-benchmark) | September 11 repository; 226 byte-exact text edits. MIT repository; [CC BY 4.0 results dataset](https://huggingface.co/datasets/alexshpunt/explicit-edit-benchmark). | **Fastest file-edit adapter.** Render its fixture workspace into Bionic files, grade complete final bytes plus untouched files. Its original Node 24/Bubblewrap runner targets Linux, so use the fixtures and a Windows-native adapter, not that runner. |
| [Microsoft DELEGATE52](https://huggingface.co/datasets/microsoft/delegate52) | April 6 dataset; 234 environments and 1,629 correlated reversible edit pairs. CDLA Permissive 2.0 dataset. | **Broader saved-file edits.** Self-contained seed/target files include Markdown, text, CSV, JSON, calendars and other formats. Import by environment and hold out whole source IDs; confirm each per-source redistribution flag and run its domain evaluator or a justified exact-state grader. |
| [Zapier AutomationBench](https://github.com/zapier/AutomationBench) | April 20 release; 200 simple and 600 business workflows. [MIT tasks/mock data](https://github.com/zapier/AutomationBench/blob/main/LICENSE); third-party API shapes retain their own ownership. | **Best everyday assistant source.** Simulated email, calendar, CRM and project tools need either a faithful tool adapter or an explicitly labelled JSON-file adaptation. Audit prompt-complete final-state checks first: the upstream standup and Asana examples omit requested fields in their assertions. |

OfficeEditBench is the latest and best match to the requested PowerPoint,
document, spreadsheet, and save/preservation traces. The first bounded smoke is
`E2-001_order_date` (XLSX), `E2-025_action_wording` (PPTX), and
`E2-048_doc_048_action` (DOCX). Give the teacher only `instruction.md` and
`input/`; keep `task.json` and reference files evaluator-side. For each task,
run `python easy/verify_task.py TASK_ID submissions/TASK_ID` on its saved
`edited.xlsx`, `edited.pptx`, or `edited.docx`. Acceptance: all three outputs
are editable/readable, the official verifier exits zero, non-target content is
preserved, tool calls and model name are logged, and Qwen SFT conversion passes
the existing format dry run. If OfficeCLI changes unrelated formatting, fix the
adapter or choose a compatible subset before any batch. Owner: Codex. Input:
the public benchmark files and the configured local gym/provider key. No user
input or GPU is required for this smoke. DeepInfra charges per token.

The eight hard OfficeEditBench clarification tasks (`OBW4-005`, `010`, `015`,
`020`, `026`, `032`, `038`, `044`) are later work. They grade a read-only first
question and fixed operator reply, but each shared workspace includes very
large Office files. Run a capability/time smoke before teacher calls. The
published counts above are tasks, **not accepted SFT traces**.
