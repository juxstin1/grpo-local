# Hosted teacher selection for SFT traces — 2026-10-03

Owner: Codex. Student: `Qwen/Qwen3.5-4B`. Teacher requests use DeepInfra's
`https://api.deepinfra.com/v1/openai`; local Docker runs the Bionic tool sandbox
and graders. The new key is in ignored `grpo-local/evals/.env`. The provider's key-limits endpoint reports no
configured monthly limit for this key, so each pilot has a fixed task
count and a local estimated-cost stop. No key value is in the run commands.

## Candidates and costs

Prices are USD per million input/output tokens from the [DeepInfra model
catalog](https://deepinfra.com/models), checked 2026-10-03. Discounts in the
catalog are included. These are hosted request prices; no local GPU is needed
for the teacher. Weight licenses below are from the publishers' Hugging Face
model cards and do not describe DeepInfra's API terms.

| Model | Input / output | Weight license | Repo | Edit | Digest | Office |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `XiaomiMiMo/MiMo-V2.6-Flash` | $0.14 / $0.28 | Not confirmed: model API returned 401 | 0 | 1 | 0 | 0 |
| `MiniMaxAI/MiniMax-M3` | $0.28 / $1.10 | Custom (`other` in model card) | 1 | 0 | 0 | 0 |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning` | $0.06 / $0.16 | Not confirmed: model API returned 401 | 0 | 0 | 0 | 0 |
| [`openai/gpt-oss-120b`](https://huggingface.co/openai/gpt-oss-120b) | $0.037 / $0.17 | Apache 2.0 | 1 | 0 | 0 | 0 |
| [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) | $0.075 / $0.25 | MIT | 1 | 1 | 1 | 0 |
| [`deepseek-ai/DeepSeek-V4-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | $0.09 / $0.18 | MIT | 1 | 1 | 0 | 1 |
| [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) | $0.06 / $0.18 | MIT | 1 | 1 | 1 | 0 |
| [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | $0.14 / $0.42 | MIT | 1 | 0 | 0 | 0 |

The four right columns are **kept wins out of one matched task per family**,
not pass-rate estimates. A kept win has `grade.pass=true`, `format_ok=true`,
no execution error, and a complete trace. The repo sample is seed 7455,
edit 9200, digest 6120, and office 6083. The first repo `gpt-oss-120b` smoke
is stored separately from the seven-model report.

## Everyday user workflows

`file_work` now generates six independent, seeded tasks per world: create a
plain-text decision note, create a Markdown decision document, remove one exact
line while preserving every other line, add a missing confirmed owner to a
saved summary, and two variants that ask which of two summaries to edit when
the request has no unique target. The grader checks the saved workspace files
or, for an ambiguous case, that no file changed and the final response asks
about both choices. Train seed 8301 screened the eight models on the first five
tasks. MiMo, MiniMax, GLM, DeepSeek V4, and DeepSeek V4-Flash-0731 each kept
four of five; V4-Flash-0731 had the lowest estimated cost among those tied.
The clarification grader initially rejected final questions without an
`ANSWER:` prefix and explicit clarification requests without `?`. The raw
pilot is unchanged; the corrected regrade in
`runs/pilots/pilot-clarify-one-1003-regrade.json` found six of eight valid
ask-first episodes. The other two changed a file. Nine focused file-work tests
pass under the corrected grader. Clarification has its own matched teacher
comparison before larger collection.

A tool error followed by a successful correction is a separate curation tag.
An HTTP 429 retry occurs outside the model's conversation and is not a
trainable retry example. Likewise, a Docker permission error is an environment
failure, not a desirable teacher action. Only graded traces with a genuine
visible tool mistake, corrected action, and saved result qualify for that tag.

The `pptx_make` family now uses Bionic's typed `office_document` schema and
OfficeCLI v1.0.153, the same version pinned by Bionic. The Linux binary is
SHA-256 verified before use and runs in the gym's no-network Docker container.
OfficeCLI is Apache 2.0 and has no per-document charge. A Python library such
as `python-pptx` is another option, but it would teach a different tool
interface from Bionic; the OfficeCLI mirror is the chosen runtime. A live
Docker smoke created, edited, viewed and validated a three-slide `.pptx`, and
the package/content grader verified slide count, titles and confirmed facts.
The first hosted teacher pilot `pilot-pptx-smoke-1003` kept 1/1 on train
seed 8401 with DeepSeek V4-Flash-0731. Its real `deck.pptx` was reopened
and graded after the run: 11,734 bytes, three slides, confirmed facts in the
requested slides, no superseded budget. The trace has 27 turns, three context
resets, visible Office tool errors followed by corrections, and final
validation. It converted to seven Qwen SFT segments; the trainer dry run kept
all seven (2,639 completion tokens, maximum segment 14,456 tokens). This is a
successful tool and grader smoke, not enough evidence to rank PowerPoint
teacher candidates. A Markdown slide outline does not count as a PowerPoint win.

## Selection rule

1. Compare models on the same generated train tasks. Sealed holdout seeds are
   refused by `collect_teacher.py`. No held-out item is used as a prompt hint.
2. Rank by kept wins per scored task. A provider HTTP error is an unscored
   attempt and forces a rerun; it is never a graded loss. Inspect format
   rejection reasons before blaming the model.
3. For `doc_digest`, inspect the note text and actions after each reset. Count
   a compaction example only if its note preserves the needed facts and the
   continuation completes the document. Compare token cost per kept win on
   eligible traces. Use one selected teacher model per family in the final
   training manifest; retain the `teacher_model` field on every record.
4. Use one win per root by default; allow a second only for a distinct tool or
   compaction behavior. Deduplicate by `(teacher_model, trace_id)` and reject
   old traces that silently accepted string-valued numeric tool arguments.

Matched finalist jobs are listed in `grpo-local/notebook/Runs.md`. Reports live
at `grpo-local/runs/pilots/*.json`; raw wins and failures are separate JSONL
files under `grpo-local-wt-filetools/sandbox-gym/data/teacher/`. Each report
records task IDs, kept/passed/format-rejected/error counts, tokens, and an
estimated USD cost from the catalog. The ten-task matched repo finalist report is complete: DeepSeek
V4-Flash-0731 kept 10/10, GLM-5.3-Flash 8/10, DeepSeek V4.1-Flash 7/10,
and gpt-oss-120b 5/10; all four rows had zero execution errors. DeepSeek
V4-Flash-0731 also had the lowest estimated cost per kept win in that report
($0.0146 / 10). It is the selected `repo_q` teacher for the next batch.
The retry-aware follow-up began edit, but one GLM attempt ended in HTTP 429
after three short retries. The scored GLM edit attempts kept 6 of 8, with one
request error unscored; remaining edit/digest/office/web/SVG/chat comparisons
must be relaunched under fresh output names. Hosted retries now use four
bounded waits of 5, 15, 30, and 60 seconds.

The first digest wins were inspected after their resets. GLM's three notes
progressively preserved 1, 3, then all 5 required confirmed facts; DeepSeek
V4-Flash-0731's two notes preserved 2 then 4, with an instruction to continue
reading for the fifth. Both explicitly labeled decoys to avoid and completed
the graded task. This is one task of qualitative evidence, not a final choice.

`sft/from_teacher.py` has verified one `gpt-oss-120b` repo win and one each of
the GLM and DeepSeek digest wins at `GYM_BUDGET=32768`. It strips teacher
reasoning from the Qwen loss target and keeps teacher identity. The current converter emits windows and notes as separate SFT rows, with
segment indexes/counts. The trainer now caps complete teacher episodes per
root and fails if one task bucket contains multiple teacher models, so it
cannot silently drop the later save/validation segments. Packing up to two
consecutive 16k collection windows into one 32k training example remains
unfinished. Collection can continue; GPU training must wait for that packing
check and a resumable trainer checkpoint.

`file_work` conversions now use `file_work_artifact` for text, Markdown,
line removal, and summary correction, and `file_work_clarify` for ask-first
tasks. This lets the matched clarification winner differ from the artifact
teacher without mixing models inside either SFT bucket. The already selected
four artifact wins were reconverted to
`sft/data/pilot-filework-1003-dsv40731-v2.jsonl`; use that file instead of
the earlier unsplit conversion. The incremental converter at
`ops/teacher_farm_convert_1003.py` admits completed farm stages only after
their bucket's teacher is selected and keeps all segments of each episode.

## Active farm and count contract

At 19:42 ADT, `teacher-farm-1003` started as a detached local ops job. It has
one collector worker, fresh unsealed train seeds, model-separated raw outputs,
and a $5 **estimated** DeepInfra cost stop between chunks. The finite plan is
up to 399 scored attempts: 100 repository answers and 160 file artifacts from
V4-Flash-0731, 30 matched clarification attempts plus up to 20 from its
winner, 15 matched PowerPoint attempts plus up to 20 from its winner, and 24
matched document-digest attempts plus up to 30 from its winner. A request or
execution error stops the coordinator after its current chunk; such an attempt
is never a graded model loss. Each stage writes `data/teacher/farm-1003-*`
and a row in `runs/pilots/teacher-farm-1003.json` before advancing. The
`runs/ops/teacher-farm-1003.log` file is the live log.

Counts must distinguish collector rows from distinct episodes and rendered
segments. At farm launch, the local Qwen collector held 800 saved pass rows,
including 774 distinct attempt IDs over 417 task roots. Hosted teacher files
held 168 saved win rows before the farm; some repeat an attempt ID across
smokes and reruns, and only 128 passed the latest strict format gate. The SFT
folder held 1,813 rendered rows across multiple conversions, not 1,813
distinct tasks. No count here approaches 30,000 verified training episodes.
The first farm stage, repo seeds 7461–7470, completed 19/20 kept with zero
execution errors at $0.016168 estimated cost. Its 19 Qwen-rendered rows plus
the earlier selected repo, artifact-file, and PowerPoint episodes passed a
40-row trainer dry run at `GYM_BUDGET=32768`: 11,600 completion tokens and a
14,456-token longest segment. No GPU training was launched.

`web_q` is an additional source-backed research set: 20 train article byline
questions over a frozen local web corpus, with Bionic `web_search` and
`fetch_url` calls required before an exact author and source URL answer can
pass. This exercises search, page opening, and citation; it does not fetch the
live internet during an episode. Five disjoint article URLs are sealed in
`data/holdout/smoke_web_q_11901-11905.json`; the teacher collector refused
holdout seed 11901. The eight-model, four-question matched screen and
16-question winner expansion are queued in `teacher-webq-queue-1003` after the
main farm exits, avoiding concurrent requests after earlier HTTP 429s.
