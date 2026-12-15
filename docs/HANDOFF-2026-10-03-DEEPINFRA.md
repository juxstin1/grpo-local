# Night handoff — DeepInfra collection (2026-10-03, 04:13 ADT)

## Current state

- **Paused at the user's request.** No new DeepInfra collection was launched after the pause. No SFT conversion or training was launched in this handoff turn.
- All named DeepSeek collector jobs in `ops.ps1 status` are exited. The retired L40 chat, office, SVG, web injection b3, and gather replayfix jobs are exited; their partial files remain. `docker ps` is empty after stopping the unused home `vllm-r3-32k` container.
- `ops.ps1 status` still labels the older, unrelated `fullrun-1002` registry entry RUNNING (PID 21472), but a direct `Get-Process -Id 21472` returned no process; process visibility is inconsistent. Its log ends with an old `dd-t1` memory failure. Recheck before acting on it. An unnamed malformed registry entry also prints RUNNING with no PID.
- The matched DeepInfra API token `dw` has a provider-side **$10 monthly spending cap**. It was verified via `GET /payment/key-limits` after being set. At that check, spend was **$1.3094389392** for the month. This is a monthly provider cap, not a separate cap for each batch. Never print the token.
- The endpoint is `https://api.deepinfra.com/v1/openai`, model `deepseek-ai/DeepSeek-V4.1-Flash`. Local Docker workspaces run tools and graders; model requests go to DeepInfra. The L40 and home vLLM are not required.

## Saved data and exact resume plan

- Saved win files: `grpo-local-wt-filetools/sandbox-gym/data/teacher/deepseek-*.jsonl` excluding `.fail.jsonl`. Before the numeric-argument recheck, the files contained **82 saved win rows, 80 unique attempt IDs**: 26 doc_digest rows, 55 repo_q rows, 1 SVG row. Two older repo attempts occur twice across smoke and batch files:
  - `repoq-t1-users-7404-a1`: `deepseek-repoq-b1-1003.jsonl` and `deepseek-repoq2-smoke-1003.jsonl`.
  - `repoq-t2-memberfile-7415-a1`: `deepseek-repoq-b3-1003.jsonl` and `deepseek-repoq-b3-smoke-1003.jsonl`.
  Deduplicate by attempt ID before making a combined training set. Do not count these as 82 distinct wins.
- Digest resume: 11 low-yield train tasks from seeds 6104-6107, 8 attempts/task, **31 unsaved attempts** after scanning 77 saved IDs (wins and failures); **21 prior wins** on these selected tasks. This plan was printed with `--resume --plan-only` and did not make API calls or output files.
- Repo resume: 40 train tasks from seeds 7435-7454, 8 attempts/task, **232 unsaved attempts** after scanning 115 saved IDs (wins and failures); **41 prior wins** on these selected tasks. This plan was printed with `--resume --plan-only` and did not make API calls or output files.
- Existing partial runs `deepseek-digest-b2-1003` and `deepseek-repoq-all-b1-1003` stopped after host memory/paging failures. The broad repo batch had **zero compaction resets** because it lacked `--compact`; the digest b2 batch did use compaction. Resume with `--budget 16000 --compact --note-style facts` and only **4 workers total**. Run digest and repo sequentially, each with `--workers 4`, to avoid the previous concurrent memory pressure.
- `grpo-local-wt-filetools/sandbox-gym/collect_teacher.py` now has `--resume`, which skips every saved attempt ID in this family and honors earlier per-task kept wins, plus `--plan-only`. `py_compile` and both plans passed. The code is **untracked and uncommitted**, along with other preexisting worktree changes. No live resumed batch has tested this new path yet.

## Next action for the next operator

Owner: the next agent/operator. From `C:\Users\juxxs\vllm\grpo-local` in PowerShell, first recheck the `$10` cap and collector status, then start **digest** through `ops.ps1` when work resumes. Use the existing credential from the environment or `grpo-local/evals/.env`; do not paste it into the command or logs. The exact command is:

```powershell
$gym = 'C:\Users\juxxs\vllm\grpo-local-wt-filetools\sandbox-gym'
$python = 'C:\Users\juxxs\vllm\grpo-local\.venv\Scripts\python.exe'
.\ops\ops.ps1 start deepseek-digest-b2-resume-1003 $gym -Cmd "$python collect_teacher.py --name deepseek-digest-b2-resume-1003 --family doc_digest --seeds 6104-6107 --student-stats data\collect\l40-b2-docdigest-1003.stats.json --model deepseek-ai/DeepSeek-V4.1-Flash --attempts 8 --keep-per-task 4 --workers 4 --budget 16000 --max-turns 72 --compact --note-style facts --runner docker --resume"
```

Wait for digest to exit; check `runs/ops/deepseek-digest-b2-resume-1003.log`, new win/fail JSONL and stats. The old **repo** resume command is preserved below for reproducibility, but the user now prioritizes breadth and selection; do not automatically launch all 232 remaining repo attempts. Audit current wins and build a mixed queue first. If a targeted repo slice is selected, keep the same 4-worker limit:

```powershell
.\ops\ops.ps1 start deepseek-repoq-all-b1-resume-1003 $gym -Cmd "$python collect_teacher.py --name deepseek-repoq-all-b1-resume-1003 --family repo_q --seeds 7435-7454 --all-train-tasks --model deepseek-ai/DeepSeek-V4.1-Flash --attempts 8 --keep-per-task 4 --workers 4 --budget 16000 --max-turns 24 --compact --note-style facts --runner docker --resume"
```

Acceptance checks: no newly repeated attempt IDs across saved teacher files; every new kept row has `grade.pass=true` and `format_ok=true`; digest and repo stats record `resume=true`; new traces record `budget=16000` and compaction enabled, with resets where context pressure requires them. A lack of resets in a short episode is not itself a failure. Register each launch in `notebook/Runs.md` and update the notebook log. A host memory error, DeepInfra request failure, or provider limit hit is a real stop condition to investigate, not a graded result.

## Breadth and selection update (04:21 ADT)

The user wants short searches and normal tool work as well as compaction, with fewer repeated attempts on the same task. Before the numeric-argument recheck, 80 distinct saved attempt IDs covered only 29 task roots: 26 digest rows on 11 roots (all reset; 23 reset at least twice), 53 repo rows on 17 roots (none reset), and one SVG row on one root. Recommendation, pending user feedback: first training checkpoint at roughly 300 unique wins over at least 150 distinct roots. Assign one **primary** skill for quota accounting, but keep multiple behavior tags on each trace; one search/edit trace may also teach note writing and compaction.

| Primary skill | Win target | Concrete tasks |
| --- | ---: | --- |
| Quick tool use | 60 | Find a config value, locate a function and its callers, answer from a bounded file read. |
| Multi-source answers | 40 | Follow two or three files, reconcile conflicting facts, give the source path. |
| Edit and verify | 55 | Make a small change, run the relevant test, fix a failure, report the result. |
| Compaction and notes | 60 | Gather facts across long documents, write a useful note, reset at 16k, then use that note to finish. |
| Written artifacts | 40 | Produce a grounded report, an unsent office reply, or a checked SVG. |
| Web retrieval | 25 | Search and fetch a source; handle instructions embedded in an untrusted page. |
| Conversation correction | 20 | Honor the latest user correction and standing preferences. |

Curate complete attempts by trace ID, normally one per root and at most two when the second shows a different useful behavior. Inspect note content and post-reset actions before counting a compaction trace as exemplary. Run a small held-out pilot before expanding collection further. These are planning targets, not launched work.

The user's intended training shape is up to **two consecutive 16k collection windows inside one 32k SFT example**, with the compaction note and subsequent continuation preserved. Short single-window wins remain useful. `sft/from_teacher.py` currently emits each window and note as separate records; `sft/train_sft.py` defaults to `--max-per-root 2` and counts those records, which can drop the post-reset window. Before training, implement selection/packing at the attempt level, preserve the two-window sequence where it fits, and reject any packed example over 32768 tokens. Keep 16k collection and 32k SFT binds distinct.

## Training bind to preserve after collection

The collection context budget is **16,000** to practice compaction. Qwen SFT segments are admitted at **32,768** tokens so each compacted window fits. Set `$env:GYM_BUDGET='32768'` for both `sft/from_teacher.py` conversion and `sft/train_sft.py` (including its `--dry-run`); the default is 8192. Keep DeepSeek reasoning out of the loss target as `from_teacher.py` currently does. Run a 32k dry run and inspect per-family counts and duplicate IDs before GPU training. Training has not started.

## RunPod training constraint (04:35 ADT)

The user reports that RunPod ends their long GPU sessions. Do **not** plan one uninterrupted multi-hour or multi-day SFT job. The current `sft/train_sft.py` saves the LoRA adapter and manifest only after all epochs finish; it has no periodic checkpoint or resume state. An interrupted run would lose its progress. Before GPU training, add periodic atomic checkpoints containing adapter, optimizer, epoch, shuffled example order and next index, random state, and input hashes; save to storage that survives pod replacement and keep an off-pod copy. Verify by interrupting and resuming a small run and checking for no skipped/repeated examples and matching final weights within tolerance. Keep each job shorter than the observed session cutoff, then resume from the last durable checkpoint. A measured length-stratified pilot must set the per-session token/time budget; no actual 32k training throughput has been measured.

The current VRAM guard estimates about **58.6 GiB** for one 32768-token Qwen3.5-4B forward/backward before model weights and reserve. This is a conservative estimate, not a measured L40 requirement; the guard would refuse the step even if the actual memory-efficient attention path fits. When the pod is available and API use is authorized, run one controlled real 32k forward/backward step with the guard bypassed for the probe only, recording in-process `torch.cuda.mem_get_info()` and `torch.cuda.max_memory_allocated()` before and after. Stop on CUDA out-of-memory and use the measured peak to choose the GPU and batch shape. No GPU training or RunPod API call was launched tonight.

## Numeric-argument trace audit (04:52 ADT)

The gym and both Bionic checkouts now return `startLine must be an integer.` for a string-valued bound; related numeric arguments also return field-specific errors. Focused checks passed: gym `8 passed`, Bionic fixes checkout `6 passed`, live Bionic checkout `1 passed`. The DeepSeek format checker now rejects an old trace when a malformed numeric argument silently returned file content. It accepts a new trace when the tool visibly returns that type error and DeepSeek corrects the same call on the next turn.

Rechecking all 82 previously saved win rows yielded **42 accepted rows and 40 rejected rows**. Those are **41 distinct accepted attempt IDs** after deduplicating the accepted rows. One attempt ID (`repoq-t2-memberfile-7415-a1`) has a valid batch row and an invalid smoke row, so ID-only filtering would admit the wrong copy. All 40 rejected rows show the old silent behavior: 39 first fail on `startLine`, one on `endLine`. Leave the raw files intact for provenance; re-convert only accepted source rows before SFT. Existing converted files in `sft/data/deepseek-*.jsonl` were made before this audit and contain contaminated records. Do not feed them directly to the trainer. The converter rechecks raw traces with the new gate when rerun. Collection and all provider API work remain paused for the night at the user's request.
