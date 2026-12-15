# SFT and terminal-task handoff — 2026-10-04 01:07 ADT

The user stopped this operator's work and asked for this handoff. **Do not
launch local training or another collection job as part of this handoff.** The
user will train on a pod. No SFT GPU training was launched in this session.

## Checkouts and working tree

- Workspace: `C:\Users\juxxs\vllm` (Windows PowerShell; no WSL).
- Main checkout: `grpo-local`, branch `wip/2026-10-02-gyms`, HEAD `bcb40b8`.
- File-tools worktree: `grpo-local-wt-filetools`, branch `feat/bionic-file-tools`,
  HEAD `2a0d1f2`.
- Both trees have pre-existing and new uncommitted work. Do not reset, clean,
  or commit the whole tree. See `git status --short` in each checkout first.
- DeepInfra key is in ignored `grpo-local/evals/.env`; never print or copy it.

## Counts: what “700 traces” means

At the last live count, `grpo-local-wt-filetools/sandbox-gym/data/teacher` had
**799 raw hosted-teacher rows**: 543 saved-win rows and 256 failure rows.
Deduplicating by `(teacher model, attempt ID)` gave **537 distinct saved wins**,
**248 distinct failures**, and **775 distinct attempts in the union**; 10 IDs
occurred in both win and failure files. Failed attempts are not SFT targets.

The current strictly selected hosted-teacher manifest
`grpo-local/runs/pilots/teacher-farm-1003-sft.json` contains **276 episodes**
(93 `repo_q`, 160 file-artifact, 23 clarification), all with **zero compaction
resets**. `sft/audit_goals.py` found the exact regenerated goal and valid
segment mapping in 276/276. It separately reported missing task-spec and
fixture hashes for all 276 and missing output-artifact hashes for 160 applicable
episodes. These metadata gaps were not silently filled in.

Completed local Qwen sandbox bundles were separately read-only audited:
38 bundles, 668 kept episodes / 690 physical win rows, **666 distinct attempt
IDs**. Only seven saved compacted-win rows, representing five distinct attempt
IDs, were found there. The older r3 adapter **already trained on 700 natural
wins**; that historical 700 is not 700 new hosted-teacher examples. Earlier
project notes also recorded 168 hosted wins before the newer farm, of which 128
passed the then-current format gate; that likely explains the remembered ~140.

## Compaction and goal signal now present

- `grpo-local-wt-filetools/sft/pack_teacher.py` groups ordered teacher segments
  into logical examples of at most two work windows and at most 32,768 total
  Qwen tokens. Each window and handoff note keeps its own causal forward; their
  loss shares an optimizer update. Overflow is split and reported, not dropped.
- `sft/train_sft.py` uses the packer. `sft/from_teacher.py` now rejects a reset
  without a trainable handoff note and matching resumed window. Hosted teacher
  reasoning is excluded from the SFT loss.
- Five graded, format-valid hosted episodes with complete notes and visible
  original goals are in the raw source files:
  `sandbox-gym/data/teacher/farm-1003-deck-screen-ds.jsonl` (PowerPoint IDs
  `pptx-brief-8402/8403/8404/8406-a1`, model
  `deepseek-ai/DeepSeek-V4-Flash-0731`) and
  `sandbox-gym/data/teacher/pilot-mdedit-screen-r2-1003-dsv4.jsonl`
  (`mdedit-medium-project_plan-12003-a1`, model
  `deepseek-ai/DeepSeek-V4-Flash`).
- Fresh converted files: `sft/data/compaction-deck-screen-1004.jsonl` and
  `sft/data/compaction-mdedit-screen-1004.jsonl`. They contain 22 physical
  rows from six wins; one extra Markdown win has no reset. With
  `GYM_BUDGET=32768`, the trainer dry run admitted nine logical examples:
  five with two work windows, eight note/resume pairings, three reported
  episode splits, maximum 24,190 tokens. The five compaction episodes are
  outside the 276-episode selected manifest and need explicit inclusion.
- `sft/test_pack_teacher.py`, `sft/test_from_teacher.py`,
  `sft/test_teacher_selection.py`, and `sft/test_audit_goals.py` had 15 focused
  tests passing before the later checkpoint edits. Goal text is in each prompt;
  there is no separate validated `goal` metadata field yet.

## Pod-training readiness and remaining gates

`sft/checkpoint.py` is a new, uncommitted atomic LoRA/optimizer/RNG/progress
checkpoint helper. `sft/train_sft.py` now accepts `--checkpoint-dir`,
`--save-every-steps`, and `--resume`, and refuses non-dry-run training without
a checkpoint directory. `sft/test_checkpoint.py` ran **2/2 CPU tests**: a tiny
LoRA interrupted/resumed run matched the uninterrupted weights, and a corrupt
adapter was rejected. No Qwen 32k backward step, pod interruption test, or
off-pod checkpoint copy was run. Treat the checkpoint feature as a candidate,
not as a proven pod recovery path.

**Mainline training blocker:** `grpo-local/docs/HANDOFF-2026-09-30.md` says the
next lifecycle SFT should start on top of the GRPO-trained r3 adapter.
`sft/train_sft.py` still calls `build_policy_and_ref(cfg)` and initializes a
fresh LoRA on the base model; it has no `--init-adapter` path. Add and verify
the intended adapter lineage, or explicitly label a base-trained run as a
separate pilot. The audited mixed dataset is also not yet frozen into one
manifest. A read-only data auditor identified one local Qwen smoke file
(`l40-docmake-smoke`) without completed `.stats.json`; exclude it rather than
counting its row. Its candidate mixed dry run included that orphan, so it is
not a final admission gate.

The handoff in `docs/HANDOFF-2026-10-03-DEEPINFRA.md` estimates 58.6 GiB for
one 32,768-token Qwen3.5-4B step before weights/reserve. That is a conservative
guard estimate, **not a measured pod requirement**. Before pod training, run a
controlled 16k/32k forward-backward probe, record in-process
`torch.cuda.mem_get_info()` and `torch.cuda.max_memory_allocated()`, choose a
persistent checkpoint directory and an off-pod copy, and verify interrupt/
resume without skipped or repeated examples. The user said training belongs
on the pod; no local GPU training should be started.

Useful read-only commands from `C:\Users\juxxs\vllm`:

```powershell
$env:GYM_BUDGET='32768'
.\grpo-local\.venv\Scripts\python.exe grpo-local-wt-filetools\sft\audit_goals.py --manifest grpo-local\runs\pilots\teacher-farm-1003-sft.json
```

From `C:\Users\juxxs\vllm\grpo-local-wt-filetools`, the validated
compaction-only admission check was:

```powershell
$env:GYM_BUDGET='32768'
..\grpo-local\.venv\Scripts\python.exe sft\train_sft.py --data sft\data\compaction-deck-screen-1004.jsonl sft\data\compaction-mdedit-screen-1004.jsonl --name compaction-five-1004 --dry-run
```

## Pinned terminal tasks: local gates passed, teacher smoke did not run

`sandbox-gym/terminal_external.py`, its four focused tests, and
`sandbox-gym/fixtures/terminal_external/` adapt three NVIDIA Nemotron Terminal
Synthetic Tasks at dataset revision
`7e53648e183cee7bcb0aed623cc91a121d37fa38` (CC BY 4.0):
`file_operations_task_0269` (seed 13100), `data_processing_task_0396`
(13101), and `debugging_task_0803` (13102). The source README/manifest pin
archive and member hashes. Upstream `tests/test_outputs.py` stays outside the
agent workspace. The local image `vllm-terminal-sft:pytest-8.3.5` is about
196 MB. All three untouched workspaces failed and independently solved
workspaces passed their upstream pytest verifiers in Docker. The initially
considered debugging task 0674 was quarantined because its expected CSV
contradicts the original script on a zero-valued row.

The **only** teacher smoke attempt, `terminal-file-0269-smoke-1004`, exited
before any DeepInfra request: sandboxed detached `ops.ps1` could not access
Docker Desktop's named pipe, and old preflight text misleadingly said the
image was missing. Its log is `grpo-local/runs/ops/terminal-file-0269-smoke-1004.log`;
there is no win or failure trace file. Preflight now reports Docker exit/stderr.
Detached `terminal-docker-probe-1004`, `terminal-docker-probe-root-1004`,
and `terminal-adapter-preflight-1004` subsequently passed when `ops.ps1 start`
was launched with `sandbox_permissions=require_escalated`. The planned
`terminal-file-0269-smoke-r2-1004` was **never launched** because the user
redirected and then stopped work. No terminal model trace was added.

If collection is explicitly resumed, run one task with a *new* name through
`grpo-local/ops/ops.ps1 start` with approved Docker Desktop access, one worker,
one attempt, `--family terminal_external --seeds 13100 --all-train-tasks
--task-name file_operations_task_0269 --model
deepseek-ai/DeepSeek-V4-Flash-0731 --budget 16000 --max-turns 24 --compact
--note-style facts --runner docker`. Inspect the win/fail trace and grader
before any batch. The key is read from the ignored `.env`; do not put it in
the command. No collection or GPU job is running from this handoff.

## Ownership and logging

`grpo-local/notebook/Claims.md` and `grpo-local-wt-filetools/notebook/Claims.md`
mark the interrupted work's claims DONE with the remaining work identified
above. The next operator should inspect current files and make fresh claims
before editing. `grpo-local/notebook/Runs.md` records the first
failed terminal smoke; its later Docker probe rows were not added. Logs and
run registries under `grpo-local/runs/ops/` are local. No commit, push, PR,
pod launch, or GPU training was made for this slice.
