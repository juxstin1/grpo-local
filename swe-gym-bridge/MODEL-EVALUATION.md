# Local base versus SFT evaluation

The user authorized actual model evaluation on 2026-10-21. The supervised
nine-task comparison launched at 23:35 local time as
`swe-model-comparison-1021`. Execution is in progress; this document does not
yet claim a completed nine-task result.

## Verified smoke result

The final fixed-prompt Hydra1735 smoke completed with valid external grading:

| Arm | Solved | Invalid | Rounds | Tool calls | Generated tokens | Patch bytes |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 0/1 | 0 | 24 | 23 | 2,189 | 0 |
| SFT-1008 | 0/1 | 0 | 24 | 23 | 4,872 | 0 |

Each arm left the one repair test failing and passed all 151 regression tests.
No expected tests were missing; the full upstream report agreed with the parsed
results. Both models used functioning tools and reached the round cap. There
were no request errors or output-truncated rounds. The base attempted edits using
invalid absolute tool paths despite the relative-path instruction; SFT explored
files and ran searches but made no patch. This is one task, not a model ranking.

The smoke-tester returned GO for transport, grading, and the reviewed information
boundary. Its two attempts are reused, without rerunning, in the nine-task batch.

Evidence:
- `runs/swe-gym-model-eval/smoke-context-1021/summary.json`: completed smoke.
- `runs/swe-gym-model-eval/comparison-1021/manifest.json`: frozen batch settings.
- `runs/ops/swe-model-comparison-1021.log`: live progress and any halt reason.
- `runs/swe-gym-model-eval/comparison-1021/summary.json`: written when the batch
  completes or halts; check `infrastructure_go`, `halted`, and per-arm totals.

Read progress from PowerShell:

```powershell
Get-Content runs\ops\swe-model-comparison-1021.log -Tail 20
```

The two dedicated model servers remain running. No stop command was issued.

## Fixed comparison

- Base: `q4/out/0.8b-base.Q4_K_M.gguf`, Qwen3.5-0.8B.
- Candidate: `q4/out/0.8b-sft.Q4_K_M.gguf`, SFT-1008 merged adapter.
- Both: Q4_K_M, thinking disabled, 32,768 context, 24 rounds maximum,
  1,024 output tokens per round, temperature 0.7, top-k 40, top-p 0.95,
  min-p 0.05, repeat penalty 1.1, server seed 42.
- Existing native Bionic loop and mirrored tools, with hashes in the manifest.
- Public issue text is preserved, preceded by the same explicit repair request
  and workspace path instructions for both models. Exact text and hash are saved.
- Nine tasks accepted by `runs/swe-gym-pilot/acceptance.json`; the three
  quarantined tasks are excluded. Each arm gets one attempt per accepted task.
- Fresh actor workspace and external verifier per attempt. No reference patch
  or private verifier tests are exposed in the actor workspace.
- A repair must satisfy the upstream repair and regression tests. Request and
  verifier errors abstain and halt the batch rather than becoming a failure score.

`serve_eval.py` starts dedicated local servers on 127.0.0.1 ports 8095/8096;
model and executable hashes are recorded in `runs/swe-gym-model-eval/servers/`.
Both servers were healthy before any inference. No existing service was stopped.
`model_eval.py` runs one smoke task per arm, then requires that smoke's valid
receipt, unchanged driver, unchanged qualified adapter, and matching server
receipts before a batch. The smoke task's two attempts are reused in the batch.

## Setup diagnostics excluded from the comparison

`smoke-1021` passed the raw issue as a question: the base answered with an
explanation instead of edits. `smoke-repair-1021` added an explicit repair
request, revealing repeated invented absolute paths. These receipts are retained
under `runs/swe-gym-model-eval/`; neither is the fixed comparison.

The final prompt also states that file paths and shell cwd are repository
relative, that `.` is the root, and that shell commands run in Linux at /testbed.
This supplies environment information without revealing a solution. The task
used to debug this prompt is therefore a development task, not untouched holdout
evidence. All nine are a small public exploratory sample; this run cannot establish
a general model ranking, a sealed benchmark score, or training-data fitness.

Native `stop=answer` alone does not guarantee a complete answer: inspect each
round's `finish` for output truncation. Generated-token counts are recorded only
when the server supplies them; they exclude prompt tokens and are not total usage.
