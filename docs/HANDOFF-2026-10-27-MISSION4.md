# Mission 4 handoff — 2026-10-27 evening, Halifax

## Current position

Missions 1–3 are complete. Mission 4 remains unfinished. **Current code uses thinking-off rendering, no token ban, and start-only tag cleanup under graded-v5 / strict-v5.** Offline qualification passes. No fresh v5 groups smoke, corrected GRPO run, or trained-checkpoint evaluation has run.

The user requested this handoff, not a new launch. Preserve their explicit **“Stop after step 1”** instruction. They also want to inspect a real rollout before allowing further steps. Do not silently restart the old six-step job or treat a launch as completion of the original run-plus-evaluation objective.

The earlier thinking-on job completed one optimizer step and was stopped as requested. Its checkpoint is diagnostic, not the intended corrected baseline.

At handoff, a process-name check found no Python process and only the pre-existing llama-server PIDs **25496 and 26472**. These are not owned smoke processes; leave them alone. Recheck router/model activity before any GPU work. Current source fingerprints were rechecked: **zero drift** against the final qualification receipt.

## Decisions that must survive the handoff

- `ops/q4_bf16_gap2.py:render` explicitly uses `enable_thinking=False`. The actual tokenizer supplies an already-closed empty block: `<|im_start|>assistant\n<think>\n\n</think>\n\n`. Open-thinking prompt suffixes are rejected by current-policy preflight/episode validation.
- **Cleanup is at the START ONLY.** Remove leading stray `<think>`/`</think>` tags, repeated leading stray tags, empty leading blocks, and whitespace beside removed tags. Never strip interior or trailing tags. Preserve nonempty balanced thinking blocks for the existing channel parser. Ordinary leading whitespace without a tag is unchanged.
- Cleanup occurs before tool parsing and final scoring. Preserve `generated`, `raw_scorer_text`, normalized `scorer_text`, sampled IDs and probabilities. A formerly unclosed leading tag can now expose a tool call to parsing; this is why a saved-artifact regrade is not full proof of the new execution loop.
- **No token ban and no BF16 logit mask.** Sampling is temperature 1, raw pre-sampling log probabilities, policy `thinking-off-unmasked-v2`. Original tokens—including stray tags—remain training targets. Positive-advantage episodes can reinforce the tag habit. The user explicitly accepts this consequence; cleanup does not unlearn it.
- Training policy: `graded-v5`, reward version `verified-partial-final-line-v5-leading-cleanup`. Work gates unchanged: failed work = 0; correct work/bad delivery = 0.9; correct work/correct delivery = 1. Future eval must use `strict-v5` for BOTH arms. V2/V3/V4 remain frozen.
- Full SFT rebuild is deferred. When rebuilt, render prompt/completion in one consistent pass matching inference, including newline tokenization. Do not rewrite or reseal historical data tonight.
- Keep parked work parked unless needed. Do not alter mirrored Bionic tools, private evaluation, scratch rules, path/link guards or parser regex as part of this fix.

## Verified evidence

Latest report: [start-only cleanup](../runs/audits/mission4-tag-cleanup-2026-10-27/REPORT.md).

- **343/343 offline tests**, no failures/errors/skips/external attempts. V5 scored 1,697 independent controls over all 192 training instances, zero mismatches.
- Final receipt: [qualification-v2.json](../runs/audits/mission4-tag-cleanup-2026-10-27/runtime/qualification-v2.json), with 76 source hashes. [Admission](../runs/audits/mission4-tag-cleanup-2026-10-27/runtime/admission.json) binds 21 inputs. The earlier 342-test receipt is superseded, not deleted.
- Independent review caught double removal of a terminal `<|im_end|>` marker; fixed. Regression confirms exactly one terminal marker is removed, and an extra trailing marker still fails.
- Independent agent copied a real passing pricing-rename rollout and executed **10 mutations plus 7 controls**. Original files stayed unchanged. [Results](../runs/audits/mission4-tag-cleanup-2026-10-27/mutations/results-v5-start-only.json), [table](../runs/audits/mission4-tag-cleanup-2026-10-27/mutations/table-v5-start-only.md), [runner](../runs/audits/mission4-tag-cleanup-2026-10-27/mutations/audit.py).

| Mutation | Graded v5 | Strict v5 |
|---|---:|---:|
| Correct work and answer | 1 | 1 |
| Add leading stray tag | 1 | 1 |
| Delete/wrong/duplicate answer | 0.9 | 0 |
| Tags only, no answer | 0.9 | 0 |
| Wrong function or unedited caller | 0 | 0 |
| Leading tags plus wrong work | 0 | 0 |
| Trailing/interior tags | 0.9 | 0 |

The original approved-decisions partial rollout was regraded from unchanged raw text/files: **v4 0.9 → v5 1.0; strict-v5 1**. [Saved regrade](../runs/audits/mission4-tag-cleanup-2026-10-27/runtime/saved-rollout-regrade.json).

The user questioned that receipt because it showed only final prose and hashes. We opened both actual source and output files in Zed and checked their hashes against the receipt. Actual output:

```json
{
  "project": "Harbor equipment program 101000",
  "budget_usd": 4321,
  "owner": "Coordinator-101000",
  "review_date": "2027-02-01"
}
```

Project matches the source's fixed top-level value; it is not a revisioned field. Budget, owner and date match highest approved revisions 2, 3 and 4. The model's prose “project (string)” was a description of the type, not what it wrote into the file.

Workspace: `runs/audits/mission4-thinking-off-2026-10-27/workspaces/groups/0f0824d3640d493283d30fa1ca26bb7a/workspaces/grpo-groups-3/`.
Source episode: `runs/audits/mission4-thinking-off-2026-10-27/episodes/groups/dd7ab7dd9860417b9f771fe9d3aaa397.json`.

A CPU test ran the actual training step on synthetic logits containing real token ID 248069. Raw IDs/probabilities stayed intact, ratio was 1, and the positive sample increased its closing-tag logit from 2 to 2.025. [Receipt](../runs/audits/mission4-tag-cleanup-2026-10-27/runtime/raw-training-check.json). This is wiring/gradient evidence, not language-model learning or GPU performance evidence.

## What happened earlier—do not mix these results

| Run/policy | Result | Meaning |
|---|---|---|
| Initial thinking-on v4 groups | 24 episodes, 2/6 mixed; 1 full, 4 partial, 19 zero | Historical diagnostic |
| Initial thinking-on GRPO step 1 | 24 episodes, 4/6 mixed, one update; stopped | Incorrect render for intended run; preserve checkpoint |
| Thinking-off, unbanned v4 groups | 24 valid, **3/6 mixed**; 12 full, 1 partial, 11 zero; 149/150 valid splits | Last completed live groups smoke, not a v5 result |
| Closing-token-ban experiment | Ban worked; model emitted opening `<think>` instead; fresh task still 0.9 | NO-GO, ban withdrawn |
| Current v5 | Offline checks/mutations and one original rollout regrade | No new live groups count |

The completed thinking-off groups smoke took approximately **9m45s** including preflight/startup. [Report](../runs/audits/mission4-thinking-off-2026-10-27/REPORT.md).

The old training step took **51m14s launch-to-stop wall time**; generation 405.9s and training/backward 2,588.1s (~43m08s). Ratio outside [0.5,2] was 2.074%, below the 5% guard. Peak training allocation was about 16.4 GB. [Timing receipt](../runs/audits/mission4-run-2026-10-27/step1-timing.json).
Checkpoint: `runs/audits/mission4-run-2026-10-27/trainer/runs/grpo-q4/mission4/adapter-step1/` and `lora-step1.f16.gguf`. Do not quietly resume it as the corrected SFT-start arm.

The SFT investigation found **3,439/3,499 trainable assistant segments** begin with `\n</think>\n\n`. Dataset SHA `b91f70578332353366bc3676430d788990f560f714e907d1dbbf0b1e4b44a651` matches the adapter manifest. Normal SFT prompt plus trained closure has the same decoded boundary text as thinking-off inference, but actual newline tokens differ: `198,198` versus `271`. This establishes exposure, not proof of the cause of any one sampled tag. [Evidence](../runs/audits/sft-gym-prefix-2026-10-27/REPORT.md).

## Next actions, owner and acceptance

Owner: the next Codex agent, under the user's existing mission scope and explicit stop conditions.

1. **Read/verify current admission.** Input: the existing 192-instance registry and current source. No model needed. Next command:

   ```powershell
   .venv\Scripts\python.exe -B ops\grpo_q4.py --run mission4-v5-preflight --prep-check --training-registry suite-training/v1/registry.json
   ```

   Acceptance: graded-v5, start-only split version, unmasked sampling metadata and current hashes. If code changes, regenerate qualification in a new receipt.

2. **Prepare a fresh v5 smoke launcher and receipts before any new training.** Input: pinned SFT-start artifacts below, current tokenizer and explicit registry. Use a new audit directory. Adapt the previous identity-checked smoke launcher; do not directly invoke its stale v4/ban configuration. Current old smoke entrypoints only expose sanity/groups; their unused training helpers are not a ready current launcher.

   An offline regrade of saved artifact-only tasks is useful as a diagnostic, but **do not automatically turn it into a 24-valid-episode training GO**. Recovery grading requires `type(execution) is RecoverySession`, a matching live session and separate observation rounds; its exported receipt is not equivalent authority. Also, cleanup can change whether a tool call executes. Never invent a RecoverySession or relabel saved metadata to bypass these checks.

   Recommended acceptance: one independently reviewed fresh v5 episode, then six tasks × four attempts, actual valid split/token/probability checks and at least one mixed usable group. Preserve infrastructure-invalid attempts separately. Record the new count; do not carry forward the old 3/6 count as v5.

3. **Prepare the training launch only after the current-policy smoke passes and the user's stop/read checkpoint is respected.** Prior settings: six total steps, task batch6, group4, parallel4, learning rate2e-5, extend0; eight rounds, 2,048 output-token ceiling, context12,288, max training sequence10,240; ratio guard5%, importance cap2. Original SFT-start adapter is the intended initialization. The current stop boundary remains step1; do not automatically continue the remaining five steps. Provide the user an entire readable rollout with tool observations and actual files, not only a final-reply/hash receipt.

4. **Original Mission4 completion remains the finished run and matched evaluation.** Use the same `strict-v5` scorer/render/sampling for SFT-start and the trained checkpoint, all six eval tasks, four valid attempts each. No corrected checkpoint comparison exists yet.

No blocker to further offline preparation is known. Fresh model behavior and the long training runtime are unfinished validation/work, not completed guarantees. Any new launch must check GPU/service state; a stale earlier authorization does not cancel the explicit step1 stop.

## Pinned environment and artifacts

- Windows PowerShell only; no WSL. Existing Python `.venv\Scripts\python.exe`; AMD RX9070XT16GiB, Windows ROCm PyTorch. No downloads/installations needed for the present path.
- Staged base/tokenizer: `runs/mission4-assets/Qwen3.5-4B/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/`. Existing cache was copied/verified, not newly downloaded.
- Q4 base: `q4/out/4b-base.Q4_K_M.gguf`, SHA `c7c31f31fc02bdff107b221c596e5c893fa26acd02475eb9506ebaec726cbe78`.
- SFT runtime LoRA: `runs/pilots/q4-bf16-gap-1010/lora-sft-1008.f16.gguf`, SHA `d12c80715c10aa7c849590bda29508b8326d768f6246fedb74403f133c0def2a`, scale1.
- SFT PEFT: `adapters-sft-1008/lora-Qwen3.5-4B-sft-hosted-distil-1007/`, weights SHA `25ba470d2efd95dcdfa059f4d547acfc8a4e6d3d68ff0a043a417bbb2649b664`.
- One owned llama-server with four slots used port8093; existing router is8097. Use `http://127.0.0.1`. Check router model status before any start; do not compete with an active GPU job.
- Native gym import came from `C:\Users\juxxs\vllm\grpo-local-wt-filetools\sandbox-gym`; do not edit its mirrored tools to fix this work.
- Historical `runs/grpo-q4` is a broken L: junction. Previous launchers redirected output into their audit directory's `trainer/`; keep all model inputs absolute and avoid that junction.
- Long work through `ops\ops.ps1`. No stop/remove/kill beyond explicit authorization. Preserve old logs, workspaces and receipts.

## Kernel lane and remaining parked items

User originally requested kernel chunks once step1 timing was known. Isolated probes are in [kernels/README.md](../runs/audits/mission4-run-2026-10-27/kernels/README.md): 60 chunk-delta CPU equivalence cases, 40 convolution cases, and a tensor-lifetime CPU check. **No GPU benchmark, no measured speedup, no kernel installed or adopted.** One old log-probability tensor can remain live through backward; potential storage at 2,048×248,320 FP32 is about2.03GB, but actual GPU savings remain unmeasured. Keep GPU benchmarks separate from smoke/training and preserve the ratio guard.

Other parking list: eval path/link guards in trainer; list_dir-invalid abort behavior; scratch.md strict-eval difference; search/nested-rename idea;0.8B GRPO; merged-vs-runtime-LoRA serving gap; gym regex parser. None was repaired in this turn.

## Workspace/communication notes

Changes are local and partly untracked; no commit/PR was made. Core changed/new files include `grpo_q4.py`, `grpo_eval.py`, `training_runtime.py`, `reply_cleanup_v1.py`, the three v5 scorer modules, `qualify_offline.py`, and sampling/cleanup/runtime tests. Preserve other dirty work. Follow notebook Claims and per-turn Log rules.

The user distrusts explanations unsupported by inspectable behavior. Show actual source/output values and executable mutations. Distinguish model claims, saved receipts, fresh verification and live runs. Do not claim a regrade proves the full execution path or that test counts prove learning. Do not restart training as a side effect of reading this handoff.
