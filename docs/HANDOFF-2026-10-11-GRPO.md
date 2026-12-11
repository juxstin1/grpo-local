# Handoff 2026-10-11 ~01:55: first GRPO loop built and run; no finished logged step yet

## Headline
- We skipped the separate gap2 measurement (user OK). The loop itself measures the Q4/bf16 gap on every step and stops itself if the gap is too big.
- **`ops/grpo_q4.py` is the loop.**
  - The Q4 llama-server (base Q4_K_M + current LoRA via `--lora`) generates.
  - bf16 + PEFT LoRA trains it, with truncated importance sampling capped at 2.
  - Log-prob plumbing, the reward graders, the optimizer step and LoRA→GGUF conversion all work.
- **No logged step yet:**
  - r1 completed one real optimizer step and then crashed at conversion, so its stats were lost.
  - r2 was stopped at 01:52 mid step-1 training (user going to bed, asked to close everything).
  - So there are no ratio, clip or VRAM numbers from a training step yet. All of that is logged to `steps.jsonl` from now on.

## How the loop works (per step)
1. Start llama-server with the current LoRA GGUF (step 0 = `runs/pilots/q4-bf16-gap-1010/lora-sft-1008.f16.gguf`).
2. Rollouts: 4 fresh train-seed tasks (file_work / doc_make / office_draft rotating, holdout seeds refused, seeds from 46000 up) × 4 attempts.
   - Bionic native loop: up to 8 requests, the last one without tools. History is what Bionic sends (no reasoning_content).
   - Sampler: temperature 1.0 only, random 31-bit seed per request, `n_probs=1` pre-sampler log-probs.
3. Stop the server, which frees VRAM. Reward = the family grader (0/1). Advantage = reward − group mean. Groups where every reward is the same are skipped.
4. Each assistant round is one training sequence: weight `w = min(exp(lp_bf16 − lp_q4), 2)` (detached), loss `−Σ w·A·lp_bf16 / tokens`. One AdamW step (lr 2e-5), grad clip 1.0.
   - **Guard:** if more than 5% of tokens have a ratio outside [0.5, 2], it doesn't step and stops.
5. Write the step to `steps.jsonl`, save the adapter, convert it (`ops/convert_lora_qwen35.py`, about 15 s), and start the next step.
- Run: `.\ops\ops.ps1 start grpo-q4-rN C:\Users\juxxs\vllm\grpo-local -Cmd ".venv\Scripts\python.exe -u ops\grpo_q4.py --run rN --steps 20"`
- Output: `runs/grpo-q4/<run>/` (`steps.jsonl`, `episodes.jsonl` with token ids and log-probs, `adapter-stepN/`, `lora-stepN.f16.gguf`, `vram.txt`, `server.log`).

## What we saw
- **Timing:** rollouts ~5 min/step (16 attempts). Training is slow because the bf16 linear-attention layers run on the PyTorch fallback (`fla` / `causal_conv1d` not installed). A full step is about 20 min.
- **r1 step 1:**
  - 9/16 passed. Groups: file_work 4/4 (no signal), doc_make 0/4 (no signal), office_draft 2/4, file_work 3/4.
  - Its adapter is saved and converts fine (`runs/grpo-q4/r1/adapter-step1`, `lora-step1.f16.gguf`), but the step's stats were lost.
- **r2 step 1:** 2/16 passed (the task picker uses a random template per seed, so these were different and harder tasks). 2 of 4 groups usable. Stopped before the step finished.
- **doc_make:** never passed, 0/8. The model reads the notes but never writes the report file.
  - It tried `office_document create` with a mangled parameter tag, and called non-existent tools (`ls_dir`, `tools`).
  - Wastes a quarter of every step.

## Fixed tonight (in `ops/grpo_q4.py`)
- **Tool-call parsing now matches llama-server.** Every `<tool_call>` block is kept, and an unknown name gets "Unknown tool" from `native.execute`.
  - Before, `recover_from_reasoning` dropped the whole message if any call had an unknown name, and the round counted as a final answer.
  - It changed 2 rounds in r1.
- **Converter base path:** `snapshot_download(local_files_only=True)` refused because the cached Qwen3.5-4B snapshot is missing README/LICENSE. The script now reads the snapshot dir from the HF cache directly.
- **Step stats** are now written before saving and converting, so a conversion crash no longer loses them.

## Open / next
1. **(Recommended)** Swap doc_make out of the rotation for a family the model sometimes passes, or prescreen tasks to ones with a 1–3/4 pass rate. Then launch r3 and read step 1's ratio, cap-clip and VRAM numbers.
2. **Speed:** install `flash-linear-attention` + `causal_conv1d` for ROCm on Windows (may not build). Otherwise training stays about 15 min/step.
3. **Not like the app yet:** `shell_command` runs in the gym's Docker sandbox (`sh -c`), not Windows Git Bash as in Bionic PR #12. Fixing it means updating the gym's Bionic mirror (`runner.shell` host path, parity tests). Ask before touching the mirror.
4. gap2 (`ops/q4_bf16_gap2.py`) is shelved. The loop's `steps.jsonl` ratio fields replace it.

## State at handoff
- Nothing of ours is running: r2 stopped via ops, no llama-server, monitors stopped. GPU free.
- Still running and not ours: `lab/train_serum.py` (python 36244, started 01:51) — left alone.
- Bionic: unchanged since the evening handoff (`docs/HANDOFF-2026-10-10-EVENING.md`).

## Update 02:35: overnight run r3 launched (user OK)
- `grpo-q4-r3`: 20 steps, `--families file_work,office_draft` (doc_make dropped; new `--families` flag). The first episode ran fine.
- In the morning: `runs/grpo-q4/r3/steps.jsonl` (reward_mean, dead_groups, ratio.*, vram_*, stepped/guard) and `runs/ops/grpo-q4-r3.log`. It stops itself if the ratio guard trips.
- Expect about 20 min/step, so about 7 h. Nothing else of ours is running.

## Night finding: doc_make is 2/3 impossible in native mode (harness, not model)
- doc_make templates t2 and t3 (2 of 3) ask for `report.pdf` 'using the make_pdf tool'. `make_pdf` is gym-only (`dialect.py`: 'Bionic has no PDF tool') and is not in the native tool list. Only t1 (`report.md`) can be done.
- In r1/r2 the model looked for make_pdf (`which make_pdf`), tried `office_document create report.pdf` (BAD_REQUEST: extension must match format) and ended up writing `report.md` or `report.mk`. That's reasonable behaviour, scored 0.
- Fix options (gym not touched tonight): (a) in the loop, keep only doc_make t1 tasks; (b) give native-mode doc_make a Markdown or docx target in the gym (changes task generation, so ask first).

## Night finding: fast linear-attention kernels aren't available here
- `flash-linear-attention` needs Triton. The ROCm torch (2.9.1, system Python312) has none, AMD's gfx120X index has no Windows triton wheel, and `triton-windows` is NVIDIA-only. `causal_conv1d` is CUDA-only. Training stays on the PyTorch fallback. Faster options would be Linux ROCm via Docker or WSL (not allowed), or the pod.

## r3 step 1 (02:50), the first logged GRPO step
- reward 0.25, dead groups 2/4, 2,475 tokens trained. Ratio: mean |d| 0.064, 2.4% outside [0.5, 2] (guard 5%), capped 0.4%. The capped ratio works.
- VRAM peaks: rollouts 15.7 GB (bf16 resident + server), training 16.2 GB of 17.1. Tight; a longer sequence could spill or OOM.
- Time: rollouts 153 s at 40 tok/s, training 749 s. So about 15 min/step, most of it the bf16 backward on the fallback path.

## Night finding: why file_work and office_draft fail (r1–r3, 31 failures)
- office_draft (11): the draft fails the content grader even though it gives `ANSWER: drafts/reply.md` (invoice 5, delivery 4, demo 2). Drafts aren't saved, so the exact grader reason is unknown. **TODO:** log the grader reason per episode.
- file_work clarify (8): the model guesses and edits a file instead of asking which one (4), or burns all 8 rounds on tool calls (4). Learnable.
- file_work text/markdown (4): the file was written but there's no `ANSWER:` line (format slip, learnable), or the answer sits inside an unclosed think block (Bionic-equivalent handling, so a real failure).
- No harness bugs found in these two families (doc_make is the exception, see above).

## Night additions (code, r3 unaffected)
- `grpo_q4.py`: each episode now records the grader's `reason` (shown in the log line). Takes effect on the next launch.
- `ops/grpo_eval.py`: fixed-set comparison. 24 tasks (seeds from 47001, all 9 file_work/office_draft templates, never used in training) × 2 attempts per adapter, same loop and sampler. Pass rate by family, plus failure reasons.
  Plan: when r3 finishes (around 07:05), run SFT vs step 10 vs step 20. Per-step training reward can't show progress because the tasks change every step.
- r3 step 2: reward 0.81, ratio unchanged (2.4% outside, 0.45% capped), VRAM 16.2 GB.

## What actually happened overnight (written 15:30)
- **Claude's session froze from 03:46 to 15:28.** No checks ran and the wake-ups didn't fire. Everything below was reconstructed afterwards.
- **r3 trained 6 steps (02:35–05:50), then crashed in step 7 at about 06:00.** llama-server returned 500 'Failed to parse input' on a sampled tool call with a garbled parameter name, and `complete()` treats every request error as fatal.
- **Steps 3–6 ran at 5 tok/s** (rollouts 20–28 min, training 14–22 min). The bf16 model stayed on the GPU during generation, so VRAM spilled into shared memory.
- Per step — reward / dead groups / % outside [0.5, 2] / % capped:
  - 1: 0.25, 2/4, 2.4%, 0.40%
  - 2: 0.81, 2/4, 2.5%, 0.44%
  - 3: 0.38, 2/4, 2.3%, 0.62%
  - 4: 0.56, 2/4, 2.6%, 0.52%
  - 5: 0.31, 1/4, 2.3%, 0.29%
  - 6: 0.56, 1/4, 2.5%, 0.66%
  - The ratio is stable and well under the guard. The reward doesn't show a trend; with different tasks each step, it can't.
- **Fixes in `grpo_q4.py` (not yet run):
  - The bf16 model moves to CPU during generation.
  - On the tool-call parse 500, it resamples with a fresh seed (up to 3 times, counted in `parse_retries`).
  - Resume flags `--resume-adapter/--resume-gguf/--step0`.
- r4 was launched from step 3 by mistake at 15:28 and stopped within seconds. Ignore `runs/grpo-q4/r4`.
- Adapters for steps 1–6: `runs/grpo-q4/r3/adapter-stepN` and `lora-stepN.f16.gguf`.

## 15:45: first eval result, training resumed
- Fixed set (24 tasks × 2 attempts): **SFT 20/48 (41.7%), r3 step 6 25/48 (52.1%).** file_work 45.8→50.0%, office_draft 37.5→54.2%.
- Of the tasks that changed, 10 improved and 4 got worse (sign test p≈0.18). That's suggestive, not proven. Most of the gain is fewer missing or wrong `ANSWER:` paths (10→6).
- Report: `runs/grpo-q4/r3/eval-s6/report.json`.
- **r4b** (15:46): continues from step 6 for 14 more steps, with the CPU-offload and parse-retry fixes. Optimizer state restarts. Output `runs/grpo-q4/r4b/`. Next eval: step 12 and step 20 against SFT on the same set.

## 21:20 RESULT: 20 GRPO steps beat SFT on the fixed set
- 24 tasks × 4 attempts = 96 attempts per arm, the same tasks, sampler and loop for each:
  - **SFT: 41/96 (42.7%)**
  - **Step 12: 49/96 (51.0%)** (+8; 10 tasks up, 5 down, paired p=0.20)
  - **Step 20: 56/96 (58.3%)** (+15; 11 tasks up, 3 down, paired permutation p=0.016, sign p=0.057)
- By family at step 20: file_work 41.7→58.3%, office_draft 43.8→58.3%.
- What improved: wrong or missing `ANSWER:` paths fell from 20 to 10. Unchanged: office drafts failing the 'project' content check (9), file_work edits to an unrelated file (6), and clarify tasks without a question (6→5).
- Caveats: one eval set from the same task generator (train-range seeds never used in training, not the sealed holdout), sampled at T=1.0 rather than Bionic's sampling settings.
- The rare tokens/probs mismatch (1 in about 2,000 requests) is now resampled and dumped to `runs/grpo-q4/mismatch-dumps.jsonl`.
- Best adapter: `runs/grpo-q4/r4b/adapter-step20` and `lora-step20.f16.gguf` (use with `q4/out/4b-base.Q4_K_M.gguf --lora`).

## 22:35 SEALED HOLDOUT: step 20 beats SFT, p=0.0002
- 35 sealed holdout tasks (30 file_work, 5 office_draft) × 4 attempts = 140 attempts per arm. All items verified to regenerate exactly (prompt + ground truth).
  - **SFT: 67/140 (47.9%)**
  - **Step 20: 92/140 (65.7%)**, +25: 17 tasks up, 2 down, 16 the same. Paired permutation p=0.0002, sign p=0.001.
- By family: file_work 48.3→63.3%, office_draft 45.0→80.0% (only 5 tasks).
- Fewer failures from a wrong `ANSWER:` path (19→13) and from not asking a question (12→7).
- Unchanged: edits to the wrong summary file (`changed-unrelated-file:docs/alpha_summary.md` 21→22). That's the next target.
- Output: `runs/grpo-q4/r4b/eval-holdout/report.json`.

## 00:10 caveat on the failure-reason labels
- For file_work clarify and clarify_one, `grade_reason` used to check the `ANSWER:` line, while the reward checks the final reply. So the eval's 'missing-question' counts (holdout 12→7) are approximate labels for clarify failures. The rewards and pass rates are unaffected. Fixed in `grpo_q4.py` for future runs; r5 still logs the old labels.
- r5 (from step 20, +doc_make t1): steps 21–23 had rewards 0.94 / 0.81 / 0.94 with 3, 2 and 3 of 4 groups dead. These families are close to saturated.
