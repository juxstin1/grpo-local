# Handoff 2026-10-12: GRPO on a RunPod 4090, step 60 is the best adapter (86.4% sealed holdout)

## Headline
- **Best adapter: `runs/grpo-q4/r6pod/lora-step60.f16.gguf`** (PEFT dir `adapter-step60`).
  - Load it with `q4/out/4b-base.Q4_K_M.gguf --lora <it>`.
  - Bionic is already set to it: `%APPDATA%\llama-studio\llama-console.toml` has the model set to the base Q4, mmproj off, and `extra_args = --lora …step60`. Backup of the previous gemma config: `llama-console.toml.bak-gemma-20261012`.
- **Sealed holdout** (35 tasks × 4 attempts, `ops/grpo_eval.py --holdout`, run on the PC with the Docker sandbox):

  | Template (n) | SFT | Step 20 | Step 35 | Step 60 |
  |---|---|---|---|---|
  | Overall | 47.9% | 65.7% | 78.6% | **86.4%** |
  | clarify (20) | 2 | 0 | 9 | 16 |
  | clarify_one (20) | 5 | 11 | 16 | 16 |
  | markdown (20) | 5 | 9 | 17 | 16 |
  | correct (20) | 17 | 19 | 15 | 17 |
  | remove (20) | 14 | 19 | 18 | 20 |
  | text (20) | 15 | 18 | 19 | 20 |
  | office: delivery (4) | 1 | 3 | 2 | 3 |
  | office: demo (8) | 6 | 6 | 7 | 6 |
  | office: invoice (8) | 2 | 7 | 7 | 7 |

  - Step 35 vs step 20: paired p = 0.034. Step 60 vs step 35: p = 0.09 (14 tasks up, 6 down).
  - Remaining failures at step 60: wrong-answer-path 7, missing-question 5, alpha_summary edit 3.
- r5 (steps 21–24, easy mix) was flat: 65.0% vs 65.7%. That's why r6 moved to a hard-task mix.
- **The pod is terminated.** The API shows 0 pods and $0/h. It ran about 4.5 h at $0.89/h (about $4).
  - Everything is on the PC: `runs/grpo-q4/r6pod/` has steps 21–60, `steps.jsonl`, `episodes.jsonl` and `pod-final/` (pod logs, run scripts, the patched llama-server source files).

## What changed in `ops/grpo_q4.py`
- `--mix kind=w,...`: template weights (kind is the second part of the task name). r6 started with clarify 3, clarify_one 3, markdown 2, delivery 2, demo, invoice and text 1, correct and remove 0.5.
  - From step 39 on, text, correct and remove went to 1.5, because step 35 had started dropping the final `ANSWER:` line on "correct" tasks.
- `--extend N`: a group with no success after `--group` attempts gets N more. That's how clarify got its first successes; before, those groups were all failures and taught nothing.
- `--parallel N`: N concurrent episodes on `llama-server -np N`. On the pod, 8 slots roughly halved generation time.
- `GRPO_RUNNER=proot` + `GRPO_ROOTFS`: on a machine without Docker, `shell_command` runs under proot in an export of `python:3.12-slim`, with only the workspace mounted at `/work` and the whole process group killed at the timeout.
  - There's no network cutoff and no memory/pid cap (Docker had both).
  - Needed because `GRPO_RUNNER=host` let the model run `grep -rn ... /` as root on the pod, and the timeout left the grep running.
- `train_step` takes a list of groups, so groups can have different sizes.
- `q4_bf16_gap2.CardVram` falls back to `nvidia-smi` on Linux.

## Pod recipe (to repeat)
- **GPU:** RTX 4090 24 GB, secure cloud. Community-cloud 4090s were out of stock.
- **Image:** `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`, 60 GB disk, no volume, so copy results off before terminating.
- **Venv:** torch 2.9.1+cu128, transformers 5.17.0, peft 0.21.0, accelerate 1.12.0, flash-linear-attention 0.5.2. `causal_conv1d` never built, and wasn't needed.
- **llama.cpp:** b8683 with CUDA (sm_89) for the server; b10034 at `/root/llama.cpp-source` for the LoRA converter.
- **Patched server** (`/root/llama.cpp-fast`, sources in `pod-final/`): `get_token_probabilities` uses `partial_sort` over the top `n_probs` instead of `std::sort` over all 248k logits.
  - Checked against the original build: identical tokens, max log-prob difference 6e-5.
  - Generation went from about 230 s to about 60 s per step.
- **Speed:** a full step took about 2.5 min on the pod, against about 40 min on the PC. Training alone is about 100 s on the pod vs about 2,000 s on the PC.
- **Copying files:** scp of a tarball. Leave out the gym's `data/corpus` (8 GB), and add the root `.py` files of `grpo-local-wt-filetools` (`gym_budget.py` and others).
- **Gotchas:**
  - The pod has no `nohup` or `setsid`; use `tmux`.
  - `pkill -f <pattern>` inside an `ssh "..."` command kills that ssh session too.
  - PowerShell eats `\$` inside double-quoted ssh commands; use single quotes.

## Open
- Try step 60 in Bionic by hand. The holdout only covers file_work and office_draft.
- Training reward was saturating (3 of 4 groups had every attempt pass by steps 50–60). More gains need harder or new task families, not more steps on this mix.
- Training memory peaked at 24.2 GB of 24.5 on step 54. For longer runs, lower `MAX_TRAIN_TOKENS` or use a 32 GB+ card.
- Copy the `partial_sort` patch into the PC's llama.cpp build too, which would speed up local GRPO generation.
- In Bionic, `shell_command` uses Git Bash on Windows, while training used a Linux sandbox. The parity gap is unchanged.
