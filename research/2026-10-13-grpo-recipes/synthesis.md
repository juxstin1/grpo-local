# GRPO recipes for small agents vs ours (2026-10-13)

**TL;DR**
- **Our loss is already "modern":** no KL, no std normalization, token-level loss, LoRA r8 at lr 2e-5. These match DeepSWE / DAPO / Dr. GRPO / LoRA-Without-Regret. Not the problem.
- **What we lack are the two biggest DAPO wins:** (1) *dynamic sampling* = **over-sample** tasks until the batch is full of useful (mixed pass/fail) groups; we only *drop* dead groups, so the batch shrinks to ~2.5 tasks. (2) *overlong / "compact" filtering* = **mask** truncated, timed-out or max-step episodes from the loss; we score them 0 and train against them.
- **Scale gap is real:** ToolRL trains 512 prompts × 4 rollouts per step; DeepSWE used 4.5K tasks for 200 steps; SWE-smith made 50K tasks by injecting bugs. We have 38 hard tasks.
- LoRA: rank 1–32 is enough for RL, and LoRA lr ≈ 10× full-FT lr; but LoRA is "less tolerant of large batch sizes". So use a moderate batch (~16–32 sequences per update), not 512.

## Verified claims (raw text checked: `src-*.txt` / `src-deepswe.md`)
| Claim | Source |
|---|---|
| DAPO ablation, AIME24 (Qwen2.5-32B): naive GRPO 30 → +overlong filtering 36 → +clip-higher 38 → +soft overlong 41 → +token-level loss 42 → +dynamic sampling 50 | [DAPO 2503.14476](https://arxiv.org/html/2503.14476v1) |
| Dynamic sampling: "over-sample and filter out prompts with the accuracy equal to 1 and 0" | DAPO |
| Overlong filtering "masks the loss of truncated samples … significantly stabilizes training and enhances performance" | DAPO |
| DeepSWE (Qwen3-32B, 4.5K R2E-Gym problems, ~200 steps, 23→42% SWE-Bench-Verified): Clip High, No KL, Dr.GRPO length normalization, leave-one-out, and **Compact Filtering**: "we mask the loss for trajectories that reach max context length, timeout during generation (20 minutes), or reach maximum steps" | [DeepSWE model card](https://huggingface.co/agentica-org/DeepSWE-Preview) |
| ToolRL (Qwen2.5 1.5–7B): "we sample a batch of 512, and generate 4 responses per query"; "we omit the KL penalty term" | [ToolRL 2504.13958](https://arxiv.org/html/2504.13958v1) |
| LoRA "fully matches the learning performance of FullFT" for RL "even with ranks as low as 1"; optimal LoRA lr is "10x the one used for FullFT"; LoRA is "less tolerant of large batch sizes" | [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) |

Unverified (brief only): SWE-smith 50K instances from 128 repos by bug synthesis; R2E-Gym 8.7K tasks (8.1K in another version); SWE-Gym 2,438; TRL reference config (rank 1, alpha 32, lr 1e-5, 16 generations, 500 steps); Search-R1 study (lr 5e-7, batch 512, group 5, 600 steps).

## Ours vs theirs
| Knob | Ours (r7) | Recipes | Change? |
|---|---|---|---|
| KL to reference | none | none (DeepSWE, ToolRL, DAPO) | no |
| Advantage | r − mean, no std | Dr. GRPO: no std; DeepSWE leave-one-out | optional: leave-one-out |
| Loss aggregation | token-level over the batch | token-level (DAPO) | no |
| LoRA | r8, α16, all linear, lr 2e-5 | r1–32, lr ≈ 10× full-FT (~1e-5) | no |
| Clip | importance weight vs Q4 capped at 2 | clip-higher 0.2/0.28 | different mechanism; leave |
| **Dead groups** | dropped → 2.5 live tasks/step | **over-sample until the batch is full** | **YES (biggest: +8 in DAPO)** |
| **Truncated / max-round / timeout episodes** | reward 0, trained on | **masked from loss** | **YES (+6 in DAPO)** |
| Rollouts per task | 4 (+4 if all fail) | 4 (ToolRL) – 16 (TRL) | 8 |
| Tasks per step | 4 (r8: 8) | 512 (ToolRL, full FT); LoRA: moderate | 16 live groups |
| Distinct hard tasks | 38 | 2.4K–50K | **YES: generate variants (bug injection)** |
| Steps | ~10 per round | 200 (DeepSWE) – 500 (TRL) | more, on a pod |

## Recipe for r9 (my synthesis)
1. **Dynamic sampling**: keep drawing tasks (each with 8 rollouts) until 16 groups have mixed results, with a cap on draws.
2. **Compact filtering**: drop episodes with stop = truncated / rounds = max / timeout from the loss, but still count them in the group's pass rate for the dynamic-sampling check.
3. **Task generator**: bug-injection variants of the diag/real shapes (renamed functions, wrong keywords, typos, broken JSON, missing imports, type errors) in fresh files and names, graded by hidden tests. Target ≥1,000 train tasks, sealed split kept separate.
4. Keep: no KL, no std, LoRA r8 at lr 1–2e-5, token-level loss, gates = sealed holdout + sealed diag + canary.
5. Run on a pod: ~100–200 steps.

## Gaps
No small-model (≤8B) *agentic* config with batch, rollouts and lr all verified; DAPO numbers are math at 32B; no evidence on dynamic sampling at tiny batch.

Research budget: 13 searches, 15 fetches across 4 agents (+5 verification fetches by me).
