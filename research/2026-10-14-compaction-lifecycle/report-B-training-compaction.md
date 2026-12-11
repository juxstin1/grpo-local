# Report B — Training compaction (RL, distillation, summary rewards)

Date 2026-10-14. Scope: training models to compact their own context, plus separate small summarizers. Production systems: see report-A.
Labels: **[V]** checked against the primary text by the research agent; **[A]** abstract or snippet only. **Regime** marks evidence from a size or task family that doesn't match 0.8B–4B tool agents.
(Written by a research subagent and saved verbatim by the parent session. The parent did not re-check the arXiv IDs.)

## 1. RL-trained memory / folding / summarization

| Work | Policy size | Reward | Credit across the reset | Result |
|---|---|---|---|---|
| MEM1 2506.15841 [V] | Qwen2.5-7B base | Outcome-only EM; a format reward *hurt* (0.466 vs 0.709 EM) | Rolling internal state; 2D attention mask stitches turns into one PPO trajectory | At 16 objectives: 3.5× the performance of Qwen2.5-14B-Inst with 3.7× less memory. **SFT on the same format collapsed beyond 6 objectives (0.000 at 16, vs 1.90 for RL)** |
| MemAgent 2507.02259 [V] | Qwen2.5-7B/14B-Instruct | Outcome-only rule verifier (multi-value NIAH: fraction found) | Multi-Conv DAPO: final-answer advantage (Dr.GRPO, no std) given to every memory-overwrite conversation; token-level loss across conversations | 14B: 78% RULER-HotpotQA at 3.5M tokens from an 8K window |
| ReSum 2509.13313 [V] | WebSailor 3B/7B/30B-A3B | Binary LLM-judge answer + format kill; **no summary reward** | Each segment becomes its own episode; trajectory advantage broadcast to all segments | +4.5% training-free, +8.2% more with ReSum-GRPO; 1K samples |
| SUPO 2510.06727 (ACL'26) [V] | Qwen2.5-32B (CodeGym), Seed-OSS-36B (BC-Plus) | Outcome-only | Same advantage for all sub-trajectories, normalized **within the rollout group** (within the sub-trajectory group was worse, 42.1 vs 47.7) | CodeGym 47.7 vs GRPO 44.5 with a 4K working window; BC-Plus 53 vs 39. **Without overlong masking, summarization collapsed**: rollouts learned to finish inside one window and the summarize rate fell to 0 |
| Context-Folding / FoldGRPO 2510.11967 [V] | Seed-OSS-36B | Outcome + token-level penalties: −1 on main-thread tokens once context passes 50%, −0.2 for an off-scope branch (GPT-5-nano judge), −1 for a failed tool call | Per-token process rewards | BC-Plus 0.620 vs 0.386 for the untrained summary agent; **a plain summary agent with GRPO already reached 0.527.** The authors call sparse outcome reward alone "insufficient" for folding |
| AgentFold 2510.24699 [A] | 30B-A3B | SFT only | n/a | 36.2% BrowseComp |
| CompactionRL 2607.05378 [V] | GLM-4.7-Flash 30B-A3B, GLM-4.5-Air | Outcome-only, shared across execution + summary segments; summary metrics avoided on purpose | Per-segment GAE scaled by (γλ)^(tokens after) | Flash at ×4 compaction: SWE-V 50.5→56.0; removing summary training costs about 2 points (66.8→64.5). The executor's score depends on the summarizer: **a Qwen3.5-27B summarizer gave 55.5 vs 50.5 for self-summarization.** Summaries got *longer* during training |
| SelfCompact 2606.23525 [V] | incl. **Qwen3.5-4B**, Qwen3-4B | Training-free, rubric-gated trigger | n/a | Math, Qwen3.5-4B: 21.9 without compaction → 33.8 with SelfCompact. With fixed-interval summaries, **40% of Qwen3-4B's answer transitions went correct→wrong**; without the rubric it fell below baseline |
| AgeMem 2601.01885 [A] | incl. Qwen3-4B-Instruct | Step-wise GRPO; answer-only vs all-returns reward compared | — | 54.3% average reported (snippet) |

Pattern: every RL success is **≥3B, mostly 30B+**, and uses an **outcome reward broadcast across the reset**. None of the main RL papers uses a summary-level recall reward; FoldGRPO shapes context size, not summary content. No paper trains self-summaries at 0.8B. The nearest small-model evidence is SelfCompact (training-free), and it shows 4B summaries destroying information.

## 2. Distilling a dedicated small summarizer

- **ACON** 2510.00615 [V]: guideline-optimized gpt-4.1 compressor LoRA-distilled into Qwen3-14B, Qwen3-8B and Phi-4; keeps ">95%" of teacher accuracy at about 1% of the cost. A distilled compressor lifted a Qwen3-14B agent on AppWorld from 25.6 to 33.9. *Regime: smallest student is about 8B.*
- **ReSumTool-30B** [V]: SFT on ⟨conversation, summary⟩ pairs from DeepSeek-R1 and gpt-oss. It beats its base but not the 120B+ summarizers everywhere. The authors write that "smaller models often struggle to extract verifiable evidence". Nothing ≤7B tested.
- **Paritok-4B** 2608.24188 [A]: Qwen3-4B LoRA trained on gpt-4.1-mini labels. It is **extractive** (selects spans) and keeps 86–89% of uncompressed SWE-bench Lite solves at 26% of the context. 96% of identifiers and numbers in its output appear in the input, so extraction limits hallucination by construction.
- **Small-model learnability gap** 2502.12143 [A]: ≤3B models learn worse from long, strong-teacher traces; mixing in short or smaller-teacher traces helps.

**Does a dedicated 0.5–1B compactor beat self-notes?** No published evidence at that size; nothing below about 4B was found. CompactionRL's 27B-vs-self result and ReSum's "small models struggle" both point to a *stronger* summarizer helping, not a smaller one. If you build a small compactor, the evidence favours **extractive** (select or quote lines) over abstractive at 0.8B, because it cannot invent facts.

## 3. Rewards that score the summary directly

- QA-as-reward is long established (Arumae & Liu 1805.10392; Eyal et al. 1904.02321; Durmus et al. 2021.findings-emnlp.47): score a summary by whether a reader can answer questions from it. Seeded-fact recall (k/5) is the exact-match version, with no QA model to game.
- Gaming modes and guards:
  1. *Verbatim dumping or padding:* hard token cap on the note (refuse at the call site, as the repo already does), or recall per token.
  2. *Keyword stuffing without usable form:* score recall through **a reader answering from the note alone** (a frozen policy copy or a fixed small model), not a substring match.
  3. *Hallucinated facts:* penalize stated values that contradict the seeded values (precision as well as recall).
  4. *Recall decoupled from success:* seed **distractor facts** that are irrelevant to the task, so dumping everything costs precision.
- Shaping can hurt. MEM1's format reward cut EM from 0.709 to 0.466, and CompactionRL and ReSum avoided summary rewards on purpose. Keep any auxiliary reward small and gated (paid only when a note is written) and **never above the outcome reward**.

## 4. Small-model pitfalls

- **SFT→RL degradation is real:** MEM1's SFT collapsed on longer horizons where RL generalized; see also SFT-memorizes/RL-generalizes 2501.17161 [A] and the learnability gap above. This matches the internal warning, and 7 rows are too few to SFT anything reliably.
- **Summarization collapse under RL:** SUPO's policy learned to *avoid* summarizing when failed overlong rollouts were penalized. Mask them instead.
- **Qwen-specific caution:** spurious-reward gains on Qwen2.5-Math (2506.10947 [A]) mean a small Qwen RL gain needs a baseline rerun before it is believed. Same as the repo's k=4 noise-floor rule.
- **Fixed-interval compaction is lossy at 4B** (SelfCompact: 40% of transitions correct→wrong), and losses compound over rounds (Compaction Cliff 2608.22752 [A]: 53%→10% of rules kept after 5 rounds, measured on Sonnet).

## 5. Recommendation

**Lead: (a) RL the policy's own notes, after making training reach the trigger.**
1. **Force the reset in training:** lower the compaction budget for doc_digest training (e.g. trigger at 3–4K, or compact after round 3) so most rollouts cross at least one note. Without this, no method ever sees the note.
2. **Credit:** broadcast the group-normalized outcome advantage to the pre-note segment, the note and the post-note segment (SUPO/MemAgent). **Mask, don't penalize, rollouts that run out of rounds** (SUPO's collapse fix).
3. **Auxiliary reward:** λ·(k/5 recalled by a note-only reader), λ ≈ 0.2–0.3 of the outcome reward, plus a contradiction penalty, a hard length cap and 2–3 seeded distractors. Use the "facts" template as the scaffold (already 3–4/5) instead of adding a prohibition.
4. **Skip SFT on teacher notes** as the warm start. If you need one, use the policy's own best-of-N "facts" notes (rejection sampling), which avoids the teacher distribution shift.

**Alternative 1, run first as a measurement: (c) teacher as runtime compactor.** The same eval with DeepSeek V4-Flash writing the note is the cheapest test of whether note quality is the binding constraint, and CompactionRL's summarizer result says it plausibly is. It also produces labelled notes for (b). Costs: an external dependency at inference, and the policy never learns to *read* notes.

**Alternative 2: (b) distilled 0.8B compactor,** extractive only (select lines or quote facts), scored with the same k/5 metric. No literature supports an abstractive ≤1B compactor.

**What would change this:**
- Teacher-compacted runs win no more than self-notes in the "facts" style: compaction isn't the bottleneck; look at post-note behaviour.
- Forced-reset RL doesn't move recall above about 4/5, or outcome reward falls after the auxiliary reward is added (gaming): switch to (c) or an extractive (b).
- Inference must stay fully local and cheap: favour an extractive (b) over (c).
- Gains under 1 point at k=4 on 26 tasks are inside the measured noise floor; rerun the baseline before reading them.

## Sources
- MEM1 https://arxiv.org/abs/2506.15841 · https://github.com/MIT-MI/MEM1
- MemAgent https://arxiv.org/abs/2507.02259
- ReSum https://arxiv.org/abs/2509.13313
- SUPO https://arxiv.org/abs/2510.06727
- Context-Folding https://arxiv.org/abs/2510.11967
- AgentFold https://arxiv.org/abs/2510.24699
- CompactionRL https://arxiv.org/abs/2607.05378
- SelfCompact https://arxiv.org/abs/2606.23525
- AgeMem https://arxiv.org/abs/2601.01885
- ACON https://arxiv.org/abs/2510.00615
- Paritok-4B https://arxiv.org/abs/2608.24188
- TRACER https://arxiv.org/abs/2608.29363
- Compaction Cliff https://arxiv.org/abs/2608.22752
- Small Model Learnability Gap https://arxiv.org/abs/2502.12143
- SFT Memorizes, RL Generalizes https://arxiv.org/abs/2501.17161
- Spurious Rewards https://arxiv.org/abs/2506.10947
- QA rewards: https://arxiv.org/abs/1805.10392 · https://arxiv.org/abs/1904.02321 · https://aclanthology.org/2021.findings-emnlp.47
