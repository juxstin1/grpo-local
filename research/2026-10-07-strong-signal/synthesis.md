# Strong training signal for scratchpad/goal use (2026-10-07)

**TL;DR**
- Published memory-agent RL (MEM1, MemAgent) uses final-answer reward only, no note term. Our gym graders and the fresh-instance-from-note check are stronger than anything found.
- Filter GRPO groups: drop all-pass and all-fail (Tmax, LEGO-RL); a 0.2-0.8 band is unverified for agents. A 3B agent paper (Nanbeige4.2) trains on the relatively easy tasks.
- Public long-context sets are mostly evals, not reward sources. Only MemAgent's HotpotQA-derived data (Apache-2.0, rule-based verifier) looks usable for RL.
- Keep the goal as a validated field and reward goal retention with a control that drops the goal.

## Verification
All claims below are from subagent briefs (summarizing fetches), not raw page text. None re-fetched by me. Treat as unverified until quoted from the source.

## q1 datasets (medium)
- MemAgent HotpotQA-derived data: Apache-2.0 repo, rule-based `\boxed{}` verifier. Usable.
- LongBench v2: Apache-2.0, 503 MC items, programmatic, but one "train" split of 503, so no held-out set if used for RL.
- BrowseComp-Plus: MIT, 830 queries, grader unstated, test split only.
- LongMemEval: MIT, GPT-4o judge, no train split: eval only.
- LoCoMo: license unconfirmed: skip. HotpotQA/RULER licenses not checked.

## q2 reward design (low)
- MEM1 and MemAgent: outcome reward only; MEM1 says no intermediate or format rewards and reports reward exploitation (formatting over content), prevention not found.
- Context-Folding FoldGRPO: only paper with fold-specific process penalties (unfolded token, out-of-scope); values unverified (paper body unreadable).
- No note-quality grader or fresh-instance-from-note reward found anywhere. Ours (handoff-gym) is novel relative to these sources.

## q3 task selection (medium)
- Tmax: drops zero-pass samples and zero-std groups, active sampling, 32 rollouts/prompt, 8 prompts/batch.
- LEGO-RL: rollout screening with a separate model; 8 rollouts, groups at 0/8 or 8/8 give no signal. Keep-band garbled.
- Nanbeige4.2-3B: keeps short-trajectory, higher pass@8 tasks.
- 0.2-0.8 band: math-only snippet, unverified for agents.

## Plan
1. Grind high-pass families on fresh roots; screen with 4-8 rollouts; drop 0/N and N/N groups.
2. doc_digest/gather_produce: easier tiers or teacher-started episodes before RL.
3. Goal as a validated row field; first facts.md write carries Goal + Progress; reward fresh-instance finish; control copy without the goal must fail.
4. Use LongMemEval/LongBench v2 as sealed evals, not training.

## Gaps
Context-Folding rewards, MEM1 hacking mitigation, Harness-1/WebSeer/ASearcher/Tongyi, NoLiMa/MRCR/Loong/InfiniteBench.

Research budget: ~14 searches, ~14 fetches across 3 agents.

## Update: Context-Folding paper text (pasted by user, 2026-10-07) -- verified from source
- Reward: binary outcome R in {0,1} plus token-level process term Q in the advantage: clip(R+Q,0,1). Unfolded-token penalty Q=-1 on main-thread tokens once main context > 50% of the limit (except branch-creating turns); out-of-scope penalty Q=-0.2 on a branch's tokens, judged by GPT-5-nano from branch prompt + returned message; failure penalty Q=-1 on failed tool-call turns.
- Stated failure modes under outcome-only reward: (i) token-heavy work left in the main context, (ii) agent never "returns" and keeps working inside the branch. FoldGRPO vs plain GRPO: +7.7% BrowseComp-Plus, +1.6% SWE-Bench Verified; main trajectory ~8K tokens over >100K processed.
- Task selection (SWE): 8 baseline rollouts per instance, keep success rate in (0, 87.5%] -> 740 instances. Difficulty tiers by acc@8: easy >=87.5%, hard 0%.
- Setup: Seed-OSS-36B, VeRL, rollout batch 32, group 8, lr 1e-6, no KL, clip 0.2/0.28, 50 steps (~2 epochs), 32K window, up to 10 branches. No SFT stage described.
- Caveat: fold actions are branch/return tools, not a notes file; 36B base, not 4B.
