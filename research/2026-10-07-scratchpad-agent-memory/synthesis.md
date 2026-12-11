# Scratchpad / memory tools for small agents: what others do (2026-10-07)

**TL;DR**
- Every paper that adds a memory/notes/fold action trains the model on that action; none leave it prompt-only. Most use RL (MEM1, MemAgent, Context-Folding, ReSum-GRPO). AgentFold is SFT-only.
- **Risk for us (verified):** Tmax reports that existing SFT datasets *degrade* Qwen3.5 (9B), even with a strong 27B teacher, and it skips SFT for Qwen3.5/3.6, using outcome-only RL. Our SFT-first plan on Qwen3.5-4B needs a before/after eval against r3 to prove it doesn't hurt.
- Perplexity's article is two-stage SFT then on-policy RL on Qwen3.5-122B/397B, but only from search summaries. The page returns 403, so its details are unverified. No scratchpad tool is documented there.
- Recommendation: add the scratchpad as an RL-trainable action (outcome reward, efficiency penalty), use SFT only as a small format warm-up gated on an eval, and do not mass-collect traces yet.

## Verification key
verified = fetched the primary page myself and saw the quote. unverified = from a subagent brief or search summary only.

## q1 Perplexity (unverified)
- Article "advancing search augmented language models" at research.perplexity.ai (308 -> perplexity.ai/hub/blog, then 403 on fetch). The title and its existence appear in search results.
- Recipe per search summary and Gate.io/BlockBeats reprints: SFT for deployment behaviors (abstention, instruction following, language consistency), then on-policy RL for accuracy and tool-use efficiency; efficiency penalty anchored on correct answers in the same group; base Qwen3.5-122B-A10B and 397B-A17B; FRAMES 57.3% at one tool call. **All unverified.**
- No Perplexity-authored arXiv paper found. No scratchpad/notes tool found in any Perplexity source.
- To close: open the page in a browser session (Chrome tool) and read it.

## q2 RL-trained memory actions (unverified, subagent brief, medium confidence)
- MEM1 (arXiv 2506.15841): Qwen2.5-7B Base, PPO, learned internal-state block, env reward only. MemAgent (2507.02259): RLVR with DAPO extension, overwrite memory per chunk, 7B/14B. Context-Folding (2510.11967): Seed-OSS-36B, branch/return actions, FoldGRPO. All train the action.
- Takeaway: memory actions are learned by outcome reward in verifiable environments, not by imitation.

## q3 Tool designs (partly verified)
- AgentFold (2510.24699): **verified** SFT-only, "without continual pre-training or RL"; fold is a learned operation inside the response; 36.2% BrowseComp.
- ReSum (2509.13313): unverified; trained summary tool (SFT, 9k pairs) plus ReSum-GRPO on 1K samples.
- Anthropic memory tool (`memory_20250818`): unverified from docs brief; client-side file commands view/create/str_replace/insert/delete/rename under /memories; no training claim. Letta: block-edit memory tools, no training claim.
- Takeaway for design: the file-style memory interface (create/str_replace/view) is the common shape and matches our existing file tools, so the scratchpad can be a reserved file the model edits with those tools plus a persistence guarantee across compaction.

## q4 Teacher-trace recipes (thin)
- SWE-smith (unverified brief): 5,016 Claude 3.7 trajectories, resolved-only filter, 32B student. Kimi K2, WebSailor, Tongyi, Nemotron: not verified. Does not answer whether to trim our mix.

## Extra, verified: Tmax (arXiv 2606.23321, 2026-06-22)
- "existing datasets seem to degrade Qwen 3.5's performance, likely due to it having undergone extensive post-training already."
- Their own SFT data with a Qwen 3.6 27B teacher "results in degraded performance for Qwen 3.5 9B, although it does aid Qwen 3 8B."
- "When training Qwen 3.5 and 3.6 models, we do not perform any initial SFT." Outcome-only RL. Bases include Qwen3.5 2B/4B/9B.
- Caveat: terminal tasks, not our gyms; teacher mismatch may matter. It still contradicts the assumption that teacher SFT is a safe warm-up.

## Implications for our harness
1. Add the scratchpad as a persisted file/tool visible across compaction, with the model deciding what to write. Its spec must still be defined; `scratchpad-v1` has no definition in the Bionic tree.
2. Train it with GRPO outcome reward plus a small tool-call/length penalty (Perplexity, MEM1 pattern), not mass imitation.
3. Before any SFT on the 294-trace mix, run a held-out eval of r3 vs r3+SFT. If it degrades (Tmax risk), drop SFT and use only the 12 note examples as a format primer or none.
4. Do not collect scratchpad traces from DeepSeek yet; one smoke trace after the tool exists.

## Gaps
- Perplexity primary text; Context-Folding paper body; ReSum/MEM1/MemAgent not independently re-fetched; q4 coverage mostly missing (Kimi K2, WebSailor, Tongyi, SWE-Gym, Nemotron).

Research budget: ~21 searches, ~26 fetches across 4 agents plus 5 fetches/1 search by me.
