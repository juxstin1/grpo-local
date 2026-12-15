# Report A: The compaction lifecycle in production agents

Date: 2026-10-14. A research subagent wrote this and the parent session saved it verbatim. The parent did not re-check the sources.
Tags: **[src]** read in source code, **[doc]** vendor docs, **[meas]** measured with a stated method, **[claim]** no published method, **[2nd]** secondary source. No system below documents whether thinking is on during the summary call.

## Comparison

| System | Trigger | Writer | Pinned verbatim / restored | Reset shape | Eval |
|---|---|---|---|---|---|
| **Claude Code** | Proactive, about 13k below the window [2nd]; manual `/compact <focus>`; clears old tool outputs first [doc]; stops with a "thrashing" error on repeated refills [doc] | Same model [doc] | Up to 5 recent files (50k budget), CLAUDE.md, user requests and key snippets [2nd, doc]; "Compact Instructions" steer it [doc] | Summary plus re-attached files, then continues automatically | None published; users report repeated work, lost rules and drift (#18477, #21925, #13337) |
| **Codex CLI** | `auto_compact_token_limit` = min(config, 90% of window); on overflow, retries after dropping the oldest item [src]; `/compact` | Same model, normal turn with `prompt.md` (progress, decisions, constraints, next steps, critical data) [src] | **All user messages verbatim, newest first, up to 20k tokens**, plus the initial context re-injected [src] | User messages + summary prefixed "Another language model started to solve this problem… avoid duplicating work"; source warns "multiple compactions can cause the model to be less accurate" [src] | None |
| **OpenHands** | Event count (`max_size` 80 or 120) or tokens; on overflow, a `CondensationRequest` [src] | Dedicated `llm`, can differ from the agent's [src] | First 4 events (`keep_first`: system + task) plus the recent tail [src] | Middle becomes one summary event; previous summary is fed back in; template USER_CONTEXT / TASK_TRACKING / COMPLETED / PENDING / CURRENT_STATE / CODE_STATE / TESTS / CHANGES / DEPS / VCS [src] | 54% vs 53% baseline, up to 2× lower per-turn cost [meas, thin setup]; ten condenser types [src] |
| **SWE-agent** | Every turn, deterministic | Code | Instance template; last n observations [src] | Older outputs become "(N lines omitted)"; superseded file windows elided [src] | JetBrains study [meas] |
| **Aider** | History > clamp(input/16, 1k, 8k) tokens; background thread [src] | **Weak model**, main model as fallback [src] | Newest ~50% kept verbatim; chat files re-sent every turn [src] | Recursive halving, depth ≤ 3, first-person summary naming files and functions [src] | None |
| **Cline** | "Approaching the limit", no number given [doc]; `new_task` handoff tool [doc] | Same model; non-Claude models fall back to truncation [doc] | Checkpoints for rollback [doc] | Summary replaces history, or a fresh task with a `<context>` block | None |
| **Roo Code** | Percentage slider; on overflow cuts 25% and retries; no re-condense within 2 messages [doc, src] | **Same model on purpose**: docs warn a different model degrades tool-call summaries [doc] | `<command>` blocks from the first message, kept as "Active Workflows" [src] | Summary onward; recursive [src] | None |
| **Goose** | min(80% of window, 225k); old tool outputs summarized in the background first [doc] | Not documented; prompt in `compaction.md` [doc] | Full transcript, UI only | Summary; can fall back to truncate, clear or ask the user [doc] | None |
| **LangChain SummarizationMiddleware** | Configured, e.g. `("tokens", N)` [src] | Any model [src] | Last 20 messages; never splits a tool call from its result [src] | One HumanMessage: SESSION INTENT / SUMMARY / ARTIFACTS / NEXT STEPS, **each filled or "None"** [src] | None |
| **Letta** | Window overflow [doc] | **Cheaper default** (Haiku, gpt-5-mini, Flash) or `self_compact_*` [doc] | ~70% newest messages; memory blocks pinned; evicted messages stay searchable [doc] | Sliding window (30% summarized, +10% steps) [doc] | None |
| **Cursor** | When context fills [blog] | Not stated | **Full chat saved as a greppable file**; long tool outputs to files [blog] | Summary plus file reference | 46.9% token cut on MCP [claim] |
| **Others** [2nd: 2609.00006] | Gemini CLI 50%, Hermes 50% (64k floor), Pi = window − 16k | Hermes uses an auxiliary model | Pi keeps cumulative read and modified file lists; OpenCode keeps the last 2 user turns and the newest 40k of tool output | OpenCode, Pi and Hermes merge incrementally | — |

## Measured evaluations

- **JetBrains, "The Complexity Trap"** (2508.21433) [meas]. SWE-agent on SWE-bench Verified, 5 configurations.
  - Masking observations older than 10 turns matched or beat LLM summarization at ~50% of the cost (Qwen3-Coder-480B: 54.8% masking, 53.8% summary, 53.4% raw).
  - **Summaries made trajectories 13–15% longer.** Summary calls were up to 7.2% of cost and rarely hit the cache. A critic-enhanced summarizer did not help.
  - Best setup was a hybrid: mask first, summarize late (N=43).
- **Factory probe eval** [meas]. 36k production messages; probes at each compression point graded 0–5 by a blind GPT-5.2 judge.
  - Scores: their anchored incremental summary 3.70, Anthropic 3.44, OpenAI 3.35.
  - **Artifact tracking was the worst dimension for every method (2.19–2.45).** OpenAI's compactor dropped file paths.
  - Their recommendation is a separate artifact index.
- **ACON** (2510.00615) [meas]. Compression guideline refined from failure pairs, then distilled into Qwen3-8B, Qwen3-14B and Phi-4. Peak tokens fell 26–54%, students kept >95% of teacher accuracy, small agents gained up to 46%.
- **ReSum-GRPO** (2509.13313) [meas]. Trajectory advantage broadcast to every segment; +8.2% over ReAct.

## Design lessons for a 0.8B–4B policy

1. **Mask deterministically first; summarize last.** The only head-to-head comparison found masking at least as good, and summaries made runs longer. Keep the trimmer as tier 1 and write the note only when masking can't fit the budget.
2. **Never make the policy's note the only place facts are kept.** Every system that holds up keeps state outside the summary. Even frontier compactors score ~2.3/5 on artifacts, so a 4B writing "Done: None" is the expected failure. Have the harness build a fact/artifact ledger (queries run with their key results, files touched, facts found) and pin it next to the note.
3. **Build "Don't repeat" from the tool-call log, not from the model.** Asking in prose ("avoid duplicating work") still produces repeated work. Pin a deterministic list of commands already run, each with its outcome. Optionally refuse an exact repeat once, as a tool observation.
4. **Keep a verbatim recent tail.** The gym's reset (task + plan + tree + note) is harsher than every surveyed system. Keep the last k tool-call/result pairs, never splitting a pair.
5. **Use fixed sections, each filled or "None", and merge incrementally.** Regenerating the summary from scratch is what causes summary-of-summary drift. Have code pre-fill the sections it can (files, commands) so the model writes only Hypothesis and Next step.
6. **Choose the summary writer deliberately.** Systems split: Roo uses the same model, while Letta, Aider and Hermes use a cheaper one. ACON shows a distilled 8–14B student keeps >95% of the teacher's value. If the note stays a policy action under GRPO, broadcast the advantage to the note segment.
7. **Keep raw history recoverable.** A greppable `history.log` in the sandbox lets a 4B get a dropped fact back with one tool call.
8. **Measure the note with probes and downstream counts.** Add artifact recall, repeated calls after the reset, and turns-to-finish versus a masking-only control. Add anti-thrash guards and a reactive overflow fallback.

**Unverified:** Claude Code's internal thresholds and file budget (from a 2026 source survey), Cline's trigger number, Goose's writer, Cursor's A/B figure, and the OpenHands benchmark setup.

## Sources
- Codex: https://github.com/openai/codex/tree/main/codex-rs/prompts/templates/compact · https://github.com/openai/codex/blob/main/codex-rs/core/src/compact.rs · https://github.com/openai/codex/blob/main/codex-rs/protocol/src/openai_models.rs
- Claude Code: https://code.claude.com/docs/en/how-claude-code-works · https://platform.claude.com/docs/en/build-with-claude/compaction · https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Claude Code issues: https://claudeissues.com/issue/18477-bug-after-compaction-claude-code-often-tries-to-re-do-what-it-had-just-been-work · https://claudeissues.com/issue/21925-design-flaw-context-compaction-destroys-workflow-no-claude-md-reload-no-pause-au · https://claudeissues.com/issue/13337-bug-auto-compact-loses-context-and-repeats-previous-actions
- OpenHands: https://raw.githubusercontent.com/OpenHands/software-agent-sdk/main/openhands-sdk/openhands/sdk/context/condenser/llm_summarizing_condenser.py · https://github.com/OpenHands/OpenHands/tree/0.59.0/openhands/memory/condenser/impl · https://docs.openhands.dev/sdk/arch/condenser · https://openhands.dev/blog/openhands-context-condensensation-for-more-efficient-ai-agents
- SWE-agent: https://github.com/SWE-agent/SWE-agent/blob/main/sweagent/agent/history_processors.py
- Aider: https://github.com/Aider-AI/aider/blob/main/aider/history.py · https://github.com/Aider-AI/aider/blob/main/aider/coders/base_coder.py · https://github.com/Aider-AI/aider/blob/main/aider/models.py
- Cline: https://docs.cline.bot/features/auto-compact · https://docs.cline.bot/exploring-clines-tools/new-task-tool
- Roo: https://roocodeinc.github.io/Roo-Code/features/intelligent-context-condensing · https://github.com/RooCodeInc/Roo-Code/blob/main/src/core/condense/index.ts
- Goose: https://goose-docs.ai/docs/guides/sessions/smart-context-management
- LangChain: https://github.com/langchain-ai/langchain/blob/master/libs/langchain_v1/langchain/agents/middleware/summarization.py · https://docs.langchain.com/oss/python/langchain/short-term-memory
- Letta: https://docs.letta.com/v1-sdk/messages/compaction/
- Cursor: https://cursor.com/blog/dynamic-context-discovery
- JetBrains: https://arxiv.org/abs/2508.21433 · Factory: https://factory.com/news/evaluating-compression · ACON: https://arxiv.org/abs/2510.00615 · ReSum: https://arxiv.org/abs/2509.13313 · Harness survey: https://arxiv.org/abs/2609.00006
