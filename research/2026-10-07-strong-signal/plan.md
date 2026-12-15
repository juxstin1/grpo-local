goal: Pick task sources and reward/grading signals that give a strong, hard-to-game training signal for a Qwen3.5-4B agent that must use a scratchpad file (facts.md) and handoff notes across context resets (8-32k windows). Feeds SFT trace collection (teacher DeepSeek-V4-Flash) and outcome-GRPO.
known:
  - Already surveyed (docs/ONLINE-TASK-SOURCES-2026-10-03.md): NVIDIA Nemotron Terminal Synthetic Tasks, Ai2 TMax-15K, HotpotQA, MIT Markdown fixtures. Don't re-find these.
  - Verified: Tmax (arXiv 2606.23321) says SFT degrades Qwen3.5 and uses outcome-only RL; ReSum/AgentFold/MEM1/MemAgent/Context-Folding train memory actions (see research/2026-10-07-scratchpad-agent-memory/synthesis.md).
  - Our digest gym grades a saved SUMMARY.md against confirmed facts and decoys; 46/48 hinted attempts reset but 0 wrote facts.md.
questions:
  q1:
    ask: Which public, verifiable long-horizon benchmarks/datasets REQUIRE carrying information across context resets or very long inputs (e.g. MemAgent's RULER-HotpotQA long-context QA, BrowseComp-Plus, LongMemEval, LoCoMo, MRCR, NoLiMa, Loong, InfiniteBench, LongBench v2)? For each: size, license, whether answers are exact-match/programmatic, whether train splits exist, and contamination risk vs a Qwen3.5 cutoff.
    done-when: >=5 datasets with dataset card or paper quote giving size, license, and grader type.
    sources: HF dataset cards > arXiv > GitHub README
    disprove: Datasets lack permissive licenses or programmatic graders (then they're unusable as RL reward).
    budget: 5/5
  q2:
    ask: What reward/grading designs give a strong signal for memory/note use specifically? Cover Context-Folding FoldGRPO dense process rewards, MEM1, MemAgent multi-conv DAPO, and any "counterfactual note" / fresh-instance-from-note rewards or note-quality graders. What reward-hacking failures did they report and how did they prevent them?
    done-when: >=3 papers with a quoted reward definition and a quoted failure/hacking observation.
    sources: arXiv > project pages > GitHub
    disprove: Papers use only final-answer reward with no note-specific term (then outcome-only is the standard).
    budget: 5/5
  q3:
    ask: How do recent agent-RL papers (2026 preferred: Tmax, Harness-1, WebSeer, ASearcher, Tongyi DeepResearch) construct training tasks with difficulty control and verifier diversity, and what pass-rate band do they select for GRPO (e.g. keep tasks with 0.2-0.8 pass rate)? Include any note about group size, rollouts per task, and dropping all-pass/all-fail groups.
    done-when: >=3 papers with a quoted task-selection or pass-rate filtering rule.
    sources: arXiv HTML > GitHub README > HF cards
    disprove: Papers report no difficulty filtering.
    budget: 5/5
