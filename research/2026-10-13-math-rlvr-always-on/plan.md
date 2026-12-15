goal: decide (a) whether to mix math/verifiable-reasoning RL data into the next GRPO round of a local
4B tool-use agent, and at what share, and (b) what architecture to copy for an "always-on" loop that keeps
improving the agent from real usage without regressing it.

known (do NOT re-find these):
  - Model: Qwen3.5-4B, Q4_K_M GGUF + LoRA, served by llama-server; trained locally (1 consumer GPU) or on a rented pod.
  - Training: our own GRPO script (ops/grpo_q4.py): groups of 4-8 rollouts, drop all-pass/all-fail groups,
    rewards are mechanical end-state checks (files, hidden tests), plus a sealed holdout (86.4%) and 28 real tasks.
  - Recent round r7 (steps 61-70) was flat on holdout and lower on real tasks: plateau, not progress.
  - Next round already planned: SFT on teacher traces with edit diagnostics, then GRPO, 80% agentic / 20% plain chat.
  - Prior research (2026-10-07) already covered: group filtering (Tmax, LEGO-RL), MEM1/MemAgent outcome-only rewards.

questions:
  q1:
    ask: Does RL on math / verifiable reasoning data (GSM8K, MATH, DAPO-Math, "RLVR") transfer to, or harm,
         agentic tool-use / multi-turn coding performance in small (1.5B-8B) models? Look for papers or tech reports
         with a controlled comparison (math-only vs agentic-only vs mixed), e.g. "Does Math Reasoning Improve General
         LLM Capabilities?" (2025), Qwen3 tech report RL stages, Nemotron/AceReason, SimpleTIR, ToRL, ReTool.
    done-when: at least one source with numbers on an agentic or tool-use benchmark (BFCL, tau-bench, SWE-bench,
         ToolBench, AppWorld) for a math-RL'd model vs its base, and a stated effect (up/down/none).
    sources: arXiv paper pages/abstracts and their tables > official tech reports > blog posts.
    disprove: a controlled result showing math-RL lowers tool-use / agent scores (negative transfer / forgetting).
    budget: 5/5
  q2:
    ask: When math and agentic/tool data are MIXED in one RL run, what mixing ratios or curricula are reported
         (e.g. "multi-domain RL", Guru dataset, "Reasoning Gym", "mixture of RL data", General-Reasoner), and what
         happened to each domain's score vs single-domain training?
    done-when: a source giving an explicit ratio/curriculum and per-domain results.
    sources: arXiv > GitHub READMEs of the datasets > blogs.
    disprove: sources reporting interference where mixing lowers the agentic domain.
    budget: 4/4
  q3:
    ask: What open frameworks/systems run RL for agents continuously or online from real usage ("always-on",
         continual RL, online RL from production traces), e.g. OpenPipe ART (+ RULER), Agent Lightning (Microsoft),
         prime-rl / INTELLECT async RL, SkyRL, rLLM, verl agent loop, Cursor/Windsurf online RL blog posts?
         For each: architecture (rollout collection, reward source, async trainer, LoRA hot-swap), single-GPU support.
    done-when: for >=3 systems, a README/doc/blog URL stating how rollouts are collected and how the policy is updated,
         and whether a single consumer GPU / LoRA is supported.
    sources: GitHub READMEs/docs > official blog posts > papers.
    disprove: n/a (descriptive).
    budget: 6/6
  q4:
    ask: What failure modes are reported for long-running / continual / self-improving RL loops for LLM agents
         (entropy or mode collapse, reward hacking, catastrophic forgetting, self-generated-task drift), and what
         guards did they use (KL to reference, replay of old data, held-out regression gates, entropy bonus,
         curriculum, task filtering)? e.g. "self-evolving agents", Absolute Zero, SWE-RL, ProRL (prolonged RL), DAPO.
    done-when: >=2 sources naming a concrete failure in a long run and the mitigation used, with numbers or a quote.
    sources: arXiv > tech reports > blogs.
    disprove: n/a.
    budget: 5/5
