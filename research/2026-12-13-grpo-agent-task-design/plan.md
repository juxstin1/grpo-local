goal: Decide what our next GRPO training tasks should look like (difficulty, reward, turn budget, count, breadth) for a ~4B local agent (Qwen3.5-4B, LoRA) doing real jobs: C++/JUCE plugin edits with a compiler, folder cleanup, README accuracy. Evidence must come from people who trained models and reported numbers (papers with ablations, lab/practitioner training write-ups), not opinion pieces.

known (do NOT re-find these; already verified in research/2026-12-11-local-work-training-targets and research/2026-10-13-grpo-recipes):
  - SFT then RL beats RL-only at 4B (EnvFactory, Qwen3-4B BFCL-MT 33.50/44.25/48.50 vs RL-only 41.38).
  - Environment breadth matters (EnvFactory 85 envs / 2,575 tasks); error-recovery RL (Fission-GRPO) +4.5 at 4B.
  - DAPO: dynamic sampling (drop all-pass/all-fail groups, over-sample) and overlong filtering; DeepSWE masks max-step/timeout episodes ("compact filtering"), 4.5K R2E-Gym tasks, ~200 steps, Qwen3-32B 23->42%.
  - LoRA rank 1-32 fine for RL, lr ~10x full FT (Thinking Machines "LoRA Without Regret").
  - ToolRL batch 512 x 4 rollouts; task-source repos (SWE-Gym, R2E-Gym, SWE-smith, AppWorld, SETA, Terminal-Bench) and their licenses.
  - Our own data: 4B model fails JUCE tasks mostly by running out of a 24-round budget and by not knowing JUCE API; 33/54 zero-reward training episodes hit an 8-round cap.

questions:
  q1:
    ask: In RL/GRPO training of LLM agents on multi-turn tool or coding tasks, what task difficulty (base-model pass rate band) and what turn-budget schedule did trainers use, and what did their ablations measure? Look specifically at AgentGym-RL (ScalingInter-RL, arXiv 2509.08755), RAGEN/StarPO (arXiv 2504.20073), SkyRL-v0 / SkyRL-SWE (NovaSky blog or arXiv), DeepSWE data filtering, and any "online difficulty filtering" or pass@k-band selection paper that reports agentic or code results.
    done-when: at least two sources each give (a) the pass-rate or difficulty selection rule they used OR the turn-budget schedule, and (b) a number comparing it against an alternative (ablation table row or figure value), with the URL and an exact quote.
    sources: arXiv HTML full text (arxiv.org/html/<id>) > official project blog / GitHub README > model card. Not Medium, not LinkedIn, not summaries.
    disprove: ablations showing no difference between difficulty-filtered and unfiltered task sets, or that a fixed large turn budget matched a curriculum.
    budget: 5/5
  q2:
    ask: For RL on multi-turn tool-using or code-editing agents, does a binary outcome reward beat partial-credit / shaped / per-turn rewards (fraction of tests passed, format reward, turn-level credit, process rewards), according to ablations? Check: ToolRL reward-design ablations (arXiv 2504.13958), MT-GRPO turn-level credit (Zeng et al. 2025, "Reinforcing Multi-Turn Reasoning in LLM Agents via Turn-Level Credit Assignment"), SWE-RL (Meta, arXiv 2502.18449), Kevin-32B multi-turn CUDA RL (Cognition blog), RLEF (arXiv 2410.02089), and any 2025-2026 paper that compares binary vs partial test reward for code agents.
    done-when: at least two ablation results (number vs number, same model, only the reward changed), with URL and quote, OR an explicit statement by the authors with the measured effect.
    sources: arXiv HTML full text > official blog with numbers > GitHub README.
    disprove: ablations where partial credit or process reward clearly beat binary outcome for multi-turn agents (report those just as carefully).
    budget: 5/5
  q3:
    ask: What task- or environment-design failures did teams report while RL-training agents (reward hacking that came from the task/verifier, e.g. editing tests or exploiting the grader; collapse such as RAGEN's "echo trap"; tasks too hard giving zero signal; infrastructure errors scored as failures; episode length blow-up), and what fix did they report with a measured effect? Check: Kevin-32B (Cognition), RAGEN, DeepSWE/rLLM blog, SkyRL blog, Prime Intellect INTELLECT-3 or verifiers/Environments Hub write-ups, METR or Anthropic/OpenAI reward-hacking reports that involve coding-agent RL environments.
    done-when: at least three distinct failure modes, each with the source URL, an exact quote describing the failure, and the fix (with a number if one was reported).
    sources: primary write-ups by the training team (blog, paper, model card) > talks/transcripts > secondary coverage (only to locate primaries).
    disprove: n/a (this is a catalogue); mark any failure that has no reported fix as "no fix reported".
    budget: 5/5
  q4:
    ask: What results exist for RL with execution/compiler feedback on small models (<=8B, ideally 3-8B) doing multi-turn code repair or terminal tasks: model, task source and count, turn budget, reward, and before/after numbers? Check: RLEF (arXiv 2410.02089, Llama 3.1 8B), SkyRL-v0 7B/8B results, SWE-smith or SWE-Gym small-model RL numbers, SETA / camel-ai terminal RL results, Nemotron or Qwen small agentic coding RL reports, and any C or C++ specific compile-error repair RL work.
    done-when: at least two small-model (<=8B) results with before/after numbers, the task count, and the turn budget (or a statement that it was single-turn), with URL and exact quote; plus a yes/no on whether any C/C++ compile-repair RL work with numbers exists.
    sources: arXiv HTML full text > HF model card > official blog > GitHub README.
    disprove: reports that small models (<=8B) gained nothing or regressed from multi-turn execution-feedback RL.
    budget: 5/5
