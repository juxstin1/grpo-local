goal: pick concrete numbers for the next (pod) GRPO round of a 4B tool-use agent: tasks per step, rollouts per
task, learning rate, LoRA rank, steps, loss variant, and how big/varied the task pool must be. Current: 4-8 tasks
per step (2.5 useful on average), 4 rollouts (+4 if all fail), lr 2e-5, ~6k trained tokens/step, 38 distinct hard
tasks + templated gym tasks; r7 plateaued.

known (do NOT re-find these):
  - Model: Qwen3.5-4B + LoRA, our own GRPO loop (importance weight vs Q4 sampler, capped), mechanical rewards,
    all-pass/all-fail groups dropped. Single 24GB-class consumer GPU locally; rented pods possible.
  - Prior research: math-RL transfer (2507.00432), reasoning/tool-use interference (2602.00994), ProRL KL+reset,
    OpenPipe ART architecture, Tmax / LEGO-RL group filtering. Don't repeat these.

questions:
  q1:
    ask: What exact GRPO/PPO hyperparameters did published agentic or multi-turn tool-use RL runs on <=14B models use:
         prompts (tasks) per step, rollouts per prompt, learning rate, number of steps, max turns, KL coefficient
         (or none), clip settings? Targets: DeepSWE (Agentica/rLLM, Qwen3-32B but recipe public), SkyRL-SQL / SkyRL-v0
         (SWE), ToolRL (2504.13958), ReTool, Agent-R1, OpenPipe ART-E (email agent, Qwen2.5 7B/14B), Search-R1, ZeroSearch.
    done-when: >=3 runs with at least batch size + rollouts per prompt + lr stated, each with a URL (paper table,
         config file, or blog) and model size.
    sources: GitHub config/yaml files > paper hyperparameter tables > official blog posts.
    disprove: n/a (descriptive)
    budget: 6/6
  q2:
    ask: What does the evidence say about LoRA for RL fine-tuning: rank needed, learning-rate multiplier vs full
         fine-tuning, sensitivity to batch size? Targets: Thinking Machines "LoRA Without Regret" (2025), Unsloth GRPO
         docs, any paper comparing LoRA vs full-parameter GRPO.
    done-when: a source stating a recommended LoRA rank and lr (or lr ratio to full FT) for RL, with a quote.
    sources: thinkingmachines.ai blog > Unsloth docs > arXiv.
    disprove: evidence that LoRA badly underperforms full FT for RL at small rank.
    budget: 4/4
  q3:
    ask: How many distinct training tasks/environments did agentic RL recipes use, and how were they generated or
         scaled (SWE-Gym, SWE-smith, R2E-Gym, Reasoning Gym, procedural/synthetic task generators, bug injection),
         including difficulty filtering before training?
    done-when: >=2 sources giving a task count and a generation method (e.g. "N synthetic bugs injected into repos").
    sources: arXiv > GitHub READMEs > HF dataset cards.
    disprove: n/a
    budget: 5/5
  q4:
    ask: Which GRPO loss/algorithm changes matter most at small batch and were adopted by agentic recipes:
         DAPO (clip-higher, dynamic sampling, token-level loss, overlong filtering), Dr. GRPO (drop std / length
         normalization), GSPO (sequence-level ratio), removing KL? Give the reported effect of each.
    done-when: DAPO's and Dr. GRPO's stated changes with their ablation numbers (quote), plus >=1 agentic recipe
         saying which it used.
    sources: arXiv papers (2503.14476 DAPO, 2503.20783 Dr. GRPO, GSPO) > recipe READMEs.
    disprove: ablations showing no gain.
    budget: 5/5
