# Math RL data + always-on GRPO loops for a local 4B agent (2026-10-13)

**TL;DR**
- **Math: a small dose is fine, not a fix.** Math-only *RL* on Qwen3-14B transferred to non-math tasks, while *SFT* on the same math made it forget (verified). But there's no tool-use benchmark evidence, and a 2026 paper shows reasoning and tool-use **compete** for the same weights in agentic RL (verified). Use math as a ≤10–20% side dish, or not at all; never as SFT.
- **Always-on: copy OpenPipe ART's shape** (serve latest LoRA → collect real rollouts → GRPO from latest → hot-reload), which is what we already half-have. prime-rl and Agent Lightning are multi-node designs.
- **The likely cause of r7's plateau is something we don't measure:** long RL runs hit entropy collapse; ProRL's guard is a KL penalty to a reference plus a hard reset of the reference and optimizer when validation stalls (verified). `grpo_q4.py` has no KL-to-reference and logs no entropy.
- Mixing ratios with per-domain results for math+agentic: not found.

## q1 Does math RL help or hurt tool use? (low-medium)
- **verified** — arXiv 2507.00432 (Qwen3-14B-Base, controlled, math-only data): "reinforcement learning (RL)-tuned models generalize well across domains, while supervised fine-tuning (SFT)-tuned models often forget general capabilities." Raw text in `src-2507.00432.txt`.
- **verified, with a correction to the brief:** in Table 1 the RL model is 40.6 vs SFT 23.5 on LiveCodeBench, but on ACPBench (agent planning) RL is **65.4 vs SFT 69.3**, i.e. RL is *lower* than SFT there. The "65.4 vs 10.7 base" comparison is against a *base* (non-instruct) model on multiple-choice, so it mostly measures format, not planning.
- No source gives math-RL vs base numbers on BFCL / tau-bench / SWE-bench / AppWorld for a 1.5–8B model. Transfer to *our* tool use is unproven.

## q2 Mixing ratios (not found)
- **verified** — arXiv 2602.00994 "Reasoning and Tool-use Compete in Agentic RL": joint training of reasoning and tool use gives "misaligned gradient directions, leading to training interference"; their fix (DART) uses **separate LoRA modules** for reasoning vs tool use and beats joint baselines on 13 retrieval-QA / NL2SQL benchmarks. Abstract in `src-2602.00994-abs.txt`. This is the disprove direction for "just add math".
- unverified leads: Guru (arXiv 2506.14965), where math/code/science benefit cross-domain but logic/simulation/tabular need in-domain; Modular Gradient Surgery (2602.02301), cross-domain interference in mixed batches.

## q3 Always-on systems (medium)
- **verified** — OpenPipe ART README (`src-art-readme.md`): "Completion requests are routed to the ART server, which runs the model's latest LoRA in vLLM." The server "runs independently on any machine with a GPU"; models are those supported by Unsloth; rewards come from your code or RULER (an LLM judge).
- unverified (brief only): prime-rl uses 3 async processes (orchestrator / vLLM / FSDP2 trainer), LoRA weights go via the filesystem, and "Single-GPU runs are supported for debugging". Agent Lightning (MIT, v1.0) has a gateway that captures traces, a rollout controller, and a verl trainer.
- Not covered: SkyRL, rLLM, Cursor-style online RL posts.

## q4 Long-run failure modes and guards (medium)
- **verified** — ProRL abstract (arXiv 2505.24864): the method "incorporates KL divergence control, reference policy resetting, and a diverse suite of tasks".
- unverified quotes (brief, WebFetch): temperature only "delays the onset of entropy collapse"; "When validation performance stagnates or degrades, we perform a hard reset of the reference model and optimizer"; the follow-up 2507.12507 says the KL term "may increasingly dominate the loss". Absolute Zero (self-play) reports unsafe CoT, with no mitigation.
- Not found: forgetting or reward hacking measured in a long *agentic* loop; replay guards with numbers.

## What this means for us (my judgment, not a source claim)
1. **Measure entropy first.** Log the mean token entropy (or mean −logprob of sampled tokens) and the pass@k spread per step. If r7's entropy fell across steps 61–70, that's the plateau.
2. **Add a KL-to-reference term** (reference = the round's start adapter, e.g. step 60) with ProRL-style resets: when the holdout and real tasks stall, reset the reference to the current best and reinit the optimizer.
3. **Math: only as a measured experiment.** If at all, use ≤10–20% verifiable math (GSM8K-hard / DAPO-style, exact-answer graded), as RL only, never SFT, and judge it on the holdout + real tasks + diag-eval. Separate LoRAs (DART) are the fallback if it interferes.
4. **Always-on = what we have, made continuous:** Bionic captures fumbles (`fumble.ps1`) → tasks with mechanical checks (`real_tasks`, hidden tests) → nightly GRPO round from the current best → gate on the sealed holdout + real tasks + diag-eval + canary → only then hot-swap Bionic's `--lora`. ART's architecture confirms the shape; we don't need its stack. Avoid LLM-judge rewards (RULER) for training, because mechanical checks are why our numbers can be trusted.

## Gaps
Tool-use transfer numbers for math RL at 4B; any mixing ratio with per-domain results; forgetting or reward hacking in continual agent loops; prime-rl / Agent Lightning claims not re-fetched.

Research budget: 13 searches, 12 fetches across 4 agents (+5 verification fetches by me).
