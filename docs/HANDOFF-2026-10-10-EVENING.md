# Handoff 2026-10-10 evening: Bionic fixes merged; GRPO design picked; Q4-vs-bf16 gap measurement half done

## Headline
- **Bionic PRs #12 and #13 are merged** (user confirmed).
  - #12: `shell_command` runs through Git Bash on Windows (falls back to `cmd`), and loop0's MCP tools are hidden from the model.
  - #13: chat streams in arrival order. Spec SSE parsing, tool cards appear live, "Thinking..." ends at the first answer text or tool call, and redraws are batched every 16 ms.
- **GRPO design, agreed with the user:**
  - The Q4 model in llama-server generates the rollouts, so the reward comes from the model that ships.
  - A bf16 + LoRA trainer applies the update, with a capped importance ratio to correct the Q4/bf16 gap.
  - Tools run on Windows.
  - Back pocket: vLLM on a pod. The user dislikes the tunnel route (files get lost, slow).
- **Step 1 is measurement only, no loop:** is the Q4/bf16 gap small enough to correct with a capped ratio? Half done; see "Open" below.

## Results so far (runs/pilots/q4-bf16-gap-1010/)
- **Token alignment works.**
  - The prompt is rendered with the HF tokenizer and sent to llama-server as token ids. The sampled ids come back, and bf16 scores those same ids.
  - Vocab: GGUF has 248,320 tokens and HF 248,077. The 243 extra are all `[PAD…]`; every real token is identical.
- **Log-probs from llama-server are pre-sampler.** They are a plain softmax of the raw logits (`get_token_probabilities`, server-common.cpp). With `samplers:["temperature"]`, T=1, they are exactly the distribution being sampled.
- **First gap numbers** (merged Q4 vs bf16, round 1 only, 456 tokens, and the attempts were duplicates, so treat these as weak):

  | family | mean diff | mean abs diff | p95 | max | outside [0.5, 2] |
  |---|---|---|---|---|---|
  | file_work | +0.005 | 0.005 | 0.035 | 0.10 | 0% |
  | doc_make | −0.023 | 0.038 | 0.18 | 0.85 | 3.6% (1 token) |
  | office_draft | +0.002 | 0.003 | 0.016 | 0.13 | 0% |

- **Identical attempts: solved.**
  - The seed works; same seed means same output, with the cache on or off.
  - But consecutive seeds (1000, 1001, …) give the same sample on this build.
  - Use a random 31-bit seed per request (`random.SystemRandom().getrandbits(31)`). That gave 4 of 4 distinct on doc_make.
  - Some round-1 repeats are genuine: the SFT model is confident there (whole-reply probability 0.34–0.77). The episodes diverge later.
- **LoRA to GGUF: solved.**
  - Upstream `convert_lora_to_gguf.py` fails on Qwen3.5 linear-attention layers: the V-head reorder can't reshape a LoRA's input dimension, and it can't `torch.cat` LoRA factors.
  - `ops/convert_lora_qwen35.py` patches only its own process: row permutations go to B, column permutations to A, and a cat of row slices concatenates the B's.
  - Verified exact (max diff 0.0 against the dense reorder). Converts in 8 s, 30 MB.
  - Output: `runs/pilots/q4-bf16-gap-1010/lora-sft-1008.f16.gguf`.
- **Hot-swapping adapters isn't possible.** `POST /lora-adapters` on b8683 only changes the scale of adapters loaded at startup, so a new adapter file means a restart. Restart time is not measured yet.
- **Memory:**
  - bf16 + LoRA load: 9.5 GB as torch sees it.
  - One backward pass on 3,335 tokens with gradient checkpointing: torch peak 12.0 GB.
  - Torch's `mem_get_info` can't see llama-server's Vulkan VRAM, so the card-level numbers in the first report undercount the server.
  - Use the Windows counter `\GPU Adapter Memory(*)\Dedicated Usage` instead (`CardVram` in gap2).
- **Speed:** 44 tok/s with the plain sampler + `n_probs=1`, against ~125 in the app. Cause not yet measured.
  - There's no "sampled token only" log-prob option; `n_probs=1` is already the minimum.
  - Candidates: the plain full-vocab sampler, or `--backend-sampling` (experimental). Both are tested in gap2.

## Open: the bigger measurement (`ops/q4_bf16_gap2.py`, written, not run to completion)
- **What it does:**
  - Both generators, one at a time: `lora` (base Q4 + converted LoRA via `--lora`, the loop's path) and `merged` (`4b-r3sft.Q4_K_M.gguf`, the comparison).
  - 3 train-seed tasks × 3 families (file_work, doc_make, office_draft) × 4 attempts, up to 3 rounds each. Tool calls are parsed and run through the gym's Bionic mirror, so later rounds include tool results.
  - Speed check (log-probs on/off, Bionic chain) and a `--backend-sampling` check (same seed, compare tokens and log-probs).
  - Cold and warm restart time.
  - bf16 scoring with the lora server resident, backward passes on the longest and the median sequence, card VRAM peaks.
  - Report: per arm, by family, by round, plus per-sequence KL. Output in `runs/pilots/q4-bf16-gap-1010/gap2/`.
- **Smoke test:** `set GAP2_SMOKE=1` (1 task per family, 1 attempt), output in `gap2-smoke/`. It was killed by Claude Code's low-RAM reaper (1.4 GB free of 32.6) before finishing. The user hasn't re-authorised the run yet.
- **Run it through ops, not as a harness background job:**
  `.\ops\ops.ps1 start q4-bf16-gap2 C:\Users\juxxs\vllm\grpo-local -Cmd "set GAP2_SMOKE=1 && .venv\Scripts\python.exe -u ops\q4_bf16_gap2.py"`, then the same command without the smoke flag.
- **RAM:** bf16 loads through CPU RAM, so it needs about 9 GB free. Other users seen were a Java app (5 GB) and the user's `harness.train_data.distill` job (python 13448). Don't touch those.
- **Decision rule once it's done:** go/no-go on a capped ratio, and the cap (the user expects a value like 2). If the gap is too big, the first fallback is a Q8_0 GGUF as the generator.

## Changed today
- **Bionic (`C:\Users\juxxs\bionic`):**
  - PR #12 (`fix/local-model-tools`) and PR #13 (`fix/stream-ordering`): merged.
  - `fix/local-model-defaults` (`ddf7fcc`, local, not pushed): external skills off by default. It's based on the user's unpushed `0bf8dde` stack (the skills switch only exists there), so it should go out together with those 4 commits.
  - Worktrees `llama-studio-local-defaults`, `-local-tools` and `-stream` each have `node_modules` as a junction to the main checkout. They can be removed now that the PRs are merged.
- **grpo-local `ops/`:**
  - `q4_bf16_gap.py`: first measurement.
  - `q4_bf16_gap2.py`: the full one.
  - `convert_lora_qwen35.py`: the LoRA converter fix.
  - `q4_seed_debug.py`: the seed investigation.
- **Claude setup:**
  - The NRAD stop hook has been removed from `~/.claude/settings.json` (backup at `settings.json.bak-nrad`); it was doubling every reply.
  - The global `CLAUDE.md` Style section now says: end every report with "Next:" (what to do now, or 2–3 options with a pick), and finish the job rather than the minimum.
  - Memory: `feedback-short-replies-be-proactive` (short replies, under ~1,200 characters, always with a Next line), and `project-next-collection-match-bionic` now notes that bash is live in the app.

## Gotchas
- **ROCm torch on Windows can hang at interpreter exit** while still holding VRAM. End scripts with `os._exit(code)`, after printing any traceback.
- **Never use consecutive llama.cpp seeds** for multiple attempts at the same task.
- **`fla` and `causal_conv1d` aren't installed.** HF Qwen3.5 uses the slow torch path for linear attention: fine for scoring, too slow to generate with.
- **Claude Code's harness kills background shells when RAM gets low,** but their child processes keep running. Check for orphaned `python` and `llama-server` processes.

## Next
1. **(Recommended)** Once the user says go and RAM is free, run the gap2 smoke test, then the full run, both via ops. Then report the gap table by family and round, memory, restart time and speed, plus go/no-go with a cap value.
2. If it's a go: build the loop. Q4 + `--lora` generates; the server restarts with the newly converted LoRA after each optimizer step; bf16 computes the update with the capped ratio; tools run on Windows.
