# Mission 2 (plan): eval the seven Q4_K_M files on llama-server

Question: as shipped in Bionic (Q4_K_M on Bionic's llama-server), does SFT-1008 beat its starting
point at each size? Every step below that touches the GPU waits for the user's go.

## Inputs (done in mission 1)
`q4/out/*.Q4_K_M.gguf` + `.sha256` + manifest: 0.8b base/sft, 4b base/r3/r3sft, 9b base/sft.
Comparisons: 0.8b sft vs base; 4b r3sft vs r3 (the SFT's start) and both vs base; 9b sft vs base.

## Server (fixed for every arm)
Bionic's binary `Documents/workspace/llamacpp-prebuilt/llama-server.exe` (build 8683, Vulkan), with
Bionic's defaults (llama-console `src/config.rs`) plus what the eval needs:

    llama-server -m <gguf> --host 127.0.0.1 --port 8081 --jinja --flash-attn on
      --cache-type-k q8_0 --cache-type-v q8_0 --fit on --gpu-layers auto
      -np <N> -c <N x 20480> --top-k 0 --min-p 0

- `-c` is shared by the slots, so each slot gets 20k: a 16k compaction window plus room for the reply.
- `--top-k 0 --min-p 0`: llama-server defaults to top-k 40 and min-p 0.05. The gym samples with
  temperature 0.7 and top-p 0.95 only, the same as collection and every past eval, so those two are off.
  Bionic's UI sampling is a separate question (see "Open").
- One server at a time. It is restarted for each arm, which reloads the model in 10-30 s.

## Eval settings (same for every arm, same as the 1008 training data)
These come from `ops/eval_sft_1008.py`: Bionic dialect, 16k budget with compaction and facts notes,
collection turn caps per family (24-72), thinking on, no hint, no reset nudge. `--base
http://127.0.0.1:8081`. The gym already handles llama-server: it sends `chat_template_kwargs`, which
llama-server applies with `--jinja`. `return_token_ids` is ignored. Compaction counts tokens with
the local tokenizer. The health check uses `/health`.

## Gate 0: compatibility (GPU ~15 min; 0.8b-base only)
1. `/apply-template` output equals the HF tokenizer's render (thinking on) for one gym conversation.
2. One episode each of repo_q, file_work and doc_digest:
   - `reasoning_content` is split out of `content`;
   - tool-call JSON parses;
   - zero request errors;
   - doc_digest triggers at least 1 compaction reset and keeps going.
3. NO-GO if any item fails. Fix it before going on; never score around it.

## Gate 1: throughput and sizing (GPU ~30 min)
- Measure on base 0.8b, 4b and 9b with `-np` 1, 2 and 4: generation tok/s, wall time per episode
  per family (one repo_q and one file_work episode each).
- Pick `-np` and the suite so that **all arms of one size finish in <= 3 h**:
  - **core** (fast families, 80 items):
    - repo_q t1/t2, file_work, file_work clarify_one, edit, svg, doc_make t1/t2, office, web_q;
  - **long** (40 items):
    - doc_digest t1-t3, gather t1/t2, doc_make t3/t4, pptx;
    - only if the measured time allows.
- 1 attempt per item to start. More attempts only on families where the arms are within 1 item.

## Gate 2: smoke (smoke-tester rule, GPU ~10 min)
1 item per arm on the chosen suite. GO/NO-GO before any batch.

## Run (runner `ops/eval_q4.py`, to be written)
- Order: 0.8b, then 4b, then 9b.
- Within a size, **arms alternate per set**: start server(arm A) -> set 1 -> stop -> arm B -> set 1
  -> ... A stop at any point therefore still leaves paired results.
- After each set, the runner appends pass@1 per arm to `runs/pilots/q4-eval-mission2.md`, with
  request errors and turn-cap hits. Each set's raw results are kept under `data/results/q4-<size>-<arm>-<set>`.
- **Stop rules:**
  - any request error;
  - a server crash or restart failure;
  - no graded attempt after 30 min on a set;
  - projected size time over budget by > 50%.
- Health check every ~20 min (ops-monitor): server alive, VRAM, RAM, progress.
- Nothing else runs on the GPU meanwhile (no vLLM, no LM Studio model loaded).

## Decision rule
- The sets are 5-25 items, so they are noisy. Report per family, decide on the **pooled core score**.
- Per size, SFT "helps" if the pooled core pass rate rises and no family drops by >= 2 items.
- 4b answers two questions:
  - r3sft vs r3: what SFT-1008 added;
  - r3sft vs base: what all training together added.

## Estimates (to be replaced by gate 1 numbers)
- Unknown until measured. vLLM on this card did 66 tok/s at 4 concurrent on 4B bf16; llama.cpp Q4
  should be faster.
- If the core set at 1 attempt doesn't fit in 3 h for 9b, cut to core-only for 9b. The suite stays
  the same across arms.

## Out of scope / open
- **Bionic's own request shape.** The gym sends tools as text in the system prompt and parses JSON
  from `content`, which is how the SFT data is written. Bionic may send native `tools` and grammar
  instead. Checking that the SFT behavior survives Bionic's real request shape is a separate mission.
- Bionic UI sampling (temperature/top-k/min-p) vs the gym's: a separate question.
- The reset nudge: not in these runs. The 1008 data has no nudge, so training and test match.

## To build before gate 0 (no GPU)
- `ops/eval_q4.py`:
  - server lifecycle per arm;
  - sha256 check of each GGUF before serving;
  - per-set interleave;
  - live paired table;
  - stop rules;
  - `--dry-run`, which prints every server and eval command without running them.
- Gate 0 script `ops/q4_gate0.py`: template parity check plus the three single-episode probes.
