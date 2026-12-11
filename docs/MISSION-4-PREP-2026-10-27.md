# Mission 4 preparation

Codex owns this prep. Input is the explicit Mission 3 registry at
`suite-training/v1/registry.json`: 192 instances, 32 per public task type.
No model, inference, service, or training launch is part of this prep.

## Decisions

1. Training uses `--training-registry`; no implicit evaluation-task fallback.
   The loader verifies the original pool, evaluator and generator/scorer hashes.
   Each graded episode must be an unchanged member of that admitted pool.
   Run config records a separate set of hashes for the new runtime, scorer,
   prompt and pool. The historical Mission 3 receipt stays unchanged.
2. Current reward is `verified-partial-final-line-v5-leading-cleanup`: 0 for failed work gates, 0.9 for
   verified work with bad/missing delivery, 1.0 for verified work and correct
   delivery. Inventory, source preservation, output correctness and live
   recovery authority remain mandatory. Invalid verifier/backend attempts raise;
   they are not zero-reward samples. Logs retain components and decimal rewards.
   Both aggregation and group advantages accept precisely these three values.
   Uniform groups skip updates; extension attempts seek a full 1.0 reward.
3. Corrected October27 after the first model run: reasoning is explicitly
   disabled with `enable_thinking=False`. The earlier prep incorrectly accepted
   the tokenizer's default thinking-enabled mode; that run is diagnostic only.
   `validated-prefix-v2` additionally accepts the exact empty, already-closed
   Qwen thinking block. Launch preflight rejects open `<think>` suffixes and
   unknown prefixes before sampling, with tools, without tools and after a tool
   response. Historical open-prefix parsing remains for old traces; it is not
   an approved new-run configuration. One explicit leading reasoning block in
   generated text remains parseable. Unclosed, nested, misplaced
   or repeated thinking blocks cannot dispatch tools or earn a format bonus under
   frozen v4. Current v5 additionally applies the start-only cleanup in decision6.
   There is no recovery of tools or answers from nonempty balanced reasoning. Raw generated text,
   canonical scorer text, parsed channels, prompt hash, sampled tokens and
   original token probabilities are retained. No leading visible whitespace is
   stripped under v4; v5 strips whitespace adjacent to removed leading tags only.
   Exactly one terminal `<|im_end|>` marker is removed from the scorer view.
4. Final-line-v4 permits inline prose mentions such as
   `Goal: Complete with ANSWER: config/worker.json.`. Earlier standalone answer
   records still invalidate delivery, including case/whitespace variants and
   records inside the leading reasoning block. The final answer stays byte-exact
   apart from trailing whitespace. The reasoning closing token is a channel
   boundary even when immediately adjacent to the visible reply. Malformed
   thinking, tool-call markup, truncation and inconsistent text mirrors fail.
   V2 and V3 remain frozen; this is an explicit new policy.
5. Historical experiment, subsequently withdrawn at the user's request:
   thinking-off sampling banned closing-think token 248069 using
   llama.cpp `logit_bias: [[248069, false]]`. Token identity is verified against
   the actual tokenizer. Returned tokens remain unmodified; a server emitting
   the banned token is infrastructure-invalid. Post-sampling probabilities are
   recorded and converted from `prob` to log probability. BF16 training masks
   the same token before log-softmax, so rollout and learner use the same support.
   Sequence metadata binds `thinking-off-close-ban-v1`; earlier unmasked rollouts
   cannot enter a new training update. The scorer and historical receipts stay
   unchanged. Rebuilding SFT with a single matching render is deferred.
   Live result: the single-token ban passed322 offline tests but failed its
   targeted model sanity gate. The model emitted an opening `<think>` instead,
   leaving final delivery invalid (0.9 work-only reward). No new groups batch or
   training is approved by that failed smoke. Evidence:
   `runs/audits/mission4-close-ban-2026-10-27/REPORT.md`.
6. Current user-authorized policy: **start-only cleanup**, never interior or
   trailing tag removal. V5 removes a leading stray `<think>` or `</think>`,
   repeated leading stray tags, empty leading think blocks and whitespace beside
   those removed tags. A nonempty balanced thinking block is preserved for the
   original channel parser. Ordinary leading whitespace without a tag remains
   significant. Normalization precedes tool parsing and final scoring; raw
   generated text, raw scorer text and the normalized view are all recorded.
   Missing/wrong/duplicate answers, bad file edits, truncation and corrupted
   reply mirrors remain failures. V4 scorers are frozen; use v5 explicitly.
   Sampling has no token ban and no logit mask. It is temperature1 with raw
   pre-sampling log probabilities (`thinking-off-unmasked-v2`). The trainer
   consumes the original sampled IDs, including any stray tag. Normalization
   does not teach the model to stop writing tags: positive-advantage episodes
   reinforce those tokens too. This tradeoff is accepted for this run; rendering
   future SFT examples identically in one pass remains deferred.
   Current evidence: `runs/audits/mission4-tag-cleanup-2026-10-27/REPORT.md`.

## Verification and usage

Acceptance requires actual mocked episodes with rewards 0, 0.9 and 1.0; no hidden
tool dispatch; unchanged sampled tokens/probabilities; registry/tamper refusal;
all independent positive/adversarial pool controls under v4; and a passing
offline qualification with network, subprocess and model-import tripwires.
Evidence is in `runs/audits/mission4-prep-2026-10-27/`.

Final result: 312/312 offline tests passed, with no skipped tests or external
attempts and unchanged sources during qualification. V4 recorded 1,697 reward
checks across all 192 instances with zero mismatches. The inherited recovery
tests additionally exercise live-session and round-order failures. Mocked native
tool episodes produce all three reward values and retain sampled token data.
Independent smoke review returned GO. Actual installed tokenizer-prefix
compatibility remains a launch-time smoke check; no model behavior was tested.

The original312-test receipt above applies to the original prep. Thinking-off
correction qualification and fresh model smoke are recorded separately under
`runs/audits/mission4-thinking-off-2026-10-27/`; old receipts are not resealed.

Offline admission command (safe to repeat without model authorization):

```powershell
.venv\Scripts\python.exe -B ops\grpo_q4.py --run mission4-prep --prep-check --training-registry suite-training/v1/registry.json
```

After a separately authorized model launch, the trainer must receive that same
registry, the intended SFT adapter/GGUF pair, run budget and `--allow-model-run`.
The later six-task comparison must use `ops/grpo_eval.py --scorer strict-v5`
for **both** SFT-start and the resulting checkpoint. This shares the new delivery
and reasoning policy but reports strict task passes, not graded reward means.
Old Mission 2 results are historical; a changed reasoning policy is not a
matched-protocol comparison against saved old episodes.

There is no blocker to offline prep. Actual mixed-reward model groups and gradient
updates remain untested until the run. CPU fixtures prove wiring, not learning.
The inherited graded reward permits regular `scratch.md`; strict evaluation
still rejects it. This parked distinction is recorded, not changed here.
Other parked tool/runtime work remains out of scope.
