# Spec: training tasks in the mixed zone (2026-10-28)

Owner: Codex (training pool, scorer and trainer). Author: Claude, from the
Mission4 pod run evidence. This spec is offline only: no model runs, no reward
weakening, no eval changes.

## Problem

GRPO learns only from groups whose 4 rollouts score differently. Groups that are
all-0 or all-1 are skipped (`ops/grpo_q4.py`, "dead_groups") but still cost
rollout time. In the Mission4 run (`runs/audits/mission4-pod-2026-10-27/pulled/episodes.jsonl`),
18 of 36 groups were dead:

| Pool type (seed) | Group rewards, steps 1-6 | Mixed | Note |
|---|---|---|---|
| rename-callers (100xxx) | 4/4 every step | 0/6 | Saturated. Pure waste. |
| approved-decisions (101xxx) | 4,2,2,2,2,3 of 4 | 5/6 | Healthy |
| **open-orders (102xxx)** | 2,0,1,0,0,0 of 4 | 2/6 | Mostly too hard |
| scoped-section-edit (103xxx) | 0,4,4,0,4,4 of 4 | 1/6 (3.9) | Bimodal by instance |
| edit-recovery (104xxx) | 3,3,4,2,3,4 of 4 | 4/6 | Healthy |
| source-authority (105xxx) | 1,3,2,1,3,3 of 4 | 6/6 | Healthy |

Eval (strict-v5, both arms): open-orders 0/8. The transcripts show three distinct failures:

1. **Rule misread (6/8).** "Highest revision, then exclude cancelled" is read as
   "if the latest is cancelled, fall back to the last open revision." B09
   (rev 2 cancelled) is kept with its rev-1 total.
2. **Output shape (7/8).** The model writes a bare list or invalid
   `[...], "total_usd": ...` instead of `{"orders": [...], "total_usd": "..."}`.
   Its "verify" step re-reads the file and ticks every item without parsing it.
3. **File creation (2/8 eval; frequent `missing-output` in training).** `reports/`
   does not exist yet. The model concludes `replace_file` cannot create it and
   stalls or reports a blocker.

## Changes

### A. Difficulty rungs for open-orders (generator, `ops/training_pool_v1.py`)

Add a `rung` field to each open-orders instance. Keep the current instances as
rung 3. Add new seeds; do not mutate existing seeds or their fingerprints.

| Rung | Content | Isolates |
|---|---|---|
| 1 | No cancelled-latest rows; `reports/` pre-exists | Shape plus decimal math only |
| 2 | Exactly one order whose latest revision is cancelled and whose earlier revision is open; `reports/` pre-exists | Failure 1 (the trap) |
| 3 | Current generator, where `reports/` is absent | Failure 3, plus everything else |

The prompt text and the scorer stay identical across rungs. Only the inputs and
the initial workspace state differ. Pre-creating an empty `reports/` directory
must not count as an "other file" for preservation or unexpected-file checks.
Verify this in the qualifier.

Target mix per open-orders slot: 40% rung 1, 40% rung 2, 20% rung 3. Revise it
once the measured pass rates are known.

### B. Shape-checked delivery family (new small root, or reuse open-orders rung 1)

The scorer already parses JSON (`output-contract`). The gap is the model's
verification habit, not the grader. No scorer change is needed. Rung 1 makes
shape the only thing that can fail, so groups split on whether the model writes
`{orders, total_usd}`.

### C. Stop wasting rollouts on saturated and bimodal instances (sampler)

- **rename-callers:** downweight to roughly 1 slot every 3 steps (it keeps
  regression coverage), or add a harder rung (multiple modules, aliased imports).
  Prefer the harder rung if the generator change is cheap.
- **scoped-section-edit:** find which instance features make `103000` and `103003`
  all-0 (`output-contract:docs/agenda-*.md;final-delivery-record`, 4/4 each),
  and which make the others all-1. Read the 8 failing transcripts before
  changing anything. It may be one feature, such as CRLF or a repeated line text.
- **Optional, trainer:** dynamic sampling. When a group is dead, draw one
  replacement instance of a different type, up to N per step. This is a small
  change in `grpo_q4.py`, but it alters step cost and the comparability of
  receipts. Do it only after A-C, and log `dead_groups` and replacements per step.

## Acceptance (offline, before any run)

- `ops/qualify_training_pool.py` passes with the new rungs. Each rung needs:
  two independent correct constructions pass; the B09-fallback answer, the
  bare-list shape, the invalid top-level JSON, the missing file, a modified
  source and a false completion claim all fail for the intended reason.
- Rung 2 instances contain exactly one cancelled-latest order with an open
  earlier revision, and the correct answer excludes it.
- The empty `reports/` directory in rungs 1-2 does not trigger the preservation
  or unexpected-file checks. There is a test for both directions.
- There is zero overlap with the six eval instances under the existing exact
  and normalized fingerprint checks.
- `ops/qualify_offline.py` stays green. The eval suite is untouched.

## First measurement (needs explicit user authorization to run a model)

A groups-only probe on SFT-1008: rung 1, 2 and 3 open-orders × 2 instances × 4
rollouts. Go if rung 1 lands at roughly 40-90% and rung 2 is mixed. If rung 1
is still 0/8, the shape failure is deeper than inputs can fix: look at SFT data
before any GRPO.

## Not in scope

- Editing tool descriptions or the work contract to hint that `replace_file`
  creates files (the tools mirror Bionic; parity rules forbid it).
- Relaxing strict-v5 or awarding partial credit for the B09 fallback.
