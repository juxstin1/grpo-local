# Discussion spec: Harness-1, search-agent GRPO, and this workspace

Date: 2026-10-27  
Status: Discussion draft with bounded option A accepted by the user on 2026-10-27.
See the decision addendum below. No model experiment is authorized.
Discussion owner: User and the next Codex session ("big daddy Codex").

## Opening prompt for the next session

Read this document and the linked workspace requirements. Discuss with me what
Harness-1 and Jasper Lu's GRPO experiments imply for our agent training work.
Challenge the proposed direction rather than treating it as a settled plan.
Help decide whether we should improve the existing general tool-use harness,
build a separate retrieval experiment, or first improve our diagnostics.
Explain what each option would prove, what it would cost to maintain, and what
could go wrong with its reward. Start with your assessment and the most
consequential question. Do not implement changes or run models during this
discussion unless I explicitly change the scope.

## 1. Why this discussion exists

The user supplied the Harness-1 paper and Jasper Lu's post to consider alongside
the ongoing reward, instruction, teacher-data and evaluation repairs here.
The central question is:

**What should the environment remember and verify, and what behavior should the
model actually learn?**

A related question is whether our current rewards distinguish an agent that
finds useful information, one that uses it correctly, and one that delivers a
verified result. Higher training reward alone does not settle those questions.

Sources:

- Local paper: `C:\Users\juxxs\Downloads\Harness-1 Reinforcement Learning for Search Agents with State-Externalizing Harnesses.pdf`.
- [Harness-1 paper, Jiang et al., June 1, 2026](https://arxiv.org/abs/2606.02373).
- [Harness-1 reference repository](https://github.com/pat-jj/harness-1).
- [Training Search Agents with GRPO, Jasper Lu, September 17, 2026](https://jasperlu.com/blog/training-search-agents-grpo/).

The preceding review read the paper's main methods/results and selected
appendices, plus the blog. It did not reproduce experiments or audit either
training implementation. Reported results below are the authors' results.

## 2. What the sources actually show

| Dimension | Harness-1 | Jasper's experiment |
| --- | --- | --- |
| Task | Retrieve evidence for a downstream answerer | Curate SEC filing chunks covering annotated facts |
| State | Candidate pool, importance-tagged curated set, full-text memory, evidence links, verification records and budgeted rendering | Seen documents and an incrementally maintained curated set |
| Initialization | First successful search seeds eight tentative curated documents | Agent must explicitly curate documents |
| Training | SFT warmup followed by CISPO | Dr. GRPO, synchronous sampling and one update per batch |
| Reward | F2 plus trajectory/answer evidence terms, diversity shaping and penalties | F4 with an empty-set penalty; separate trajectory-bonus and format-penalty experiments |

Relevant observations:

- Jasper's plain run improves final evaluation F1 from about 0.19 to 0.33.
  Early reward gains partly reflect learning to curate anything rather than
  retrieving better evidence.
- Adding trajectory recall improves discovery, but final F1 remains about 0.33
  at the same update budget. Better intermediate behavior need not improve delivery.
- The format-penalty run ends around F1 0.36 and recall 0.43, versus 0.33 and
  0.32. Its trajectories also grow to about 30 turns versus 17. The 0.39 F1
  headline is a peak checkpoint, not the final checkpoint.
- Harness-1 combines learned behavior with substantial environment assistance.
  Its `verify` tool uses a model-based entailment check; a recorded yes/no
  judgment is not an infallible correctness oracle. See paper sections 2–3 and
  appendices B and I.2.

Interpretation limits: the blog's main evaluation curves use 32 queries; its
dataset viewer advertises 64 evaluation queries, so the exact split must be
resolved before reproduction. Batch-size changes also change update counts at
fixed prompts seen. Neither source establishes which learning rate, reward
weights or interface will work for our models and general file/tool tasks.

## 3. Workspace facts and boundaries

Read before proposing work:

- [Repair ownership and constraints](REPAIR-2026-10-26.md).
- [Public outcome-contract suite](../suite-v2/README.md).
- [Recovery contract](RECOVERY-TASK-2026-10-26.md).
- [Teacher admission repair](TEACHER-REPAIR-2026-10-26.md).
- [Endpoint/dataset repair](EVAL-REPAIR-2026-10-26.md).
- [Active file claims](../notebook/Claims.md).

At this document's creation, the active suite README lists five public roots.
Another task has open claims for a source-authority fixture and related files;
recheck its handoff before discussing current coverage. Do not overwrite that work.

The following constraints remain in force:

- No training, inference, model downloads or model-service starts/restarts.
  A CLI opt-in flag does not change the user's restriction.
- Backend failures are invalid attempts, not negative rewards or successes.
- Recovery requires live harness observations in separate rounds. Exported
  receipts and model assertions cannot replace those observations.
- Historical teacher examples remain legacy/unreplayed until admitted through
  the required evidence and replay checks. Changed prompts invalidate old wins.
- Private evaluation remains disabled pending an independent evaluator boundary.
- Mirrored Bionic tools must remain unchanged. Any proposed state wrapper needs
  an explicit parity and interface review.

There is no blocker to discussion or offline design. Coverage and teacher replay
are unfinished work. Model experiments require changed user authorization;
private evaluation also requires the missing evaluator boundary.

## 4. Options to debate

| Option | Concrete artifact | What it could establish | Cost or limitation |
| --- | --- | --- | --- |
| A. Diagnostics first | Episode report separating observed evidence, selected evidence, final artifact, protocol errors and infrastructure validity | Whether existing failures arise before discovery, during selection, or during execution/delivery | Does not itself improve model behavior; some general tasks have no simple evidence-recall metric |
| B. Explicit state in the existing harness | Compact rendering of observed revisions, writes, unresolved checks and readbacks | Whether externally maintained state reduces lost constraints and repeated work | Changes the observation interface; risks leaking answers or treating stale state as truth |
| C. Separate retrieval experiment | Public corpus, annotated evidence sets, lexical search tools and deterministic set scorer | A bounded test of the blog's retrieval-specific learning setup | Adds a separate task family; success would not establish general coding or tool-use competence |

Provisional recommendation: **A before B or C**, because it helps identify what
needs improvement while preserving current correctness rewards. This is a
discussion starting point, not an approved implementation plan. No new model or
dependency is selected. If either becomes necessary, compare concrete options,
licenses, runtime requirements and cost before choosing.

Questions to resolve:

1. Is the target a better search subagent, or better behavior across our existing
   file edits, source selection and recovery tasks?
2. Which state can the harness derive from observed events without supplying
   hidden answers, deciding relevance, or overstating verification?
3. Should discovery and format remain diagnostics, become reward terms, or be
   enforced as interface rules? What adversarial behavior would each encourage?
4. Does SFT warmup make sense after teacher admission, and which demonstrated
   behavior would it teach that RL should not have to rediscover?
5. What evidence would justify a later experiment: within-group reward variation,
   best-of-N headroom, matched inference budgets, independent task splits, and
   repeated evaluations? Define these before interpreting learning curves.

## 5. Candidate first artifact, if agreed

**Artifact:** an offline episode-diagnostic contract and report with scripted
controls. **Owner:** Codex. **Inputs:** public task fixtures, trusted harness
events, current artifact verifiers and mocked tool transport.

Acceptance criteria:

- Separate wrong-source selection, correct-source/wrong-output, verified correct
  delivery, and infrastructure failure into distinguishable outcomes.
- Preserve the existing success/failure/invalid verdicts; diagnostic scores do
  not turn an incorrect artifact into success.
- Reject fabricated receipts and claims of verification. Detect stale evidence
  after a file changes. Same-round calls cannot establish sequential observation.
- Keep grader-only expectations out of learner-visible state.
- Pass the existing offline qualification gate with models and network disabled.

Next action after discussion: choose an option and record its scope, owner,
required inputs, acceptance criteria and first implementation step. For option A,
define the event/report schema and adversarial controls before editing the trainer.
The existing offline acceptance command is:

```powershell
.venv\Scripts\python.exe -B ops\qualify_offline.py
```

## 6. Decisions to capture in the discussion

- Target behavior and explicit exclusions: **unresolved**.
- Chosen option and reason: **unresolved**.
- Harness-maintained state versus model decisions: **unresolved**.
- Diagnostic metrics versus reward terms: **unresolved**.
- First artifact, owner and acceptance tests: **unresolved**.
- Conditions for any later model experiment: **unresolved; models remain off**.

The discussion is complete when these decisions are concrete enough to review.
It does not need to end with permission to train or with a model selection.

## Decision addendum, 2026-10-27

The user accepted the recommendation for a small offline diagnostic artifact
covering existing source-authority and recovery tasks. Codex owns implementation
and scripted qualification. This supersedes only the unresolved first-artifact
decision above; it does not approve a retrieval branch, learner-visible state,
new rewards, model calls or a training experiment.

Use trusted tool events and existing verifiers. Separate evidence availability,
output patterns, final correctness and infrastructure validity; inferred source
selection remains unknown. Passing without reads is recorded honestly. Matching
later-round observations and current revisions are required for readback claims.
The first step is the event/report schema and adversarial controls, followed by
the existing offline gate. See [the implemented contract](EPISODE-DIAGNOSTICS-2026-10-27.md).

The earlier five-root snapshot is historical: the source-authority work completed
with six public roots and 246 passing offline tests before this diagnostic work.
Next decision is whether the scripted reports justify instrumenting live
collection. No live integration or model execution is part of this first artifact.
