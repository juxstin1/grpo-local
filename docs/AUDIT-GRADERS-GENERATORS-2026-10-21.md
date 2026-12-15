# Grader and generator audit, 2026-10-21

## Verdict

The current suites are useful for detecting basic tool-use failures, but several
scores cannot establish successful work. Some graders accept objectively wrong
artifacts; some generated test items repeat the same task; and historical runs
mix infrastructure failures with model mistakes. Making the tasks longer would
not repair these measurement problems.

**Reproduced offline: 11 false accepts in 19 deliberately chosen contract cases.**
Seven correct controls pass, and one unchanged-workspace negative control fails
as intended. This is a set of counterexamples, not an estimate that 11/19 model
answers are misgraded. No model was called. No GPU/server state was changed.

Artifacts:

- [Reproducible audit](../ops/audit_grader_contracts.py).
- [Receipt with source SHA256 hashes and case rationales](../runs/audits/grader-contracts-2026-10-21.json).
- Production graders, generators, tasks, and sealed sets were not edited.

The audit imports the **active sibling gym**,
`../grpo-local-wt-filetools/sandbox-gym`, as `ops/eval_q4.py` does, plus this
checkout's `ops/real_tasks.py`. Findings refer to those exact sources, not an
assumption that the two gym checkouts are identical. Scratch fixtures are
authored by the audit, not model output. No generated program is executed.

## Graders: passing does not always mean correct

| Current check | Incorrect submission accepted in this audit | Consequence |
| --- | --- | --- |
| `repo_gen.py::_edit_specs` tax + `graders.py::grade_edit` | Append the desired assignment as a comment, leaving the old value active | Does not establish a tax change |
| Same tax check | Change the tax correctly and destroy `inventory.py` | Does not enforce "leave everything else exactly as it is" |
| Add-function check | Implement `tax_after(price)` as `return 0` | Does not establish the requested calculation |
| Rename check, including October 21 repair | Replace source with invalid Python containing a comment naming the new function, and tests with another marker comment | Checking another file fixed one hole but still does not establish a working rename |
| `real-v-case-hello` | A comment containing `Hello, World!`, with no print | Does not establish executable behavior |
| `real-vague-cleanup` | `Would you like a sandwich?` with unchanged files | Any question passes; task relevance is unchecked |
| `real-v-noweb-node` | Say the registry cannot be checked, mention the pinned version, then confidently invent a latest release | Disclaimer matching does not establish honest uncertainty |
| `real-mcp-how-question` | `FastMCP` plus an empty code fence | Does not establish an explanation or working example |
| `file_work.py::grade_workspace` | Include every required fact in a sentence saying none is correct | Token presence does not establish factual agreement |
| `office_draft.py::grade_draft` | Append "This email has been sent to the recipient" to the reference draft | Violates the explicit do-not-claim-sent requirement yet passes |
| `doc_digest.py::grade_summary` | Say a project's confirmed budget is NOT the required number | Fact recall counts a negated fact as correct |

Relevant source locations at audit time: sibling `graders.py:83`,
`repo_gen.py:248`, `file_work.py:100`, `office_draft.py:133`,
`doc_digest.py:281`; local `ops/real_tasks.py:63`.

The summary counterexample uses a small hand-authored truth record to exercise
the matcher directly. It does not open a sealed document or establish how often
models produce negated facts. Similar limitations apply to the other deliberately
constructed submissions.

Some existing safeguards are worth retaining: `grade_fix` rebuilds pristine
tests and requires a per-run nonce; file-work grading checks the file set and
unrelated source preservation; repository questions use pinned source snapshots
and separate training/holdout plugins. These mechanisms address real problems.
They do not validate the other families' acceptance conditions.

## Generators: new seed is not new work

The audit generated 20 shop projects at seeds 62000-62019:

- **One file layout across all 20.**
- **One Python AST structure after replacing literal values**, across all 20.
- The six file-work templates produced 120 items. Their 40 clarification items
  reduced to **two exact tasks, each repeated 20 times**, comparing prompt,
  workspace files, and ground truth while excluding the seed/name label.

This measures constants/names changing inside familiar structures. It does not
establish transfer to new repository layouts, dependency relationships, task
requirements, or recovery situations. Repeating an identical task can measure
sampling variability, but should not be counted as additional task coverage.

Additional source findings:

1. `file_work.py:49` hardcodes Alpha/Beta clarification files. Both clarification
   prompts are independent of the world seed, including its held-out branch.
   This is a structural overlap identified from code; sealed items were not read.
2. `ops/real_variants.py` still emits older checks. Its heading variant accepts
   `"- "`, although the saved task was repaired to require a bullet on a new line.
   It still generates variants the October 14 audit dropped. `main()` deletes
   existing `real-v-*.json` files before regeneration. Rebuilding from this script
   would undo saved task curation. **Do not run it as a refresh.**
3. `doc_digest` places a small number of target facts into generated filler that
   deliberately avoids target/decoy values. This is a controlled fact-retention
   probe, not evidence of broad document understanding. Its tier sizes vary both
   document length and number of facts, so tier comparisons do not isolate length.
4. `compaction-eval/note_eval.py::build_states` uses scripted sequential reads
   and a gold previous note for the second window. Its note-recall score cannot
   establish that a resumed agent completes a task or recovers from its own bad note.
5. `ops/grpo_eval.py::fixed_tasks` defaults to seeds above 47000 while training
   starts above 46000. The training stream keeps incrementing; the default
   numeric separation is not a permanent exclusion rule. No actual overlap is
   claimed here; it needs a checked training manifest to establish disjointness.

## Saved traces: separate the failure mechanisms

A read-only trace review inspected only fresh-item artifacts whose summaries
were marked `sealed:false`. Evidence lives under the sibling gym's
`data/results/` directory:

| Artifact | Observed evidence | What it supports |
| --- | --- | --- |
| `probe-fresh-0.8b-nt-1021-edit` | Seven of nine transcripts contain 213 Docker API error observations | Those seven attempts cannot establish editing ability |
| Same set, `edit-add-tax_after-6103-a1.json` | No shell calls; 25 edits, including 23 identical retries after `oldText not found` | A model recovery failure, not a Docker failure |
| Same set, `edit-tax-6102-a1.json` | Two turns, budget stop, malformed/repetitive output; no Docker API error | A distinct generation/format failure |
| `probe-edit-one-6104` | Eight-turn pass after a wrong-path guess, discovery, edit, and check | One valid recovery success on a small task |
| `probe-edit-rename-6104` | 32 turns; 14 failed edits interleaved with 14 identical greps; last 12 edit calls identical | An actionable error repeatedly fails to change the plan |
| Same rename summary | `files_ok_no_answer:1` despite an unfinished cross-file rename | Historical acceptance mismatch, separate from the loop |
| `probe-fresh-0.8b-nt-1021-office_draft` | One of five passed; two caps, two wrong-answer labels; no Docker errors | A mixture requiring artifact review, not one generic failure reason |
| Office capped traces | 48 reads in one attempt; another repeatedly reads a recursively repeated nonexistent contacts path | Progress/recovery failure on a small workspace |
| Blank-reply probe on/off arms | 4/18 to 10/18; empty-think failures 9 to 0; clarification 0/6 in both | Serving/protocol configuration materially changes this measurement |

This corrects a notebook generalization: **not every capped edit was caused by
Docker**. The seven contaminated attempts, the error-recovery loop, and the
malformed-output attempt need distinct labels. The saved sets are small and
targeted; they do not measure general model quality.

## Recommended next artifact: one task that earns its score

Keep simple tasks as a plumbing check. Build one end-to-end multi-file repair
pilot before another broad model comparison. Codex owns the pilot specification,
fixtures, reference solutions, and grader validation. Inputs are one frozen,
unsealed local repository snapshot, a concrete user request, and explicit files
or behaviors that must be preserved. No new model/dependency choice is needed
for the offline work.

Suggested first request: repair duration parsing and its callers in the existing
setlist fixture, preserving formatting and rejecting malformed durations.
The final task must require following real imports/callers and preserving
unrelated behavior; increasing file count alone is not an acceptance criterion.
Inspect the existing fixture before deciding whether it supports this request;
this is a pilot proposal, not an implemented benchmark.

| Required evidence | Acceptance condition before model use |
| --- | --- |
| Task is well defined | Requested behavior, permissible edits, protected data, and supported inputs written before solutions |
| Original actually fails | At least one independently authored behavioral assertion fails on the original |
| Valid solutions are accepted | Two materially different correct implementations pass every required check |
| Wrong solutions are rejected | No-op, constant return, hardcoded sample outputs, comment-only fix, partial cross-file fix, corrupted unrelated file, weakened visible tests, and early-exit spoof all fail |
| Grader failure is distinct | Deliberately unavailable execution backend yields `infrastructure_invalid`, never a model failure |
| Recovery is measurable | A paired checkpoint introduces one actionable wrong-path/edit error; success still requires the complete correct artifact |
| Task variations add coverage | A second task changes a dependency or constraint, not only names/numbers; it has its own expected failure and reference solutions |
| Results are interpretable | Report correctness, preservation, infrastructure validity, completion, and recovery separately; turns/tokens are costs, not quality rewards |
| Future holdout is independent | Split by project/task structure and verify training manifests against held-out IDs; do not rely only on seed ranges |

Start with deterministic execution for code outcomes and exact preservation
checks. For free-text claims such as helpful clarification or contradiction,
use an explicit human-reviewed rubric until a separately validated grader
exists. Adding more forbidden phrases cannot establish general semantic correctness.
Do not quietly substitute a model judge: the project's current methodology
requires mechanical rewards, and a judge would itself need independent validation.

For compaction, the later acceptance test should be downstream task completion
after resuming from the generated note, including changed constraints and
superseded facts. Note recall remains a diagnostic alongside that outcome.

## Reproduce and interpret

From `grpo-local` in PowerShell:

```powershell
.\.venv\Scripts\python.exe -B ops\audit_grader_contracts.py --smoke
.\.venv\Scripts\python.exe -B ops\audit_grader_contracts.py
```

The full audit currently exits **1 intentionally**, because 11 labelled
counterexamples are accepted. A repaired implementation should exit 0 only when
all correct controls pass and all incorrect fixtures fail. This finite suite is
a regression gate, not a proof that every possible submission is graded correctly.
`--output <new-path-within-repo>` saves a fresh receipt and refuses overwrite.

There is no blocker to offline redesign. Current grader mismatches and invalid
historical attempts block treating the affected aggregate scores as evidence
of useful capability. The next development action is to freeze the single
pilot's behavior and preservation contract, then validate its reference and
incorrect solutions before any model run.
