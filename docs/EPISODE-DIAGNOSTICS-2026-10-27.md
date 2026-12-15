# Offline episode diagnostics, 2026-10-27

Owner: Codex. Scope: the public supplier-authority and edit-conflict recovery
roots. This implements option A of the Harness/GRPO discussion: a diagnostic
contract, live event collector, scripted examples and adversarial controls.
No model, dependency, reward term or learner-visible state is introduced.

## Event and report contract

`DiagnosticSession` copies the task and binds one untouched fixture workspace.
Its trusted caller opens a round, dispatches tools through `execute`, then supplies
the actual rendered tool messages at the next round. Each message must identify
an earlier call and match its result hash. Producing a result alone does not prove
availability. Availability does not prove attention, understanding or causal use.

Events record call ID, round, tool, argument/observation hashes, before/after file
hashes and revision counters, complete-read evidence, and the first later round
that included the matching observation. No raw file contents, expected outputs
or model prose appear in the diagnostic report. Recognized reads are exact UTF-8
`read_file` (scripted adapter), `read_file_chars`, and `read_file_lines`; incomplete
or unrecognized results receive no complete-read credit.
This diagnostic adapter currently accepts integer read ranges only; native tools
may also accept integral floats or special zero-length defaults. Such calls can
receive no read credit here even when the native recovery verifier accepts them.
That conservative limitation does not change their original grading verdict.

Revisions advance whenever a snapshot observes changed bytes, deletion or
restoration. Equal final bytes do not restore freshness after an observed change.
Changes entirely between snapshots cannot be detected. A write must be observed
before a later-round readback, and that readback must itself be observed before
the report can describe verified delivery. Same-round calls do not satisfy this.
The recorded write must belong to the current output revision. A change detected
outside dispatch is labelled `untracked-change`: later reads can be fresh, but
cannot attribute that revision to an older write or its available sources.

The report separates:

- **grader**: the unchanged existing grader's status, reason and reward, or
  invalid when that grader raises `InvalidReward`;
- **infrastructure**: dispatch/storage failures and read-tool mutations;
- **evidence**: produced, observed and fresh complete reads, including source
  availability when the output last changed;
- **output patterns**: violations consistent with supplier overrides, without
  asserting why the output was chosen;
- **delivery**: complete observed readback of the current output revision;
- **classification**: an explanatory label, never a replacement reward.

Source selection remains `unknown`. Correct sources being available plus an
incorrect artifact is distinguishable from an output matching supplier overrides,
but neither establishes the model's internal reasoning. An invalid diagnostic
or transport can coexist with a passing artifact-only grader; the report retains
both facts and cannot be admitted as a training result.

Only the live `RecoverySession` owned by the collector establishes recovery.
Exported reports and message hashes cannot reconstruct a live session. Report
exports are copies, not replay authority. The trusted Python caller could forge
events or modify memory: this is not isolation from a malicious host operator.

## Inputs, acceptance and execution

Inputs are public fixture files, actual callback results, rendered tool messages,
and the existing graders. The first implementation is a standalone offline
runner; it is not connected to training/evaluation collection or learner context.
Scripted callbacks use authored temporary files, not native tool execution.

Acceptance: correct artifact without reads retains its passing grade but lacks
read evidence; correct observed delivery, sources-available/wrong-output,
supplier-override output and infrastructure-invalid attempts have distinguishable
reports. Forged/partial/stale reads, same-round acknowledgments, stale readbacks,
source restoration and exported recovery receipts cannot establish verification.
Existing pass/fail/invalid outcomes remain intact. All controls must pass offline.

```powershell
.venv\Scripts\python.exe -B ops\qualify_offline.py
.venv\Scripts\python.exe -B ops\diagnose_scripted.py --output runs\audits\episode-diagnostics-2026-10-27\examples.json
```

The demonstration command exclusively creates a report outside every temporary
learner workspace and refuses to overwrite an existing report. Reports are
labelled scripted/offline and unusable for training. Receipt and installation
evidence live under `runs/audits/episode-diagnostics-2026-10-27/`.

No blocker exists for offline diagnostics. Live model usefulness, native tool
adapter fidelity, private evaluation and broad task coverage remain unverified.
Next decision: review the example distinctions before authorizing instrumentation
of the live collection path. Models remain off; no training experiment is implied.
