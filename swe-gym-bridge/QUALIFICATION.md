# SWE-Gym pilot qualification — 2026-10-21

**9 of 12 imported tasks accepted; 3 quarantined. Zero model calls.**
The bridge uses the existing Bionic tools and native episode loop, pinned task
images, and the original SWE-Gym test parser and grader. All twelve candidates
were checked; failed environments were retained in the results, not replaced.

This establishes task/environment integration, not model performance. The entire
pilot remains integration-only: no training release and no sealed evaluation claim.

## Final evidence

- [Machine-readable acceptance](../runs/swe-gym-pilot/acceptance.json): task dispositions and exact receipt paths.
- [Qualification batch](../runs/swe-gym-pilot/qualification-1021/summary.json): 11 pairs plus the separately reviewed DVC3806 smoke.
- [DVC3806 smoke](../runs/swe-gym-pilot/dvc-check-3806/pair.json): two expected failures, then 15 reference passes.
- [Scripted Bionic integration](../runs/swe-gym-pilot/wiring-qualified-hydra-1735/integration.json): four rounds, two edited files, shell execution against `/testbed/hydra`, exported patch, 152 reference tests passed with exit 0.
- [Offline contracts](../runs/swe-gym-pilot/contracts-qualified.json): 12 tests passed, including private-reference exclusion, source/split checks, error handling, original tool transport, and grader agreement.

Current adapter fingerprint:
`85ecde35528bb7ce575f78397a1617c505eeaa2be8f0081f3ab53072e3bfb5e9`.
Older receipts with a different fingerprint cannot authorize model episodes.

## Task disposition

F2P means the listed bug-repair checks; P2P means the listed regression checks.
These are required-test counts, not the upstream parser's raw entry count, which
can also include lines emitted by logger tests.

| Task | Candidate split | F2P | P2P | Acceptance |
| --- | --- | ---: | ---: | --- |
| facebookresearch__hydra-1735 | training | 1 | 151 | GO |
| facebookresearch__hydra-1695 | training | 2 | 67 | GO |
| facebookresearch__hydra-1456 | training | 11 | 232 | GO |
| facebookresearch__hydra-1601 | training | 6 | 487 | Quarantined |
| pydantic__pydantic-9023 | development | 9 | 1 | GO |
| pydantic__pydantic-9137 | development | 10 | 9 | GO |
| pydantic__pydantic-9303 | development | 2 | 375 | GO |
| pydantic__pydantic-8965 | development | 2 | 76 | GO |
| iterative__dvc-4075 | evaluation | 2 | 2 | Quarantined |
| iterative__dvc-4001 | evaluation | 1 | 6 | Quarantined |
| iterative__dvc-3806 | evaluation | 2 | 13 | GO |
| iterative__dvc-3998 | evaluation | 4 | 3 | GO |

Repository identities do not cross splits. These role labels are reservations,
not permission to train or an assertion that the public data is uncontaminated.

The three quarantines are concrete:

- **Hydra1601:** the reference passes all declared checks, but four additional
  trailing-backslash list/dict tests fail; full pytest exits 1. Root cause is not
  established. The clean-reference gate therefore rejects this task.
- **DVC4075 and DVC4001:** installed NetworkX imports `fractions.gcd` under Python
  3.9, producing ImportErrors. Reference suites report 10 and 16 failures,
  respectively. These need a separately pinned environment repair and new
  pristine/reference acceptance; changing their expected answers is not a fix.

## What was corrected during qualification

The pilot caught both external environment problems and adapter mistakes:

- Setup failures were masked by upstream shell continuation; setup now fails closed.
- Network dependency re-resolution was replaced with the immutable image's installed
  environment plus import-path/version checks.
- Hydra's incompatible snail teardown plugin is disabled; public ANTLR parsers
  are regenerated from the bundled jar for both grading and exported workspaces.
- Patch application now includes the pinned upstream fallback. Its actual fuzz
  application output is retained, rather than silently changing reference patches.
- Windows reads logs as UTF-8, and verifier streams retain their original order.
- Agreement compares complete upstream test-status reports, not only a pass/fail bit.
- Bionic shell transport returns bytes as required by the existing tools.
- A blanket traceback-string rejection was removed: intentionally logged exception
  text is not itself a failed test. Exit codes and required test statuses decide.

All final accepted pairs use the same source fingerprint and execution profile.
The grader's test definitions and upstream parser modules were not edited.
The adapter's environment changes are explicit in [README.md](README.md).

## Use and remaining work

The reusable artifact is `bridge.py` plus `pilot.json` and the final validation
receipts. Codex owns the adapter; callers supply the existing harness configuration,
model ID, endpoint, and episode limits. `run_harness_episode` refuses stale or
unqualified validation receipts. The `native` loop has a complete scripted
transport check; the alternate compaction loop is wired but not qualified here.

There is no blocker to a separately authorized baseline on the nine accepted
tasks. The next artifact would be a baseline JSONL plus transcripts, using one
fixed configuration for all accepted tasks; request failures must stay separate
from task scores. No model was selected or invoked by this pilot.

Read-only next command, from the repository root:

```powershell
.\.venv\Scripts\python.exe -X utf8 -B swe-gym-bridge\pilot.py inspect
```

This pilot is not yet a GRPO reward source. Candidate-induced setup/collection
failures conservatively abstain, and deliberate grader tampering has not been
qualified. Those are required follow-ups before using these scores for training.
The local Python dependencies also emit a nonfatal ResourceTracker shutdown
exception after results; that warning remains documented rather than hidden.
