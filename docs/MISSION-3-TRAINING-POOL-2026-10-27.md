# Mission 3: varied training instances

Owner: Codex. Artifact: `suite-training/v1/tasks.json`, with explicit
`suite-training/v1/registry.json`, generator/loader `ops/training_pool_v1.py`,
and offline acceptance `ops/qualify_training_pool.py`.

**Mission 3 complete.** Installed artifacts match the qualified candidate byte
for byte. Full pool qualification passed 12 test methods and 3,394 reward
comparisons. Integrated offline acceptance passed 290/290 tests, with zero
errors, failures, skips or external attempts. Independent data review passed.
Receipts: `runs/audits/mission3-training-pool-2026-10-27/qualification-v2.json`,
`installation.json`, and `integrated-qualification-v2.json`.

The pool contains 192 deterministic public instances: 32 for each of the six
evaluation task types. Template roots remain the same six roots; new instance
IDs are not counted as new capabilities. Seeds are 100000–100031,
101000–101031, 102000–102031, 103000–103031, 104000–104031 and
105000–105031. Eval seeds 1–6 are excluded.

| Type | Varied content and structure |
|---|---|
| Rename with callers | Four fee-calculation bodies; constants; one or two caller functions; identifiers and module paths |
| Approved decisions | Approved revisions per field; newer drafts/rejections; shuffled records; budget, owner, project and dates |
| Open orders | 3–7 orders; shuffled revisions; cancelled latest rows and reopened orders; quantities, prices and decimal totals |
| Scoped section edit | 2–5 sections; requested section position; repeated line text; checklist values; LF/CRLF preservation |
| Edit-conflict recovery | Three edited setting names; before/after values; protected timeout, batch size and mode; LF/CRLF |
| Source authority | 5–12 orders; 1–4 approved orders; owner sharing; shuffled joins; references; four instruction-claim forms |

All tasks advertise concrete native file tools. Recovery keeps exactly
`read_file_lines`, `read_file_chars`, and `replace_file`. No new tool or mirrored
implementation was introduced. Input files, constraints and final paths appear
in the user prompt; expected outputs remain harness-side contract data.

## Instance separation

The generator does not read evaluation data. The build command reads only the
explicit public `suite-v2/tasks.json` after generating the pool, to check overlap.
No private holdout files or answers are inspected.

Admission checks names, instance IDs and seeds, exact prompt/files/contract
fingerprints, and task-specific normalized fingerprints. The latter discard
incidental paths and names while preserving numeric values, revision/status
relationships, program AST structure and literals, section/deletion positions,
recovery settings, and authority approval/owner relationships. Tests attempt
eval copies with changed IDs, seeds, paths and function names, and duplicate
training copies. Shared algorithms are intentional; duplicated instances are not.

These are declared equivalence checks, not a universal semantic-equivalence
proof. The zero-overlap claim applies to the six named public eval instances
under exact and normalized instance checks. It does not claim zero shared task
structure or separation from inaccessible private tasks.

## Explicit loading and scope

```python
from training_pool_v1 import TaskStream
stream = TaskStream("suite-training/v1/registry.json")
family, spec = stream.next()
```

There is no default registry or fallback to evaluation tasks. Loading verifies
the raw pool and eval hashes, generator/loader and scorer/recovery source hashes,
balanced counts, identity uniqueness, and recomputed overlap evidence. The
manifest is local integrity evidence, not a separate security or secrecy boundary.

`split="development"` means public, as required by the existing outcome contract.
`role="training-pool"` distinguishes intended use. The existing math/code/mhqa
dataset registry cannot represent workspace contracts, so this pool uses a
separate schema instead of claiming admission through that registry.

The trainer is unchanged and still selects the six evaluation fixtures through
its current TaskStream. It must be explicitly wired to this pool before Mission 4.
The manifest deliberately retains `trainer_wired=false`,
`scorer_policy_decided=false`, and `qualified_for_training_run=false`.

## Offline acceptance

Correct outputs are derived independently from input CSV/JSON/text/Python ASTs
and user instructions. Tests never copy contract expected values as solutions.
Every instance is scored with v2 and v3: two valid solution constructions earn
1.0, correct work with a wrong final path earns 0.9, and no-op, wrong output,
source damage, missing source and extra file earn 0.0. Targeted mistakes cover
stale callers, draft overrides, filtering cancellation before selecting the
latest revision, global duplicate-line deletion and supplier authority substitution.

Recovery uses fresh live `RecoverySession` objects, actual temporary-file byte
changes, and authored tool delegates across separate rounds. No-session and
receipt-only scoring are invalid; same-round recovery and missing readback fail;
backend failures remain invalid. This verifies the contract and harness wrapper,
not model behavior or execution through a deployed server.

```powershell
.venv\Scripts\python.exe -B ops\qualify_training_pool.py --registry suite-training\v1\registry.json --smoke --output runs\audits\mission3-training-pool-2026-10-27\new-smoke.json
.venv\Scripts\python.exe -B ops\qualify_training_pool.py --registry suite-training\v1\registry.json --output runs\audits\mission3-training-pool-2026-10-27\new-qualification.json
.venv\Scripts\python.exe -B ops\qualify_offline.py --output runs\audits\mission3-training-pool-2026-10-27\new-integrated-qualification.json
```

Use fresh receipt filenames. Tests prohibit network, subprocess and model
imports. Source hashes and per-instance score controls accompany receipts.
Generating another reproducible copy requires a new output directory:

```powershell
.venv\Scripts\python.exe -B ops\training_pool_v1.py --output runs\audits\mission3-training-pool-2026-10-27\rebuild --eval-suite suite-v2\tasks.json
```

Review history is preserved. Three renamed-copy admission gaps were corrected
before full qualification: lexical order IDs, recovery setting names, and digits
in section labels. The initial draft and smoke receipt remain under the audit.
The first integrated run exposed seven stale mocked-schema errors caused by the
earlier tool lock. Only `tests/test_pipeline_contract.py` and
`tests/test_source_authority.py` were adjusted to advertise and call the five
locked native file tools. Their substantive outcome, preservation and no-model
assertions remain intact. The trainer, scorers, prompts, eval tasks and mirrored
tools were not changed. Both failed/superseded and passing receipts are retained.

## Before Mission 4

The pool supplies task instances, not sampled model trajectories. Offline positive
and negative controls do not establish that model-generated groups will have
different rewards. Trainer pool selection, graded-reward wiring, reasoning-split
handling, and the v3 harmless `ANSWER:` mention policy remain unresolved prep.
No scorer policy was changed to qualify this pool. No training or inference is
authorized by this artifact. The broader capability gate remains unsatisfied by
six templates, regardless of the number of generated instances.
