# SWE-Gym bridge: 12-task integration pilot

The separately authorized live base/SFT evaluation is documented in
[MODEL-EVALUATION.md](MODEL-EVALUATION.md). Its model calls and outcomes are
separate from the scripted qualification controls below.

This bridge uses real repository issues through the existing Bionic gym. It imports
the gym's `Task`, `Workspace`, file tools, and `native.run_episode` or
`agent.run_episode`. It supplies the task-specific Docker environment and invokes
the pinned upstream SWE-Gym test parser and grader. It does not implement another
agent loop or start a model server.

**Owner:** Codex owns this adapter and CPU verification. The caller supplies the
existing harness configuration, model ID, and episode budget for any later model
experiment. No model experiment or training run is part of this pilot.

## Sources and selection

- [SWE-Gym dataset](https://huggingface.co/datasets/SWE-Gym/SWE-Gym), revision
  `bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb`; dataset card declares MIT.
- [SWE-Gym evaluator](https://github.com/SWE-Gym/SWE-Bench-Fork), revision
  `242429c188fcfd06aad13fce9a54d450470bf0ac`; MIT license retained in `vendor/LICENSE`.
- Six upstream Python modules are retained without modification. The two package
  `__init__.py` files are local namespace wrappers for Windows imports.
- `source/provenance.json` pins downloaded file hashes and source URLs.
- `pilot.json` pins task IDs, base commits, source-row hashes, and amd64 Docker
  manifest digests. `judge/instances.json` holds private reference/test patches.

| Repository | Count | Reserved candidate role |
| --- | ---: | --- |
| facebookresearch/hydra | 4 | training |
| pydantic/pydantic | 4 | development |
| iterative/dvc | 4 | evaluation |

The split is by entire repository, never by random rows. Every item remains
**integration-only**, with `training_release=false` and `evaluation_sealed=false`.
These are SWE-Gym training examples, not a sealed benchmark or official benchmark
score. Public issue/source overlap with previous model training is not excluded.

Selection uses source metadata before model results: 2–5 changed files, 1–12
failure tests, at least one regression test, patch under 16,000 characters,
prompt under 10,000 characters, then deterministic version/hash ordering.
This is a tractable integration sample, not a representative difficulty estimate.
Dataset MIT does not replace individual repository/dependency license terms;
those notices remain in the source checkout and container.

SWE-Gym was chosen over SWE-smith for this first pilot because its tasks originate
in real issues and supplied fixes. SWE-smith is a useful next source for synthetic
bug training in real repositories; it still needs the same verifier controls.
Neither source has an API fee for local task execution; both cost local CPU,
storage, and any separately authorized model inference. Unsloth's training
examples can inform a later trainer integration; they are not the acceptance test.

## Acceptance and isolation

For each task, run a fresh pristine checkout and a fresh reference-patched checkout.
The pristine checkout must exhibit a listed failure and preserve all listed
regressions. The reference must pass every listed failure and regression test
with test-process exit 0. Both reports must agree with the upstream grader.
Missing tests, setup errors, Docker errors, timeout, or invalid test exit invalidate
the attempt. They are not reported as a model score of zero.
Traceback text alone is not a failure signal: logger tests can deliberately print
it. A reference must exit 0, and both stages must agree on the full upstream test
status report, not merely on the resolved/unresolved boolean.

All containers have no network, no GPU, 2 CPUs, 4 GiB memory, a process limit, and
an internal timeout. Existing services and images are untouched. Images downloaded
for this pilot are retained. Pulls check available host disk space first; Docker's
own disk quota can still fail independently. The twelve manifests contain 6.97 GiB
of distinct compressed layers; unpacked usage is larger.

The `pinned-image-v1` execution profile is recorded in each receipt:

1. Keep the image's installed dependencies. Replace the upstream reinstall stage
   with an import-from-`/testbed` assertion and a complete installed-package version
   inventory in the log. Re-running `pdm add` or `pip --upgrade` requires network
   and would resolve a new environment instead of retaining the pinned one.
2. Regenerate Hydra's parsers from its checked-in ANTLR jar. Hydra also sets
   `PYTEST_ADDOPTS=-p no:snail`, disabling an incompatible test-ordering
   plugin whose teardown crashes after the tests finish. Test definitions and
   upstream result parsers are unchanged.
3. Run host Python with `-X utf8` so the unchanged upstream reader can decode
   Unicode pytest output on Windows. Merge verifier stdout/stderr inside the
   container before capture, preserving marker/test ordering.

Patch application follows the [pinned upstream runner](https://github.com/SWE-Gym/SWE-Bench-Fork/blob/242429c188fcfd06aad13fce9a54d450470bf0ac/swebench/harness/run_evaluation.py#L107):
try git apply, then its `patch --batch --fuzz=5` fallback. Actual application output
is retained. The runner reference and its hash are in `source/runner-reference.*`.
The earlier strict-only adapter incorrectly rejected some valid reference patches.

`upstream-eval.sh` retains the original generated commands. `guarded-eval.sh`
records the actual executed wrapper, which fails on setup errors, captures the
test exit, and checks cleanup. Both scripts and the log are hashed in receipts.
This is therefore an adapted offline execution profile, not a claim of exact
upstream runner equivalence.

The actor receives the original issue text and a new git history containing only
the base source. It receives no reference patch, hidden test patch, issue comments,
upstream git history, grader directory, or host Docker socket. Windows-incompatible
symlinks/case collisions fail preparation. A candidate patch is tested in a fresh
container, not in the actor's modified test environment. This pilot has not been
qualified against deliberate grader tampering or adversarial patch submissions.

## Commands (PowerShell, repository root)

Inspect and run offline contracts:

```powershell
.\.venv\Scripts\python.exe -X utf8 -B swe-gym-bridge\pilot.py inspect
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s swe-gym-bridge -p test_bridge.py -v
```

Long CPU verification goes through the existing supervisor. Use a new run/output
name each time; result files are never overwritten:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\ops\ops.ps1 start swe-gym-check-NEW C:\Users\juxxs\vllm\grpo-local -Cmd ".venv\Scripts\python.exe -X utf8 -B -u swe-gym-bridge\pilot.py validate --instance facebookresearch__hydra-1735 --output runs\swe-gym-pilot\check-NEW --pull"
```

`pilot.py prepare --instance ID --output NEW_ACTOR_DIR` exports a fresh workspace.
It also regenerates Hydra's gitignored parsers using the checked-in ANTLR jar,
then verifies that no tracked source changed. Its preparation receipt is stored
beside the actor directory. Use this command (or `runtime_workspace.prepare`)
instead of the lower-level tracked-file export alone.
`pilot.py grade --instance ID --patch FILE --output NEW_RESULT_DIR` scores an
exported patch. `validate_batch.py --smoke PAIR_JSON --output NEW_DIR` requires a
current successful smoke receipt before running the remaining items serially.

For a later model experiment, import `bridge` and use the existing configuration:

```python
episode = bridge.run_harness_episode(
    cfg, instance_id, actor_workspace,
    validation=validated_pair_json,
    loop="native", api_id=existing_model_id, max_rounds=24,
)
# Reject request errors before scoring; retain transcript and model/config hashes.
if episode.error:
    raise bridge.InfrastructureError(episode.error)
candidate = bridge.workspace_patch(instance_id, actor_workspace)
receipt = bridge.grade_patch(instance_id, candidate, new_result_directory)
```

The supplied validation receipt must match the current adapter source hash,
manifest, task, execution profile and image. The hash covers `bridge.py`,
`profiles.py`, and `runtime_workspace.py`; source changes during execution fail
closed. The caller owns model/config selection and transcript retention.
`loop="agent"` forwards tokenizer/compaction arguments to the existing loop;
only the native loop has a scripted integration control in this pilot.

The default live harness path is
`C:\Users\juxxs\vllm\grpo-local-wt-filetools\sandbox-gym`.
The bridge changes none of its mirrored tools. The scripted transport receipt
records imported harness file hashes; this does not substitute for the project's
separate Bionic parity suite.

## Evidence and known limits

See `runs/swe-gym-pilot/` and `runs/ops/swe-gym-*.log` for actual outcomes.
The first two Hydra receipts are **superseded**, even though their JSON says GO:
the first masked an install failure; the second masked plugin teardown failure.
Current code rejects those receipts by adapter hash and stricter exit checks.
The v3/v4 controls established intermediate behavior but have also been superseded
by the final profile. Use the final acceptance report's receipt paths, not a
historical JSON field saying GO. `image_profile_probe.py` is retained as diagnostic
evidence only; its receipts cannot authorize a model episode.

`integration_smoke.py` uses known reference edits with scripted responses through
the existing native loop, reads/edits files, executes a shell command, exports the
patch, and grades it. It makes zero model requests and is not a solved-task result.

The local Python environment emits upstream invalid-escape warnings and a
`multiprocess.ResourceTracker` shutdown exception after execution. These are
separate from container test results; inspect exit status and receipts. Dependency
versions are recorded in `host-environment.json`. A clean dependency environment
is a follow-up, not evidence that these warnings disappeared.

Do not train on this pilot or publish its pass fraction as model performance.
Before that, finish all task acceptance checks, define a larger split with leakage
review, and run the same baseline and candidate through the same harness settings.
Candidate-induced collection/setup failures currently conservatively abstain;
separating those from infrastructure faults needs qualification before reward use.
