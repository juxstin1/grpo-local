# Handoff 2026-12-13: task-design research and the real-pool-v1 training pool

Continues `docs/HANDOFF-2026-12-11-LOCAL-JOBS.md`.
- **No model was run this session**: no training, inference, downloads or model services. AGENTS.md still forbids running models without a new instruction from the user.
- Nothing was committed.

## What the user asked for

1. Research what GRPO training tasks for agents should look like, using results from people who actually trained models, not hype.
2. Build training data from **real repos and GitHub material**, **one problem at a time**, each verified.
3. Widen the jobs list: JUCE, API, documentation, research, Postgres, SQLite.
4. Then "keep building". The user declined the difficulty measurement for now.

## Research

Location: `research/2026-12-13-grpo-agent-task-design/synthesis.md`. Sources are saved in `src/`, and the key claims were checked against them.

Findings that drive the task design:
- **Calibrate the pass rate.** SETA's buckets:
  - above 0.5: make the task harder;
  - between 0 and 0.5: vary the context;
  - 0: simplify it.
- **Binary reward is at least as good as partial-only reward** (VeRPO).
- **Every check must test a goal the prompt states** (SETA).
- **Seal leaks.** Maco-RL: 42.84% of positive-reward trajectories were leaks.
- **Tasks that are too hard lead to reward hacking** (Kevin-32B).
- **RAGEN's 75%/50% filtering gain is a PPO result.** GRPO gains only modestly from it.

These are summarized in memory `project-training-targets-research.md`.

## The pool: `data/real-pool-v1` (training only; local-jobs-v1/v2 stay held out)

Twelve problems. **All 12 pass `controls`**: the start state fails, every reference fix passes, and every near miss fails. **All 12 pass `selftest`**: driving the real Bionic shell tool with no model, then grading. The table with details is in `data/real-pool-v1/README.md`.

| Job | Problems |
|---|---|
| JUCE | `delay-intervals-missing-include` (build error), `delay-intervals-tempo-api` (deprecated API migration, behaviour harness), `easymeter-state-restore` (bug the repo's own CTest catches, plus a grader harness that loads a released-format project) |
| docs | `delay-intervals-readme-numbers` (one of the errors is real in the repo: 0 vs 20 ms), `easymeter-readme-stereo-history` |
| research | `delay-intervals-research-delay-samples` (12000, not the formula's 24000), `juce-research-installed` (JUCE 9 moved `AudioProcessor`, so memory gives the wrong answer) |
| postgres | `chinook-pg-invoice-totals`, `chinook-pg-customer-view` |
| sqlite / api | `chinook-sqlite-duplicate-customers` (with a decoy), `chinook-sqlite-python-api` (the checks run the script) |
| cleanup | `easymeter-cleanup-gitignore` (the repo's real `.gitignore`, with decoys) |

Sources:
- Matth-ewe-f/audio-plugin-delay-intervals @0713f63 (MIT).
- bgivenb/EasyMeter @5b6f87d (MIT).
- lerocha/chinook-database (MIT).
- Every prep change is listed in `repos/*/SOURCE.json`.
- Raw downloads are in `runs/juce-real/raw/`. Externalizer was rejected because it is an empty template.

## Code

`ops/real_pool.py` (it replaces the old `ops/juce_real.py`) handles environments, bases, grading, controls and selftest. Usage: `image|base|controls|selftest`. The problems are defined in `data/real-pool-v1/make_tasks.py`.

It extends `ops/jobs_checks.py`, which was **not modified**, so the eval grader's hash is unchanged. On top of it, real_pool adds:
- `same_except`;
- `real_compile`, with a harness and a `run`;
- `db_expect` / `db_tables`;
- `run_expect`: the outputs come from the reference fix, and the commands run on a copy of the workspace;
- `binary_files` (base64);
- a per-task shell `image`.

Docker images:
- `grpo-work-sandbox:1`, built from `ops/work_sandbox/Dockerfile`: Postgres 16, sqlite3, python3. `pg-up`/`pg-down` wrap every shell call.
- `grpo-juce-real-delay-intervals:1` and `grpo-juce-real-easymeter:1`: the grader images, holding the original sources, prebuilt, plus `harness/<repo>/`.

Docker volumes, the prebuilt start states:
- `jr-base-delay-intervals-missing-include`
- `jr-base-delay-intervals-tempo-api`
- `jr-base-easymeter-state-restore` (420 MB build)
- `jr-base-chinook-pg-invoice-totals`
- `jr-base-chinook-pg-customer-view`

The SQLite base databases are in `runs/real-pool/cache/`.

## Gotchas found

- **Line endings.** Windows Python `write_text` turns LF into CRLF, and git has `core.autocrlf=true`. So:
  - prep uses bytes;
  - `repo_files` reads with `newline=""`;
  - `data/real-pool-v1/.gitattributes` is `* -text`.
- **Prebuilt objects.** After the start-state build, the base volume deletes the `.o` files the task is about. Otherwise the model's first build says "no work to do" and the warnings never show.
- **5 s shell timeout.** Bionic's shell defaults to 5 s, with a 60 s maximum. JUCE rebuilds take 8–12 s, so the model has to pass `timeoutMs`. This was left as is because the real Bionic behaves the same way.
- **JUCE selftest working directory.** JUCE selftests run with the repo as the working directory, so the `probe` commands must not `cd` into it.
- **Noisy Postgres failures.** If a `db_expect` query errors (for example, the view is missing), `ON_ERROR_STOP` also blanks the table hashes. The fail verdict is still correct, but the failure list is noisy.
- **g++, not MSVC.** The JUCE sandbox is g++ on Linux, but the user's machine uses MSVC.

## Not done / next

- **The episode runner isn't wired up.** `real_pool` still needs hooking into an episode runner like `ops/jobs_eval.py`. It needs to:
  - call `prepare`, `make_runner` and `grade`;
  - set the JUCE cwd to the repo;
  - copy the volume per episode.

  This is untested with a model.
- **Difficulty calibration.** Run step60 8 times per task to place each problem in the SETA buckets. This **needs the user's explicit OK to run the model.** The user declined for now on 2026-12-13.
- **Breadth.** Add a non-audio repo, such as a Python CLI or a docs-heavy project, so the pool does not lean toward plugins. Also add more cleanup and SQLite problems. Keep making them one at a time, with controls and a selftest.
