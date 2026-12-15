# real-pool-v1: training problems built from real material

**This is a training pool, not an eval.** `data/local-jobs-v1` and `data/local-jobs-v2` stay held out.

Problems are made by hand, one at a time, from real sources:
- GitHub repos in `repos/<repo>/`. Each `SOURCE.json` records the URL, commit, license and every prep change.
- Public datasets in `seeds/`.

Design rules (from `research/2026-12-13-grpo-agent-task-design/synthesis.md`):
- Every check tests something the prompt states.
- Every near miss names the shortcut it blocks.
- There is no git history.
- The JUCE build folder is prebuilt from the *broken* state, so it holds nothing from the answer.
- Untrusted code and data run only in networkless Docker sandboxes, never on the host.

## Environments (`ops/real_pool.py`)

**`juce`** (shell image `grpo-juce-sandbox:1`: g++, CMake, Ninja, JUCE 9.0.2 at `/opt/JUCE`):
- Grader image: `grpo-juce-real-<repo>:1`. It holds the original sources prebuilt, plus the behaviour tests in `harness/<repo>/`. The model never sees it.
- The grader requires every editable source file to be present as a regular file before building. This prevents a deleted file from falling back to the original in the grader image.
- The episode build volume is a copy of `jr-base-<task>`. The files the task is about are left uncompiled, so the first build shows their real errors or warnings.

**`work`** (shell image `grpo-work-sandbox:1` from `ops/work_sandbox/Dockerfile`: PostgreSQL 16, sqlite3, python3):
- Postgres: the data directory is a per-episode copy of `jr-base-<task>`. Every shell call is wrapped in `pg-up`/`pg-down`, so `psql -d chinook` just works.
- SQLite: the `.db` file sits in the workspace.
- Database checks compare query results and per-table hashes against the reference fix's end state.

## Commands

```powershell
.venv\Scripts\python.exe -B ops\real_pool.py image <repo>                          # JUCE grader image
.venv\Scripts\python.exe -B data\real-pool-v1\make_tasks.py [task ...]             # tasks/ + controls/ (DB bases + hashes)
.venv\Scripts\python.exe -B ops\real_pool.py base     data\real-pool-v1\tasks\<t>.json   # JUCE start-state volume
.venv\Scripts\python.exe -B ops\real_pool.py controls data\real-pool-v1\tasks\<t>.json
.venv\Scripts\python.exe -B ops\real_pool.py selftest data\real-pool-v1\tasks\<t>.json
```

What each check covers:
- `controls`: the start state fails, every ref passes (including alternative correct fixes), and every near miss fails.
- `selftest`: no model. It drives the real Bionic shell tool the way an episode would, applies the first ref, and grades.

## Problems

All 12 passed controls and selftest on 2026-12-13. The EasyMeter source deletion case was added on 2026-12-14.

| Task | Job | Source | What's wrong | Controls |
|---|---|---|---|---|
| delay-intervals-missing-include | juce build | Matth-ewe-f/audio-plugin-delay-intervals @0713f63 (MIT) | `#include "Filter.h"` removed, so `filter->` is an incomplete type | 1 start + 3 refs + 6 misses |
| delay-intervals-tempo-api | juce API | same | `handleTempoSync` uses the deprecated `getCurrentPosition`; migrate to `getPosition()` with the same behaviour (the harness drives `processBlock` with fake play heads) | 1 + 2 + 6 |
| delay-intervals-readme-numbers | docs | same | The README's **real** error "0 to 250 ms" (the code allows 20–250), plus an injected 16→12 | 1 + 1 + 6 |
| delay-intervals-research-delay-samples | research | same | Question: echo spacing at 90 BPM, dotted 8th, 48 kHz. The formula gives 24000, but the code clamps to 250 ms, so the answer is 12000 | 1 + 1 + 3 |
| chinook-pg-invoice-totals | postgres | lerocha/chinook-database (MIT) | 5 invoice totals corrupted (a line missing, counted twice, a typo, zeroed, 1 cent off) | 1 + 2 + 5 |
| chinook-sqlite-duplicate-customers | sqlite | same | 4 duplicate accounts (email case or space variants) holding 5 invoices, plus a same-name decoy with a different email | 1 + 1 + 5 |
| easymeter-state-restore | juce bug | bgivenb/EasyMeter @5b6f87d (MIT) | Stereo history is loaded from the Loudness key `"history"`, so the repo's **own** smoke test fails. The grader's harness also loads a released-format project, which catches cheats like hard-coding 24 or changing the save key | 1 + 2 + 6 |
| easymeter-readme-stereo-history | docs | same | Fill in the Stereo history lengths (3/6/12/24) from the code, in the house style; the Loudness values (20/60/120) are a decoy | 1 + 1 + 5 |
| easymeter-cleanup-gitignore | cleanup | same (the repo's real `.gitignore`) | 18 ignored junk files in 9 ignored folders, nested `.DS_Store`s, an ignored `*.xcodeproj/` inside a kept folder; decoys `Builds/`, `tmp.wav`, `docs/build-notes.md` | 1 + 1 + 8 |
| chinook-sqlite-python-api | api | Chinook + a script written for the task | `top_tracks.py` uses psycopg-style `%s` and `(genre)` instead of `(genre,)`. Checks run the script; a genre with an apostrophe catches f-string SQL | 1 + 2 + 5 |
| chinook-pg-customer-view | postgres | Chinook + a customer with no orders | Create a reporting view with an exact column contract; traps: LEFT JOIN (60 rows, not 59), counting lines instead of invoices, a table instead of a view | 1 + 1 + 5 |
| juce-research-installed | research | JUCE 9.0.2 in the sandbox | Which version, and which header declares `AudioProcessor`. JUCE 9 moved it to `juce_audio_processors_headless`, so answering from memory is wrong | 1 + 1 + 4 |

## Known traits

Shell timeouts:
- Bionic's shell defaults to a 5 s timeout and allows at most 60 s.
- JUCE builds after an edit take about 8–11 s, so the model has to pass `timeoutMs`, as it would in the real Bionic.
- `psql` and `sqlite3` calls take about 1 s.

Other traits:
- The JUCE sandbox compiles with g++ on Linux, while the user's machine uses MSVC. The grader uses the same g++ the model saw.
- Rejected repos are listed in `runs/juce-real/raw/REJECTED.txt` (Externalizer was an empty template).
- EasyMeter builds in about 100 s from scratch (prebuilt in the base volume); after the fix, a rebuild takes about 10–12 s. Its own CTest smoke tests run inside the sandbox.
- Checks can now run commands (`run_expect`: the outputs are captured from the reference fix and run on a copy of the workspace) and carry binary files (`binary_files`, base64).
- A task can pick its shell image (`image`), e.g. the research task uses the JUCE image for `/opt/JUCE`.
