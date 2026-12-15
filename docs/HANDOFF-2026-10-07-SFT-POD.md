# Handoff: hosted-teacher SFT package, trace farms, pod run — 2026-10-07 23:35 ADT (updated 2026-10-08 00:10: farms STOPPED)

State when the user stepped away. No pod run has started; nothing on any GPU is running from this session.

## 1. The deliverable: `runpod-sft-1007`

- Tarball `C:\Users\juxxs\vllm\runpod-sft-1007.tar.gz` (66 MB), hash in `runpod-sft-1007.tar.gz.sha256`
  (`d37c90aa…dfba8a5`, rebuilt after adding the eval section to README-POD.md). Same content unpacked at `C:\Users\juxxs\vllm\runpod-sft-1007\`.
- Contents: `README-POD.md` (steps), `setup.sh`, `launch.py` (dry run by default, `--train` is explicit),
  `build_dataset.py`, `finalize_package.py`, `adapter/lora-Qwen3.5-4B-sft-r3/` (61 MB, base Qwen3.5-4B,
  LoRA r=8, config validated), `dataset/` (train.jsonl + manifest + exclusions), `code/`.
- Data: 637 episodes / 595 roots / 713 rows / 661 packed examples, max 32,244 tokens (cap 32,768).
  Mostly DeepSeek-V4-Flash-0731 (+ older audited GLM/V4/V4.1/gpt-oss/MiMo/MiniMax). Families: file_work
  (248 artifact + 47 clarify), repo_q 154, doc_make 84, edit 35, web_q 23, svg 17, doc_digest 8,
  md_edit 7, pptx 6, gather 6, office 2. 36 note+resume pairings, 14 two-window examples.
- **`facts.md` hint is stripped from every prompt** (context distillation). Hinted traces are admitted only if
  they wrote a `Goal:` line to `facts.md` and reread it after a reset. Only **5** such traces made this
  snapshot, so the scratchpad lesson is thin.
- Local dry run (`python launch.py` in the package folder) passed: adapter identity OK, 661 examples.
- Recipe is r3's: seed 0, 1 epoch, batch 8, lr 1e-4, LoRA r=8. **lr 1e-4 on top of an existing adapter is
  unvalidated.** Default init adapter = the *SFT* r3 adapter; if the intent was a GRPO checkpoint, pass
  `--init-adapter`. (The old "no --init-adapter" blocker is gone: `sft/init_adapter.py` exists.)
- Pod: user has an **A100**. Needs the 80 GB card: the 32k step is a guard estimate of ~59 GiB before
  weights (not measured). Verify with `nvidia-smi`; do the README step-3 memory and resume probe first.

### Fixes made to the template (`runpod-distil-1004`) for this package
- Goal-vs-spec check falsely rejected every `doc_digest` trace (regenerated line count; Bionic dialect rewrites
  prompt wording). Now normalizes `about N lines in all` and applies `dialect.PROMPT_REWRITES`.
- Builder accepts in-progress farm files (`big-1007-*`, `fast-1007-*` without stats.json), marked
  `in_progress` in the manifest; per-row gates still apply, bundle stats reconciliation is skipped for them.
- `--rebuild` flag; `launch.py` no longer forces `HF_HUB_OFFLINE` (`--offline` to opt in).

## 2. Trace farms (DeepInfra, DeepSeek-V4-Flash-0731) — STOPPED 2026-10-08 00:06, see Update below

Started because the user wanted far more traces. **Cost is negligible** (~$0.43 for 287 kept on the fast
farm); the cap will not bind. Both loop until target/cap or a stop file, so they will keep running
overnight unless stopped.

- `farm-fast-1007` (`ops/farm_fast_1007.py 5000 40`): repo_q, file_work, doc_make, edit, svg, office,
  seeds 42000+, 20-seed waves, 4 workers (`ops/farm_fast_workers.txt`, re-read each wave). At 23:31:
  287 kept, first six waves done.
- `farm-big-1007` (`ops/farm_big_1007.py 5000 60`): doc_digest with the facts.md goal-first hint
  (`ops/hint_facts_goal_r2_1007.txt`), seeds 30000+, 60-task wave ≈ 2 h (up to 72 turns each).
  At 23:31 the file had 24 wins / 28 fails in the first wave; still running.
- Combined files at 23:31: 411 wins, 120 fails. Files: `grpo-local-wt-filetools/sandbox-gym/data/teacher/{big,fast}-1007-*`.
- Logs `runs/ops/farm-{fast,big}-1007.log`; reports `runs/pilots/farm-{fast,big}-1007.json`; events in
  `runs/ops/events.log`. Graceful stop: create `ops/farm_fast_stop.txt` / `ops/farm_stop.txt` (stops after
  the current wave). `ops.ps1 stop` needs `-Confirm -Reason` and the user's explicit OK.
- Host RAM is the cap: 31 GB total, ~3-4 GB free with Docker Desktop up and a 4 GB `UnrealEditor-Cmd`
  running. **Docker Desktop was down at 22:15; I started it.** If it dies, the farms' waves fail with no stats.
- 5000 tonight was not achievable: digest ≈ 30 episodes/h, fast families ≈ 200+/h at 4 workers.
- `ops/hint_facts_goal_*.txt` files must stay in `ops/`: the builder uses them to strip hints.
- `collect_teacher.py` gained `--hint`; `ops/teacher_model_pilot.py` gained `--hint/--hint-file` and an
  opt-in V4-Pro-0813 (`OPT_IN`, only runs when named with `--only-model`). Pro costs ~37x Flash
  ($1.30/$2.60 per M), dropped for bulk.
- `ops/facts_reread_audit.py`: read-only per-win check (Goal line written, facts.md reread after a reset).
- The 3-teacher digest screen (`pilot-digest-hint-screen-1007`, GLM/V4-Flash/V4.1) was still running when last
  checked; GLM ignored the hint (0 writes). Treat it as low value; leave or stop with the user's OK.

## 3. Findings that matter (full detail: `research/2026-10-07-scratchpad-agent-memory/synthesis.md`, `research/2026-10-07-strong-signal/synthesis.md`)

- **Tmax (arXiv 2606.23321, verified):** existing SFT datasets *degrade* Qwen3.5 (9B); its own 27B-Qwen3.6-teacher
  SFT also degraded it; it skips SFT for Qwen3.5/3.6 and uses outcome-only RL. So **the r3 vs r3+SFT eval is
  the gate**, not the loss.
- Context-Folding (pasted source, verified): outcome reward + token-level process penalties (unfolded-token
  -1 past 50% context, out-of-scope -0.2, failure -1); task filter = keep success rate in (0, 87.5%] over 8
  rollouts. MEM1/MemAgent are outcome-only. No fresh-instance-from-note reward found anywhere; ours is novel.
- `facts.md` is the "scratchpad": a file the model writes with `replace_file`, hinted in the prompt. Local Qwen
  wrote it **0 times in 48 hinted digest attempts** (46 had resets). DeepSeek-V4-Flash-0731 with the goal-first
  hint writes it; V4-Pro rereads after reset reliably, Flash does so only some of the time. `scratchpad-v1`
  in Bionic's spec table has no definition in `llama-studio-fetch-offset`; do not invent one (parity rule).
- Gym tools (14) map to Bionic names via `dialect.py`; episodes see ~6-10 tools.
- Goal statement as training signal: store `goal` as a validated field, have the model write Goal/Progress
  first in `facts.md`, reward fresh-instance-finishes-from-note with a goal-dropped control. Not implemented.

## 4. Open items / next

1. Pod: upload, `bash setup.sh`, memory + resume probe, train, copy checkpoints off-pod (README-POD.md).
2. Eval r3 vs r3+SFT on sealed holdouts (`gym_v1`, fresh_edit/find 9100-9119, per-family 5-seed sets incl.
   digest 9601-9625, code/math sealed). `eval.py --sealed … --attempts 4`, unhinted prompt. Add a
   `facts.md` write-then-reread rate on the digest holdouts (no metric exists yet). 5-seed sets are noisy.
3. When the digest farm has more passing `facts.md` traces: `python build_dataset.py --rebuild` in the package
   folder, `python finalize_package.py`, re-upload only `dataset/`.
4. Per-teacher comparison (LoRA on 100-150 audited traces from each teacher + the student's own wins) was
   proposed, not started.
5. Self-hosting a bigger teacher on RunPod was judged not worth it: bottleneck is local sandbox RAM/Docker and
   episode length, not generation. Only lever not tested: running sandbox workers on the pod (`host` runner).
6. Not done: hint stripping inside `sft/from_teacher.py` itself (done only in this package's builder);
   `goal` metadata field; Progress line convention in the facts.md hint.

## 5. Rules kept
No pod/GPU launched, nothing deleted, no run killed (the 22:00 `ops.ps1` hint-quoting failure exited by
itself). The DeepInfra key stays in ignored `grpo-local/evals/.env`; it was opened in Notepad at the user's
request and never printed or copied. Notebook Claims/Log lines (a Codex-only rule) were not written for this
session; events are in `runs/ops/events.log`.

## Update 2026-10-08 00:10 — farms stopped at the user's request
- User said "stop the farm, going to bed". `ops.ps1 stop` was run for `farm-fast-1007` and `farm-big-1007`
  (reason logged in `runs/ops/events.log`; `taskkill /T` also ended the collector children). Verified no
  `collect_teacher` / `farm_*_1007` process remains. The stop-file flags were removed, so a restart needs only
  `ops.ps1 start` again with the same commands (see section 2).
- Final raw counts in `sandbox-gym/data/teacher/{big,fast}-1007-*`: **897 wins / 257 fails / 897 distinct roots /
  5,890 assistant turns in the wins**; only 41 wins have context resets (25 of them doc_digest).
  By family (wins/fails): file_work 383/97, doc_make 198/17, repo_q 149/11, edit 59/61, svg 40/0,
  gather_produce 30/9, doc_digest 25/35, office_draft 13/27.
- Spend: about $2.63 total (fast $1.01, digest+gather farm $1.62). `farm-big-1007.json` still says "running"
  because the farm was killed before its final save; its numbers lag the raw files slightly.
- The last wave of each farm was cut mid-flight: those `.jsonl` files have no `.stats.json`. The builder accepts
  in-progress `big-1007-*` / `fast-1007-*` files (per-row gates apply), so `build_dataset.py --rebuild` still works.
- **The tarball `C:\Users\juxxs\vllm\runpod-sft-1007.tar.gz` is unchanged**: 637 episodes, sha256 `d37c90aa…dfba8a5`.
  About 260 of today's wins are not in it. User decision: train this snapshot first and see how it does;
  rebuild (about 7 min: `ops.ps1 start … build_dataset.py --rebuild`, then `finalize_package.py`) only for a second pass.
- Not stopped (user said "the farm" only): `pilot-digest-hint-screen-1007` (3-teacher digest screen; its GLM stage
  was stuck in HTTP 500 retries). Low value; stop it with `ops.ps1 stop` when the user approves.
- Docker Desktop was started by this session; leave it up for any restart.
