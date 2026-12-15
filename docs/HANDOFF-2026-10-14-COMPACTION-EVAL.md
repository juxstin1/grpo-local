# Handoff 2026-10-14: compaction-only note eval + compaction research

Written at the end of a session started from `desktop/tiny-agents`. Nothing in the existing gym code was modified. Everything new is untracked:
- `compaction-eval/`
- `research/2026-10-14-compaction-lifecycle/`
- this file

## Why
The user says compaction is the biggest problem across the gyms. The question for this session: can a teacher (DeepSeek V4-Flash) write the notes, and should a small compactor be distilled from it? Before deciding, measure **note quality on its own**, separate from episodes.

## State of compaction, verified by reading the code and docs
- **sandbox-gym** (`sandbox-gym/compact.py` + `notes.py`):
  - At 75% of the budget the policy writes its own handoff note.
  - The reset keeps only system + task + plan + note + file tree, with no recent turns. The `wt-filetools` fixes later added a 2-turn tail.
  - Measured base-4B failure (Log 2026-10-02 :116-127): notes said "Done: None", kept 0 of 5 facts (`skeleton`) or 3-4 of 5 (`facts`), and every smoke failed.
- **The best note code is unmerged.** It lives only on `feat/bionic-file-tools` (`grpo-local-wt-filetools`): 9b09d78 cumulative notes + 2-turn tail, 884a3ac `--note-style facts`, 68ebda7 NOTE_CAP 800. `wip/2026-10-02-gyms` still has the bcb40b8 version. `wt-filetools` also has uncommitted changes that aren't mine (compact.py, agent.py, ...).
- **GRPO has never trained note-writing.** `ops/grpo_q4.py` runs at 12k context with 8 rounds, and r1-r8 show zero `ctx_full` stops. The teacher SFT set has zero resets, and only 7 compacted-and-won rows exist.
- **aura-teacher-harness has no compaction at all.** Prod trims deterministically (`.parity/aura-runtime/src/budget.rs`) in observe mode. Bionic uses a rolling 24-message window that drops the task (`PARITY-DRIFT-2026-10-14.md`).
- **handoff-gym** already scores notes **by outcome**: a frozen reader resumes from the note, with oracle/off/force modes. The new eval is the cheaper complement: it scores the note's content directly.

## Built: `compaction-eval/` (see its README)
- `note_eval.py`:
  - States: doc_digest t1 training seeds at 32k, read through the real Bionic `read_file_lines` up to the trigger. Each window shows the writer 2 of 5 facts.
  - `fresh` = window 1. `carry` = window 2 plus a correct previous note.
  - The prompt is the tree's own `notes.handoff_prompt`, imported from `--tree`, default `wt-filetools`.
  - Scores: recall of facts seen in the window, recall of carried facts, decoys present, over-cap (counts as 0). Request errors are recorded as missing.
  - Resumable. `--report` prints a summary table.
- `test_note_eval.py`: 6 offline checks, all passing (correct note = perfect; "Done: None" = 0; dropped carried fact caught; decoy flagged; over-cap fails).
- `PREDICTION-pilot.md`: expected numbers, written before any call.

## The pilot did NOT produce results
`out/notes-pilot.jsonl` has 40 rows and all 40 are **401 Unauthorized** from DeepInfra. The key in the env and the one in `evals/.env` are the same key, and it gets 401 even on `/v1/openai/models`, so it is revoked or rotated. No local vLLM was up, so the 4B arm didn't run either. **There are zero note scores so far. Don't cite any.**

## Research (subagent reports, saved verbatim; arXiv IDs not re-checked)
- `report-A-production-lifecycle.md`: how Claude Code, Codex, OpenHands, SWE-agent, Aider, Cline/Roo, Goose, LangChain, Letta and Cursor compact.
  - Every robust system keeps state outside the summary (verbatim user messages, re-attached files, file lists) plus a verbatim recent tail. The gym's reset is harsher than all of them.
  - JetBrains (measured): masking old tool output ≈ summarization at half the cost, and summaries made runs 13-15% longer.
  - Factory (measured): artifact tracking is the weakest dimension for every compactor.
- `report-B-training-compaction.md`:
  - Every RL compaction success is 3B or larger, mostly 30B+, with outcome reward shared across the reset. None scores the summary directly.
  - MEM1: SFT collapses on long tasks. SUPO: mask rollouts that run out of rounds, or summarizing collapses.
  - CompactionRL: a stronger summarizer helps (27B 55.5 vs self 50.5).
  - A ≤1B compactor only has support if it's extractive.
- Both reports agree on what to do first, and it needs no training: have the harness pin a fact/artifact ledger and a "don't repeat" list built from the tool log, next to the note.

## Next (in order)
1. **Fix the DeepInfra key** (`evals/.env` + env), then resume. The same command fills in only the missing rows, for well under $1:
   ```
   cd compaction-eval
   ..\.venv\Scripts\python.exe -u note_eval.py --seeds 5100-5104 --samples 2 --workers 4 --tag pilot ^
     --writer name=dsv4-0731,base=https://api.deepinfra.com/v1/openai,model=deepseek-ai/DeepSeek-V4-Flash-0731,key=DEEPINFRA_API_KEY ^
     --writer name=glm53,base=https://api.deepinfra.com/v1/openai,model=zai-org/GLM-5.3-Flash,key=DEEPINFRA_API_KEY
   ```
   Note: request errors are skipped on resume, so errored rows are retried, but the report still counts the old error rows as `miss`. Start a new `--tag` for a clean table.
2. **4B self-note arm:** serve Qwen3.5-4B on :8000 (ROCm launch, not the CUDA command in AGENTS.md; no restart while another eval is using the GPU), then add `--writer name=q4b,base=http://127.0.0.1:8000/v1,model=Qwen/Qwen3.5-4B,think=on` to the same tag. This is the comparison that decides things: teacher vs self at the same prompt.
3. Read the result against the prediction. If teacher ≫ 4B, note writing is the bottleneck: choose between the teacher as runtime compactor, an extractive distilled compactor, or RL with forced resets (report B). If they're close, the bottleneck is after the note: build the harness ledger (report A, lessons 2-4).
4. Separately, decide whether to merge the three `wt-filetools` compaction commits into `wip/2026-10-02-gyms`.

Limits: the trace is scripted (sequential reads, cleaner than the policy's real search-hunting), one task family, n = 5 seeds × 2 kinds × 2 samples. Treat recall differences under ~0.15 as noise until a rerun.
