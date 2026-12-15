# Operations and experiment scripts

Run commands from the repository root in Windows PowerShell. Use `127.0.0.1`
for local HTTP endpoints. Linux tooling runs in Docker, never through WSL.

## Job supervision

[ops.ps1](ops.ps1) owns detached long-running jobs and their logs:

```powershell
.\ops\ops.ps1 status
```

For an authorized run, the interface is
`start <name> <cwd> -Cmd "<command>"`. Record the run in
[notebook/Runs.md](../notebook/Runs.md); logs and registry files live at
`runs/ops/<name>.log` and `runs/ops/<name>.json`. Decisions go through
`ops.ps1 note "<decision>"` into `runs/ops/events.log`.

Stopping requires an explicit user instruction plus `-Confirm -Reason`.
Never start or restart a server on a GPU being used by a scored evaluation or
pilot. Follow the smoke and data-auditor gates in [AGENTS.md](../AGENTS.md)
before a batch or training run.

## Script map

| Scripts | Purpose / reference |
| --- | --- |
| `eval_q4.py`, `eval_sft_1008.py`, `run_mission2.py` | Model comparison orchestration; see [Q4 plan](../docs/PLAN-Q4-EVAL-2026-10-08.md) |
| `grpo_q4.py`, `grpo_eval.py` | GRPO training and evaluation orchestration; see [GRPO handoff](../docs/HANDOFF-2026-10-11-GRPO.md) |
| `real_tasks.py`, `real_variants.py`, `make_diag_eval.py` | Task construction and checking; see [real-task audit](../docs/AUDIT-REAL-TASKS-2026-10-14.md) |
| `probe_blank_q4.py`, `probe_fresh_q4.py`, `longctx_q4.py`, `niah_q4.py` | Diagnostic experiments; see [2026-10-21 evidence and limitations](../docs/EXP-2026-10-21-0.8B-THINKING-OFF.md) |
| `teacher_*.py`, `farm_*.py` | Collection orchestration; inspect each script's provider, data paths, and date before use |
| `overnight*`, dated `.cmd` scripts | Saved experiment launch sequences; inspect them before reusing |
| `bionic_cdp.ps1`, `bionic_chats.mjs`, `bionic_drive.mjs` | Bionic browser interaction helpers |
| `trace_md.py`, `smoke_report.py`, `facts_reread_audit.py` | Trace presentation, reporting, and audits |
| `convert_lora_qwen35.py`, `patches/` | Adapter conversion and saved patches |

These are experiment scripts with different dependencies, not a single uniform
CLI. Reading a script is safer than assuming `--help` has no side effects.

`eval_q4.py` explicitly imports the sibling
`../grpo-local-wt-filetools/sandbox-gym` and reads models from `q4/out/`.
Preserve those paths until the callers have been migrated and checked together.
Keep dated launch scripts in place while handoffs and logs refer to them.
