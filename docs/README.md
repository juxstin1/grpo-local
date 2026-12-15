# Documentation index

Use dated evidence to identify the configuration and limitations of a result.
Historical handoffs describe the state at their date, not today's running services.

## Recent evidence

- [2026-10-21 grader/generator audit](AUDIT-GRADERS-GENERATORS-2026-10-21.md): authored false-acceptance cases and task diversity.
- [2026-10-21 SWE-Gym qualification](../swe-gym-bridge/QUALIFICATION.md): real-task acceptance and quarantined environments.
- [2026-10-21 experiments](EXP-2026-10-21-0.8B-THINKING-OFF.md): thinking-off behavior, Docker failures, and interrupted long-context work.
- [2026-10-15 SFT evaluation handoff](HANDOFF-2026-10-15-0.8B-SFT-EVAL.md).
- [2026-10-14 real-task audit](AUDIT-REAL-TASKS-2026-10-14.md).
- [2026-10-14 compaction evaluation](HANDOFF-2026-10-14-COMPACTION-EVAL.md).
- [2026-10-14 parse-error handoff](HANDOFF-2026-10-14-PARSE-ERROR.md).
- [2026-10-14 parity drift](PARITY-DRIFT-2026-10-14.md).
- [2026-10-13 probes](HANDOFF-2026-10-13-PROBES.md).

## Plans and methodology

- [Training loop and evidence gates](../SKILL.md).
- [Q4 evaluation plan](PLAN-Q4-EVAL-2026-10-08.md) and [Mission 2](MISSION-2-Q4-EVAL-PLAN.md).
- [SFT goals and terminal plan](SFT-GOAL-AND-TERMINAL-PLAN-2026-10-03.md).
- [Task expansion](TASK-EXPANSION-2026-10-03.md), [task sources](ONLINE-TASK-SOURCES-2026-10-03.md), and [teacher selection](TEACHER-SELECTION-2026-10-03.md).
- [Original workspace-gym plan](NEXT-workspace-gym.md).

## History and operational records

- [2026-10-12 GRPO pod handoff](HANDOFF-2026-10-12-GRPO-POD.md).
- [2026-10-11 GRPO handoff](HANDOFF-2026-10-11-GRPO.md).
- [2026-10-10 handoff](HANDOFF-2026-10-10.md) and [evening update](HANDOFF-2026-10-10-EVENING.md).
- [2026-10-09 handoff](HANDOFF-2026-10-09.md).
- [2026-10-07 SFT pod handoff](HANDOFF-2026-10-07-SFT-POD.md).
- [2026-10-04 terminal handoff](HANDOFF-2026-10-04-SFT-TERMINAL.md).
- [2026-10-03 provider handoff](HANDOFF-2026-10-03-DEEPINFRA.md).
- [2026-10-02 handoff](HANDOFF-2026-10-02.md).
- [2026-09-30 operations handoff](HANDOFF-2026-09-30.md).
- [2026-09-29 handoff](HANDOFF-2026-09-29.md) and [historical state page](state.md).
- [Notebook conventions](../notebook/README.md), [decisions](../notebook/Decisions.md), and [run register](../notebook/Runs.md).

List all handoffs, including ones added after this index:

```powershell
Get-ChildItem docs\HANDOFF-*.md | Sort-Object Name -Descending
```
