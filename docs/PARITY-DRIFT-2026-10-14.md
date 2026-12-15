# Parity drift 2026-10-14: the eval/training loop vs the Bionic you actually run

**Bottom line:** the model is trained and scored in an older Bionic than the one you use. You run `C:\Users\juxxs\bionic\llama-studio-agentctx`, branch `fix/agent-context`, which is unmerged. The gym mirrors `BIONIC_DIR` = `llama-studio-fetch-offset`. Scores and training reflect the old app.

## Measured
- **File and shell tools** (`bionic_file_tools_parity.py`, BIONIC_DIR=agentctx): **70 of 741 cases differ**:
  - `read_file_lines` 33, `read_file_chars` 12, `shell` 12, `shell_pipe` 12, `shell:files` 1.
  - **Shell:** your Bionic runs Git Bash; the gym runs cmd (`exit /b`, `python -c print(...)` break under bash).
- **Agent loop / prompt** (`test_native_parity.py`): it crashes against agentctx. Bionic's system-prompt block now `await`s the workspace root, which the harness can't extract. So the prompt drift is real but not byte-measured.
- **Round limit:** the gym allows 8 tool rounds; your Bionic allows 24, plus a "tools are off, say what's left" note on the last one. In the 10-14 baseline, **49 of 73 failures stopped exactly at round 8.**

## agentctx commits the gym does not (fully) mirror
| Commit | Change | In gym? |
|---|---|---|
| b1c740d | builtin file/shell tool bug fixes | partly (parity shows read_file diffs) |
| 4d82b9f | drop run_python | check |
| ec89491 | round-trip reasoning, recover replies stuck in `<think>` | yes (native.py cites it) |
| 0f31e5e | context planned against the server's real n_ctx | no (gym has no compaction) |
| 6ad4bc0 | local models get **bash** on Windows; hide loop0 | **no** |
| 3c6fe0d | context trim keeps meaning (trim tool output first, caps) | no |
| 67bca64 | **24 rounds**, last-round note, "shell is bash" | **no** (eval-only flag `--bionic-agentctx` added tonight for rounds + note) |
| 3c5621d | read-only tools skip approval classifier | n/a (gym has no classifier) |
| cad43fd, 1bf93ee | repair malformed replayed tool args | no (gym uses json.loads; counted) |
| fbad94c | system prompt: workspace root, bash, "this is Windows, python not python3" | **no** |
| a363f69, 6ebb839 | spec 31 edit diagnostics | yes (mirrored) |

## Why it matters
- **Training on the old loop teaches habits for an app you no longer run:** cmd shell, 8 rounds, no workspace note.
- **The 39% baseline understates step 60 in your real app.** Tonight's arm B (24 rounds) measures part of the gap. The shell and prompt differences remain.

## Decision for you
**Rule (AGENTS.md):** mirrored tools are never edited to make parity pass. So syncing the gym is your call. Options:
1. **(my pick)** Merge `fix/agent-context` into Bionic main, point BIONIC_DIR at it, then re-mirror the gym: bash shell, 24 rounds plus the note, the system-prompt "where" block. Re-baseline after that, then train. Training before this repeats the drift.
2. Keep the gym on fetch-offset and only use the `--bionic-agentctx` eval flag. That's cheap, but it covers just the rounds.
3. Revert your Bionic to the mirrored version. Not recommended: the agentctx fixes are the ones that made the JUCE build work.
