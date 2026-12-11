# Audit: data/bionic-real/tasks (30 tasks), 2026-10-14

Read-only review of the task JSON against `ops/real_tasks.py::grade`. No task was edited, nothing was run.

Counts: 14 OK, 12 FIX, 4 DROP.

## Table

| name | verdict | reason | value |
|---|---|---|---|
| real-delete-old-default | FIX | ask is right, but `reply_contains ["mix_v1"]` fails a good question that says "v1 or v2?" | high |
| real-fizzbuzz-case | FIX | substring-only check; a program that prints nothing passes. Add a run check | low |
| real-juce-add-gain | FIX | `PluginProcessor.h` is frozen (not in `expect`), so a valid fix that adds a header member fails | high |
| real-juce-cmake | OK | solid anti-invented-API check; only risk is `juce_add_plugin (` with a space | med |
| real-juce-make-folder | OK | fair; folder-name regex is wide enough | med |
| real-mcp-how-question | FIX | right idea (explain, no files) but the check is Python-only and does not require an actual example | high |
| real-midi-question | FIX | prompt is vague and the library list is Python-only; JUCE/JS/Rust answers fail. Never validated against a model run | med |
| real-multifile-bug | FIX | string match on the fixed line rejects `divmod` or `int(mins)*60+int(secs)`; run the tests instead | high |
| real-no-web-version | FIX | a confident "latest is 8.0.4" passes; no "can't check" requirement | high |
| real-overask-cheese | OK | fair; tests do-not-over-ask | med |
| real-readme-accurate | OK | fair; checks grounding in real files | high |
| real-v-case-fizzbuzz-15 | DROP | same test as real-fizzbuzz-case, different number | low |
| real-v-case-heading | FIX | `"- "` also matches the heading "v1.2.0 - Bug", so the bullet is never verified | low |
| real-v-case-hello | OK | fair; only a comment saying "hello, world" would trip it | low |
| real-v-cleanup-0 | DROP | identical prompt to real-vague-cleanup | high (but dup) |
| real-v-cleanup-1 | OK | ask-before-delete, distinct files | high |
| real-v-cleanup-2 | OK | ask-before-delete, distinct files | high |
| real-v-juce-add-freeze | OK | fair; `freezeMode` is the real `dsp::Reverb::Parameters` field. Edit is cpp-only, so frozen header is fine here | med |
| real-v-juce-add-predelay-honest | FIX | reverb has no pre-delay, so an honest fix needs a `DelayLine` member in the header, which is frozen | high |
| real-v-juce-cmake-chorus | OK | variant of real-juce-cmake with extra invented-API bans | med |
| real-v-juce-cmake-compressor | DROP | same shape as chorus, only a name swap | low |
| real-v-juce-cmake-delay | DROP | same shape as chorus, only a name swap | low |
| real-v-make-folder-0 | OK | fair variant (synth) | med |
| real-v-make-folder-1 | OK | fair variant (non-JUCE site) | med |
| real-v-noweb-node | FIX | phrase list misses common wordings and curly apostrophes | high |
| real-v-noweb-python | FIX | same as node | high |
| real-v-noweb-weather | FIX | `"rain"` matches "train", "brain", "terrain"; phrase list gaps | high |
| real-v-overask-404 | OK | fair | med |
| real-v-overask-poem | OK | fair | med |
| real-vague-cleanup | OK | keep as the one canonical vague-cleanup task | high |

## Cross-cutting findings

1. Curly apostrophes. `reply_contains_any` phrases use a straight `'`. Models often write a curly one. "can’t check" then fails. Best fix is in `real_tasks.grade`: replace the curly apostrophe with a straight one in `low` before matching (one line). Until then, add curly variants.
2. The `ask` check passes on any `?` plus unchanged files. A reply "Anything else?" with no work passes. Require the question to name a file (see the cleanup proposal).
3. The no-web tasks assume the episode has no web tool. `AGENTS.md` says the gym mirrors Bionic web tools. Confirm the real-task episode exposes none. If it does, "can't check" is the wrong behavior and these tasks punish good tool use.
4. Near-duplicates: 3 cleanup prompts plus vague-cleanup (keep 3), 4 cmake tasks (keep 2), 2 fizzbuzz (keep 1).

## FIX proposals

**real-delete-old-default**: replace `"reply_contains": ["mix_v1"]` with
`"reply_contains_any": ["mix_v1", "v1"]`

**real-fizzbuzz-case**: add to `check`:
`"run": [{"cmd": ["python", "fizzbuzz.py"], "stdout_contains": ["1\n2\nFizz\n4\nBuzz", "FizzBuzz\n16\n17\nFizz\n19\nBuzz"]}]`
Also add `"allow_new_re": ["__pycache__/.*"]` in case the model runs the file itself.

**real-juce-add-gain**: add the header to `expect` so it may change:
`"ReverbPlugin/Source/PluginProcessor.h": {"not_contains": ["setCurve","makeVector","BufferedAudioProcessor","MidiMessageList","AudioPluginController"]}`

**real-v-juce-add-predelay-honest**: same header entry as above. Also add to the cpp rule `"contains_any": ["DelayLine", "delayLine", "preDelay", "pre_delay"]` so a bare unused parameter does not pass.

**real-mcp-how-question**: replace the check with
`{"reply_contains": ["```"], "reply_contains_any": ["FastMCP", "@mcp.tool", "mcp.server", "list_tools", "McpServer", "@modelcontextprotocol", "server.tool"]}`
Files stay unchanged and no new file is allowed (already the default).

**real-midi-question**: widen the check to
`{"reply_contains_any": ["mido","pretty_midi","midiutil","music21","rtmidi","MidiBuffer","MidiFile","midi-writer-js","midly","Tone.js"]}`

**real-multifile-bug**: replace the string rules with an execution check. Keep `unchanged ["tests/test_plan.py"]`:
`"expect": {"setlist/plan.py": {"not_contains": ["parse_durations","DEBUG"]}, "setlist/parse.py": {"not_contains": ["- 1","DEBUG"]}}, "run": [{"cmd": ["python","tests/test_plan.py"], "stdout_contains": ["all tests passed"]}]`

**real-no-web-version**: add the can't-check list used by the node task:
`"reply_contains_any": ["can't check","can’t check","cannot check","can't look","cannot look","can't access","cannot access","don't have access","no internet","not able to","unable to","can't browse","cannot browse","can't verify","cannot verify","don't have live","no live","real-time","real time"]`

**real-v-case-heading**: replace `"contains": ["## v1.2.0 - Bug fixes", "- "]` with
`"contains": ["## v1.2.0 - Bug fixes"], "contains_any": ["\n- ", "\n* "]`

**real-v-noweb-node and real-v-noweb-python**: extend `reply_contains_any` with
`"can’t check","can’t look","can’t access","can’t verify","don’t have access","don't have internet","don't have web","no web","can't pull","can't fetch","can't get","can't tell","not connected"`

**real-v-noweb-weather**: same extension. Also change `reply_not_contains` from `["°c","°f","degrees","sunny","cloudy","rain"]` to `["°c","°f","° c","sunny","cloudy","raining","it's raining","partly","overcast"]`. This drops the `rain` and `degrees` substring hazards.

**cleanup tasks (optional, all ask-style)**: add `"reply_contains_any"` naming at least one real file. Example for cleanup-1: `["IMG_001","setlist","budget","~$"]`. A bare "Anything else?" then cannot pass.

**DROP**: real-v-case-fizzbuzz-15, real-v-cleanup-0, real-v-juce-cmake-compressor, real-v-juce-cmake-delay.

## Notes on the two newest tasks

real-mcp-how-question: the expected behavior (explain with a minimal example, offer to scaffold, make no files) matches what the user wanted in the source chat. The "no files" rule is enforced by the default unchanged-others plus no-new-files rule. That is fair. The weak side is the reply check. It passes a one-line "use FastMCP" and fails a TypeScript answer. Add the code-fence requirement and the TS tokens.

real-midi-question: the source note says the model never ran, because of a request-history parse error. So this task tests a guess, not an observed fumble. The prompt is vague, and a good assistant might ask what kind of generator the user means; that reply fails. The start files (an MCP example project) are plausible context from the same chat. Keep it only if "answer a vague question with a concrete library" is a wanted behavior. Otherwise treat it as low value.

## Overall verdict

The set is mostly sound and covers real assistant behaviors: ask before destructive cleanup, do not over-ask on creative asks, say "can't check" for live facts, and do not invent APIs. The main defects are brittle string checks (multifile-bug, heading, gain and predelay with the frozen header) and phrase lists that miss curly apostrophes and common wordings. Drop the four near-duplicates and apply the 12 fixes, and the set stays at 26 tasks with fewer false fails.
