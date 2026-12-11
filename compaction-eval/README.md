# compaction-eval

Scores the handoff note directly: does it keep the facts the writer saw? It doesn't resume, run an episode or grade an answer, so a writer can be compared in a few minutes for under a dollar.

- **States:** doc_digest t1 train seeds at the 32k budget, read through the real Bionic `read_file_lines` up to the compaction trigger (75%).
  - `fresh` is window 1.
  - `carry` is window 2 plus a gold previous note. It tests "carry every finding forward", which is where the 2026-10-02 smokes failed ("Done: None").
- **Prompt:** the tree's own `notes.handoff_prompt` (default `--tree ../grpo-local-wt-filetools`: facts style, cumulative notes, NOTE_CAP 800).
- **Score:** doc_digest's own matchers.
  - Per note: recall of facts seen in the window, recall of carried facts, decoy values present, and over-cap.
  - Over-cap notes count as recall 0.
  - Request errors are listed as missing, never as 0.

```
..\.venv\Scripts\python.exe test_note_eval.py                     # offline scorer checks
..\.venv\Scripts\python.exe note_eval.py --seeds 5100-5104 --tag pilot --writer name=...,base=...,model=...[,key=ENV][,think=on|off]
..\.venv\Scripts\python.exe note_eval.py --report out\notes-pilot.jsonl
```

Local writer (the gym call: thinking capped at NOTE_THINK_CAP, note at NOTE_CAP):
`--writer name=q4b,base=http://127.0.0.1:8000/v1,model=Qwen/Qwen3.5-4B,think=on`

Limits:
- The trace is scripted (sequential reads), so it is cleaner than the policy's real search-hunting traces. It isolates writing quality, not reading behaviour.
- One task family.
- n is small: 5 seeds × 2 kinds × K samples. Read differences under ~0.15 recall as noise until it has been rerun.
