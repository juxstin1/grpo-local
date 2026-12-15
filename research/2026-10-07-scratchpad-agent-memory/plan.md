goal: Decide how to add a model-callable scratchpad/notes tool to our Qwen3.5-4B SFT+GRPO tool-use harness (Bionic-dialect JSON tool calls, 8-16k windows, harness-written handoff note on compaction) and what teacher traces to collect.
known:
  - Our harness today: tools read_file_lines/list_dir/search_file_line/replace_file/shell_command/checkpoint(note, plan?). Compaction handoff note is validated against fixed sections; no free scratchpad tool exists in the gym. Bionic spec lists `scratchpad-v1` but no definition is in our tree.
  - SFT data: ~294 DeepSeek/GLM teacher traces, short (median 3 calls), only ~12 note-bearing. Training = LoRA SFT then outcome-based GRPO.
  - Today is 2026-10-07; prefer sources from 2025-2026.
questions:
  q1:
    ask: Find the Perplexity (PPLX / Perplexity AI) paper or technical report about fine-tuning a model for agentic search/tool use with a local/custom harness. Give exact title, URL, date, base model(s) and size, training recipe (SFT vs RL, reward, data sources, trace filtering), tools in the harness, any scratchpad/notes/memory/context-management tool, and headline results.
    done-when: A primary source (arXiv, perplexity.ai research page, or HF) is fetched and the fields above are quoted, or three searches show no such paper exists.
    sources: arXiv > research.perplexity.ai / perplexity.ai blog > HF > secondary coverage
    disprove: No Perplexity-authored paper on fine-tuning with their own harness found.
    budget: 5/5
  q2:
    ask: For MEM1 (Zhou et al. 2025), MemAgent (ByteDance Seed 2025) and Context-Folding (ByteDance 2025, "Scaling Long-Horizon LLM Agent via Context-Folding"): base model + size, how the memory/notes/folding action is exposed (tool call vs special format), whether trained by SFT, RL or both, reward and data used, and reported gains. Note anything about small (<=8B) models.
    done-when: Each paper's arXiv abstract + method section is fetched and the fields are quoted.
    sources: arXiv > GitHub repo README > HF
    disprove: A paper does not train the model on its own memory action (only prompts it).
    budget: 6/6
  q3:
    ask: For ReSum (Alibaba Tongyi 2025), AgentFold (2025), Anthropic's memory tool/context editing (docs), and Letta/MemGPT: how is the notes/summary/memory action defined (signature, persistence, size limits), and which of them train a model on it (data, SFT vs RL) versus only prompt it?
    done-when: Primary doc or paper fetched for each, with signature/format and training claim quoted.
    sources: arXiv > official docs (docs.anthropic.com, docs.letta.com) > GitHub
    disprove: No training described (prompting-only) -- report that explicitly.
    budget: 6/6
  q4:
    ask: What do published SFT-on-teacher-trace recipes for agentic tool use with <=8B students report about trace filtering and quantity? Cover Kimi K2 agentic data synthesis, Qwen3/Qwen-Agent or Tongyi DeepResearch (WebSailor/WebShaper), SWE-smith/SWE-Gym, and Nemotron/TMax terminal data: trace counts, rejection-sampling rules, turn-length/diversity findings, and whether SFT-then-RL beat RL alone.
    done-when: At least three papers with numeric trace counts and a filtering rule each are quoted.
    sources: arXiv > tech reports > HF dataset cards
    disprove: Papers show short/narrow traces are sufficient (then trimming our mix is unnecessary).
    budget: 6/6
