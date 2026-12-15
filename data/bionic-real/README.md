# Real Bionic fumbles → GRPO tasks

The loop for training on how the model actually fails in Bionic.

1. **Capture (you, right after a fumble), from `C:\Users\juxxs\vllm\grpo-local`:**
   ```powershell
   .\ops\fumble.ps1 -Prompt "what you asked" -What "what it did / what it should have done" -Folder C:\the\project
   ```
   - This writes `drafts/<stamp>-<name>.json` with your request, your note and a snapshot of the folder's text files.
   - The snapshot is taken after the fumble. If the model already changed a file, describe the original in `-What`.
2. **Curate (Claude):** add a `check` (format in `ops/real_tasks.py`), repair the start files if needed, and move the file to `tasks/`.
   - Real requests don't ask for `ANSWER:` lines, so checks use the end state of the files plus the final reply. Use `"answer"` only if the request asked for a path back.
   - Typical checks:
     - Ambiguous request: `{"ask": true, "reply_contains": ["<option a>", "<option b>"]}`.
     - Edit: `{"expect": {"docs/x.md": {"contains": [...], "not_contains": [...]}}}`. Every other file must stay byte-identical, which is the default.
3. **Baseline:**
   ```powershell
   .venv\Scripts\python.exe -u ops\grpo_eval.py --real --attempts 4 --out runs/grpo-q4/real-eval-s60 --adapters step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf
   ```
   - Tasks it already passes 4/4 aren't worth training on.
4. **Train from step 60** (pod recipe: `docs/HANDOFF-2026-10-12-GRPO-POD.md`):
   ```
   GRPO_RUNNER=proot GRPO_ROOTFS=/root/sbx-rootfs LLAMA_SERVER=/root/llama.cpp-fast/build/bin/llama-server \
   python -u ops/grpo_q4.py --run r7 --steps 20 --step0 60 --seed0 51000 --parallel 8 --extend 4 \
     --families file_work,office_draft \
     --mix real=4,clarify=1,clarify_one=1,markdown=1,correct=1,text=1,remove=1,delivery=1,demo=0.5,invoice=0.5 \
     --resume-adapter runs/grpo-q4/r6pod/adapter-step60 --resume-gguf runs/grpo-q4/r6pod/lora-step60.f16.gguf
   ```
   - `real=4` with the gym templates still in the mix, so it keeps what it learned.
5. **Gate:** the new step must not drop below step 60 on the sealed holdout (86.4%), and must beat step 60 on `--real`.
   - Once both hold, switch Bionic's `extra_args --lora` to the new step.

## Reading real conversations

- `.\ops\bionic_cdp.ps1`: (re)launches Bionic with DevTools on 127.0.0.1:9229. Chats are kept; a loaded model has to be started again.
- `node ops\bionic_chats.mjs`: exports every session, in order, to `chats/` (`.json` full, `.md` readable, `index.jsonl`).

