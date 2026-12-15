@echo off
cd /d C:\Users\juxxs\vllm\grpo-local
.venv\Scripts\python.exe -u ops\grpo_eval.py --real --tasks-dir data/diag-eval/tasks --attempts 4 --diag-ab --out runs/diag-eval/1013-visible --adapters step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf
.venv\Scripts\python.exe -u ops\grpo_eval.py --real --tasks-dir data/diag-eval/sealed --attempts 4 --diag-ab --out runs/diag-eval/1013-sealed --adapters step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf
echo [diag-eval] DONE

