@echo off
cd /d C:\Users\juxxs\vllm\grpo-local
.venv\Scripts\python.exe -u ops\grpo_eval.py --real --attempts 4 --out runs/grpo-q4/r7/eval-real-s70 --adapters step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf,step70=runs/grpo-q4/r7/lora-step70.f16.gguf
.venv\Scripts\python.exe -u ops\grpo_eval.py --holdout --attempts 4 --out runs/grpo-q4/r7/eval-holdout-s70 --adapters step70=runs/grpo-q4/r7/lora-step70.f16.gguf
echo [morning] DONE

