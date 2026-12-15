@echo off
cd /d C:\Users\juxxs\vllm\grpo-local
echo [overnight] step60 baseline on real tasks
.venv\Scripts\python.exe -u ops\grpo_eval.py --real --attempts 4 --out runs/grpo-q4/real-eval-s60-6tasks --adapters step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf
echo [overnight] probe batch 2
node ops\bionic_drive.mjs data\bionic-real\probe-batch2.json
echo [overnight] DONE

