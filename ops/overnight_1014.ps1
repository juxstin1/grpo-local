# 2026-10-14 night: step-60 baseline on every real Bionic task (incl. the 2 new "how would you" questions).
# Eval only, no training (goal-drift rule: audit before any training). Self-advancing, nothing to stop.
Set-Location C:\Users\juxxs\vllm\grpo-local
$py = ".venv\Scripts\python.exe"
Write-Output "[n1014] real-task baseline step60, K=4"
& $py -u ops\grpo_eval.py --real --attempts 4 --out runs/grpo-q4/real-eval-s60-1014 `
    --adapters "step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf"
Write-Output "[n1014] eval rc=$LASTEXITCODE"
Write-Output "[n1014] DONE"
