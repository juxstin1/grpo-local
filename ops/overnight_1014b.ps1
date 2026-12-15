# 2026-10-14 night, part 2: step60 on the audited real-task set (26 fixed + 4 new question tasks), K=4,
# two loops: (A) the 8-round mirror it was trained on, (B) the user's Bionic loop (24 rounds + last-round note).
# Eval only. Self-advancing, nothing to stop.
Set-Location C:\Users\juxxs\vllm\grpo-local
$py = ".venv\Scripts\python.exe"
$ad = "step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf"
Write-Output "[n1014b] A: 8 rounds"
& $py -u ops\grpo_eval.py --real --attempts 4 --out runs/grpo-q4/real-eval-s60-1014b-r8 --adapters $ad
Write-Output "[n1014b] A rc=$LASTEXITCODE"
Write-Output "[n1014b] B: bionic-agentctx loop (24 rounds)"
& $py -u ops\grpo_eval.py --real --attempts 4 --bionic-agentctx --out runs/grpo-q4/real-eval-s60-1014b-r24 --adapters $ad
Write-Output "[n1014b] B rc=$LASTEXITCODE"
Write-Output "[n1014b] DONE"
