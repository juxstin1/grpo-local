# After overnight-r7's evals finish: resume r7 from step 63, one episode at a time (fewer llama-server
# token/probability mismatches than --parallel 2), until the user is up. Local, reversible.
Set-Location C:\Users\juxxs\vllm\grpo-local
while (-not (Select-String -Path runs\ops\overnight-r7.log -Pattern '\[ops\] exit' -Quiet)) { Start-Sleep 30 }
Write-Output "[r7b] real-task eval s60 vs s63 (no log-probs)"
& .venv\Scripts\python.exe -u ops\grpo_eval.py --real --attempts 4 --out runs/grpo-q4/r7/eval-real-s63 --adapters "step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf,step63=runs/grpo-q4/r7/lora-step63.f16.gguf"
Write-Output "[r7b] resuming r7 from step 63, parallel 1"
& .venv\Scripts\python.exe -u ops\grpo_q4.py --run r7 --steps 9 --step0 63 --seed0 52100 --families file_work,office_draft `
    --mix "real=4,clarify=1,clarify_one=1,markdown=1,correct=1,text=1,remove=1,delivery=1,demo=0.5,invoice=0.5" `
    --extend 4 --parallel 1 --resume-adapter runs/grpo-q4/r7/adapter-step63 --resume-gguf runs/grpo-q4/r7/lora-step63.f16.gguf
Write-Output "[r7b] DONE"
