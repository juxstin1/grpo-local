# Overnight 2026-10-12, part 2 (after overnight-1012 finishes): local GRPO round r7 from r6pod step 60 with the
# real Bionic tasks mixed in, then score it. Local only (no pod). Reversible: new run dir, Bionic's model server
# is stopped to free VRAM (start it again from the app).
$ErrorActionPreference = "Continue"
Set-Location C:\Users\juxxs\vllm\grpo-local
$log1 = "runs\ops\overnight-1012.log"; $log3 = "runs\ops\overnight-batch3b.log"
Write-Output "[r7] waiting for overnight-1012 to finish"
while (-not ((Test-Path $log1) -and (Select-String -Path $log1 -Pattern '\[ops\] exit' -Quiet))) { Start-Sleep 30 }
Write-Output "[r7] waiting for probe batch 3"
while (-not ((Test-Path $log3) -and (Select-String -Path $log3 -Pattern '\[ops\] exit' -Quiet))) { Start-Sleep 30 }
Write-Output "[r7] overnight-1012 done; stopping Bionic's model server to free VRAM"
try { Invoke-RestMethod -Method Post http://127.0.0.1:8099/api/server/stop -TimeoutSec 30 | Out-Null } catch { Write-Output "[r7] WARN server stop: $_" }
Start-Sleep 5
$mix = "real=4,clarify=1,clarify_one=1,markdown=1,correct=1,text=1,remove=1,delivery=1,demo=0.5,invoice=0.5"
Write-Output "[r7] training 12 steps from step 60"
& .venv\Scripts\python.exe -u ops\grpo_q4.py --run r7 --steps 12 --step0 60 --seed0 52000 --families file_work,office_draft `
    --mix $mix --extend 4 --parallel 2 `
    --resume-adapter runs/grpo-q4/r6pod/adapter-step60 --resume-gguf runs/grpo-q4/r6pod/lora-step60.f16.gguf
$last = Get-ChildItem runs\grpo-q4\r7\lora-step*.f16.gguf -ErrorAction SilentlyContinue |
    Sort-Object { [int]($_.Name -replace '\D', '') } | Select-Object -Last 1
if (-not $last) { Write-Output "[r7] no adapter produced; stopping"; exit 1 }
$n = [int]($last.Name -replace '\D', '')
Write-Output "[r7] trained through step $n; scoring on real tasks (s60 vs s$n) and the sealed holdout"
& .venv\Scripts\python.exe -u ops\grpo_eval.py --real --attempts 4 --out runs/grpo-q4/r7/eval-real `
    --adapters "step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf,step$n=runs/grpo-q4/r7/$($last.Name)"
& .venv\Scripts\python.exe -u ops\grpo_eval.py --holdout --attempts 4 --out runs/grpo-q4/r7/eval-holdout `
    --adapters "step$n=runs/grpo-q4/r7/$($last.Name)"
Write-Output "[r7] DONE"
