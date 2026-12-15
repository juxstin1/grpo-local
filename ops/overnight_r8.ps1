# r8: same start as r7 (step 60) but a recipe aimed at r7's plateau (2-3 of 4 groups/step were all-pass):
# 8 tasks/step instead of 4, mix weighted to tasks it still fails (real + diag-eval visible split), gym
# templates kept at a sliver against forgetting. Diagnostics OFF so only the recipe changes.
# Then the gates, in order: sealed holdout (clean), sealed diag split (clean), real tasks (trained on: informational).
# Local, self-advancing, nothing to stop. Bionic is not touched.
Set-Location C:\Users\juxxs\vllm\grpo-local
$py = ".venv\Scripts\python.exe"
Write-Output "[r8] training 4 steps from step 60, task-batch 8"
& $py -u ops\grpo_q4.py --run r8 --steps 4 --step0 60 --task-batch 8 --group 4 --extend 4 --parallel 1 --seed0 53100 `
    --families file_work,office_draft `
    --mix "real=4,diag=4,clarify=0.5,clarify_one=0.5,markdown=0.5,correct=0.5,text=0.5,remove=0.5,delivery=0.5,demo=0.25,invoice=0.25" `
    --resume-adapter runs/grpo-q4/r6pod/adapter-step60 --resume-gguf runs/grpo-q4/r6pod/lora-step60.f16.gguf
$last = Get-ChildItem runs\grpo-q4\r8\lora-step*.f16.gguf -ErrorAction SilentlyContinue |
    Sort-Object { [int]($_.BaseName -replace '\D', '') } | Select-Object -Last 1
if (-not $last) { Write-Output "[r8] no adapter produced; stopping"; exit 1 }
$tag = $last.BaseName -replace '^lora-|\.f16$', ''
Write-Output "[r8] gates for $tag"
& $py -u ops\grpo_eval.py --holdout --attempts 4 --out runs/grpo-q4/r8/eval-holdout-$tag --adapters "$tag=$($last.FullName)"
& $py -u ops\grpo_eval.py --real --tasks-dir data/diag-eval/sealed --attempts 4 --out runs/grpo-q4/r8/eval-diagsealed-$tag `
    --adapters "step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf,$tag=$($last.FullName)"
& $py -u ops\grpo_eval.py --real --attempts 4 --out runs/grpo-q4/r8/eval-real-$tag `
    --adapters "step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf,$tag=$($last.FullName)"
Write-Output "[r8] DONE"
