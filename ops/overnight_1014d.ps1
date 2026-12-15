# 2026-10-14 night, part 4: reword the 3 "act, don't describe" prompt lines (ops/prompt_patch_questions_1014.json)
# instead of appending a rule (1014c: appended rule = no gain on questions, 13->13). Same setup as 1014b arm B
# (62/120). Eval only.
param([switch]$Smoke)
Set-Location C:\Users\juxxs\vllm\grpo-local
$py = ".venv\Scripts\python.exe"
$ad = "step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf"
if ($Smoke) {
    & $py -u ops\grpo_eval.py --real --tasks-dir runs/smoke-1014/tasks-q --attempts 1 --bionic-agentctx --transcripts `
        --prompt-patch ops/prompt_patch_questions_1014.json --out runs/smoke-1014/out-patch --adapters $ad
    exit $LASTEXITCODE
}
Write-Output "[n1014d] reworded-prompt arm, 30 tasks"
& $py -u ops\grpo_eval.py --real --attempts 4 --bionic-agentctx --transcripts --prompt-patch ops/prompt_patch_questions_1014.json `
    --out runs/grpo-q4/real-eval-s60-1014d-patch --adapters $ad
Write-Output "[n1014d] rc=$LASTEXITCODE"
Write-Output "[n1014d] DONE"
