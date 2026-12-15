# 2026-10-14 night, part 3: does a one-rule prompt fix stop "acts on questions" without making it passive?
# Same as overnight-1014b arm B (audited 30 tasks, 24-round Bionic loop, K=4, step60) + one rule appended to the
# agent system prompt. Compare with runs/grpo-q4/real-eval-s60-1014b-r24 (62/120). Eval only.
param([switch]$Smoke)
Set-Location C:\Users\juxxs\vllm\grpo-local
$py = ".venv\Scripts\python.exe"
$rule = 'Questions vs. requests: when the user asks a question ("how would I...", "how do I...", "what if I wanted...", "what''s the difference..."), answer it in your reply: explain, show a short example, then offer to do it. Don''t edit or create files for a question. When the user tells you to do something, do it.'
if ($Smoke) {
    & $py -u ops\grpo_eval.py --real --tasks-dir runs/smoke-1014/tasks-q --attempts 1 --bionic-agentctx --transcripts `
        --prompt-extra $rule --out runs/smoke-1014/out-rule --adapters "step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf"
    exit $LASTEXITCODE
}
Write-Output "[n1014c] rule arm, 30 tasks"
& $py -u ops\grpo_eval.py --real --attempts 4 --bionic-agentctx --transcripts --prompt-extra $rule `
    --out runs/grpo-q4/real-eval-s60-1014c-rule --adapters "step60=runs/grpo-q4/r6pod/lora-step60.f16.gguf"
Write-Output "[n1014c] rc=$LASTEXITCODE"
Write-Output "[n1014c] DONE"
