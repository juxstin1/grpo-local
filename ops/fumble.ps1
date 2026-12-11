# Save a Bionic fumble as a draft training task (data/bionic-real/drafts/). Claude turns drafts into tasks
# (adds the "check") -> data/bionic-real/tasks/, which GRPO trains on (--mix real=W) and grpo_eval scores (--real).
#
#   .\ops\fumble.ps1 -Prompt "what you asked" -What "what it did wrong / what it should have done" -Folder C:\proj
#
# The folder snapshot is taken NOW (text files <= 64 KB, max 60 files, skips .git/node_modules/etc.). If the
# model already changed files, say what they looked like before in -What and the draft gets repaired.
param(
    [Parameter(Mandatory)][string]$Prompt,
    [Parameter(Mandatory)][string]$What,
    [string]$Folder = (Get-Location).Path,
    [string]$Name = ""
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path $Folder).Path
$skip = '\\(\.git|node_modules|dist|build|target|__pycache__|\.venv|venv|\.next|\.cache)(\\|$)'
$exts = '\.(txt|md|markdown|csv|tsv|json|jsonl|ya?ml|toml|ini|cfg|conf|py|js|mjs|ts|tsx|jsx|html?|css|xml|sql|sh|ps1|bat|log|rst|env\.example)$'
$files = [ordered]@{}
$skipped = @()
Get-ChildItem $root -Recurse -File -Force -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notmatch $skip } | Sort-Object FullName | ForEach-Object {
        $rel = $_.FullName.Substring($root.Length).TrimStart('\').Replace('\', '/')
        if ($_.Name -notmatch $exts -or $_.Length -gt 65536) { $skipped += $rel; return }
        if ($files.Count -ge 60) { $skipped += $rel; return }
        $files[$rel] = [IO.File]::ReadAllText($_.FullName)
    }
if (-not $Name) { $Name = ($Prompt.ToLower() -replace '[^a-z0-9]+', '-').Trim('-'); $Name = $Name.Substring(0, [Math]::Min(40, $Name.Length)) }
$stamp = Get-Date -Format "yyyyMMdd-HHmm"
$draft = [ordered]@{
    name    = "real-$Name"
    prompt  = $Prompt
    files   = $files
    source  = [ordered]@{ date = (Get-Date -Format "yyyy-MM-dd HH:mm"); folder = $root; what_happened = $What
                          skipped_files = $skipped; snapshot = "taken after the fumble" }
}
$dir = Join-Path $PSScriptRoot "..\data\bionic-real\drafts"
New-Item -ItemType Directory -Force $dir | Out-Null
$out = Join-Path $dir "$stamp-$Name.json"
$draft | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 $out
"saved $out ($($files.Count) files, $($skipped.Count) skipped)"
