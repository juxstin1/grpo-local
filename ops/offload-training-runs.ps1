param([switch]$Execute)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$source = Join-Path $root 'runs\grpo-q4'
$offloadRoot = 'L:\Project-Offloads\grpo-local'
$destination = Join-Path $offloadRoot 'runs\grpo-q4'
$tag = Get-Date -Format 'yyyyMMdd-HHmmss'
$staging = Join-Path $root "runs\.grpo-q4-offload-staging-$tag"
$receipt = Join-Path $offloadRoot "manifests\grpo-q4-$tag.json"
function Assert-Within([string]$path, [string]$parent) {
    $absolute = [IO.Path]::GetFullPath($path)
    $prefix = [IO.Path]::GetFullPath($parent).TrimEnd('\') + '\'
    if (-not $absolute.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path outside intended root: $absolute"
    }
}
Assert-Within $source $root
Assert-Within $staging $root
Assert-Within $destination $offloadRoot
if (-not (Test-Path -LiteralPath $source -PathType Container)) { throw 'Source directory missing' }
if ((Get-Item -LiteralPath $source -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Source already linked' }
if (Test-Path -LiteralPath $destination) { throw 'Destination exists; refusing to merge or overwrite' }
if (Test-Path -LiteralPath $staging) { throw 'Staging path exists' }
$entries = @(Get-ChildItem -LiteralPath $source -Force -Recurse)
if (@($entries | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count) { throw 'Source contains links; review before relocation' }
$files = @($entries | Where-Object { -not $_.PSIsContainer })
$bytes = [long](($files | Measure-Object Length -Sum).Sum)
$drive = [IO.DriveInfo]::new('L:\')
if (-not $drive.IsReady -or $drive.DriveFormat -ne 'NTFS') { throw 'Expected L: NTFS SSD is unavailable' }
if ($drive.AvailableFreeSpace -lt $bytes + 1GB) { throw 'Insufficient destination free space' }
$plan = [ordered]@{source=$source; destination=$destination; files=$files.Count; bytes=$bytes; GB=[math]::Round($bytes/1e9,3); receipt=$receipt}
$plan | ConvertTo-Json
if (-not $Execute) { exit 0 }
New-Item -ItemType Directory -Path (Split-Path $destination), (Split-Path $receipt) -Force | Out-Null
Write-Output 'COPY: preserving source until every destination file is hash verified'
& robocopy $source $destination /E /COPY:DAT /DCOPY:DAT /R:1 /W:1 /XJ /NFL /NDL /NJH /NJS /NP
if ($LASTEXITCODE -gt 7) { throw "Robocopy failed with exit $LASTEXITCODE; originals retained" }
$copied = @(Get-ChildItem -LiteralPath $destination -File -Force -Recurse)
if ($copied.Count -ne $files.Count) { throw 'Destination file count mismatch; originals retained' }
$manifest = @()
$i = 0
foreach ($file in $files) {
    $relative = $file.FullName.Substring($source.Length + 1)
    $target = Join-Path $destination $relative
    Assert-Within $target $destination
    $current = Get-Item -LiteralPath $file.FullName -Force
    if ($current.Length -ne $file.Length -or $current.LastWriteTimeUtc -ne $file.LastWriteTimeUtc) { throw "Source changed: $relative" }
    $originalHash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
    $copyHash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash
    if ($originalHash -ne $copyHash) { throw "Hash mismatch: $relative; originals retained" }
    $manifest += [ordered]@{path=$relative; bytes=$file.Length; sha256=$originalHash}
    $i++
    if ($i % 100 -eq 0) { Write-Output "HASH: $i / $($files.Count)" }
}
$nowFiles = @(Get-ChildItem -LiteralPath $source -File -Force -Recurse)
if ($nowFiles.Count -ne $files.Count) { throw 'Source changed during copy; originals retained' }
$record = [ordered]@{status='copy_verified'; created=(Get-Date -Format o); plan=$plan; files=$manifest}
$record | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receipt -Encoding UTF8
Write-Output 'VERIFIED: all file hashes match; switching original path to SSD junction'
# Both resolved move targets are within the explicitly named project workspace.
Assert-Within ([IO.Path]::GetFullPath($source)) $root
Assert-Within ([IO.Path]::GetFullPath($staging)) $root
Move-Item -LiteralPath $source -Destination $staging
try {
    New-Item -ItemType Junction -Path $source -Target $destination | Out-Null
} catch {
    if (-not (Test-Path -LiteralPath $source)) { Move-Item -LiteralPath $staging -Destination $source }
    throw
}
$link = Get-Item -LiteralPath $source -Force
if ($link.LinkType -ne 'Junction' -or [string]$link.Target -ne $destination) { throw 'Unexpected junction; retained staging copy' }
if (@(Get-ChildItem -LiteralPath $staging -File -Force -Recurse).Count -ne $manifest.Count) { throw 'Staging file count changed; retained both copies' }
foreach ($entry in $manifest) {
    $original = Join-Path $staging $entry.path
    if ((Get-FileHash -LiteralPath $original -Algorithm SHA256).Hash -ne $entry.sha256) { throw 'Staging changed; retained both copies' }
    if ((Get-FileHash -LiteralPath (Join-Path $source $entry.path) -Algorithm SHA256).Hash -ne $entry.sha256) { throw 'Junction file hash mismatch; retained both copies' }
}
# Delete only the verified local staging copy, never the junction or SSD target.
$resolvedStaging = (Resolve-Path -LiteralPath $staging).Path
Assert-Within $resolvedStaging (Join-Path $root 'runs')
if ($resolvedStaging -ne $staging -or ((Get-Item -LiteralPath $staging -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Unexpected staging target' }
Remove-Item -LiteralPath $resolvedStaging -Recurse -Force
$record.status = 'relocated_and_junction_verified'
$record['completed'] = Get-Date -Format o
$record | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receipt -Encoding UTF8
@"
# grpo-local offloaded files

This folder contains preserved project artifacts, not disposable scratch files.

- runs/grpo-q4: historical training runs, checkpoints, logs, and evaluation results.
- manifests/: SHA-256 file inventories and relocation receipts.
- Original project path: $source
- Storage location: $destination

The original path is a Windows directory junction. Keep L: connected when using
these historical runs. Active 0.8B model files and current SWE evaluation files
remain on C:. No existing files elsewhere on this SSD were changed.
"@ | Set-Content -LiteralPath (Join-Path $offloadRoot 'README.md') -Encoding UTF8
Write-Output "DONE: relocated $bytes bytes ($($files.Count) files), receipt $receipt"
exit 0
