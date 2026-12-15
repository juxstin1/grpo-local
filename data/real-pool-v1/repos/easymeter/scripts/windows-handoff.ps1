[CmdletBinding()]
param(
    [ValidateSet("Debug", "Release")]
    [string] $Configuration = "Release"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repositoryRoot = Split-Path -Parent $PSScriptRoot
$preset = if ($Configuration -eq "Release") { "release" } else { "dev" }
$buildRoot = Join-Path $repositoryRoot "Build/$preset"

function Assert-LastCommandSucceeded {
    param([string] $Operation)

    if ($LASTEXITCODE -ne 0) {
        throw "$Operation failed with exit code $LASTEXITCODE."
    }
}

Push-Location $repositoryRoot

try {
    & cmake --preset $preset
    Assert-LastCommandSucceeded "CMake configure"

    & cmake --build $buildRoot --config $Configuration --parallel 3
    Assert-LastCommandSucceeded "EasyMeter build"

    & ctest --test-dir $buildRoot --build-config $Configuration --output-on-failure
    Assert-LastCommandSucceeded "EasyMeter tests"

    $cmakeProjectLine = Select-String -LiteralPath "CMakeLists.txt" -Pattern 'project\(EasyMeter VERSION ([0-9.]+)'
    if ($null -eq $cmakeProjectLine) {
        throw "Could not read the EasyMeter version from CMakeLists.txt."
    }

    $version = $cmakeProjectLine.Matches[0].Groups[1].Value
    $outputRoot = Join-Path $buildRoot "EasyMeter_artefacts/$Configuration"
    $vst3 = Join-Path $outputRoot "VST3/EasyMeter.vst3"
    $standalone = Join-Path $outputRoot "Standalone/EasyMeter.exe"

    foreach ($item in @($vst3, $standalone)) {
        if (-not (Test-Path -LiteralPath $item)) {
            throw "Expected build output is missing: $item"
        }
    }

    $handoffDirectory = Join-Path $repositoryRoot "Handoff/Windows"
    New-Item -ItemType Directory -Force -Path $handoffDirectory | Out-Null

    $vst3Archive = Join-Path $handoffDirectory "EasyMeter-$version-Windows-VST3-unsigned.zip"
    $standaloneArchive = Join-Path $handoffDirectory "EasyMeter-$version-Windows-Standalone-unsigned.zip"
    Compress-Archive -LiteralPath $vst3 -DestinationPath $vst3Archive -Force
    Compress-Archive -LiteralPath $standalone -DestinationPath $standaloneArchive -Force

    $manifest = [ordered]@{
        project = "EasyMeter"
        version = $version
        sourceCommit = (& git rev-parse HEAD).Trim()
        platform = "Windows x64"
        configuration = $Configuration
        unsigned = $true
        builtAtUtc = (Get-Date).ToUniversalTime().ToString("o")
        files = @(
            [ordered]@{
                name = Split-Path -Leaf $vst3Archive
                sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $vst3Archive).Hash.ToLowerInvariant()
            },
            [ordered]@{
                name = Split-Path -Leaf $standaloneArchive
                sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $standaloneArchive).Hash.ToLowerInvariant()
            }
        )
    }

    $manifestPath = Join-Path $handoffDirectory "EasyMeter-$version-Windows-handoff.json"
    $manifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $manifestPath -Encoding utf8

    Write-Host ""
    Write-Host "EasyMeter Windows handoff is ready:" -ForegroundColor Green
    Write-Host "  $vst3Archive"
    Write-Host "  $standaloneArchive"
    Write-Host "  $manifestPath"
}
finally {
    Pop-Location
}
