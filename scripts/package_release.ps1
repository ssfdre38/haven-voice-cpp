param(
    [string]$Version = '1.0.0',
    [string]$OutDir = ''
)
$ErrorActionPreference = 'Stop'

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot 'dist'
}

Write-Host "[package] Building haven-voice-cpp v$Version (Release, AVX2/FMA, static runtime)..."
Push-Location $RepoRoot
try {
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure
} finally {
    Pop-Location
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$stageDir = Join-Path $OutDir "haven-voice-v$Version-win-x64"
if (Test-Path $stageDir) { Remove-Item $stageDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

Copy-Item (Join-Path $RepoRoot 'build\haven-voice-server.exe') $stageDir
Copy-Item (Join-Path $RepoRoot 'build\haven-voice-cli.exe') $stageDir
Copy-Item (Join-Path $RepoRoot 'README.md') $stageDir

$zipPath = Join-Path $OutDir "haven-voice-v$Version-win-x64.zip"
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
Compress-Archive -Path (Join-Path $stageDir '*') -DestinationPath $zipPath -CompressionLevel Optimal
Remove-Item $stageDir -Recurse -Force

$hash = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLowerInvariant()
$sumLine = "$hash  $(Split-Path -Leaf $zipPath)"
$sumPath = Join-Path $OutDir 'SHA256SUMS.txt'
Set-Content -Path $sumPath -Value $sumLine -Encoding ascii

Write-Host "[package] Created $zipPath ($((Get-Item $zipPath).Length) bytes)"
Write-Host "[package] SHA256: $sumLine"
