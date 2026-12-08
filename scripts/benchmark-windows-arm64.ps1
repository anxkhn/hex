# End-to-end Windows ARM64 (Snapdragon X) setup, build, optional signing, and
# 3-way benchmark script: CPU (ONNX) vs NPU (QNN Hexagon) vs GPU (DirectML).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\scripts\benchmark-windows-arm64.ps1
#   powershell -ExecutionPolicy Bypass -File .\scripts\benchmark-windows-arm64.ps1 -PfxPath .\anas-khan-codesign.pfx -SkipBuild
param(
    [string]$PfxPath = "",
    [string]$WavPath = "",
    [switch]$SkipOrtSetup,
    [switch]$SkipBuild,
    [switch]$IncludeGgufCpu
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repoRoot

# Ensure user-local Rust / WinGet shims are on PATH in this shell.
$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
$wingetLinks = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links"
$env:Path = "$cargoBin;$wingetLinks;$env:Path"

function Refresh-BuildToolsPath {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsRoot = & $vswhere -latest -products * -property installationPath
        if ($vsRoot) {
            # Load full VS Developer environment in current scope (dot-source).
            $devShell = Join-Path $vsRoot "Common7\Tools\Launch-VsDevShell.ps1"
            if (Test-Path $devShell) {
                & $devShell -Arch arm64 -SkipAutomaticLocation | Out-Null
            }
            $msvcLinks = Get-ChildItem (Join-Path $vsRoot "VC\Tools\MSVC\*\bin\*\arm64\link.exe") -ErrorAction SilentlyContinue |
                Sort-Object { $_.FullName -match 'Hostarm64' }, FullName
            $msvcLink = $msvcLinks | Select-Object -Last 1
            if ($msvcLink) {
                $env:CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER = $msvcLink.FullName
                $env:Path = $msvcLink.DirectoryName + ";" + $env:Path
                Write-Host "Using MSVC ARM64 linker: $($msvcLink.FullName)" -ForegroundColor DarkGray
            }
            $extra = @(
                (Join-Path $vsRoot "VC\Tools\Llvm\ARM64\bin"),
                (Join-Path $vsRoot "VC\Tools\Llvm\x64\bin"),
                (Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"),
                (Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin")
            ) | Where-Object { Test-Path $_ }
            if ($extra.Count -gt 0) {
                $env:Path = ($extra -join ";") + ";" + $env:Path
            }
        }
    }
    # Remove GNU/Rust coreutils `link.exe` from PATH so it can never shadow MSVC link.exe.
    $filtered = ($env:Path -split ";") | Where-Object { $_ -and ($_ -notmatch '(?i)\\coreutils\\bin$') }
    $env:Path = $filtered -join ";"
}

Refresh-BuildToolsPath

if (-not $SkipBuild) {
    if (-not $env:CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER) {
        Write-Host "ARM64 MSVC linker not found; installing Microsoft.VisualStudio.Component.VC.Tools.ARM64..." -ForegroundColor Yellow
        $vsInstaller = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vs_installer.exe"
        $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
        if ((Test-Path $vsInstaller) -and (Test-Path $vswhere)) {
            $vsRoot = & $vswhere -latest -products * -property installationPath
            if ($vsRoot) {
                & $vsInstaller modify --installPath $vsRoot --add Microsoft.VisualStudio.Component.VC.Tools.ARM64 --add Microsoft.VisualStudio.Component.VC.Llvm.Clang --passive --norestart --wait
                Refresh-BuildToolsPath
            }
        }
    }
    $missing = @("cargo", "clang-cl", "cmake", "ninja") | Where-Object {
        -not (Get-Command $_ -ErrorAction SilentlyContinue)
    }
    if ($missing.Count -gt 0) {
        Write-Host "Missing build tools ($($missing -join ', ')); running scripts\setup-windows.ps1 -SkipCheck..." -ForegroundColor Yellow
        & (Join-Path $PSScriptRoot "setup-windows.ps1") -SkipCheck
        $env:Path = "$cargoBin;$wingetLinks;$env:Path"
        Refresh-BuildToolsPath
    }
    if (-not (Get-Command "cargo" -ErrorAction SilentlyContinue)) {
        throw "cargo is still not on PATH after setup; open a new PowerShell window and re-run this script."
    }
    & rustup target add aarch64-pc-windows-msvc | Out-Null
}

if (-not $SkipOrtSetup) {
    $qnnDll = Join-Path $env:LOCALAPPDATA "hex\runtime\ort-qnn\onnxruntime.dll"
    $dmlDll = Join-Path $env:LOCALAPPDATA "hex\runtime\ort-dml\onnxruntime.dll"
    if (-not (Test-Path $qnnDll) -or -not (Test-Path $dmlDll)) {
        & (Join-Path $PSScriptRoot "setup-windows-arm64-ort.ps1")
    } else {
        Write-Host "ONNX Runtime ARM64 libraries already installed under %LOCALAPPDATA%\hex\runtime\" -ForegroundColor DarkGray
    }
}

$hex = Join-Path $repoRoot "target\aarch64-pc-windows-msvc\release\hex.exe"
if (-not $SkipBuild) {
    Write-Host "`nBuilding Windows ARM64 release (zero telemetry, offline-only)..." -ForegroundColor Cyan
    $env:CC = "clang-cl"
    $env:CXX = "clang-cl"
    $env:CMAKE_GENERATOR = "Ninja"
    $env:TRANSCRIBE_CMAKE_ARGS = "-DGGML_NATIVE=OFF -DGGML_OPENMP=OFF"
    $env:HEX_TEST_BUILD = "1"
    $env:HEX_OFFLINE_ONLY = "1"
    cargo build --locked --release --target aarch64-pc-windows-msvc
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path $hex)) {
    throw "hex.exe not found at $hex (re-run without -SkipBuild)"
}

if ($PfxPath) {
    & (Join-Path $PSScriptRoot "sign-windows-local.ps1") -ExecutablePath $hex -PfxPath $PfxPath -Offline
}

$modelDir = Join-Path $env:LOCALAPPDATA "hex\models\parakeet-tdt-0.6b-v2-int8"
if (-not (Test-Path (Join-Path $modelDir "nemo128.onnx"))) {
    Write-Host "`nONNX model files not found in: $modelDir" -ForegroundColor Yellow
    Write-Host "Place nemo128.onnx, encoder-model[.int8].onnx, decoder_joint-model[.int8].onnx, and vocab.txt there, then re-run with -SkipBuild." -ForegroundColor Yellow
    exit 1
}

if (-not $WavPath) {
    $WavPath = Join-Path $repoRoot "android\app\src\diagnostics\assets\speed-test.wav"
}
$wav = (Resolve-Path $WavPath).Path

$env:RUST_LOG = "info"
Write-Host "`n--- Detected Devices ---" -ForegroundColor Cyan
& $hex model devices 2>&1 | Out-String | Write-Host

$settingsPath = Join-Path $env:APPDATA "hex\settings.json"
$logPath = Join-Path $env:LOCALAPPDATA "hex\logs\process.log"
$origSettings = if (Test-Path $settingsPath) { Get-Content $settingsPath -Raw } else { "{}" }
$results = @()

function Invoke-Bench {
    param([string]$Label, [string]$Model, [string]$Device, [string]$OrtDll)
    Write-Host "`n================ $Label ================" -ForegroundColor Cyan
    if ($OrtDll) {
        $env:ORT_DYLIB_PATH = $OrtDll
    } else {
        Remove-Item Env:ORT_DYLIB_PATH -ErrorAction SilentlyContinue
    }
    $obj = $origSettings | ConvertFrom-Json
    $obj | Add-Member -NotePropertyName "transcription_device" -NotePropertyValue $Device -Force
    New-Item -ItemType Directory -Force -Path (Split-Path $settingsPath) | Out-Null
    [IO.File]::WriteAllText($settingsPath, ($obj | ConvertTo-Json -Depth 20), (New-Object Text.UTF8Encoding($false)))

    $beforeLines = if (Test-Path $logPath) { (Get-Content $logPath | Measure-Object -Line).Lines } else { 0 }
    $swCold = [System.Diagnostics.Stopwatch]::StartNew()
    $coldOut = & $hex transcribe --model $Model $wav 2>&1 | Out-String
    $swCold.Stop()
    if ($LASTEXITCODE -ne 0) { throw "$Label cold run failed (exit $LASTEXITCODE): $coldOut" }

    $swWarm = [System.Diagnostics.Stopwatch]::StartNew()
    $warmOut = & $hex transcribe --model $Model $wav 2>&1 | Out-String
    $swWarm.Stop()
    if ($LASTEXITCODE -ne 0) { throw "$Label warm run failed (exit $LASTEXITCODE): $warmOut" }

    $boundEp = "unknown"
    if (Test-Path $logPath) {
        $epLine = Get-Content $logPath | Select-Object -Skip $beforeLines | Where-Object { $_ -match 'loaded Parakeet TDT ONNX model' } | Select-Object -Last 1
        if ($epLine -match 'ep="([^"]+)"') { $boundEp = $Matches[1] }
    }

    $coldMs = [math]::Round($swCold.Elapsed.TotalMilliseconds)
    $warmMs = [math]::Round($swWarm.Elapsed.TotalMilliseconds)
    Write-Host "Transcript: $($warmOut.Trim())" -ForegroundColor DarkGray
    Write-Host "$Label [ep=$boundEp] -> COLD: ${coldMs} ms | WARM: ${warmMs} ms" -ForegroundColor Green

    $script:results += [PSCustomObject]@{
        Backend = $Label
        BoundEp = $boundEp
        Model   = $Model
        ColdMs  = $coldMs
        WarmMs  = $warmMs
    }
}

$ortQnn = Join-Path $env:LOCALAPPDATA "hex\runtime\ort-qnn\onnxruntime.dll"
$ortDml = Join-Path $env:LOCALAPPDATA "hex\runtime\ort-dml\onnxruntime.dll"

try {
    Invoke-Bench -Label "CPU (ONNX)"            -Model "parakeet_v2_onnx" -Device "cpu" -OrtDll $ortQnn
    Invoke-Bench -Label "NPU (QNN Hexagon)"     -Model "parakeet_v2_onnx" -Device "npu" -OrtDll $ortQnn
    Invoke-Bench -Label "GPU (DirectML Adreno)" -Model "parakeet_v2_onnx" -Device "gpu" -OrtDll $ortDml

    if ($IncludeGgufCpu) {
        Invoke-Bench -Label "CPU (GGUF Parakeet)" -Model "parakeet_unified_en" -Device "cpu" -OrtDll ""
    }
} finally {
    if ($origSettings -ne "{}") {
        [IO.File]::WriteAllText($settingsPath, $origSettings, (New-Object Text.UTF8Encoding($false)))
    }
}

Write-Host "`n================ Summary ================" -ForegroundColor Cyan
$results | Format-Table -AutoSize
