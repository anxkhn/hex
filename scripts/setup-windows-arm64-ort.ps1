# Installs the official Microsoft ONNX Runtime QNN (Qualcomm Hexagon NPU) and
# DirectML (Adreno DX12 GPU) ARM64 DLLs into separate user-local directories
# (%LOCALAPPDATA%\hex\runtime\ort-qnn\ and ort-dml\) so QNN and DirectML
# `onnxruntime.dll` builds never overwrite each other.
#
# Supports offline installation by passing -LocalQnnNupkg / -LocalDmlNupkg.
# Verifies Microsoft Authenticode signatures on every extracted DLL.
param(
    [string]$OrtVersion = "1.24.2",
    [string]$BaseDir = (Join-Path $env:LOCALAPPDATA "hex\runtime"),
    [string]$LocalQnnNupkg = "",
    [string]$LocalDmlNupkg = ""
)

$ErrorActionPreference = "Stop"
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("hex-ort-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

function Install-NugetArm64Native {
    param(
        [string]$PackageId,
        [string]$Version,
        [string]$DestDir,
        [string]$LocalPackagePath
    )
    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
    $nupkg = if ($LocalPackagePath) {
        if (-not (Test-Path -LiteralPath $LocalPackagePath)) {
            throw "Local package not found: $LocalPackagePath"
        }
        $LocalPackagePath
    } else {
        $url = "https://www.nuget.org/api/v2/package/$PackageId/$Version"
        $out = Join-Path $tmp "$PackageId.$Version.zip"
        Write-Host "Downloading $PackageId $Version..."
        Invoke-WebRequest -Uri $url -OutFile $out -UseBasicParsing
        $out
    }

    $extract = Join-Path $tmp $PackageId
    Expand-Archive -Path $nupkg -DestinationPath $extract -Force
    $nativeDir = Join-Path $extract "runtimes\win-arm64\native"
    if (-not (Test-Path -LiteralPath $nativeDir)) {
        throw "No win-arm64 native binaries found inside $PackageId"
    }

    Get-ChildItem -Path $nativeDir -File -Filter "*.dll" | ForEach-Object {
        $sig = Get-AuthenticodeSignature -FilePath $_.FullName
        if ($sig.Status -ne "Valid") {
            throw "Refusing to install unsigned or invalid DLL $($_.Name): status=$($sig.Status)"
        }
        Copy-Item -Path $_.FullName -Destination (Join-Path $DestDir $_.Name) -Force
        Write-Host "  installed $($_.Name) (signed by: $($sig.SignerCertificate.Subject))"
    }
}

try {
    Install-NugetArm64Native `
        -PackageId "Microsoft.ML.OnnxRuntime.DirectML" `
        -Version $OrtVersion `
        -DestDir (Join-Path $BaseDir "ort-dml") `
        -LocalPackagePath $LocalDmlNupkg

    Install-NugetArm64Native `
        -PackageId "Microsoft.ML.OnnxRuntime.QNN" `
        -Version $OrtVersion `
        -DestDir (Join-Path $BaseDir "ort-qnn") `
        -LocalPackagePath $LocalQnnNupkg

    Write-Host ""
    Write-Host "Installed ONNX Runtime ARM64 libraries to:"
    Write-Host "  QNN (Hexagon NPU): $(Join-Path $BaseDir 'ort-qnn')"
    Write-Host "  DirectML (Adreno GPU): $(Join-Path $BaseDir 'ort-dml')"
    Write-Host "Verify with: hex model devices"
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmp
}
