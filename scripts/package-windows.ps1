<#
.SYNOPSIS
    Builds and verifies TueriLLM Windows release artifacts.
.DESCRIPTION
    Produces:
      - tuerillm-windows-<arch>.exe
      - tuerillm-<ver>-windows-<arch>.zip
      - SHA256SUMS.txt
.EXAMPLE
    pwsh -File scripts/package-windows.ps1 -Binary target\release\tuerillm.exe -Version 0.4.0 -Arch x86_64 -OutDir dist
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Binary,

    [Parameter(Mandatory = $true)]
    [string]$Version,

    [ValidateSet("x86_64", "arm64")]
    [string]$Arch = "x86_64",

    [Parameter(Mandatory = $true)]
    [string]$OutDir
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

# Strip optional leading "v" from version tags (e.g. v0.4.0 -> 0.4.0).
$Version = $Version -replace '^v', ''
if ([string]::IsNullOrWhiteSpace($Version)) {
    throw "error: -Version must not be empty"
}

if (-not (Test-Path -LiteralPath $Binary -PathType Leaf)) {
    throw "error: binary not found: $Binary"
}
$BinaryPath = (Resolve-Path -LiteralPath $Binary).Path

$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
$OutDirPath = (Resolve-Path -LiteralPath $OutDir).Path

$WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) ("tuerillm-winpkg-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

try {
    $RawBinName = "tuerillm-windows-$Arch.exe"
    $ZipName = "tuerillm-$Version-windows-$Arch.zip"
    $RawBinPath = Join-Path $OutDirPath $RawBinName
    $ZipPath = Join-Path $OutDirPath $ZipName
    $ChecksumsPath = Join-Path $OutDirPath "SHA256SUMS.txt"

    $ZipRoot = "tuerillm-$Version-windows-$Arch"
    $ZipStage = Join-Path $WorkDir $ZipRoot
    $CompStage = Join-Path $ZipStage "completions"
    New-Item -ItemType Directory -Path $CompStage -Force | Out-Null

    Write-Host "==> Staging TueriLLM $Version (windows-$Arch)"
    Copy-Item -LiteralPath $BinaryPath -Destination (Join-Path $ZipStage "tuerillm.exe") -Force
    Copy-Item -LiteralPath (Join-Path $RepoRoot "LICENSE") -Destination (Join-Path $ZipStage "LICENSE") -Force
    Copy-Item -LiteralPath (Join-Path $RepoRoot "README.md") -Destination (Join-Path $ZipStage "README.md") -Force
    Copy-Item -LiteralPath (Join-Path $RepoRoot "packaging\windows\Uninstall TueriLLM.cmd") -Destination (Join-Path $ZipStage "Uninstall TueriLLM.cmd") -Force
    Copy-Item -LiteralPath (Join-Path $RepoRoot "tuerillm.example.toml") -Destination (Join-Path $ZipStage "tuerillm.example.toml") -Force

    Write-Host "==> Generating shell completions"
    $PsComp = & $BinaryPath completions powershell
    if ($LASTEXITCODE -ne 0) {
        throw "error: failed to generate PowerShell completions (exit $LASTEXITCODE)"
    }
    $PsCompText = (($PsComp | Out-String) -replace "`r`n", "`n").TrimEnd("`n") + "`n"
    if ($PsCompText.Trim().Length -eq 0) {
        throw "error: generated PowerShell completions are empty"
    }
    [System.IO.File]::WriteAllText((Join-Path $CompStage "tuerillm.ps1"), $PsCompText, $Utf8NoBom)

    $BashComp = & $BinaryPath completions bash
    if ($LASTEXITCODE -ne 0) {
        throw "error: failed to generate Bash completions (exit $LASTEXITCODE)"
    }
    $BashCompText = (($BashComp | Out-String) -replace "`r`n", "`n").TrimEnd("`n") + "`n"
    if ($BashCompText.Trim().Length -eq 0) {
        throw "error: generated Bash completions are empty"
    }
    [System.IO.File]::WriteAllText((Join-Path $CompStage "tuerillm.bash"), $BashCompText, $Utf8NoBom)

    # 1. Standalone executable
    Write-Host "==> Copying standalone binary: $RawBinName"
    Copy-Item -LiteralPath (Join-Path $ZipStage "tuerillm.exe") -Destination $RawBinPath -Force

    # 2. Zip archive
    Write-Host "==> Building zip archive: $ZipName"
    if (Test-Path -LiteralPath $ZipPath) {
        Remove-Item -LiteralPath $ZipPath -Force
    }
    Compress-Archive -Path $ZipStage -DestinationPath $ZipPath -CompressionLevel Optimal -Force

    # 3. Checksums (GNU sha256sum format: "<lowercase-sha256>  <filename>\n")
    Write-Host "==> Generating SHA256SUMS.txt"
    $FilesToHash = @($RawBinName, $ZipName) | Sort-Object -Culture ([System.Globalization.CultureInfo]::InvariantCulture)
    $SumLines = foreach ($FileName in $FilesToHash) {
        $Hash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $OutDirPath $FileName)).Hash.ToLowerInvariant()
        "$Hash  $FileName"
    }
    [System.IO.File]::WriteAllText($ChecksumsPath, ($SumLines -join "`n") + "`n", $Utf8NoBom)

    # 4. Verify every artifact
    Write-Host "==> Verifying artifacts"

    Write-Host "--- Standalone binary --version ---"
    $GotVer = (& $RawBinPath --version | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw "error: $RawBinName --version failed (exit $LASTEXITCODE)"
    }
    Write-Host $GotVer
    if (-not $GotVer.Contains($Version)) {
        throw "error: binary version '$GotVer' does not contain expected '$Version'"
    }

    Write-Host "--- Zip archive contents ---"
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $ZipArchive = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        $EntryNames = @($ZipArchive.Entries | ForEach-Object { $_.FullName -replace '\\', '/' })
        foreach ($Entry in $EntryNames) {
            Write-Host "  $Entry"
        }
        $Required = @(
            "$ZipRoot/tuerillm.exe",
            "$ZipRoot/LICENSE",
            "$ZipRoot/README.md",
            "$ZipRoot/tuerillm.example.toml",
            "$ZipRoot/Uninstall TueriLLM.cmd",
            "$ZipRoot/completions/tuerillm.ps1",
            "$ZipRoot/completions/tuerillm.bash"
        )
        foreach ($Req in $Required) {
            if ($EntryNames -notcontains $Req) {
                throw "error: missing required entry '$Req' in $ZipName"
            }
        }
    }
    finally {
        $ZipArchive.Dispose()
    }

    Write-Host "--- SHA256SUMS.txt verification ---"
    foreach ($Line in ([System.IO.File]::ReadAllLines($ChecksumsPath))) {
        if ([string]::IsNullOrWhiteSpace($Line)) { continue }
        $Parts = $Line -split '  ', 2
        if ($Parts.Count -ne 2) {
            throw "error: malformed checksum line: $Line"
        }
        $ExpectedHash = $Parts[0].ToLowerInvariant()
        $TargetFile = $Parts[1]
        $ActualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $OutDirPath $TargetFile)).Hash.ToLowerInvariant()
        if ($ActualHash -ne $ExpectedHash) {
            throw "error: checksum mismatch for $TargetFile (expected $ExpectedHash, got $ActualHash)"
        }
        Write-Host "${TargetFile}: OK"
    }

    Write-Host "==> All Windows artifacts built and verified in $OutDirPath"
    Get-ChildItem -LiteralPath $OutDirPath | Format-Table Name, Length -AutoSize
}
finally {
    if (Test-Path -LiteralPath $WorkDir) {
        Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
