# Install TueriLLM on Windows, as the `tuerillm` and `tllm` commands.
#
#   irm https://github.com/MicroHealthLLC/tuerillm/releases/latest/download/install.ps1 | iex
#
# Downloads the latest release's tuerillm-windows-x86_64.exe, checks it against the
# release's SHA256SUMS.txt, then runs `tuerillm install`, which copies it to
# %LOCALAPPDATA%\Programs\TueriLLM\bin, writes tllm.cmd next to it, and adds that
# folder to your user Path. Undo with `tuerillm uninstall`.
#
# $env:TUERILLM_VERSION = '0.8.0' installs that release instead of the latest.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$repo = 'MicroHealthLLC/tuerillm'
if ($env:TUERILLM_VERSION) {
  $base = "https://github.com/$repo/releases/download/v$($env:TUERILLM_VERSION.TrimStart('v'))"
} else {
  $base = "https://github.com/$repo/releases/latest/download"
}
$asset = 'tuerillm-windows-x86_64.exe'
if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64' -and $env:PROCESSOR_ARCHITEW6432 -ne 'AMD64') {
  throw "No TueriLLM build for Windows $($env:PROCESSOR_ARCHITECTURE); only x86_64 is published."
}

$work = Join-Path ([System.IO.Path]::GetTempPath()) ('tuerillm-install-' + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work -Force | Out-Null
try {
  Write-Host "Downloading $asset from $base ..."
  $exe = Join-Path $work 'tuerillm.exe'
  $sums = Join-Path $work 'SHA256SUMS.txt'
  Invoke-WebRequest -UseBasicParsing -Uri "$base/$asset" -OutFile $exe
  Invoke-WebRequest -UseBasicParsing -Uri "$base/SHA256SUMS.txt" -OutFile $sums

  $want = $null
  foreach ($line in Get-Content -LiteralPath $sums) {
    $parts = $line -split '\s+', 2
    if ($parts.Count -eq 2 -and $parts[1].TrimStart('*') -eq $asset) { $want = $parts[0].ToLowerInvariant() }
  }
  if (-not $want) { throw "$asset is not listed in SHA256SUMS.txt." }
  $got = (Get-FileHash -Algorithm SHA256 -LiteralPath $exe).Hash.ToLowerInvariant()
  if ($got -ne $want) { throw "SHA-256 mismatch for $asset (expected $want, got $got)." }
  Write-Host 'SHA-256 verified.'

  & $exe install @args
  if ($LASTEXITCODE -ne 0) { throw "tuerillm install failed (exit $LASTEXITCODE)." }
} finally {
  Remove-Item -Recurse -Force -LiteralPath $work -ErrorAction SilentlyContinue
}
