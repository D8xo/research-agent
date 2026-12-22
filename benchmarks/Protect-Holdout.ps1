# Run under the Windows profile that will retain custody of the private batch.
[CmdletBinding(DefaultParameterSetName = 'Verify')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Seal')]
    [byte[]]$PrivateBytes,

    [Parameter(Mandatory, ParameterSetName = 'Verify')]
    [switch]$Verify
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Security
$scope = [System.Security.Cryptography.DataProtectionScope]::CurrentUser
$folder = Join-Path (Split-Path -Parent $PSScriptRoot) '.holdout'
$file = Join-Path $folder 'final-v1.dpapi'
$receipt = Join-Path $PSScriptRoot 'manifest.json'
$public = Get-Content -Raw -LiteralPath $receipt -Encoding UTF8 | ConvertFrom-Json
if ($public.version -cne 'v1' -or $public.private_sha256 -cnotmatch '^[a-f0-9]{64}$') {
    throw 'A valid v1 manifest is required.'
}

function Assert-HoldoutDigest([byte[]]$Bytes) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $digest = [BitConverter]::ToString($sha.ComputeHash($Bytes)).Replace('-', '').ToLowerInvariant()
        if ($digest -cne $public.private_sha256) { throw 'Private batch does not match the manifest.' }
    } finally {
        $sha.Dispose()
    }
}

if ($PSCmdlet.ParameterSetName -eq 'Seal') {
    Assert-HoldoutDigest $PrivateBytes
    $protected = [System.Security.Cryptography.ProtectedData]::Protect($PrivateBytes, $null, $scope)
    if (-not (Test-Path -LiteralPath $folder)) {
        New-Item -ItemType Directory -Path $folder | Out-Null
    }
}
if ((Get-Item -Force -LiteralPath $folder).Attributes -band [IO.FileAttributes]::ReparsePoint) {
    throw 'A linked custody directory is not allowed.'
}
if ($PSCmdlet.ParameterSetName -eq 'Seal') {
    $stream = [IO.File]::Open($file, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
    try {
        $stream.Write($protected, 0, $protected.Length)
    } finally {
        $stream.Dispose()
    }
}

if ((Get-Item -Force -LiteralPath $file).Attributes -band [IO.FileAttributes]::ReparsePoint) {
    throw 'A linked archive is not allowed.'
}
$sealedBytes = [IO.File]::ReadAllBytes($file)
$restored = [System.Security.Cryptography.ProtectedData]::Unprotect($sealedBytes, $null, $scope)
try {
    Assert-HoldoutDigest $restored
} finally {
    [Array]::Clear($restored, 0, $restored.Length)
}
Write-Output 'Protected batch matches the private digest in the manifest.'
