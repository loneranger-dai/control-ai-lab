param(
    [ValidateRange(1, 86400)]
    [int]$ZipTimeoutSeconds = 420,
    [ValidateRange(1, 86400)]
    [int]$ModelTimeoutSeconds = 900,
    [switch]$VerifyOnly
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1')

$version = '0.40.19'
$baseUrl = "http://$env:OLLAMA_HOST"
$archive = Join-Path $env:LAB_ROOT 'cache\downloads\ollama-windows-amd64.zip'
$expectedHash = '0114b9f103d783b96f14390cf7f11d0fa360040b3ee9941f370fdee503cca308'
$install = Split-Path -Parent $env:LAB_OLLAMA_EXE
$model = 'qwen3:8b'
$manifest = Join-Path $env:OLLAMA_MODELS 'manifests\registry.ollama.ai\library\qwen3\8b'
$logs = Join-Path $env:LAB_ROOT 'artifacts'

if (-not (Test-Path -LiteralPath $env:LAB_OLLAMA_EXE -PathType Leaf)) {
    if ($VerifyOnly) { throw 'Ollama executable is missing.' }

    if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) {
        $partial = "$archive.part"
        $url = "https://github.com/ollama/ollama/releases/download/v$version/ollama-windows-amd64.zip"
        Write-Host "Downloading Ollama ZIP once (limit $ZipTimeoutSeconds s) to $partial"
        & curl.exe -q --fail --location --silent --show-error --connect-timeout 25 --max-time $ZipTimeoutSeconds --output $partial $url
        if ($LASTEXITCODE -ne 0) { throw "Ollama ZIP download failed (curl exit $LASTEXITCODE)." }
        if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ine $expectedHash) {
            throw 'Downloaded Ollama ZIP SHA-256 mismatch.'
        }
        Move-Item -LiteralPath $partial -Destination $archive
    }
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ine $expectedHash) {
        throw 'Existing Ollama ZIP SHA-256 mismatch.'
    }

    $parent = Split-Path -Parent $install
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
    $staging = Join-Path $parent ("extract-" + [guid]::NewGuid().ToString('N'))
    Write-Host 'Ollama ZIP SHA-256 verified. Extracting on D:.'
    Add-Type -AssemblyName 'System.IO.Compression.FileSystem'
    [System.IO.Compression.ZipFile]::ExtractToDirectory($archive, $staging)
    if (-not (Test-Path -LiteralPath (Join-Path $staging 'ollama.exe') -PathType Leaf)) {
        throw 'The archive did not contain ollama.exe at its root.'
    }
    Move-Item -LiteralPath $staging -Destination $install
}

$listener = Get-NetTCPConnection -LocalPort 11434 -State Listen -ErrorAction SilentlyContinue
if ($listener) {
    foreach ($entry in $listener) {
        $owner = Get-Process -Id $entry.OwningProcess -ErrorAction Stop
        if ($entry.LocalAddress -ne '127.0.0.1' -or $owner.Path -ine $env:LAB_OLLAMA_EXE) {
            throw 'Port 11434 is already in use by a different listener.'
        }
    }
} elseif ($VerifyOnly) {
    throw 'Ollama service is not listening.'
} else {
    $serverArgs = @{
        FilePath = $env:LAB_OLLAMA_EXE
        ArgumentList = 'serve'
        WorkingDirectory = $env:LAB_ROOT
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = Join-Path $logs 'ollama-serve.out.log'
        RedirectStandardError = Join-Path $logs 'ollama-serve.err.log'
    }
    $server = Start-Process @serverArgs
}

$deadline = [DateTime]::UtcNow.AddSeconds(20)
do {
    try {
        $health = Invoke-RestMethod "$baseUrl/api/version" -TimeoutSec 2
        break
    } catch {
        if (($server -and $server.HasExited) -or [DateTime]::UtcNow -ge $deadline) {
            throw 'Ollama did not start. See artifacts\ollama-serve.err.log.'
        }
        Start-Sleep -Milliseconds 300
    }
} while ($true)
if ($health.version -ne $version) { throw "Unexpected Ollama version: $($health.version)" }
Write-Host "Ollama $($health.version) is listening at $baseUrl"

$tags = Invoke-RestMethod "$baseUrl/api/tags" -TimeoutSec 5
$tag = $tags.models | Where-Object name -eq $model | Select-Object -First 1
if (-not $tag -or -not (Test-Path -LiteralPath $manifest -PathType Leaf)) {
    if ($VerifyOnly) { throw "$model is not present in the D: model directory." }
    Write-Host "Pulling $model once (limit $ModelTimeoutSeconds s). See artifacts\ollama-pull.err.log for progress."
    $pullArgs = @{
        FilePath = $env:LAB_OLLAMA_EXE
        ArgumentList = @('pull', $model)
        WorkingDirectory = $env:LAB_ROOT
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = Join-Path $logs 'ollama-pull.out.log'
        RedirectStandardError = Join-Path $logs 'ollama-pull.err.log'
    }
    $pull = Start-Process @pullArgs
    if (-not $pull.WaitForExit($ModelTimeoutSeconds * 1000)) {
        Stop-Process -Id $pull.Id -ErrorAction SilentlyContinue
        throw "Model pull timed out after $ModelTimeoutSeconds seconds. Partial files remain on D:."
    }
    if ($pull.ExitCode -ne 0) { throw "Model pull failed (exit $($pull.ExitCode)). See artifacts\ollama-pull.err.log." }
    $tags = Invoke-RestMethod "$baseUrl/api/tags" -TimeoutSec 5
    $tag = $tags.models | Where-Object name -eq $model | Select-Object -First 1
}

if (-not $tag -or $tag.digest -notlike '500a1f067a9f*' -or $tag.details.quantization_level -ne 'Q4_K_M') {
    throw 'Model tag, digest, or quantization does not match the expected qwen3:8b Q4_K_M manifest.'
}
$actualDigest = (Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash.ToLowerInvariant()
$contents = Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json
# Ollama 0.40.19 stores the registry manifest as a blob referenced by the local manifest.
$registryManifest = $contents.layers | Where-Object {
    $_.mediaType -eq 'application/vnd.docker.distribution.manifest.v2+json' -and
    $_.digest -eq "sha256:$($tag.digest)"
} | Select-Object -First 1
if ($actualDigest -ne $tag.digest -and -not $registryManifest) {
    throw 'The local manifest does not reference the expected registry manifest.'
}
foreach ($layer in (@($contents.config) + @($contents.layers))) {
    if ($layer.digest -notmatch '^sha256:[0-9a-f]{64}$') { throw 'Unexpected blob digest format.' }
    $blob = Join-Path $env:OLLAMA_MODELS ('blobs\' + $layer.digest.Replace(':', '-'))
    if ((Get-Item -LiteralPath $blob).Length -ne $layer.size) { throw "Unexpected blob size: $blob" }
    if ((Get-FileHash -LiteralPath $blob -Algorithm SHA256).Hash -ine $layer.digest.Substring(7)) {
        throw "Blob SHA-256 mismatch: $blob"
    }
}

& $env:LAB_OLLAMA_EXE list
if ($LASTEXITCODE -ne 0) { throw 'ollama list failed.' }
& $env:LAB_OLLAMA_EXE show $model
if ($LASTEXITCODE -ne 0) { throw 'ollama show failed.' }
$tag | Add-Member -NotePropertyName local_manifest_sha256 -NotePropertyValue $actualDigest
$tag | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $logs 'ollama-model.json') -Encoding utf8
Write-Host "Verified $model $($tag.details.quantization_level) sha256:$($tag.digest) at $env:OLLAMA_MODELS"
