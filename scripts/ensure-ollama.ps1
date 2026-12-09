$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1')
$url = "http://$env:OLLAMA_HOST/api/version"
try { $health = Invoke-RestMethod $url -TimeoutSec 2 } catch { $health = $null }
if (-not $health) {
    if (Get-NetTCPConnection -LocalPort 11434 -State Listen -ErrorAction SilentlyContinue) {
        throw 'Port 11434 is occupied without a working Ollama API.'
    }
    $startup = @{
        FilePath = $env:LAB_OLLAMA_EXE
        ArgumentList = 'serve'
        WorkingDirectory = $env:LAB_ROOT
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = Join-Path $env:LAB_ROOT 'artifacts\ollama-runtime.out.log'
        RedirectStandardError = Join-Path $env:LAB_ROOT 'artifacts\ollama-runtime.err.log'
    }
    $server = Start-Process @startup
    $deadline = [DateTime]::UtcNow.AddSeconds(20)
    do {
        try { $health = Invoke-RestMethod $url -TimeoutSec 2 } catch {
            if ($server.HasExited -or [DateTime]::UtcNow -ge $deadline) {
                if (-not $server.HasExited) { Stop-Process -Id $server.Id }
                throw 'Ollama did not become ready. See artifacts\ollama-runtime.err.log.'
            }
            Start-Sleep -Milliseconds 300
        }
    } until ($health)
}
if ($health.version -ne '0.40.19') { throw "Unexpected Ollama version $($health.version)" }
