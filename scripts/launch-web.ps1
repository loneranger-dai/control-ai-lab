$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1')
& (Join-Path $PSScriptRoot 'ensure-ollama.ps1')
$url = 'http://127.0.0.1:8501'
$healthUrl = "$url/_stcore/health"
try { $healthy = (Invoke-WebRequest $healthUrl -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 }
catch { $healthy = $false }
if (-not $healthy) {
    $argsForServer = @{
        FilePath = Join-Path $env:LAB_ROOT '.venv\Scripts\python.exe'
        ArgumentList = @('-m','streamlit','run','web/app.py','--server.headless','true')
        WorkingDirectory = $env:LAB_ROOT
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = Join-Path $env:LAB_ROOT 'artifacts\streamlit.out.log'
        RedirectStandardError = Join-Path $env:LAB_ROOT 'artifacts\streamlit.err.log'
    }
    $web = Start-Process @argsForServer
    $deadline = [DateTime]::UtcNow.AddSeconds(30)
    do {
        try { $healthy = (Invoke-WebRequest $healthUrl -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch {
            if ($web.HasExited -or [DateTime]::UtcNow -ge $deadline) {
                if (-not $web.HasExited) { Stop-Process -Id $web.Id }
                throw 'Streamlit startup failed. See artifacts\streamlit.err.log.'
            }
            Start-Sleep -Milliseconds 250
        }
    } until ($healthy)
}
$candidates = @()
foreach ($base in ${env:ProgramFiles(x86)}, $env:ProgramFiles, $env:LOCALAPPDATA) {
    if ($base) {
        $candidates += Join-Path $base 'Microsoft\Edge\Application\msedge.exe'
        $candidates += Join-Path $base 'Google\Chrome\Application\chrome.exe'
    }
}
$browser = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $browser) { throw "Open $url in Chromium using a profile on D:." }
$profile = Join-Path $env:LAB_ROOT 'cache\browser'
$diskCache = Join-Path $env:LAB_ROOT 'cache\browser-disk'
Start-Process -FilePath $browser -ArgumentList @("--user-data-dir=$profile","--disk-cache-dir=$diskCache",$url) -WindowStyle Normal
