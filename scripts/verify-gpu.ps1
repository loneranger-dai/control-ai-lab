param(
    [ValidateSet('qwen3:8b','qwen3:4b')][string]$Model = 'qwen3:8b',
    [switch]$Concurrent
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1')
& (Join-Path $PSScriptRoot 'ensure-ollama.ps1')
$base = "http://$env:OLLAMA_HOST"
$tags = Invoke-RestMethod "$base/api/tags" -TimeoutSec 5
if (-not ($tags.models | Where-Object name -eq $Model)) { throw "Model is not installed: $Model" }

function Invoke-GpuSample($instruction) {
    $body = @{
        model = $Model; messages = @(@{role='user';content=$instruction})
        think = $false; stream = $false; keep_alive = '5m'
        options = @{num_ctx=4096;temperature=0;num_predict=224}
    } | ConvertTo-Json -Depth 6
    Invoke-RestMethod "$base/api/chat" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 60
}

$null = Invoke-GpuSample 'Reply with READY.'
$mode = if ($Concurrent) { 'concurrent' } else { 'baseline' }
$work = Join-Path $env:LAB_ROOT ('artifacts\gpu-' + $Model.Replace(':','-') + '-' + $mode)
$null = New-Item -ItemType Directory -Path $work -Force
$csv = Join-Path $work 'memory.csv'
$observer = $null
$viewer = $null
$quitFlag = Join-Path $work ("cancel-" + [guid]::NewGuid().ToString('N'))
$snapshot = "$quitFlag.json"
$cases = @(
    'Explain in English what PID anti-windup and actuator saturation do in a spring-mass-damper slider. Give three details.',
    'Describe in English the six steps for Panda to transfer the cube. Explain how to stop before the obstacle.'
)
try {
    if ($Concurrent) {
        $viewerArgs = @{
            FilePath = Join-Path $env:LAB_ROOT '.venv\Scripts\python.exe'
            ArgumentList = "-m control_lab panda --demo clearance --viewer --viewer-hold --progress $snapshot --cancel-file $quitFlag"
            WorkingDirectory = $env:LAB_ROOT; WindowStyle = 'Hidden'; PassThru = $true
            RedirectStandardOutput = Join-Path $work 'viewer.out.log'
            RedirectStandardError = Join-Path $work 'viewer.err.log'
        }
        $viewer = Start-Process @viewerArgs
        $deadline = [DateTime]::UtcNow.AddSeconds(15)
        while (-not (Test-Path -LiteralPath $snapshot)) {
            if ($viewer.HasExited -or [DateTime]::UtcNow -ge $deadline) { throw 'Panda viewer failed to become ready.' }
            Start-Sleep -Milliseconds 100
        }
    }
    $observerArgs = @{
        FilePath = (Get-Command nvidia-smi.exe -ErrorAction Stop).Source
        ArgumentList = '--query-gpu=memory.used,memory.free --format=csv,noheader,nounits --loop-ms=250'
        WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = $csv
        RedirectStandardError = Join-Path $work 'nvidia-smi.err.log'
    }
    $observer = Start-Process @observerArgs
    $results = @(foreach ($instruction in $cases) {
        for ($run = 1; $run -le 3; $run++) {
            $reply = Invoke-GpuSample $instruction
            $now = (Invoke-RestMethod "$base/api/ps" -TimeoutSec 5).models | Where-Object name -eq $Model
            if (-not $reply.done -or -not $reply.message.content -or $reply.eval_duration -le 0) {
                throw 'An Ollama sample did not complete successfully.'
            }
            if ($viewer -and $viewer.HasExited) { throw 'Panda viewer closed during sampling.' }
            [pscustomobject]@{
                example = $instruction; repetition = $run
                tokens_per_s = 1e9 * $reply.eval_count / $reply.eval_duration
                all_gpu = [bool]($now -and $now.size -gt 0 -and $now.size_vram -ge $now.size)
            }
        }
    })
    & $env:LAB_OLLAMA_EXE ps
} finally {
    if ($observer -and -not $observer.HasExited) { Stop-Process -Id $observer.Id }
    if ($viewer -and -not $viewer.HasExited) {
        New-Item -ItemType File -Path $quitFlag -Force | Out-Null
        if (-not $viewer.WaitForExit(5000)) {
            & taskkill.exe /PID $viewer.Id /T /F | Out-Null
        }
    }
}
$memory = @(Get-Content $csv | Where-Object { $_ -match '^\d+,\s*\d+$' } |
    ConvertFrom-Csv -Header used_mib,free_mib)
if (-not $memory.Count) { throw 'No valid nvidia-smi memory samples.' }
$minFree = ($memory | ForEach-Object { [int]$_.free_mib } | Measure-Object -Minimum).Minimum
$ordered = @($results.tokens_per_s | Sort-Object)
$median = ($ordered[2] + $ordered[3]) / 2
$allGpu = -not ($results | Where-Object { -not $_.all_gpu })
$summary = [pscustomobject]@{model=$Model; mode=$mode; requests=$results; minimum_free_mib=$minFree;
    median_tokens_per_s=$median; all_gpu=$allGpu;
    passed=($minFree -ge 512 -and $allGpu -and $median -ge 15)}
$summary | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $work 'summary.json') -Encoding utf8
$summary | Select-Object model,mode,minimum_free_mib,median_tokens_per_s,all_gpu,passed
if (-not $summary.passed) { exit 1 }
