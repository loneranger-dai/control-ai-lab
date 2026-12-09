$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1')
$ProgressPreference = 'SilentlyContinue'

$commit = '8161bba264d7fa7c99ca301e91e7fb44737676ad'
$source = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/$commit/franka_emika_panda"
$destination = Join-Path $env:LAB_ROOT 'assets\menagerie\franka_emika_panda'
$null = New-Item -ItemType Directory -Path (Join-Path $destination 'assets') -Force

function Save-Asset($relative) {
    $path = Join-Path $destination $relative
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        Invoke-WebRequest "$source/$relative" -OutFile "$path.part" -TimeoutSec 20
        Move-Item -LiteralPath "$path.part" -Destination $path
    }
}
Save-Asset 'panda.xml'
Save-Asset 'LICENSE'
[xml]$mjcf = Get-Content (Join-Path $destination 'panda.xml') -Raw
$meshes = @($mjcf.SelectNodes('//asset/mesh[@file]') | ForEach-Object { $_.GetAttribute('file') } | Sort-Object -Unique)
if (-not $meshes -or @($meshes | Where-Object { $_ -notmatch '^[A-Za-z0-9_-]+\.(obj|stl)$' }).Count) {
    throw 'Unexpected Panda mesh references.'
}
$relativeFiles = @('panda.xml','LICENSE') + @($meshes | ForEach-Object { "assets/$_" })
$meshFiles = $relativeFiles | Where-Object { $_ -like 'assets/*' }
if ($PSVersionTable.PSVersion.Major -ge 7) {
    $failures = @($meshFiles | ForEach-Object -ThrottleLimit 8 -Parallel {
        $ErrorActionPreference = 'Stop'
        $ProgressPreference = 'SilentlyContinue'
        $path = Join-Path $using:destination $_
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            try {
                Invoke-WebRequest "$using:source/$_" -OutFile "$path.part" -TimeoutSec 20
                Move-Item -LiteralPath "$path.part" -Destination $path
            } catch { "$_ | $path" }
        }
    })
    if ($failures.Count) { throw ($failures -join [Environment]::NewLine) }
} else {
    foreach ($relative in $meshFiles) { Save-Asset $relative }
}
$files = @(foreach ($relative in $relativeFiles) {
    $path = Join-Path $destination $relative
    $file = Get-Item -LiteralPath $path
    if ($file.Length -eq 0) { throw "Empty asset: $relative" }
    [pscustomobject]@{
        path = $relative; bytes = $file.Length
        sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    }
})
$actual = @(Get-ChildItem -LiteralPath $destination -File -Recurse)
if ($actual.Count -ne $files.Count) { throw 'Unexpected files in Panda asset directory.' }
[pscustomobject]@{ commit = $commit; source = $source; files = $files } |
    ConvertTo-Json -Depth 4 | Set-Content (Join-Path $env:LAB_ROOT 'artifacts\panda-assets.json') -Encoding utf8
Write-Host "Verified $($files.Count) Panda files from $commit"
