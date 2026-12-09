$ProgressPreference = 'SilentlyContinue'

$env:LAB_ROOT = Split-Path -Parent $PSScriptRoot
$env:LAB_OLLAMA_EXE = Join-Path $env:LAB_ROOT 'tools\ollama\v0.40.19\ollama.exe'
if (-not $env:LAB_OLLAMA_MODEL) {
    $env:LAB_OLLAMA_MODEL = 'qwen3:8b'
}
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:OLLAMA_NO_CLOUD = '1'
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_MAX_LOADED_MODELS = '1'

$env:OLLAMA_MODELS = Join-Path $env:LAB_ROOT 'models\ollama'
$env:HF_HOME = Join-Path $env:LAB_ROOT 'cache\huggingface'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
$env:HF_XET_CACHE = Join-Path $env:HF_HOME 'xet'
$env:HF_ASSETS_CACHE = Join-Path $env:HF_HOME 'assets'
$env:PIP_CACHE_DIR = Join-Path $env:LAB_ROOT 'cache\pip'
$env:PIP_CONFIG_FILE = 'NUL'
$env:TEMP = Join-Path $env:LAB_ROOT 'cache\tmp'
$env:TMP = $env:TEMP
$env:CUDA_CACHE_PATH = Join-Path $env:LAB_ROOT 'cache\cuda'
$env:MPLCONFIGDIR = Join-Path $env:LAB_ROOT 'cache\matplotlib'

$labDirectories = @(
    $env:OLLAMA_MODELS
    $env:HF_HUB_CACHE
    $env:HF_XET_CACHE
    $env:HF_ASSETS_CACHE
    $env:PIP_CACHE_DIR
    $env:TEMP
    $env:CUDA_CACHE_PATH
    $env:MPLCONFIGDIR
    (Join-Path $env:LAB_ROOT 'cache\downloads')
    (Join-Path $env:LAB_ROOT 'artifacts')
)
foreach ($labDirectory in $labDirectories) {
    New-Item -ItemType Directory -Path $labDirectory -Force -ErrorAction Stop | Out-Null
}
