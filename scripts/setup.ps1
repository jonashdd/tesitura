param(
    [switch]$SkipModels
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Invoke-WithRetry {
    param(
        [string]$Label,
        [scriptblock]$Action,
        [int]$MaxAttempts = 3,
        [int]$DelaySeconds = 5
    )
    for ($i = 1; $i -le $MaxAttempts; $i++) {
        Write-Host "    [$i/$MaxAttempts] $Label" -ForegroundColor DarkGray
        & $Action
        if ($LASTEXITCODE -eq 0) {
            return
        }
        if ($i -lt $MaxAttempts) {
            Write-Host "    Fallo transitorio (exit $LASTEXITCODE). Reintentando en ${DelaySeconds}s..." -ForegroundColor Yellow
            Start-Sleep -Seconds $DelaySeconds
        }
    }
    throw "Falló '$Label' tras $MaxAttempts intentos."
}

Write-Host "==> Verificando requisitos para VoiceStudio en esta PC..." -ForegroundColor Cyan

# 1. Espacio libre en disco (>= 12 GB para PyTorch CUDA + Qwen3-TTS + Whisper + build Rust)
$driveLetter = (Get-Item $Root).PSDrive.Name
$freeGb = [math]::Round((Get-PSDrive -Name $driveLetter).Free / 1GB, 1)
if ($freeGb -lt 12) {
    throw "Espacio insuficiente en ${driveLetter}: (${freeGb} GB libres). Se recomiendan al menos 12 GB libres."
}
Write-Host "  [OK] Disco ${driveLetter}: ${freeGb} GB libres" -ForegroundColor Green

# 2. Herramientas base
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Falta Rust/cargo. Instalalo desde https://rustup.rs/ y reiniciá PowerShell."
}
Write-Host "  [OK] cargo encontrado" -ForegroundColor Green

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    throw "Falta FFmpeg en PATH. Instalalo con: winget install Gyan.FFmpeg"
}
Write-Host "  [OK] ffmpeg encontrado" -ForegroundColor Green

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw "No se detectó nvidia-smi. Instalá drivers NVIDIA CUDA antes de continuar."
}
$gpuInfo = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
Write-Host "  [OK] GPU NVIDIA: $gpuInfo" -ForegroundColor Green

# 3. Microsoft Edge WebView2 Runtime (requerido para la ventana nativa .exe)
$wv2Keys = @(
    'HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}',
    'HKLM:\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}',
    'HKCU:\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}'
)
$wv2Ver = $wv2Keys | ForEach-Object { if (Test-Path $_) { (Get-ItemProperty $_ -ErrorAction SilentlyContinue).pv } } | Select-Object -First 1
if (-not $wv2Ver) {
    Write-Host "  [AVISO] No se detectó WebView2 Runtime. Bajalo desde https://developer.microsoft.com/microsoft-edge/webview2/" -ForegroundColor Yellow
} else {
    Write-Host "  [OK] WebView2 Runtime $wv2Ver" -ForegroundColor Green
}

# 4. Visual Studio C++ Build Tools (requerido por rustc MSVC)
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$hasMsvc = (Get-Command cl.exe -ErrorAction SilentlyContinue) -or (
    (Test-Path $vswhere) -and (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
)
if (-not $hasMsvc) {
    Write-Host "  [AVISO] No se detectaron Visual Studio C++ Build Tools (MSVC). Si cargo falla, instalalas con: winget install Microsoft.VisualStudio.2022.BuildTools" -ForegroundColor Yellow
} else {
    Write-Host "  [OK] Visual Studio C++ Build Tools detectadas" -ForegroundColor Green
}

# 5. Python 3.11 específicamente (evita incompatibilidades de ruedas PyTorch/qwen-tts en 3.13/3.14)
$pyExe = $null
$pyArgsPrefix = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    $null = & py -3.11 --version 2>$null
    if ($LASTEXITCODE -eq 0) {
        $pyExe = "py"
        $pyArgsPrefix = @("-3.11")
    }
}
if (-not $pyExe -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $ver = (& python --version 2>&1)
    if ($ver -match "3\.11\.") {
        $pyExe = "python"
    } else {
        throw "Se encontró '$ver', pero VoiceStudio requiere Python 3.11. Instalalo con: winget install Python.Python.3.11"
    }
}
if (-not $pyExe) {
    throw "Falta Python 3.11. Instalalo con: winget install Python.Python.3.11"
}
$pyVerText = (& $pyExe @pyArgsPrefix --version 2>&1)
Write-Host "  [OK] $pyVerText" -ForegroundColor Green

# 6. Crear entorno virtual aislado
$VenvDir = Join-Path $Root "data\engines\qwen3_tts\.venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Host "==> Creando entorno Python en $VenvDir..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $VenvDir) | Out-Null
    & $pyExe @pyArgsPrefix -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "Error creando el venv de Python." }
}

# 7. Instalar dependencias Python con timeouts, reintentos y progreso visible
$pipFlags = @("--timeout", "120", "--retries", "5", "--progress-bar", "on")

Write-Host "==> Actualizando pip..." -ForegroundColor Cyan
Invoke-WithRetry -Label "pip install --upgrade pip" -Action {
    & $VenvPy -m pip install --upgrade pip @pipFlags
}

Write-Host "==> Instalando PyTorch CUDA (cu128, ~2.5 GB)..." -ForegroundColor Cyan
Invoke-WithRetry -Label "PyTorch + torchaudio cu128" -Action {
    & $VenvPy -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128 @pipFlags
}

Write-Host "==> Instalando qwen-tts, soundfile y faster-whisper..." -ForegroundColor Cyan
Invoke-WithRetry -Label "qwen-tts / soundfile / faster-whisper" -Action {
    & $VenvPy -m pip install qwen-tts soundfile faster-whisper @pipFlags
}

# 8. Pre-descarga de modelos (para que el primer arranque de vs-studio.exe sea 100% fluido y offline)
if (-not $SkipModels) {
    $env:HF_HUB_DISABLE_SYMLINKS = "1"
    $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
    $env:HF_HUB_DISABLE_XET = "1"
    Write-Host "==> Pre-descargando Qwen3-TTS 1.7B (~3.5 GB) y faster-whisper-small (~480 MB)..." -ForegroundColor Cyan
    Invoke-WithRetry -Label "Descarga Hugging Face (Qwen3-TTS 1.7B + Whisper small)" -Action {
        & $VenvPy -c "from huggingface_hub import snapshot_download; print('-> Qwen3-TTS-12Hz-1.7B-Base...'); snapshot_download('Qwen/Qwen3-TTS-12Hz-1.7B-Base', etag_timeout=30, max_workers=4); print('-> faster-whisper-small...'); snapshot_download('Systran/faster-whisper-small', etag_timeout=30, max_workers=4); print('OK modelos')"
    }
} else {
    Write-Host "==> Omitida pre-descarga de modelos (-SkipModels). Se bajarán en el primer uso." -ForegroundColor Yellow
}

# 9. Compilar app de escritorio nativa (.exe con ícono incrustado si está rc.exe)
Write-Host "==> Compilando vs-studio.exe (release)..." -ForegroundColor Cyan
cargo build --release --bin vs-studio
if ($LASTEXITCODE -ne 0) { throw "Error compilando vs-studio." }

Copy-Item (Join-Path $Root "target\release\vs-studio.exe") (Join-Path $Root "vs-studio.exe") -Force
Write-Host ""
Write-Host "Listo. Hacé doble clic en .\vs-studio.exe (o ejecutalo desde esta carpeta)." -ForegroundColor Green
Write-Host "Si preferís modo navegador/servidor: .\vs-studio.exe serve (http://127.0.0.1:3950)" -ForegroundColor DarkGray
