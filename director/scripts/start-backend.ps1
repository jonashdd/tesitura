param(
    [int]$Port = 3900,
    [int]$WaitSeconds = 180
)
$ErrorActionPreference = 'Stop'
$studioRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$root = Join-Path $studioRoot 'runtime'
$dataDir = Join-Path $studioRoot 'data'
$modelsDir = Join-Path $studioRoot 'models'
$proj = Join-Path $root 'project'
$py = Join-Path $proj '.venv\Scripts\python.exe'
$env:OMNIVOICE_DATA_DIR = $dataDir
$env:OMNIVOICE_ENGINES_DIR = (Join-Path $dataDir 'engines')
$env:OMNIVOICE_CACHE_DIR = $modelsDir
$env:OMNIVOICE_VOXCPM2_DIR = (Join-Path $dataDir 'engines\voxcpm2\voxcpm2')
if (-not (Test-Path $py)) {
    Write-Host "ERROR: no existe el runtime en $py" -ForegroundColor Red
    Write-Host "Instalá VoiceStudio y creá el runtime (ver README de voice-director)."
    exit 1
}
$listening = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($listening) {
    Write-Host "El backend de VoiceStudio ya está escuchando en http://127.0.0.1:$Port"
    exit 0
}
$env:PYTHONDONTWRITEBYTECODE = '1'
$outLog = Join-Path $root 'backend.out.log'
$errLog = Join-Path $root 'backend.err.log'
$p = Start-Process -FilePath $py `
    -ArgumentList '-m', 'uvicorn', 'main:app', '--app-dir', 'backend', '--host', '127.0.0.1', '--port', "$Port" `
    -WorkingDirectory $proj -RedirectStandardOutput $outLog -RedirectStandardError $errLog -WindowStyle Hidden -PassThru
Write-Host "Iniciando VoiceStudio backend (pid $($p.Id)) en http://127.0.0.1:$Port ..."
$tries = [math]::Ceiling($WaitSeconds / 2)
for ($i = 0; $i -lt $tries; $i++) {
    Start-Sleep -Seconds 2
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2
        if ($r.StatusCode -eq 200) {
            Write-Host "Backend listo: $($r.Content)"
            exit 0
        }
    } catch {
        if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) {
            Write-Host "El backend terminó antes de tiempo. Últimas líneas del log:" -ForegroundColor Red
            if (Test-Path $errLog) { Get-Content $errLog -Tail 30 }
            exit 1
        }
    }
}
Write-Host "No respondió en $WaitSeconds s. Revisá $errLog" -ForegroundColor Red
if (Test-Path $errLog) { Get-Content $errLog -Tail 30 }
exit 1
