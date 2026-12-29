param([int]$Port = 3900)
$conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $conn) {
    Write-Host "No hay ningún backend escuchando en el puerto $Port."
    exit 0
}
$procId = $conn.OwningProcess
$info = Get-CimInstance Win32_Process -Filter "ProcessId=$procId" -ErrorAction SilentlyContinue
Write-Host "Deteniendo pid $procId ($($info.CommandLine))"
Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
Write-Host "Listo."
