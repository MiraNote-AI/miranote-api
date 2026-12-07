# Launcher used by the scheduled task (and runnable by hand).
# Loads .env, waits for the Tailscale IP to exist, then runs the service and
# relaunches it if it exits. Logs go to logs\service.log.
$ErrorActionPreference = "Continue"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $dir
New-Item -ItemType Directory -Force "$dir\logs" | Out-Null
$log = "$dir\logs\service.log"

foreach ($line in Get-Content "$dir\.env" -ErrorAction Stop) {
    if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)=(.*)$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim(), "Process")
    }
}
if (-not $env:STT_FUNASR_HOST) { $env:STT_FUNASR_HOST = "100.90.84.34" }
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$python = Join-Path $dir ".venv\Scripts\python.exe"

# A previous launcher that was ended (task stopped, crash) can leave its python
# child behind still holding the port. Clear it so this launcher owns the service.
Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -like "*$dir\service.py*"
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

while ($true) {
    # At boot Tailscale can come up after this task; binding earlier would fail.
    $deadline = (Get-Date).AddMinutes(10)
    while (-not (Get-NetIPAddress -IPAddress $env:STT_FUNASR_HOST -ErrorAction SilentlyContinue) -and (Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 5
    }
    "$(Get-Date -Format o) starting service on $($env:STT_FUNASR_HOST):$($env:STT_FUNASR_PORT)" | Add-Content $log
    & cmd.exe /c "`"$python`" `"$dir\service.py`" >> `"$log`" 2>&1"
    "$(Get-Date -Format o) service exited code=$LASTEXITCODE, restarting in 10s" | Add-Content $log
    Start-Sleep -Seconds 10
}

