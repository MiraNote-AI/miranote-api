<#
Install (or replace) the scheduled task that keeps the STT service running.

  powershell -ExecutionPolicy Bypass -File install_task.ps1 [-Uninstall]

Elevated (Run as administrator):
  - task runs as SYSTEM, starts AT BOOT without anyone logging in
  - adds a Windows Firewall rule opening TCP 8790 to the Tailscale range
    (100.64.0.0/10) only
Not elevated:
  - task runs as the current user and starts AT LOGON (this PC auto-logs-on
    at boot, so in practice the same); no firewall rule is added

Either way: a separate watchdog trigger re-checks every 5 minutes (a no-op while the
task is running), and Task Scheduler restarts the task if it fails. run_service.ps1
itself also relaunches python if it exits.
#>
param([switch]$Uninstall)

$ErrorActionPreference = "Stop"
$TaskName = "MiraNote-STT-FunASR"
$RuleName = "MiraNote STT FunASR (tailnet 8790)"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$elevated = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
            ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed existing task $TaskName"
}
if ($elevated -and (Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue)) {
    Remove-NetFirewallRule -DisplayName $RuleName
}
if ($Uninstall) {
    # Also stop a service process left running by the removed task.
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match [regex]::Escape("$dir") -and $_.CommandLine -match 'run_service|service\.py' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Write-Host "Uninstalled."
    return
}

if (-not (Test-Path "$dir\.env")) { throw ".env missing in $dir (needs STT_FUNASR_TOKEN); see README.md" }
if (-not (Test-Path "$dir\.venv\Scripts\python.exe")) { throw ".venv missing in $dir; see README.md" }

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$dir\run_service.ps1`"" `
    -WorkingDirectory $dir

if ($elevated) { $trigger = New-ScheduledTaskTrigger -AtStartup }
else           { $trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME" }
# Independent watchdog trigger: every 5 minutes, forever. A repetition attached
# to the boot/logon trigger is dropped when the task is ended, this one is not.
# While the task is running the repeat is ignored (MultipleInstances IgnoreNew).
$watchdog = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes 5) -RepetitionDuration (New-TimeSpan -Days 3650)
$trigger = @($trigger, $watchdog)

$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)

if ($elevated) {
    $principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
} else {
    $principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
}
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal | Out-Null

if ($elevated) {
    New-NetFirewallRule -DisplayName $RuleName -Direction Inbound -Action Allow -Protocol TCP `
        -LocalPort 8790 -RemoteAddress "100.64.0.0/10" -Profile Any | Out-Null
    Write-Host "Task registered as SYSTEM at boot; firewall rule added."
} else {
    Write-Host "Task registered as $env:USERNAME at logon (not elevated: no boot-without-login, no firewall rule)."
}
Start-ScheduledTask -TaskName $TaskName
Write-Host "Started $TaskName. Log: $dir\logs\service.log"
