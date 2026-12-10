<#
.SYNOPSIS
  Registers the scheduled tasks that keep workstation telemetry running, and starts them.

.DESCRIPTION
  \Cooling\HWiNFO logging      at logon and daily at 04:00: Start-HwinfoLogging.ps1 (highest
                               privileges, so HWiNFO starts without a UAC prompt; the daily run
                               rotates the CSV)
  \Cooling\HWiNFO watchdog     every 2 min: Start-HwinfoLogging.ps1 -IfStaleS 30, which restarts
                               logging only if HWiNFO is gone or its CSV stopped growing
  \Cooling\Telemetry publisher at logon: pythonw ws_telemetry.py, restarted every minute if it
                               stops; log in C:\cooling\telemetry\ws_telemetry.log

  Both run as the logged-in user in the interactive session. Registering a highest-privileges task
  needs admin, so this re-launches itself elevated (UAC prompt). Run New-TelemetryConfig.ps1 first.
#>
param(
    [string]$TelemetryDir = 'C:\cooling\telemetry',
    [int]$KeepDays = 0
)
$ErrorActionPreference = 'Stop'

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).
    IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    $argList = "-NoProfile -File `"$PSCommandPath`" -TelemetryDir `"$TelemetryDir`" -KeepDays $KeepDays"
    # Not -Wait: it also waits for every process the child starts (HWiNFO keeps running).
    $p = Start-Process pwsh -Verb RunAs -ArgumentList $argList -PassThru
    $p.WaitForExit()
    exit $p.ExitCode
}

$log = Join-Path $TelemetryDir 'install.log'
Start-Transcript -Path $log | Out-Null
try {
    $pythonw = Join-Path $TelemetryDir '.venv\Scripts\pythonw.exe'
    foreach ($f in @($pythonw, (Join-Path $TelemetryDir '.env'), (Join-Path $TelemetryDir 'ca.crt'))) {
        if (-not (Test-Path $f)) { throw "missing $f (run New-TelemetryConfig.ps1 first)" }
    }
    $scripts = $PSScriptRoot
    $publisher = (Resolve-Path (Join-Path $scripts '..\ws_telemetry.py')).Path
    $user = "$env:USERDOMAIN\$env:USERNAME"
    $pwsh = (Get-Command pwsh).Source

    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
        -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)

    # HWiNFO logging: logon + daily rotation.
    $hwAction = New-ScheduledTaskAction -Execute $pwsh -WorkingDirectory $scripts -Argument (
        "-NoProfile -WindowStyle Hidden -File `"$scripts\Start-HwinfoLogging.ps1`" " +
        "-LogDir `"$TelemetryDir\hwinfo-logs`" -KeepDays $KeepDays")
    $hwTriggers = @(
        (New-ScheduledTaskTrigger -AtLogOn -User $user),
        (New-ScheduledTaskTrigger -Daily -At '04:00')
    )
    $hwPrincipal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Highest
    Register-ScheduledTask -TaskPath '\Cooling\' -TaskName 'HWiNFO logging' -Action $hwAction `
        -Trigger $hwTriggers -Principal $hwPrincipal -Settings $settings -Force | Out-Null
    Write-Host 'Registered \Cooling\HWiNFO logging'

    # HWiNFO watchdog: every 2 min, restart logging only if HWiNFO is gone or its CSV went stale
    # (e.g. HWiNFO closed and reopened by hand, which starts it without -l).
    $wdAction = New-ScheduledTaskAction -Execute $pwsh -WorkingDirectory $scripts -Argument (
        "-NoProfile -WindowStyle Hidden -File `"$scripts\Start-HwinfoLogging.ps1`" " +
        "-LogDir `"$TelemetryDir\hwinfo-logs`" -KeepDays $KeepDays -IfStaleS 30")
    $wdTrigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) `
        -RepetitionInterval (New-TimeSpan -Minutes 2)
    $wdSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 10) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskPath '\Cooling\' -TaskName 'HWiNFO watchdog' -Action $wdAction `
        -Trigger $wdTrigger -Principal $hwPrincipal -Settings $wdSettings -Force | Out-Null
    Write-Host 'Registered \Cooling\HWiNFO watchdog'

    # Publisher: logon (30 s after, so HWiNFO has started), restarted by the task settings if it exits.
    $pubAction = New-ScheduledTaskAction -Execute $pythonw -WorkingDirectory $TelemetryDir -Argument (
        "`"$publisher`" --log-file `"$TelemetryDir\ws_telemetry.log`"")
    $pubTrigger = New-ScheduledTaskTrigger -AtLogOn -User $user
    $pubTrigger.Delay = 'PT30S'
    $pubPrincipal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskPath '\Cooling\' -TaskName 'Telemetry publisher' -Action $pubAction `
        -Trigger $pubTrigger -Principal $pubPrincipal -Settings $settings -Force | Out-Null
    Write-Host 'Registered \Cooling\Telemetry publisher'

    Start-ScheduledTask -TaskPath '\Cooling\' -TaskName 'HWiNFO logging'
    Start-Sleep 10
    Start-ScheduledTask -TaskPath '\Cooling\' -TaskName 'Telemetry publisher'
    Write-Host 'Started both tasks.'
}
finally {
    Stop-Transcript | Out-Null
}
