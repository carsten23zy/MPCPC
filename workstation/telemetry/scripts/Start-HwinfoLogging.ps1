<#
.SYNOPSIS
  (Re)starts HWiNFO with CSV logging into a new file named by its start time.

.DESCRIPTION
  HWiNFO Pro starts sensor logging from the command line (-l<file>); the 1 s poll comes from
  SensorInterval=1000 in HWiNFO64.INI. Any running HWiNFO is closed first, so this also rotates
  the log: the scheduled task "Cooling\HWiNFO logging" runs it at logon and daily at 04:00, which
  keeps each file to about a day (~200 MB). ws_telemetry.py follows the newest file.

  HWiNFO needs admin rights: run from the scheduled task (highest privileges, no prompt) or accept
  the UAC prompt when run by hand.

  With -IfStaleS N it only acts when logging has stopped: HWiNFO is not running, or the newest
  hwinfo-*.csv has not been written for N seconds (HWiNFO closed by hand and reopened without -l,
  or logging halted). The task "Cooling\HWiNFO watchdog" runs it this way every 2 min, so a manual
  close costs at most a couple of minutes of data instead of everything until the next 04:00 run.
#>
param(
    [string]$HwinfoExe = 'C:\Program Files\HWiNFO\HWiNFO.exe',
    [string]$LogDir = 'C:\cooling\telemetry\hwinfo-logs',
    [int]$KeepDays = 0,  # delete hwinfo-*.csv older than this many days; 0 keeps everything
    [int]$IfStaleS = 0   # >0: do nothing while HWiNFO runs and the newest CSV is fresher than this
)
$ErrorActionPreference = 'Stop'

if ($IfStaleS -gt 0) {
    $running = Get-Process -Name HWiNFO, HWiNFO64 -ErrorAction SilentlyContinue
    $newest = Get-ChildItem $LogDir -Filter 'hwinfo-*.csv' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime | Select-Object -Last 1
    $ageS = if ($newest) { ((Get-Date) - $newest.LastWriteTime).TotalSeconds } else { [double]::MaxValue }
    if ($running -and $ageS -lt $IfStaleS) { exit 0 }   # logging fine: stay silent
    $why = if (-not $running) { 'HWiNFO is not running' } else { "newest CSV is $([int]$ageS) s old" }
}

# HWiNFO runs elevated, so closing it needs admin too.
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).
    IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    $argList = "-NoProfile -File `"$PSCommandPath`" -HwinfoExe `"$HwinfoExe`" -LogDir `"$LogDir`" -KeepDays $KeepDays -IfStaleS $IfStaleS"
    # Not -Wait: it also waits for every process the child starts (HWiNFO keeps running).
    $p = Start-Process pwsh -Verb RunAs -ArgumentList $argList -PassThru
    $p.WaitForExit()
    exit $p.ExitCode
}

New-Item -ItemType Directory -Force $LogDir | Out-Null
# The scheduled task has no console: keep a record of each run next to the logs.
Start-Transcript -Path (Join-Path (Split-Path $LogDir) 'hwinfo-start.log') -Append | Out-Null
if (-not (Test-Path $HwinfoExe)) { throw "HWiNFO not found at $HwinfoExe" }
if ($IfStaleS -gt 0) { Write-Warning "Logging stopped ($why): restarting HWiNFO" }

function Stop-Hwinfo {
    $running = Get-Process -Name HWiNFO, HWiNFO64 -ErrorAction SilentlyContinue
    if (-not $running) { return }
    Write-Host "Closing HWiNFO (pid $($running.Id -join ', '))"
    # A clean close lets HWiNFO finish the CSV; kill it if it does not exit in time.
    $running | ForEach-Object { $_.CloseMainWindow() | Out-Null }
    foreach ($p in $running) {
        if (-not $p.WaitForExit(10000)) { Stop-Process -Id $p.Id -Force; $p.WaitForExit(5000) | Out-Null }
    }
    # Starting again at once can hang on "Analyzing..." while the old instance's driver is released.
    Start-Sleep 5
}

$file = $null
foreach ($attempt in 1..3) {
    Stop-Hwinfo
    $file = Join-Path $LogDir ("hwinfo-{0:yyyyMMdd-HHmmss}.csv" -f (Get-Date))
    Write-Host "Starting HWiNFO (attempt $attempt), logging to $file"
    Start-Process $HwinfoExe -ArgumentList "-l`"$file`"" -WorkingDirectory (Split-Path $HwinfoExe)

    # Usually the file appears within seconds; the startup scan can take longer after a restart.
    $deadline = (Get-Date).AddSeconds(180)
    while ((Get-Date) -lt $deadline -and -not ((Test-Path $file) -and (Get-Item $file).Length -gt 0)) {
        Start-Sleep 2
    }
    if ((Test-Path $file) -and (Get-Item $file).Length -gt 0) { Write-Host 'Logging.'; break }
    Write-Warning "HWiNFO has not written $file after 180 s"
    $file = $null
}
if (-not $file) { Write-Error 'HWiNFO is not logging after 3 attempts' }

if ($KeepDays -gt 0) {
    Get-ChildItem $LogDir -Filter 'hwinfo-*.csv' |
        Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-$KeepDays) -and $_.FullName -ne $file } |
        Remove-Item -Verbose
}
