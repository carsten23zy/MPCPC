<#
.SYNOPSIS
  Copies the hub's latest nightly InfluxDB backup to a dated folder on the workstation.

.DESCRIPTION
  The hub writes /var/backups/influx/latest at 03:30 (hub/scripts/influx-backup.sh). This script
  copies it over SSH (alias opz3) to <Dest>\<yyyy-MM-dd of the backup>, checks the byte count
  against the hub's, and fails if the backup is older than -MaxAgeHours, so a hub that stopped
  backing up does not go unnoticed. A folder that already exists for that backup is left alone.

  The backup holds InfluxDB's metadata including API tokens: keep Dest out of OneDrive and the repo.

  Register the daily task (09:00, catches up if the PC was off) with -Register.
#>
param(
    [string]$HubAlias = 'opz3',
    [string]$Dest = 'C:\cooling-backups',
    [double]$MaxAgeHours = 30,
    [switch]$Register
)
$ErrorActionPreference = 'Stop'

if ($Register) {
    $action = New-ScheduledTaskAction -Execute 'powershell.exe' `
        -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -HubAlias $HubAlias -Dest `"$Dest`""
    $trigger = New-ScheduledTaskTrigger -Daily -At 09:00
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1)
    Register-ScheduledTask -TaskName 'Cooling hub backup pull' -Action $action -Trigger $trigger `
        -Settings $settings -Description 'Copies the hub InfluxDB backup to the workstation' -Force | Out-Null
    Write-Host "Registered task 'Cooling hub backup pull' (daily 09:00)"
    return
}

$remote = '/var/backups/influx/latest'
# Finish time, then the total size of the backup files (COMPLETED excluded).
$info = ssh $HubAlias "cat $remote/COMPLETED && find $remote -type f ! -name COMPLETED -printf '%s\n' | awk '{s+=`$1} END {print s}'"
if ($LASTEXITCODE -ne 0 -or $info.Count -ne 2) { throw "no completed backup on the hub ($remote)" }
$completed = [datetime]::Parse($info[0], [cultureinfo]::InvariantCulture,
    [System.Globalization.DateTimeStyles]::AdjustToUniversal)
$remoteBytes = [long]$info[1]
$ageH = ([datetime]::UtcNow - $completed).TotalHours
if ($ageH -gt $MaxAgeHours) { throw ("hub backup is {0:N1} h old (completed {1:u}): check cooling-influx-backup on the hub" -f $ageH, $completed) }

$target = Join-Path $Dest $completed.ToString('yyyy-MM-dd')
if (Test-Path $target) { Write-Host "already have $target"; return }

New-Item -ItemType Directory -Force $Dest | Out-Null
$tmp = "$target.partial"
if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
scp -q -r "${HubAlias}:$remote" $tmp
if ($LASTEXITCODE -ne 0) { throw "scp failed ($LASTEXITCODE)" }

$localBytes = (Get-ChildItem $tmp -File -Recurse | Where-Object Name -ne 'COMPLETED' |
    Measure-Object Length -Sum).Sum
if ($localBytes -ne $remoteBytes) { throw "size mismatch: hub $remoteBytes B, local $localBytes B (left in $tmp)" }
Rename-Item $tmp (Split-Path $target -Leaf)
Write-Host ("copied {0:N1} MB to {1}" -f ($localBytes / 1MB), $target)
