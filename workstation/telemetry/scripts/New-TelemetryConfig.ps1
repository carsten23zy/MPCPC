<#
.SYNOPSIS
  Prepares C:\cooling\telemetry: Python venv, the hub's ca.crt and .env with the MQTT password.

.DESCRIPTION
  The `workstation` broker password is read from the hub (~/secrets/mqtt-workstation.pw) over SSH
  straight into .env; it is never printed. Store it there first with
  ..\..\fancontrol-plugin\scripts\Set-HubMqttPassword.ps1 -User workstation
  The folder stays outside the repo and outside OneDrive.
#>
param(
    [string]$OutDir = 'C:\cooling\telemetry',
    [string]$HubAlias = 'opz3',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'

New-Item -ItemType Directory -Force $OutDir, (Join-Path $OutDir 'hwinfo-logs') | Out-Null

$venv = Join-Path $OutDir '.venv'
if (-not (Test-Path (Join-Path $venv 'Scripts\python.exe'))) {
    & $Python -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'creating the venv failed' }
}
& (Join-Path $venv 'Scripts\python.exe') -m pip install -q -r (Join-Path $PSScriptRoot '..\requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }

scp -q "${HubAlias}:pki/ca.crt" (Join-Path $OutDir 'ca.crt')
if ($LASTEXITCODE -ne 0) { throw 'scp of ca.crt failed' }

$pw = (ssh $HubAlias 'cat secrets/mqtt-workstation.pw' | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $pw) {
    throw 'could not read ~/secrets/mqtt-workstation.pw on the hub (run Set-HubMqttPassword.ps1 -User workstation)'
}
$envFile = Join-Path $OutDir '.env'
Set-Content -Encoding utf8NoBOM $envFile "WS_MQTT_PASS=$pw"
$pw = $null
# Only the current user may read it.
icacls $envFile /inheritance:r /grant:r "${env:USERNAME}:(R,W)" | Out-Null
Write-Host "Wrote $envFile (password not shown), ca.crt and the venv in $OutDir."
