<#
.SYNOPSIS
  Writes the real plugin config (FanControl.CoolingMqtt.json) and ca.crt into a staging folder.

.DESCRIPTION
  The fancontrol broker password is read from the hub (~/secrets/mqtt-fancontrol.pw) over SSH
  straight into the config file; it is never printed. Keep the output folder outside the repo
  and outside OneDrive. Then copy it into FanControl's Plugins folder (see README).
#>
param(
    [string]$OutDir = 'C:\cooling\fancontrol-plugin',
    [string]$HubAlias = 'opz3'
)
$ErrorActionPreference = 'Stop'

New-Item -ItemType Directory -Force $OutDir | Out-Null
scp -q "${HubAlias}:pki/ca.crt" (Join-Path $OutDir 'ca.crt')
if ($LASTEXITCODE -ne 0) { throw 'scp of ca.crt failed' }

$example = Join-Path $PSScriptRoot '..\FanControl.CoolingMqtt.example.json'
$cfg = Get-Content -Raw $example | ConvertFrom-Json
$cfg.password = (ssh $HubAlias 'cat secrets/mqtt-fancontrol.pw' | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $cfg.password) { throw 'could not read the fancontrol password from the hub' }

$target = Join-Path $OutDir 'FanControl.CoolingMqtt.json'
$cfg | ConvertTo-Json | Set-Content -Encoding utf8NoBOM $target
$cfg = $null
Write-Host "Wrote $target and ca.crt (password not shown)."
