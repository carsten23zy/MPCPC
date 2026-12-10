<#
.SYNOPSIS
  Copies the built plugin and its config into FanControl's Plugins folder and restarts FanControl.
  Needs admin; re-launches itself elevated (UAC prompt) if necessary.
#>
param(
    [string]$FanControlDir = 'C:\Program Files (x86)\FanControl',
    [string]$ConfigDir = 'C:\cooling\fancontrol-plugin',
    [string]$Configuration = 'Release'
)
$ErrorActionPreference = 'Stop'

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).
    IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    # Build first (as the user, before elevating), so a stale bin\ is never installed.
    $proj = Join-Path $PSScriptRoot '..\src\FanControl.CoolingMqtt\FanControl.CoolingMqtt.csproj'
    dotnet build $proj -c $Configuration --nologo -v q
    if ($LASTEXITCODE -ne 0) { throw "build failed ($LASTEXITCODE)" }
    # Start-Process does not quote array items, and these paths contain spaces.
    $argList = "-NoProfile -File `"$PSCommandPath`" -FanControlDir `"$FanControlDir`" " +
               "-ConfigDir `"$ConfigDir`" -Configuration $Configuration"
    $p = Start-Process pwsh -Verb RunAs -ArgumentList $argList -Wait -PassThru
    exit $p.ExitCode
}

$log = Join-Path $ConfigDir 'install.log'
Start-Transcript -Path $log | Out-Null
try {
    $build = Join-Path $PSScriptRoot "..\src\FanControl.CoolingMqtt\bin\$Configuration\net10.0"
    $files = @(
        (Join-Path $build 'FanControl.CoolingMqtt.dll'),
        (Join-Path $build 'MQTTnet.dll'),
        (Join-Path $ConfigDir 'FanControl.CoolingMqtt.json'),
        (Join-Path $ConfigDir 'ca.crt')
    )
    foreach ($f in $files) { if (-not (Test-Path $f)) { throw "missing $f (build first / run New-PluginConfig.ps1)" } }

    $exe = Join-Path $FanControlDir 'FanControl.exe'
    $running = Get-Process FanControl -ErrorAction SilentlyContinue
    if ($running) {
        Write-Host 'Stopping FanControl'
        $running | ForEach-Object { $_.CloseMainWindow() | Out-Null }
        if (-not $running.WaitForExit(5000)) { $running | Stop-Process -Force; Start-Sleep 1 }
    }

    $dst = Join-Path $FanControlDir 'Plugins'
    Copy-Item $files $dst -Force
    Write-Host "Copied plugin, MQTTnet, config and ca.crt to $dst"

    Write-Host 'Starting FanControl'
    Start-Process $exe -WorkingDirectory $FanControlDir
}
finally {
    Stop-Transcript | Out-Null
}
