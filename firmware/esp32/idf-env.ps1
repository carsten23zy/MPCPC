# Load the ESP-IDF environment into the current PowerShell session and cd to the firmware.
# Dot-source it:   . .\firmware\esp32\idf-env.ps1
# The "ESP-IDF" VS Code terminal profile runs this for you.

$IdfPath = 'C:\esp\esp-idf-v5.5.6'

# export.ps1 calls plain `python`. If PATH doesn't have it, ask the py launcher
# where Python 3 lives and put that folder first, so this works whatever PATH holds.
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    $exe = $null
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $exe = & py -3 -c 'import sys; print(sys.executable)' 2>$null
    }
    if (-not $exe -or -not (Test-Path $exe)) {
        Write-Error 'Python 3 not found (neither python nor the py launcher); install Python 3.'
        return
    }
    $env:Path = (Split-Path $exe) + ';' + $env:Path
}

# IDF refuses to run when it thinks it's inside MSYS/Git Bash
Remove-Item Env:MSYSTEM -ErrorAction SilentlyContinue

. "$IdfPath\export.ps1" | Out-Null
if (-not (Get-Command idf.py -ErrorAction SilentlyContinue)) {
    Write-Error "ESP-IDF export failed; see the messages above."
    return
}
Set-Location $PSScriptRoot
Write-Host "ESP-IDF $((idf.py --version) -replace 'ESP-IDF ','') ready in $PSScriptRoot" -ForegroundColor Green
Write-Host 'idf.py build | idf.py -p COM4 flash monitor  (Ctrl+] leaves the monitor)'
