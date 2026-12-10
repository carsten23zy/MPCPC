<#
.SYNOPSIS
  Stores an existing MQTT user's password on the hub in ~/secrets/mqtt-<user>.pw (mode 600).

.DESCRIPTION
  Interactive: the password is typed on the hub's terminal (not echoed) and never passes through
  the workstation's files or history. It is then checked by logging in to the broker and publishing
  an empty, non-retained message to cooling/status/<user>. Hub scripts such as e2e-fans.sh read the file,
  so the password only has to be entered once.
#>
param(
    [string]$User = 'controller',
    [string]$HubAlias = 'opz3'
)
$ErrorActionPreference = 'Stop'
if ($User -notmatch '^[a-z0-9_-]+$') { throw "invalid user name: $User" }

$remote = @'
set -e
umask 077
mkdir -p ~/secrets
f=~/secrets/mqtt-__USER__.pw
read -rsp 'MQTT password for __USER__: ' pw; echo
printf %s "$pw" > "$f"; unset pw
# An empty, non-retained message to the user's own status topic: every user may write it, so this
# checks the login even for write-only users such as workstation.
if mosquitto_pub -h 192.168.8.108 -p 8883 --cafile ~/pki/ca.crt -u __USER__ -P "$(cat "$f")" \
     -t cooling/status/__USER__ -n; then
  echo "password OK, stored in $f"
else
  rm -f "$f"; echo "login FAILED, nothing stored"; exit 1
fi
'@ -replace '__USER__', $User

ssh -t $HubAlias ($remote -replace "`r", '')
