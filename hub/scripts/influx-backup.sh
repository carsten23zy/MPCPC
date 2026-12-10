#!/usr/bin/env bash
# Nightly InfluxDB backup on the hub. Installed as /usr/local/bin/influx-backup.sh and run by
# cooling-influx-backup.timer (03:30) as user carsten, whose influx CLI config holds the admin
# token that `influx backup` needs.
#
# Writes a full backup (all buckets, metadata, tasks, tokens) to $DEST/latest. The new backup is
# built in latest.tmp and only replaces latest once it has completed, so a failed run keeps the
# previous night's copy. latest/COMPLETED holds the finish time (UTC, ISO 8601); the workstation's
# Pull-HubBackup.ps1 and the watchdog both read it.
#
# Restore (on a fresh InfluxDB with the same version): influx restore --full <dir>
set -euo pipefail

DEST=${INFLUX_BACKUP_DIR:-/var/backups/influx}
tmp="$DEST/latest.tmp"

rm -rf "$tmp"
mkdir -p "$tmp"
influx backup "$tmp" >/dev/null
date -u +%Y-%m-%dT%H:%M:%SZ > "$tmp/COMPLETED"
rm -rf "$DEST/latest"
mv "$tmp" "$DEST/latest"
echo "backup OK: $(du -sh "$DEST/latest" | cut -f1) in $DEST/latest"
