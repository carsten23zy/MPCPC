#!/usr/bin/env bash
# End-to-end check of the FanControl plugin (the hard gate): steps each fan's offset in turn,
# then checks clamping, that a malformed command is ignored and the stale fallback, printing
# PASS/FAIL per check (exit 1 on any failure). Run it ON THE HUB, with the plugin in FanControl:
#
#   ssh opz3 'bash -s' < workstation/fancontrol-plugin/scripts/e2e-fans.sh
#
# It publishes as a user allowed to write cooling/fans/cmd and read cooling/fans/state, which is
# `controller` (see docs/Hub setup). The password is read from ~/secrets/mqtt-controller.pw
# (create it with mode 600; never print it), or MQTT_PASS if set. Watch the fan RPMs in
# FanControl at the same time: each fan should rise for its own step only.
set -euo pipefail

HOST=${HOST:-192.168.8.108}
PORT=${PORT:-8883}
CAFILE=${CAFILE:-$HOME/pki/ca.crt}
USER_NAME=${USER_NAME:-controller}
PW_FILE=${PW_FILE:-$HOME/secrets/mqtt-$USER_NAME.pw}
STEP=${STEP:-30}        # offset in points for each step
HOLD=${HOLD:-40}        # seconds per step
FALLBACK=${FALLBACK:-100}  # plugin's fallbackOffset: what every fan gets once stale
if [[ -z "${MQTT_PASS:-}" ]]; then
  [[ -r "$PW_FILE" ]] || { echo "no password: set MQTT_PASS or create $PW_FILE" >&2; exit 1; }
  MQTT_PASS=$(<"$PW_FILE")
fi

common=(-h "$HOST" -p "$PORT" --cafile "$CAFILE" -u "$USER_NAME" -P "$MQTT_PASS" -V mqttv5)
seq=0

seq=0
fails=0
log=$(mktemp)

send() {  # send <chassis> <cpu> <gpu>
  seq=$((seq + 1))
  mosquitto_pub "${common[@]}" -i "e2e-pub-$$" -q 1 -D publish message-expiry-interval 15 \
    -t cooling/fans/cmd \
    -m "{\"ts\":$(date +%s.%3N),\"seq\":$seq,\"mode\":\"test\",\"chassis\":$1,\"cpu\":$2,\"gpu\":$3}"
}

hold() {  # hold <seconds> <chassis> <cpu> <gpu>: refresh every 5 s, as a controller would
  local end=$((SECONDS + $1))
  while ((SECONDS < end)); do send "$2" "$3" "$4"; sleep 5; done
}

check() {  # check <label> <chassis> <cpu> <gpu> <stale> <seq>: test the latest state message
  local s; s=$(tail -n 1 "$log")
  if jq -e --argjson c "$2" --argjson p "$3" --argjson g "$4" --argjson st "$5" --argjson q "$6" \
       '.chassis == $c and .cpu == $p and .gpu == $g and .stale == $st and .seq == $q' <<<"$s" >/dev/null 2>&1
  then echo "PASS $1: $s"
  else echo "FAIL $1 (want chassis=$2 cpu=$3 gpu=$4 stale=$5 seq=$6): ${s:-no state received}"; fails=$((fails + 1))
  fi
}

status=$(mosquitto_sub "${common[@]}" -i "e2e-st-$$" -t cooling/status/fancontrol -C 1 -W 3 2>/dev/null || true)
if [[ "$status" == online ]]; then echo "PASS plugin status: online"
else echo "FAIL plugin status: '${status:-none}' (is FanControl running with the plugin?)"; fails=$((fails + 1)); fi

mosquitto_sub "${common[@]}" -i "e2e-sub-$$" -t cooling/fans/state > "$log" &
sub=$!
trap 'kill $sub 2>/dev/null; send 0 0 0; rm -f "$log"' EXIT
sleep 2

echo "== chassis +$STEP"; hold "$HOLD" "$STEP" 0 0;  check "chassis step" "$STEP" 0 0 0 "$seq"
echo "== cpu +$STEP";     hold "$HOLD" 0 "$STEP" 0;  check "cpu step" 0 "$STEP" 0 0 "$seq"
echo "== gpu +$STEP";     hold "$HOLD" 0 0 "$STEP";  check "gpu step" 0 0 "$STEP" 0 "$seq"
echo "== clamp 150/-20/50"; hold 10 150 -20 50;     check "clamp" 100 0 50 0 "$seq"
echo "== malformed command"
mosquitto_pub "${common[@]}" -i "e2e-pub-$$" -q 1 -t cooling/fans/cmd -m '{"chassis":"oops"}'
sleep 3;                                            check "malformed ignored" 100 0 50 0 "$seq"
echo "== silence after one command"
send 20 20 20; sleep 3;                             check "single command" 20 20 20 0 "$seq"
sleep 15;                                           check "stale after 15 s" "$FALLBACK" "$FALLBACK" "$FALLBACK" 1 "$seq"

echo "== $([[ $fails -eq 0 ]] && echo 'ALL PASSED' || echo "$fails FAILED")"
exit $((fails > 0))
