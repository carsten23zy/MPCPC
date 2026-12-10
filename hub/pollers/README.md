# Hub pollers

## Tapo P110 power poller

Two Tapo P110 plugs are polled once a second over the LAN and republished to MQTT by
[`tapo_poller.py`](tapo_poller.py). It runs on the hub as the `cooling-tapo` systemd unit.

| Plug | IP (fixed) | What is plugged in | Topic |
| --- | --- | --- | --- |
| `workstation` | 192.168.8.107 | PC **and** monitor | `cooling/power/workstation` |
| `levoit` | 192.168.8.109 | Levoit tower fan | `cooling/power/levoit` |

The IPs are set in [`hub/config/tapo.toml`](../config/tapo.toml). Check the name-to-IP mapping with
`--identify` (below) and give both plugs a DHCP reservation on the router.

**Payloads** (QoS 1, not retained; `ts` is when the reading was taken, `seq` counts per plug)

```json
{"ts": 1794823800.0, "seq": 812, "p_plug_w": 182.345, "p_monitor_w": 24.5, "p_w": 157.845, "e_today_wh": 950}
{"ts": 1794823800.0, "seq": 812, "p_w": 23.456, "e_today_wh": 120}
```

- `p_w` is always the device's own power. For the workstation it is `p_plug_w − p_monitor_w`,
  floored at 0. This is the wall power the model and MPC use.
- `p_plug_w` is the raw reading and `p_monitor_w` is the constant that was subtracted, so the
  monitor can be recalibrated later and the PC power recomputed from the stored data.
- `e_today_wh` is the plug's own daily energy counter (it resets at midnight), useful as a
  cross-check on integrated `p_w`.
- `cooling/status/tapo` is `online` / `offline` (retained, last will).

Telegraf already subscribes to `cooling/power/#`, so the readings go into InfluxDB as measurement
`power`, with tag `device` set to `workstation` or `levoit`.

### Monitor subtraction

The monitor isn't part of the thermal system, so its draw is removed as a constant measured once
with [`tapo_calibrate.py`](tapo_calibrate.py). With the PC idle, the script records the plug with the monitor
on and then off (in standby from its own power button) over several cycles. It reports the mean
paired difference: pairing cancels slow drift in the idle PC's draw.

A constant only holds if the monitor's draw is steady, so during collection:

- Keep the brightness at the value used for calibration (an LCD backlight then draws almost
  the same whatever is on screen; an OLED does not, so recalibrate with typical content if yours is OLED).
- Set Windows **Turn off my screen** to *Never*. While the screen sleeps, `p_w` reads
  low by about `monitor.w`. The raw `p_plug_w` is still correct.
- Recalibrate if the monitor settings change, and commit the new value with its `calibrated` note.

## Setup on the hub

Already done: the files are in `/opt/cooling`, the MQTT user `tapo` has a new password in
`/opt/cooling/.env` (`TAPO_MQTT_PASS`), and the unit file is installed (not enabled yet).

1. In the Tapo app, enable **Me → Tapo Lab → Third-Party Compatibility**. Recent firmware refuses
   the local API without it.
2. Add the Tapo account to `/opt/cooling/.env` on the hub. Type it in yourself, without echoing it
   or saving it in shell history:

   ```bash
   ssh -t opz3 'read -rp "Tapo email: " u; read -rsp "Tapo password: " p; echo; printf "TAPO_USERNAME=%s\nTAPO_PASSWORD=%s\n" "$u" "$p" >> /opt/cooling/.env; chmod 600 /opt/cooling/.env'
   ```

3. Check which plug is which (the PC draws far more than the Levoit):

   ```bash
   ssh opz3 'cd /opt/cooling && set -a && . ./.env && set +a && .venv/bin/python hub/pollers/tapo_poller.py --identify'
   ```

4. Start it: `ssh opz3 'sudo systemctl enable --now cooling-tapo && journalctl -u cooling-tapo -n 20 --no-pager'`
5. Calibrate the monitor (interactive; instructions at the top of `tapo_calibrate.py`), put `w`
   and `calibrated` in `hub/config/tapo.toml`, copy it to the hub and run `sudo systemctl restart cooling-tapo`.

## Weather and carbon poller

[`ext_poller.py`](ext_poller.py) fetches two free, keyless APIs every 5 min and publishes them as
MQTT user `apis`. It runs on the hub as the `cooling-ext` systemd unit; settings are in
[`hub/config/ext.toml`](../config/ext.toml).

| Topic | Source | Fields |
| --- | --- | --- |
| `cooling/ext/weather` | [Open-Meteo](https://open-meteo.com) current conditions at 51.50, −0.17 (Imperial College London, South Kensington), 15 min resolution | `t_out_c`, `rh_out_pct`, `dew_point_c`, `p_msl_hpa`, `cloud_pct`, `wind_kmh`, `solar_w_m2`, `is_day` |
| `cooling/ext/carbon` | [NESO Carbon Intensity API](https://carbonintensity.org.uk) (GB), half-hour slots | national `ci_forecast`, `ci_actual`, `ci_index` (0 very low … 4 very high); London `ci_region_forecast`, `ci_region_index`, `gen_<fuel>_pct` |

- `ts` is the time the data refers to (Open-Meteo's `current.time`, or the start of the carbon
  slot), not the fetch time. Polls inside one slot overwrite the same InfluxDB point.
- The national `actual` is published after its slot has started, so each poll re-fetches the last
  3 h of slots (`history_h`) and the actuals fill in. Regional data is forecast only, for the
  current slot.
- Carbon intensity is in gCO₂/kWh. Neither topic is a model input (ambient comes from the room
  sensor): weather is context for the report, carbon is c_k for the carbon-aware variant.
- A failing API is logged once per outage and skipped; the watchdog alerts if a topic is silent
  for 20 min. `cooling/status/apis` is `online` / `offline` (retained, last will).
- To change the location, edit `[weather]` and `region_id` in the config (regions 1–17 are
  listed in the API docs; 0 = national only), copy it to the hub and restart `cooling-ext`.

Check what it would publish without publishing:

```bash
ssh opz3 'cd /opt/cooling && .venv/bin/python hub/pollers/ext_poller.py --once'
```

## Tests

```bash
python -m unittest discover -s tests
```
