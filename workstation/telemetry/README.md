# Workstation telemetry

HWiNFO logs every sensor to CSV at 1 Hz. [`ws_telemetry.py`](ws_telemetry.py) tails the CSV and also reads the GPU through NVML, then publishes both to the hub over MQTT. The full CSV stays on the workstation as the raw archive; only the fields named in [`workstation/config/telemetry.toml`](../config/telemetry.toml) go to InfluxDB.

| Source | How | Topic |
| --- | --- | --- |
| HWiNFO Pro 8.54 | CSV log started with `-l<file>`, 1 s poll (`SensorInterval=1000` in `HWiNFO64.INI`), one row per poll, flushed every row | `cooling/ws/hwinfo` |
| NVML (`nvidia-ml-py`) | Read every second, on wall-clock seconds | `cooling/ws/nvml` |

Both go out QoS 1, not retained, as MQTT user `workstation` over TLS on 8883. `cooling/status/workstation` carries `online`/`offline` (retained; the last will is `offline`). Telegraf already subscribes to `cooling/ws/#`, so the data lands as measurement `ws` with `device` set to `hwinfo` or `nvml`.

## Payloads

`cooling/ws/hwinfo`, one message per CSV row. `ts` is the row's own timestamp (HWiNFO writes local time, which is converted to Unix time), so each reading is stamped when HWiNFO polled the sensors, not when the line was read:

```json
{"ts": 1796258892.154, "seq": 1, "t_cpu_pkg": 67, "p_cpu_pkg_w": 57.406, "clk_cpu_eff_mhz": 894,
 "thr_cpu_pkg_thermal": 0, "rpm_chassis": 1212, "t_gpu_hotspot": 45, "lim_gpu_power": 0, "fps_avg": 32.8, ...}
```

There are 40 fields: CPU temperatures, power, clocks and throttle flags; board, VRM, PCH, DIMM and SSD temperatures; the chassis, CPU-cooler and GPU fan speeds; GPU temperature, hot spot, memory junction and performance limiters; and PresentMon frame rate. HWiNFO's Yes/No sensors become 1/0, and an empty cell leaves its field out of the message.

`cooling/ws/nvml`:

```json
{"ts": 1796258892.01, "seq": 1, "p_gpu_w": 51.102, "e_gpu_j": 2065983.204, "p_gpu_limit_w": 450.0,
 "t_gpu": 36, "clk_gpu_mhz": 210, "clk_sm_mhz": 210, "clk_mem_mhz": 10501, "util_gpu": 1,
 "util_gpu_mem": 0, "duty_gpu_fan": 33, "pstate": 0, "thr_mask": 1, "thr_idle": 1, "thr_sw_power": 0,
 "thr_hw_slowdown": 0, "thr_sw_thermal": 0, "thr_hw_thermal": 0, "thr_hw_power_brake": 0, ...}
```

`e_gpu_j` is NVML's energy counter since the driver loaded, which is useful for checking the integral of `p_gpu_w`. `thr_mask` is the raw clock-event reason bitmask, and each `thr_*` field is one bit of it. These feed the evaluation's throttling metric.

### Choosing columns

HWiNFO repeats some column names. For example, `CPU Package [°C]` appears three times: CPU DTS, CPU enhanced, and the motherboard's reading. `"Name#n"` selects the n-th column with that name, and a plain `"Name"` selects the first. To change the field list, edit `[hwinfo.fields]` and run

```powershell
C:\cooling\telemetry\.venv\Scripts\python.exe workstation\telemetry\ws_telemetry.py --check
```

This prints the newest log, any field whose column is missing, and the payload the last row would produce. The publisher logs a warning for each missing column and leaves that field out. `tests/test_hwinfo_core.py` checks the committed config against a real header in `tests/data/hwinfo_sample.csv`. If HWiNFO's sensors or layout change, refresh that sample (the header plus two rows of a new log).

## Logging and rotation

[`scripts/Start-HwinfoLogging.ps1`](scripts/Start-HwinfoLogging.ps1) closes any running HWiNFO and starts it again, logging to `C:\cooling\telemetry\hwinfo-logs\hwinfo-<yyyyMMdd-HHmmss>.csv`. It runs at logon and daily at 04:00, so each file covers about a day (roughly 2.4 kB per row, about 200 MB per day), as the design doc's risk table asks. The publisher follows the newest file by creation time. At startup it skips rows already in the file, because the CSV is the archive. A file that appears later is read from its first row, after the old file has been finished. When HWiNFO closes a log it appends a repeated header and a row of sensor-group names; lines that do not start with a date are skipped. If no row arrives for `stale_s` (10 s), the publisher logs a warning and logs again when rows return.

The daily restart leaves a gap of a few seconds in `cooling/ws/hwinfo`. NVML keeps running through it. `-KeepDays n` on the install script deletes logs older than n days. By default every log is kept, so copy them off with the nightly backup before the disk fills.

## Setup

1. Store the `workstation` broker password on the hub, typing it once at the hub's prompt:

   ```powershell
   .\workstation\fancontrol-plugin\scripts\Set-HubMqttPassword.ps1 -User workstation
   ```

2. Create the venv, `ca.crt` and `.env` (holding `WS_MQTT_PASS`, readable only by you) in `C:\cooling\telemetry`. This folder is outside the repo and outside OneDrive:

   ```powershell
   .\workstation\telemetry\scripts\New-TelemetryConfig.ps1
   ```

3. Register and start the two scheduled tasks (asks for admin once). Logs go to `C:\cooling\telemetry\ws_telemetry.log` and `install.log`:

   ```powershell
   .\workstation\telemetry\scripts\Install-Telemetry.ps1
   ```

   | Task | Triggers | Runs |
   | --- | --- | --- |
   | `\Cooling\HWiNFO logging` | logon, daily 04:00 | `Start-HwinfoLogging.ps1`, with highest privileges (HWiNFO needs admin; the task avoids the UAC prompt) |
   | `\Cooling\Telemetry publisher` | logon + 30 s | `pythonw ws_telemetry.py --log-file ...`, unelevated |

   The publisher runs straight from the repo, so `git pull` followed by restarting the task (`Stop-ScheduledTask` / `Start-ScheduledTask -TaskPath '\Cooling\' -TaskName 'Telemetry publisher'`) deploys a change.

4. Check end to end on the hub:

   ```bash
   influx query 'from(bucket:"raw") |> range(start:-1m) |> filter(fn:(r) => r._measurement == "ws") |> group(columns:["device"]) |> count()'
   ```

   With both sources running, each device shows about 60 points per field.

Without MQTT, `--dry-run` prints the payloads instead of publishing them.

## Notes

- Keep the Windows date format unchanged during collection. HWiNFO writes the date in the locale's short format (`3.12.2026` here), and `date_format` in the config must match it.
- `ts` comes from local time through `time.mktime`. During the hour repeated when the clocks go back in October, timestamps are ambiguous. Leave that hour out of any analysis.
- HWiNFO's own GPU readings (`p_gpu_w`, `t_gpu`, `clk_gpu_mhz` in `hwinfo`) duplicate NVML's. NVML is the source for the model; the HWiNFO copies are only a cross-check.

## Tests

```bash
python -m unittest discover -s tests
```
