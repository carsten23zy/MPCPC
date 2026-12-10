# Commissioning session (design phase 0, about 2 h)

Follow this at the rig, top to bottom. Every command runs in a terminal in the repo root with the
system Python (`python`, which has pandas, pyarrow, scipy, paho-mqtt and torch). Each test prints
its result at the end and saves it in its run folder under `data/raw/commissioning/<test>-<time>/`
(with the raw export, so `python -m commissioning.<test> analyse <folder>` reruns it offline).
Ctrl+C aborts a test cleanly: it kills its benchmark, sends its end marker and still exports.

The layout is fixed (design, Case and sensor placement): the Levoit stands at one place, aimed at
the solid front panel, oscillation off, and the 8 sensors all sit outside the case:

| Name | Place |
| --- | --- |
| `amb` | Room air, about 50 cm from the case under the desk, at the height of the side intakes (the air the PC draws; above the desk is warmer), shaded; out of the Levoit's stream and below and beside the top exhaust, never above it |
| `lev_out` | In the Levoit's stream, halfway between its blades and the front panel |
| `cpu_front`, `cpu_back` | Port (CPU) panel, outside, 1–2 cm off the mesh, near its front edge / near its back edge |
| `gpu_front`, `gpu_back` | Starboard (GPU) panel, the same |
| `top_front`, `top_back` | Top exhaust, 1–2 cm above the fans, toward the front / toward the back |

| Time | Step | FanControl |
| --- | --- | --- |
| done | Sensor offsets, closed box (7 Dec, 42 min); sensors named and mounted (8 Dec) | — |
| done | Steps 0–5 on 8 Dec: dry run PASS (`dryrun-20261208-024615`), quick power map, pilot GO (`pilot-20261208-043312`), limits set | — |
| 0:00 | 0. Pre-flight | Experiment |
| 0:05 | 1. Dry run of the whole pipeline (30 min) | Experiment |
| 0:37 | 2. Idle power map, quick (20 min) | Experiment |
| 0:57 | 3. Check the mounts (5 min) | — |
| 1:02 | 4. Pilot + peak temperatures (53 min) | **Stock** |
| 1:55 | 5. Go / no-go and commit the results | — |
| later | Sensor lag step test, in its own short session (at the end of this file) | Experiment |

## Before the session (not rig time)

- [x] Windows: pause updates for the longest period, sleep off, one power plan locked, **Turn off my
      screen: Never**, monitor at the calibrated brightness (25%, see `hub/config/tapo.toml`).
- [x] The monitor-share calibration is done (118.36 W, 2026-11-16). Redo it with
      `hub/pollers/tapo_calibrate.py` only if the monitor or its brightness changed.
- [x] HWiNFO logging and `ws_telemetry.py` running. Until 7 Dec 21:45 HWiNFO stopped writing its
      log about 10 s after each (re)start and nothing restarted it (almost no `ws/hwinfo` data on 4–6
      Dec); the "HWiNFO watchdog" task installed then restarts it within 2 min, and an hour after
      that the only gaps were 3–14 s stalls shared with `ws/nvml` while a 4.9 GB download was running.
      Keep downloads and other heavy disk use off the rig during sessions; still watch it in step 0.
- [x] Sensors named on the node (8 Dec), channel = index: 0 `amb`, 1 `lev_out`, 2 `gpu_front`,
      3 `cpu_front`, 4 `gpu_back`, 5 `cpu_back`, 6 `top_front`, 7 `top_back`. Label each board
      with its name if not done yet.
- [x] The 7 Dec offset run saved under these names in `processing/sensor_offsets.toml` (version 1,
      committed 8 Dec). Offsets −0.14 to +0.39 °C (spec ±2 °C), noise
      0.09–0.13 °C (one 0.125 °C step). The room drifted 0.55 °C during it; that cancels in the
      offsets (each is relative to the group at the same moment) apart from about 0.01 °C through
      lag differences, so no rerun.
- [x] Firmware offsets cleared (`cal clear`, 8 Dec): offsets live only in `processing/sensor_offsets.toml`.
- [x] Optional, for the clock-offset metric: add `CTRL_MQTT_PASS=<password of broker user controller>`
      to `C:\cooling\telemetry\.env` (on the hub in `~/secrets/mqtt-controller.pw`; copy it without
      printing it). Without it the dry run skips the arrival log.
- [x] `python -m pytest tests -q` passes.

## 0. Pre-flight (5 min)

Load FanControl's **Experiment** configuration. Then:

```powershell
python -m processing.export_raw --last 5m --name preflight
```

```powershell
python -m processing.quality data/raw/preflight
```

**Expect** every 1 Hz source (`sensors_array`, `ws_hwinfo`, `ws_nvml`, `power_workstation`,
`power_levoit`, `levoit_state`, `fans_state`) near 100% received and 5 s blocks complete, and
`sensors_array` with one `t_<name>` per sensor (8). **Stop** if a source is missing: fix it first.

## Sensor offsets and noise: done

Done on 7 Dec (`data/raw/commissioning/offsets-20261207-220356`); its offsets are saved (see "Before
the session"). The co-location test runs before mounting, so any difference between the boards is
the board's own offset; at their mounts they see different air, so the offset could not be
separated from the place. A redo, only if a board is replaced: bundle the 8 boards in a closed box,
20 cm or more from the ESP32, the PC and your hands, and run `python -m commissioning.sensor_offsets run`.

**Check after mounting (optional, no rig time):** with the PC and the Levoit off for an hour (e.g.
overnight), all 8 offset-corrected readings should agree within about 0.2 °C. A sensor reading
warm is picking up heat from its mount or from the ESP32.

## 1. Dry run of the whole pipeline (30 min)

FanControl on **Experiment**. Leave the PC alone: the real scheduler (`excite.py`, seed 1)
runs benchmarks and drives the fans and the Levoit for 28 min, then stops.

```powershell
python -m commissioning.dryrun run --minutes 30
```

**Expect** a per-source message count every minute (about 60 each), then the report: every 1 Hz
source ≥ 95% received and ≥ 95% complete 5 s blocks, workload blocks with scored runs, the Levoit
target following the schedule, and after the scheduler stops `stale` = 1 and all offsets 100 within
about 15 s, with fan RPM rising. **Must end with `DRY RUN PASS`.** A failure here (a silent source,
no fallback) stops the session: fix it before anything else, because data collection relies on it.

## 2. Idle power map (20 min)

FanControl on **Experiment**, PC idle, nothing else running, nobody touching the Levoit or its
remote. The Levoit is at its fixed place.

```powershell
python -m commissioning.power_map run --quick
```

**Expect** a table with the Levoit's draw per level, close to the node's own `fan cal` table in
`firmware/esp32/levoit_codes.txt` (2.8 W at level 2, 6.2 W at 6, 18.7 W at 12; `levoit_level`
equal to `level`) and the workstation change per fan offset (a few W at most,
with its standard error; RPM rising with the offset). It saves `commissioning/results/power_map.csv`
for the MPC. If time is spare at the end, the full map (all 13 levels, 9 offsets) is
`python -m commissioning.power_map run` (34 min).

## 3. Check the mounts (5 min)

The sensors are mounted at the places in the table at the top; none go inside the case. Check that
the side and top sensors sit 1–2 cm off the mesh, not touching it (the panel conducts heat from
inside), that each board's cable stays clear of the fan blades, and that each board's name matches
its place. Photograph the layout for the report.

## 4. Pilot and peak temperatures (53 min)

Load FanControl's **Stock** configuration. The Levoit is at its fixed place, aimed at the front
panel, oscillation off.

```powershell
python -m commissioning.pilot run
```

It runs with no prompts after the first, each condition after 2 min of rest at its Levoit setting
and with 4 min of load: FurMark with the Levoit off, max, off, max, off; then Cinebench off, max,
off. Alternating the Levoit, rather than moving it, gives repeats of both settings, so the
run-to-run noise is measured for off and for max.

**Expect** per condition: runs, Cinebench score or FurMark FPS, J per point or frame (both plugs),
GPU/CPU die and side-intake temperatures (mean of the four `cpu_*`/`gpu_*` sensors), and
`amb_rise`, how much the room sensor rose during the load; then the Levoit's effect against
run-to-run noise, the verdict, and the peak-temperature table with its recommendation. **Act on a
room-sensor warning**: if `amb` rose more than 0.3 °C under load it sees the PC's heat, and ambient
would become load-dependent in the model; move it further from the case and exhaust before collecting.
It saves `commissioning/results/pilot.csv` and `pilot_effects.csv`. The peak table alone:
`python -m commissioning.peak_temps analyse <pilot folder>`.

## 5. Go / no-go and commit (5 min)

**Go / no-go (design, phase 0):** if the Levoit's effect is within run-to-run noise, reframe before
collecting. The pilot prints `GO` when the Levoit moves a die or intake temperature by more than
2× the run-to-run noise, and says whether performance (score, FPS, J per unit) is also beyond noise:

- `GO` with performance beyond noise: performance is an evaluation axis.
- `GO`, performance within noise: frame results as equal performance with less actuation effort
  and energy, backed by logged clocks.
- `NO-GO`: stop and reframe before the excitation sessions.

Also required before collecting: `DRY RUN PASS` (step 1), and the CPU limit decided from the peak
check. If Stock Cinebench went to 87 °C or more, raise the CPU limit to 95 °C and T_ref to 85 °C
(move the FanControl CPU safety curve to start ramping at 92 °C in the Experiment config) before
the first excitation session; record the decision in the design doc.

Leave the Levoit and the sensors where they are for the rest of the project. Then commit the results:

```powershell
git add processing/sensor_offsets.toml commissioning/results/
```

```powershell
git commit -m "Commissioning results: sensor offsets, power map, pilot"
```

Copy the printed result tables (`*.txt` in each run folder) into the dataset notes; the run folders
themselves are under `data/raw` and go to the dataset archive, not to git.

**Outcome, 8 Dec 2026.** The first pilot (`pilot-20261208-033859`) is invalid: the Levoit was not
plugged in, so every condition was "off". Keep the folder, mark it invalid in the dataset notes, and
do not use it. The rerun (`pilot-20261208-043312`) is GO with equal performance: the Levoit lowers
the GPU by 2.2 °C and the intakes by 2.7–3.1 °C, no score or FPS changes beyond noise, and Cinebench
J per point rises (the Levoit's own 19 W). The verdict text was corrected on 8 Dec: an earlier
version counted that rise as "performance is an evaluation axis", and summed the three CPU throttle
flags (396 "s" per 4 min window; really about 198 s). Limits set from the peaks: GPU 84 °C, T_ref
78 °C, safety ramp 81→84 °C; CPU 100 °C (TjMax), T_ref 85 °C at low weight, safety ramp 92→95 °C
(design doc, Constraints).

## Sensor lag: done (finger release, 8 Dec 2026)

Done on the mounts instead of the step test below: `python -m commissioning.sensor_lag finger --sensor amb --levoit 0`
and `--sensor lev_out --levoit 6`, two releases each (`lag_finger_amb-20261208-063955`,
`lag_finger_lev_out-20261208-070017`). `lev_out` 35–48 s (40 s into `model/signals.toml`), `amb` 100–110 s;
rows in `commissioning/results/sensor_lag.csv`.

## Alternative: sensor lag step test (about 20 min)

Not part of the commissioning go/no-go; needed for the report's sensor characterisation (design,
Time-series analysis). Take one or two boards off their mounts (all are the same part, so one or
two describe all eight) and warm them for about 10 min in still air a few degrees above the room,
e.g. near the warm case top but out of the exhaust and the Levoit's stream. The Levoit stays at its
fixed place; you will hold the boards in its stream, between it and the front panel. Put them back
on their mounts afterwards and check their names against their places.

```powershell
python -m commissioning.sensor_lag run
```

At the first prompt the Levoit goes to 12; press Enter to see the sensors' readings (they should be
a few °C above the room). At the second prompt move them, in one movement, into the stream and hold
them still, pressing Enter at that moment. Hold them there for 5 min.

**Expect** one row per sensor moved (the others stay on their mounts and fit nothing useful): `tau_s` (tens of seconds for a bare board in moving air), dead time,
step size, `ok` = True. A row flagged "step only …" needed more warming: rerun it.
