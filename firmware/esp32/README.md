# ESP32-S3 cooling node firmware

Board: ESP32-S3-DevKitC-1 v1.1 (ESP32-S3-WROOM-2, octal flash + octal PSRAM).
Framework: ESP-IDF v5.5.6, installed at `C:\esp\esp-idf-v5.5.6`.

Step 1 (this commit): learn the Levoit remote's codes with the VS1838B and send them
back through two TSAL6200 LEDs. The RMT peripheral does both, with a 38 kHz carrier
at 33 % duty on transmit.

Step 2: eight MCP9808 sensors behind a PCA9548A I2C multiplexer, with a calibration
command that matches them while they sit at one temperature.

Step 3: Wi-Fi + MQTT 5 (TLS) to the hub, and a Levoit level controller: levels 0–12 over IR,
each change confirmed by the fan's Tapo P110 power reading (see [Levoit control](#levoit-control)).

Step 4: the temperature array published to the hub at 1 Hz, with a 10-minute buffer for broker
outages (see [Publishing the temperatures](#publishing-the-temperatures)).

## Pins

| GPIO | Use | Notes |
|---|---|---|
| 4 | IR TX | to the 2N2222 base through 330 Ω |
| 5 | IR RX | VS1838B OUT (active low, idles high) |
| 5V pin | LED supply | USB VBUS, not the 3.3 V regulator |
| 6 | I2C SDA | to the PCA9548A, 4.7 kΩ pull-up to 3V3 |
| 7 | I2C SCL | to the PCA9548A, 4.7 kΩ pull-up to 3V3 |
| 15 | PCA9548A RESET | active low; 10 kΩ pull-up to 3V3 |

Avoid GPIO 35–37 (octal PSRAM on WROOM-2), 0/3/45/46 (strapping), 19/20 (USB) and 38 (on-board RGB LED).
GPIO 8/9 and 17/18 are free for a second I2C bus if one is needed later.

## Wiring

```
 5V ──┬───────────────┐
      │             TSAL6200 #1   (anode = long leg, towards 5V)
    100µF            │
      │             TSAL6200 #2
 GND ─┘              │
                    15 Ω  1/4 W
                     │
                     C
 GPIO4 ── 330 Ω ──── B   2N2222 (P2N2222A, TO-92: flat face towards you, legs down = E B C)
                     E
                     │
 GND ────────────────┘

 VS1838B (dome facing you, legs down):  1 OUT → GPIO5   2 GND → GND   3 VCC → 3V3
 (optional: 100 Ω in series with VCC and 10 µF across VCC–GND for a cleaner supply)
```

Current: (5 V − 2 × 1.4 V − 0.2 V) / 15 Ω ≈ 130 mA peak per pulse. The TSAL6200 is rated
200 mA peak at ≤ 50 % duty and 100 µs pulses; the 38 kHz carrier gives 8.7 µs pulses at
33 % duty, so this is well inside the rating. Base drive is about 8 mA, a forced beta near 16,
enough to saturate the transistor at 130 mA. Check the TSAL6200 polarity (long leg is the
anode, flat on the rim is the cathode) and check your transistor's pinout against its
datasheet, as some 2N2222 TO-92 parts use a different order.

Keep the receiver out of the LEDs' direct line; the firmware also ignores what it hears
for 30 ms after each transmission.

## Build and flash

Plug the board's **USB** connector (the one labelled USB, not UART) into the PC. It shows up as a COM port.

In VS Code, open a terminal with the **ESP-IDF** profile (the `+` dropdown in the terminal
panel); it loads the environment and changes to this folder. Elsewhere, dot-source
`idf-env.ps1`, which also finds Python through the `py` launcher if `python` isn't on PATH:

```powershell
. .\firmware\esp32\idf-env.ps1
idf.py set-target esp32s3     # first time only
idf.py build
idf.py -p COM4 flash monitor  # Ctrl+] to leave the monitor
```

The board shows up as COM4 (USB-Serial/JTAG, VID 303A PID 1001). Once this firmware is on it,
flashing resets the chip by itself. The factory demo firmware used its own USB stack (it showed
up as COM3, PID 4001), so the first flash needed download mode by hand: hold BOOT, tap RST, wait a
second, release BOOT. If the boot log shows `boot:0x21 DOWNLOAD`, GPIO0 is still being held low.

Run the monitor in Windows Terminal (VS Code's terminal works too); a plain console host
disables line editing at the `node>` prompt.

## Console

At the `node>` prompt (`help` lists everything):

| Command | What it does |
|---|---|
| `test` | blink the IR LEDs for 1 s; watch through a phone camera (front cameras often lack an IR filter) |
| `learn <name>` | wait 15 s for a remote button and store the frame in NVS under `<name>` (≤ 15 chars) |
| `send <name> [repeats]` | transmit a stored code |
| `nec <addr> <cmd> [repeats]` | transmit an NEC code, e.g. `nec 0x00 0x45` |
| `raw <m,s,m,...> [repeats]` | transmit raw mark/space durations in µs |
| `save <name> <m,s,...>` | store raw durations as a code (restore from a `dump`) |
| `list` / `dump` / `del <name>` | list, print for backup, or delete stored codes |
| `rx on\|off` | print every frame the receiver sees (on by default) |

Everything received is printed as `RX NEC addr=… cmd=…` when it decodes as NEC, followed by
its raw durations in the same format `raw` and `save` accept.

### Temperature array

| Command | What it does |
|---|---|
| `scan` | list every I2C address that answers, per mux channel, and rebuild the sensor list |
| `i2cget <ch\|-1> <addr> <reg> [len]` | raw register read for diagnosis (`-1` = no mux channel) |
| `temps [count] [raw]` | read every sensor once a second; calibrated unless `raw`; last column is the spread |
| `cal [seconds] [dry]` | calibrate (default 300 s); `dry` prints the result without saving |
| `cal show` / `cal clear` | print or delete the saved offsets |
| `tname` / `tname <i> <name>` / `tname <i> -` | list, set or remove a sensor's location name (index from `scan`) |
| `pub` | publishing status: backlog, sent, dropped, seconds without a clock, field names |

The firmware finds sensors on every mux channel (mux at 0x70, A0–A2 to GND): MCP9808s at
0x18–0x1F, checked by their IDs, and LM75-family parts (LM75A/B, PCT2075, ...) at 0x48–0x4F,
checked by a plausible, repeatable temperature read. Any channel and address mix works.
The current boards are LM75-type at 0x48 (0.125 °C steps, ±2 °C max absolute error, which is
why calibration matters). Detection uses real register reads rather than `i2c_master_probe`,
which gave phantom ACKs at random addresses on this bus. Give every sensor
its own address (A2 A1 A0 straps: ch n → base + n) anyway: offsets are stored by channel and
address, and a sensor with a unique address keeps its offset if it is re-plugged on another
channel. The bus runs at 50 kHz with 0.0625 °C resolution (250 ms conversions).

## Calibrating the temperature array

The calibration is a one-point offset match: each sensor gets the offset that moves its mean
onto the median of all the sensor means. That removes sensor-to-sensor differences, which is
what the model's temperature differences rely on; the absolute level stays as good as the
median sensor (MCP9808: ±0.25 °C typical, ±0.5 °C max; LM75B: ±2 °C max).

1. Bundle the sensors together, boards touching or a few mm apart, in a box or under a cloth
   so there is no draught. Keep them 20 cm or more from the ESP32, the PC and your hands.
2. Power up and wait 10–15 minutes for everything to settle. `temps 30` should show a
   steady spread.
3. `cal` (5 minutes). It prints each sensor's mean, standard deviation and offset, and warns
   if a sensor dropped reads, is noisy, needs an offset beyond its spec (±0.5 °C MCP9808, ±2 °C LM75), or the room
   temperature drifted during the run (rerun later in that case).
4. Check: `temps 30`. With LM75 parts, single 1 s readings still spread 0.15–0.35 °C (0.125 °C steps
   plus about 0.08 °C noise per sensor); that averages down in the 5 s blocks. MCP9808s get
   to about 0.1 °C.
5. Copy the `cal show` output into the dataset notes so the offsets are in git.

An offset beyond spec usually means that sensor sat somewhere warmer (near the ESP32 or a
hand) rather than a bad part: move it and rerun before blaming the sensor.

## Publishing the temperatures

Once SNTP has set the clock, the node reads every sensor on each whole second and publishes the
calibrated values (QoS 1, not retained). It starts by itself at boot, with no console command.

| Topic | Rate | Payload |
|---|---|---|
| `cooling/sensors/array` | 1 Hz | `{"ts", "seq", "n", "ok", "t_<key>": °C, ...}`: `n` sensors in the list, `ok` read this second; a failed sensor's field is left out (no NaN in JSON) |
| `cooling/sensors/meta` | every 60 s, and at once after a `scan`, `cal` or `tname` | `{"ts", "seq", "n", "backlog", "dropped", "no_clock", "off_<key>", "ch_<key>", "addr_<key>", ...}`: the offset applied to each calibrated sensor and where it sits on the bus |

Telegraf stores both as measurement `sensors`, devices `array` and `meta`. The raw reading is
`t_<key> − off_<key>`, so the data can be recalibrated later.

`<key>` is the sensor's location name. Name the sensors before collection starts, since renaming one
mid-run changes its field name in the database. Names are kept in NVS by channel and address, the same
way as the offsets. A sensor without a name is published as `c<ch>_<addr hex>`, for example `t_c3_48`.
The names used, from the design doc's sensor map (all eight sensors sit outside the case):

| # | Location | Name |
|---|---|---|
| 1 | Room air, about 50 cm from the case, shaded | `amb` |
| 2 | Levoit stream, between its blades and the front panel | `lev_out` |
| 3 / 4 | Port (CPU) panel, outside, near the front / back edge | `cpu_front` / `cpu_back` |
| 5 / 6 | Starboard (GPU) panel, outside, near the front / back edge | `gpu_front` / `gpu_back` |
| 7 / 8 | Above the top exhaust, toward the front / back | `top_front` / `top_back` |

```
node> scan              # note each sensor's index
node> tname 0 amb
node> tname             # shows the MQTT field each sensor will get
```

**Outages.** Samples go into a 600 s ring buffer, about 34 KB of RAM. When the broker is back, the
backlog is sent oldest first, 40 messages a second on top of the live one, with each sample's original
`ts` and `seq`. A gap shorter than 10 minutes therefore leaves no hole in InfluxDB. Longer outages
overwrite the oldest samples, which are counted in `dropped`. Seconds before the first SNTP sync are
not recorded at all (`no_clock`), because they cannot be given a true timestamp. Check `pub` on the
console, or `backlog`/`dropped` in `meta`.

## Learning the Levoit

1. `rx on`, press each remote button, and note whether it decodes as NEC.
2. Store each one: `learn power`, `learn speed_up`, `learn speed_down`, `learn osc`, `learn mode`, ...
3. Check each by sending it with the remote out of the way: `send power`.
4. `dump` and paste the output into `levoit_codes.txt` here so the codes are kept in git.

The design wants absolute levels 0–12, but most fan remotes only have up/down. If so, the
level controller will reach a level from a known state (power on → known default level,
then N × speed-up), and the Levoit's metered plug confirms it.

## Network setup

The node joins Wi-Fi and connects to Mosquitto on the hub as user `esp32` (MQTT 5, TLS on
`mqtts://192.168.8.108:8883`, last will `cooling/status/esp32` = `offline`, retained).
Credentials are typed at the console once and kept in NVS, so they never enter git:

```
node> wifi "<ssid>" <wifi password>
node> mqtt pass <esp32 broker password>
node> net                      # wifi up, mqtt up, time synced?
```

The broker certificate is checked against the project CA, which is built into the firmware from
`main/ca.crt` (ignored by git; the build stops with a message if it is missing):

```powershell
scp opz3:pki/ca.crt firmware/esp32/main/ca.crt
```

`mqtt uri <uri>` changes the broker address. If the TLS handshake fails on the name check, `mqtt cn hub.local`
checks against the certificate's DNS name instead (`mqtt cn skip` turns the name check off; avoid it).
The clock comes from SNTP (hub first, then `pool.ntp.org`); state messages are only published once
it is set, so `ts` is always real.

After pulling this change, delete the generated `sdkconfig` once (or run `idf.py fullclean`) so the
new defaults in `sdkconfig.defaults` (MQTT 5, two SNTP servers) take effect.

## Levoit control

The Levoit's remote only has power, speed up and speed down (NEC address `0x05`, commands
`0x01`/`0x04`/`0x06`; the real remote sends exactly these). Measured on 2026-12-02 (`fan test all`):

- **The speed stops at the ends.** Up from 12 stays at 12 and down from 1 stays at 1; it does not wrap.
- **It resumes the last level** when switched on (off at 4, back at 4; off at 9, back at 9).
- **The display sleeps 3–4 s after a press, and a running fan then swallows the first press of
  any button**, power included: a lone power press does not switch a running fan off, but two do.
  Waking with a different button does not work for power (down + power fails). An off fan acts
  on the first power press.
- **After a big jump the motor ramps for longer than 8 s**, and power read while approaching a level from
  below is 0.3–0.7 W lower than from above (still well inside half the gap to the next level).

Counting presses alone would therefore drift, so the controller closes the loop on power:

1. Read the settled P110 power (`cooling/power/levoit`, published by the hub's Tapo poller),
   and look it up in the per-level power table made by `fan cal`.
2. Press the shortest way to the target (up or down; power to switch on or off). If the fan is
   running and more than `wake_idle` s have passed since the last press, the same button goes
   out once more first, to wake the display.
3. Wait `settle` ms, then keep reading 3 s windows until two agree within 0.15 W (the motor has
   stopped ramping), and repeat until the measured level is the target (8 rounds at most, then
   `fault` and a retry 30 s later).

A level change takes 18–40 s end to end, almost all of it waiting for the reading to settle; the
fan itself reacts within a few seconds. The `level` in the state only changes once it is confirmed.

While idle it keeps comparing power with the level it set; if they disagree for 4 s it re-drives
(`corrections` counts these). A press on the real remote (heard by the VS1838B) hands the fan to
the person: the controller stops enforcing until the next command (`manual`=1). At boot nothing is
pressed until a command arrives.

The hub ACL lets `esp32` read `cooling/power/levoit` (added 2026-12-02; backup
`/etc/mosquitto/acl.bak-20261202-204018`).

**MQTT**

| Topic | Dir | Payload |
|---|---|---|
| `cooling/levoit/cmd` | in, QoS 1 | `{"ts", "seq", "mode", "level"}`; `level` 0 = off, 1–12, −1 = release to manual. Dropped if `ts` is more than 15 s from the node's clock |
| `cooling/power/levoit` | in | the hub poller's `{"ts", "seq", "p_w", ...}` |
| `cooling/levoit/state` | out, 1 Hz, QoS 1 | `{"ts", "seq", "level", "target", "verified", "fault", "busy", "manual", "p_w", "power_ok", "match_err_w", "ir_tx", "remote", "corrections", "cmd_seq", "mode"}` |

`level` is the level measured from power (−1 unknown), `verified` is 1 once the last command was
confirmed, and `mode` repeats the sender's mode. Use `level`, not the command, as the model input.

Send a level from the hub, for example:

```bash
mosquitto_pub -h 127.0.0.1 -u controller -P "$(cat ~/secrets/mqtt-controller.pw)" -V mqttv5 -D publish message-expiry-interval 15   -t cooling/levoit/cmd -m "{\"ts\":$(date +%s),\"seq\":1,\"mode\":\"manual\",\"level\":6}"
```

**Console**

| Command | What it does |
|---|---|
| `fan` | status: measured level, target, power, table settings |
| `fan <0-12>` / `fan off` | set a target and wait for it to be confirmed (up to 2 min) |
| `fan release` | stop enforcing (manual) |
| `fan read` / `fan watch [s]` | one settled power reading / live power with the level it maps to |
| `fan press power\|up\|down [n]` | raw presses (switches to manual), then a reading |
| `fan cal [dry]` | build the power table (about 5 min) |
| `fan test wrap\|resume\|wake\|steps\|all` | behaviour tests, below |
| `fan table [clear]` | print or delete the table |
| `fan set settle\|window\|wake\|wake_idle\|wraps <v>` | tune timing (ms) and behaviour flags |

**Calibrating** (`fan cal`): keep the remote away and don't touch the fan. It finds the off draw
and switches the fan on, waits for the start-up overshoot to settle, then presses up one at a
time. The first press comes after 12 s idle: if it does nothing, every later step sends a wake press first. A level only counts when the power moves by more
than the larger of 0.25 W and 3× the reading noise, so a swallowed press does not create a fake level. A drop in power means
the speed wrapped (12 → 1) and gives level 1. If the power instead stops rising, the fan stops at 12 and the
table is read on the way down. It prints the table with the gaps between levels and warns if
two levels are closer than 3× the noise.

**Tests** (each needs the table and prints a `RESULT` line):

| Test | What it checks | Saves |
|---|---|---|
| `wrap` | up from 12 and down from 1 | `wraps` |
| `resume` | switch off at level 4 and at 9, wait 10 s, switch on: does it come back at 4/9 or a fixed level? | — |
| `wake` | 1, 2, 3, 4, 6 and 8 s after a press, is one up press acted on or swallowed? | `wake`, `wake_idle` |
| `steps` | drives 3, 11, 1, 12, 6, 0, 7, 2, 0 end to end and times each | — |

Run `fan cal` then `fan test all` (about 20 min) after moving the fan or the IR LEDs, and copy
the table and the `RESULT` lines into `levoit_codes.txt` so they are in git. The results from
2026-12-02 are there: `steps` reached and verified 9/9 targets, each in one round of presses.
