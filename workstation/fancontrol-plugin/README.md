# FanControl plugin: Cooling MQTT

A [FanControl](https://getfancontrol.com) v284 plugin that receives the controller's fan-duty offsets over MQTT and exposes them as three temperature sensors, so FanControl can add them onto each fan's flat floor curve.

- Subscribes to `cooling/fans/cmd` on the hub (MQTT 5, TLS on 8883, user `fancontrol`, server certificate checked against the project CA).
- Exposes the sensors **Offset Chassis**, **Offset CPU** and **Offset GPU** (IDs `CoolingMqtt/offset/chassis|cpu|gpu`). Their value is the offset in points, 0–100.
- Publishes the offsets it actually applies on `cooling/fans/state` at 1 Hz (QoS 1, not retained), plus retained `online`/`offline` on `cooling/status/fancontrol` (the last will is `offline`).

## Behaviour

Command, one message for all three fans:

```json
{"ts": 1792805616, "seq": 42, "mode": "excitation", "chassis": 20, "cpu": 0, "gpu": 40}
```

- `ts` (Unix s, set at the source), `seq` (integer) and the three offsets are required numbers; `mode` is an optional string. Anything else is a malformed message: it is ignored, logged, and does not count as a command.
- Each offset is clamped to 0–100, and every clamp is logged. Offsets are never negative, so no fan can go below its floor.
- **Stale rule:** all offsets are `fallbackOffset` (default 100, full cooling) when the last command's `ts` is more than `staleSeconds` (15 s) away from now (old, or in the future because of a bad clock), when no valid command has arrived for 15 s, when the plugin is disconnected, and at startup until the first command. The floor alone is not safe under load, so a dead controller or broker means full cooling, never the floor. It is loud on purpose: a failed run is obvious.
- The network runs on background tasks. FanControl's `Update()` only reads in-memory state, so a slow or dead broker never stalls fan control. Reconnects back off from 1 s to 30 s.

State, published every second:

```json
{"ts": 1792805617.004, "seq": 42, "chassis": 20, "cpu": 0, "gpu": 40, "age": 1.004, "stale": 0}
```

`seq` is the last accepted command's seq (-1 before the first), `age` is seconds since that command's `ts` (-1 before the first), `stale` is 1 when the offsets have fallen back to `fallbackOffset`. All fields are numeric, so Telegraf keeps them all (measurement `fans`, device `state`).

## Layout

| Path | What |
| --- | --- |
| `src/FanControl.CoolingMqtt/OffsetCore.cs` | Parse, clamp and stale rule. No FanControl or network dependency |
| `src/FanControl.CoolingMqtt/MqttLink.cs` | MQTTnet client: TLS, reconnect, subscribe, 1 Hz state publish |
| `src/FanControl.CoolingMqtt/CoolingMqttPlugin.cs` | `IPlugin2` entry point and the three sensors |
| `src/FanControl.CoolingMqtt/PluginConfig.cs` | Config file model |
| `tests/FanControl.CoolingMqtt.Tests/` | xUnit tests for `OffsetCore` |
| `FanControl.CoolingMqtt.example.json` | Config template (placeholder password) |
| `scripts/New-PluginConfig.ps1` | Writes the real config and `ca.crt`, password pulled from the hub |
| `scripts/Install-Plugin.ps1` | Copies plugin + config into FanControl and restarts it (UAC prompt) |
| `scripts/Set-HubMqttPassword.ps1` | Stores an MQTT user's password on the hub in `~/secrets/` (typed once, checked) |
| `scripts/e2e-fans.sh` | End-to-end check, run on the hub |

## Build and test

Needs the .NET 10 SDK and FanControl installed (the build references `C:\Program Files (x86)\FanControl\FanControl.Plugins.dll`; pass `-p:FanControlDir=...` if it lives elsewhere). It is not copied to the output.

```bash
dotnet build workstation/fancontrol-plugin/FanControl.CoolingMqtt.slnx -c Release
```

```bash
dotnet test workstation/fancontrol-plugin/FanControl.CoolingMqtt.slnx -c Release
```

The plugin files end up in `src/FanControl.CoolingMqtt/bin/Release/net10.0/`: `FanControl.CoolingMqtt.dll` and `MQTTnet.dll`.

## Config

The real config holds the broker password, so it stays out of the repo (`FanControl.CoolingMqtt.json` and `ca.crt` are in `.gitignore`) and out of OneDrive. Create it with:

```powershell
.\workstation\fancontrol-plugin\scripts\New-PluginConfig.ps1
```

This copies `~/pki/ca.crt` from the hub and reads `~/secrets/mqtt-fancontrol.pw` over SSH (alias `opz3`) straight into `C:\cooling\fancontrol-plugin\FanControl.CoolingMqtt.json`, without printing it. Fields are as in `FanControl.CoolingMqtt.example.json`; a relative `caPath` is resolved against the plugin folder. `fallbackOffset` (0–100, default 100) is the offset every fan gets while stale. Without a valid config the plugin logs why and holds all offsets at 100.

## Install (admin)

After building and creating the config:

```powershell
.\workstation\fancontrol-plugin\scripts\Install-Plugin.ps1
```

It asks for elevation, stops FanControl, copies the two DLLs, the config and `ca.crt` into the Plugins folder, and starts FanControl again (transcript in `C:\cooling\fancontrol-plugin\install.log`). By hand:

1. Quit FanControl (tray icon → Exit).
2. Copy into `C:\Program Files (x86)\FanControl\Plugins\` (from an elevated PowerShell):

   ```powershell
   $src = 'workstation\fancontrol-plugin\src\FanControl.CoolingMqtt\bin\Release\net10.0'
   $dst = 'C:\Program Files (x86)\FanControl\Plugins'
   Copy-Item "$src\FanControl.CoolingMqtt.dll", "$src\MQTTnet.dll" $dst
   Copy-Item 'C:\cooling\fancontrol-plugin\FanControl.CoolingMqtt.json', 'C:\cooling\fancontrol-plugin\ca.crt' $dst
   ```

3. Start FanControl. Its log (`log.txt` in the FanControl folder, written once a plugin logs) should show `[Cooling MQTT] connected to 192.168.8.108:8883 as fancontrol`, and the three Offset sensors appear under temperature sources at 100 until the first command.

To update the plugin, quit FanControl, copy the two DLLs again and restart it.

## FanControl curve setup

Two FanControl configurations, switched between runs:

- **Stock** (the current `userConfig.json`): each fan on its *Stock* curve. Used for C0 and for everyday use. Offsets are not wired in, so the plugin has no effect.
- **Experiment**: each fan on a flat floor plus its offset, with a safety curve on top. Used for excitation and every controller except C0.

| Fan | Control | Offset sensor | Floor | Safety curve source |
| --- | --- | --- | --- | --- |
| Chassis exhaust | `/lpc/nct6798d/control/0` | Offset Chassis | 20 % | CPU package |
| CPU air cooler | `/lpc/nct6798d/control/1` | Offset CPU | 20 % | CPU package |
| RTX 4090 | `NVApiWrapper/0-AD102-A/control/0` | Offset GPU | 30 % | GPU core |

The floors are the lowest duty that still changes speed, read from FanControl's own calibration: the chassis and CPU fans sit at their minimum RPM up to 10 % and respond from 20 %; the 4090's fans are flat at about 1085 RPM up to 30 %.

For each fan, in the Experiment configuration:

1. **Floor curve.** A *Flat* curve at the floor above, for example "Chassis floor".
2. **Offset curve.** A *Graph* curve, for example "Chassis offset 1:1". Temperature source: *Offset Chassis*. Points: 0 → 0 % and 100 → 100 % (a straight line, nothing else). Hysteresis 0, response time 0–1 s, so it follows each command exactly.
3. **Controlled curve.** A *Mix* curve, function *Sum*, of the floor and offset curves. FanControl caps the result at 100 %.
4. **Safety curve.** A *Graph* curve on the safety source: 0 % until 3 °C below that component's limit, rising to 100 % at the limit (the limits are in the design doc). This is the hardware-side shield: it works even if the controller, the broker or the plugin is dead.
5. **Fan curve.** A *Mix* curve, function *Max*, of the controlled curve and the safety curve. Assign it to the fan's control. Check that FanControl accepts a Mix inside a Mix; if not, put floor, offset and safety into one Mix (Max) and give up the floor-plus-offset sum only for the safety path.
6. Note the control's *Step up/down* (8 %/update now) and *Start/Stop* settings in the report: they shape how fast an offset step reaches the fan.

With all offsets at 0 and temperatures below the safety band, each fan runs at its floor.

The built configurations are copied to `workstation/config/fancontrol/` (`stock.json`, `experiment.json`); FanControl's own copies live in its `Configurations` folder. In `experiment.json` the curves are named *X MPC* (floor + offset, Sum), *CPU/GPU Limit Ramp* (92→95 °C CPU since 8 Dec 2026, was 87→90; 81→84 °C GPU since 8 Dec 2026, was 79→82) and *Safety X* (Max of the two), and each control runs its *Safety X* curve. Checked on 7 Dec 2026: the GPU fan went from the 100 % fallback to its floor at offset 0, to 70 % at +40, and back, each step settling in 10–15 s because of the 8 %-per-update step limit.

## End-to-end check (the hard gate)

With the plugin running, step each fan's offset and confirm on `cooling/fans/state` and in FanControl's RPM readings that each fan follows its own command:

```bash
ssh opz3 'bash -s' < workstation/fancontrol-plugin/scripts/e2e-fans.sh
```

The script runs on the hub as broker user `controller` (it can write `cooling/fans/cmd` and read `cooling/fans/state`). It reads that user's password from `~/secrets/mqtt-controller.pw` on the hub (or `MQTT_PASS`). The file is in place since 29 Oct; to (re)create it, run `.\workstation\fancontrol-plugin\scripts\Set-HubMqttPassword.ps1 -User controller` in a terminal and type the password once at the hub's prompt. It checks the retained `online` status, holds +30 points on chassis, then CPU, then GPU (40 s each, refreshed every 5 s like a controller), sends a command that must be clamped to 100/0/50, a malformed command that must be ignored, and finally one command followed by silence, after which `stale` must turn to 1 and all offsets to the fallback (`FALLBACK`, default 100). Each check prints PASS or FAIL against the latest `cooling/fans/state` message, the run ends with `ALL PASSED` or `n FAILED` (exit 1), and it sends all-zero on exit (15 s later the plugin goes stale, so the fans then run at the fallback until a controller publishes again). About 2.5 min. Last run: all 8 checks passed on 29 Oct 2026 (MQTT side; fan RPMs not yet checked, since the curves did not exist).

The script checks only what the plugin applies. For the gate, also watch each fan's RPM in FanControl during its step, once the Mix curves are set up.

Without the script, the same check by hand on the hub:

```bash
mosquitto_sub -h 192.168.8.108 -p 8883 --cafile ~/pki/ca.crt -u controller -P '<pw>' -V mqttv5 -v -t cooling/fans/state
```

```bash
mosquitto_pub -h 192.168.8.108 -p 8883 --cafile ~/pki/ca.crt -u controller -P '<pw>' -V mqttv5 -q 1 \
  -D publish message-expiry-interval 15 -t cooling/fans/cmd \
  -m "{\"ts\":$(date +%s),\"seq\":1,\"mode\":\"test\",\"chassis\":30,\"cpu\":0,\"gpu\":0}"
```

The state should show `"chassis":30,...,"stale":0` for about 15 s and then fall back to 100 with `"stale":1`.
