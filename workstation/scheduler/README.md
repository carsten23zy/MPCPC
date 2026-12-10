# Data-collection scheduler

During data collection, [`excite.py`](excite.py) does two independent things at once:

- **Actuator excitation:** it drives the four actuators with independent random processes, so the model can separate the effect of airflow from the effect of workload (see "Actuator excitation" in the technical design). Logic: [`sched_core.py`](sched_core.py).
- **Workload blocks:** in a second thread, it runs blocks drawn at random from a library (idle, Cinebench R23, FurMark 2, PyTorch training, 7-Zip, and FurMark with 7-Zip at once) and logs each block and the throughput of every run (see "Workload schedule"). Logic: [`workload_core.py`](workload_core.py); runner: [`workloads.py`](workloads.py).

The two use separate random streams from the same seed, so the workload schedule and the actuator schedule are independent of each other. Settings are in [`workstation/config/scheduler.toml`](../config/scheduler.toml).

## Actuator excitation

| Actuator | Values | Topic |
| --- | --- | --- |
| Levoit | level 0–12 (0 = off) | `cooling/levoit/cmd` |
| Chassis, CPU cooler, GPU fans | offset 0, +10, …, +70 points above each fan's flat floor (chassis 20 %, CPU cooler 20 %, GPU 30 %) | `cooling/fans/cmd` (one message for all three) |

- Each actuator holds its value for its own random time, uniform over 3–8 min, then steps to a different value from its set. The four switching clocks are independent.
- About 20% of the time is **stock**: Levoit off and all offsets 0. Stock periods last 2–10 min, and excited periods 12–36 min (mean 24 min), so stock is 20% of the time over the long run. Each session starts with a stock period. The actuator clocks keep running through stock; afterwards each actuator resumes its own process.
- Offsets are never negative, and FanControl's Experiment configuration adds them to each fan's flat floor, so no fan goes below its floor. Its safety curve can still raise a fan above floor + offset near a limit, which is why the model's fan input is RPM.

## Workload blocks

| Block | Runs | Duration | Throughput per run (`cooling/jobs/perf`) |
| --- | --- | --- | --- |
| `idle` | nothing | 5–30 min | — |
| `cinebench` (class `cpu`) | Cinebench R23.2 multi-core, one pass after another (`g_CinebenchCpuXTest=true g_CinebenchMinimumTestDuration=1`) | 5–20 min | `score` (CB points) and `run_s`, one per pass of about 46–49 s |
| `furmark` (class `gpu`) | FurMark 2.11 timed benchmark (`furmark.exe --demo furmark-gl --benchmark --max-time <s> --no-score-box`), 1280×720 windowed, loops of `loop_s` = 60 s | 5–20 min | `frames`, `score` (= `frames`), `fps_avg`, `fps_min`, `fps_max`, `bench_ms`, `t_gpu_max`, `run_s`, one per loop |
| `train` (class `mixed`) | PyTorch ResNet-50 training on synthetic data, fp16 autocast, batch 64 ([`train_synth.py`](train_synth.py)), one process for the whole block | 15–60 min | `images_per_s`, `images`, `iters`, `it`, `loss`, `run_s` (the window), one per `log_every` = 100 iterations (~4.6 s) |
| `sevenzip` (class `cpu`) | `7z b 1` passes, one after another: CPU-bursty | 5–15 min | `mips` (the "Tot:" rating), `mips_comp`, `mips_decomp`, `usage_pct`, `mips_per_thread`, `run_s`, one per pass of ~21 s |
| `combo` (class `mixed`) | FurMark loops (as `furmark`) and `7z b 1 -mmt<n>` passes at the same time; `n` drawn once per block from `threads` = 2, 4, 6, 8 and sent as `threads` in every `cooling/jobs/block` message | 5–15 min | both: FurMark's fields per loop, 7-Zip's per pass, under the label `combo` |
| `llm` (class `gpu`) **eval only** | llama.cpp `llama-bench` (CUDA build, a GGUF model, `-p 8192 -n 32 -r 20 -ngl 99 -o jsonl`: prefill-heavy, about 390 W and 24 s per run; `-p 512 -n 128 -r 3` only reached 71 °C on Stock, see the design doc's pre-evaluation checks), one run after another | 10–20 min | `pp_tps` (prompt processing, tokens/s), `tg_tps` (generation, tokens/s), `ttft_ms` (prompt time), `tokens` (all tokens processed, for J per token), `reps`, `run_s`, one per run |

Blocks are drawn by `weight` per block in the config (default 1; the CPU-bound `cinebench` and `sevenzip` have 0.25, because on all-core load the CPU safety ramp holds the chassis and CPU fans at 100 % and those blocks carry little fan excitation; at 0.5 they still took 51 % of session 1), and each lasts a time drawn uniformly from its range.

**Why `combo`.** In session 1 every block loaded one chip or the other, so CPU and GPU power correlated at −0.6 and the model could not tell which chip's heat moved which temperature. `combo` loads both at once. All-core Cinebench with FurMark would pin the CPU at TjMax and hold the chassis and CPU fans at 100 % through the CPU safety ramp, so 7-Zip runs on a drawn thread count instead. With FurMark running (its own ~45 W of CPU), 4 threads gave 93 W and 8 threads 114 W of CPU package power, at or above the 92 °C ramp start in only 3–10 % of samples; all 20 threads alone give about 145 W at TjMax (8 Dec 2026), so 12 or more would pin the ramp. FurMark needs a free CPU thread to feed the GPU, so its FPS in a combo block is not comparable with a `furmark` block's. No evaluation trace is a combined load: the block is for identifying the model. A block always lasts its drawn time:

- A Cinebench pass, 7-Zip pass or llama-bench run still running at the block's end is killed (with its child processes), and has no score.
- The last FurMark loop is shortened to fit, and a remainder under 25 s is idle.
- The training process is told the block's length and stops itself 5 s before the end, after logging its last, partial window (`partial` = 1). It is killed if it is still running 60 s later.

**The held-out block.** `llm` (LLM inference) is the unseen evaluation workload (T4) and must never appear in training data. Its block has `eval_only = true`; `draw_block` removes every eval-only block before drawing, whatever its weight, and an `llm` block without `eval_only` is refused when the config loads. `excite.py` therefore cannot run it; [`run_block.py`](run_block.py) runs it by name for evaluation (`tests/test_workload_core.py`, `HeldOutTests`, checks all of this). An eval-only block does not change the excitation draws for a given seed.

**LLM files.** The `llm` block needs two files the repo does not ship, at the paths in `[workload]` (`llama_bench_exe`, `llm_model`). Until both exist it logs an error and idles for the block:
- llama.cpp's Windows CUDA release from its GitHub releases page: `llama-<build>-bin-win-cuda-12.4-x64.zip` and the matching `cudart-llama-bin-win-cuda-12.4-x64.zip`, unzipped into `C:\Programs (Others)\llama.cpp\`. The release zip unpacks into its own folder (`llama-b13056-bin-win-cuda-12.4-x64\`); copy the three DLLs of the cudart zip (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`) into that folder, beside `llama-bench.exe` and `ggml-cuda.dll`, and point `llama_bench_exe` at it. Installed and checked on 7 Dec 2026 (build b13056): about 12,100 tokens/s prompt processing and 170 tokens/s generation, one run every ~5 s.
- A ~7–8B instruct model as a Q4_K_M GGUF (about 4.9 GB, well inside the 4090's 24 GB), e.g. `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`, in `C:\Programs (Others)\llama.cpp\models\`. Another model works too: change `llm_model`.

MLPerf Client is not installed on this machine; adding it as a second T4 runner is a TODO.

**How the scores are read.**
- Cinebench prints `CB 18797.71 (0.00)` to stdout when a pass finishes.
- FurMark 2 with `--no-score-box` exits by itself after the run and prints a `[ Demo Quick Stats ]` block to stdout (`- SCORE : 5810`, `- duration : 6000 ms`, `- FPS (min/avg/max) : 912 / 944 / 974`, `.max temperature: 57°C`). With custom settings `SCORE` is the number of frames rendered in the timed window (it equals `frames` in FurMark's `_scores_maxtime.csv`), so it grows with the loop length: compare loops by `fps_avg`, and use `frames` for J per frame. The exit code is 1 even on success, so it is ignored.
- `7z b 1` prints a table; the runner takes the `Tot:` line (usage %, MIPS per thread, total rating MIPS) and the compress/decompress ratings from `Avr:`. On this machine `7z` is NanaZip 7.0 (a 7-Zip fork with the same benchmark), about 110,000 MIPS per pass.
- `llama-bench -o jsonl` prints one JSON record per test: the prompt-processing record (`n_prompt` > 0, `n_gen` = 0) and the generation record (`n_gen` > 0) each carry `avg_ts`, tokens/s averaged over the repetitions. A run killed before its generation record has no result.
- `train_synth.py` prints `PERF {json}` every `log_every` iterations. It needs a Python with torch and CUDA (`python_exe` in the config; the telemetry venv has no torch). Measured: about 1,400 images/s. `channels_last` memory format ran 6× slower on this card and driver, so the script uses plain NCHW.

**Gaps.** Each run includes start-up: about 8 s for Cinebench, about 6.5 s for FurMark 2 (start-up, a ~4 s warm-up under load that is not timed, and shutdown), about 3 s for a 7-Zip pass (it measures the CPU clock first), a few seconds per llama-bench run (loading the model to the GPU), and about 10 s once per training block (importing torch, cuDNN autotuning). The load therefore dips briefly between runs. Those dips are visible in `p_gpu_w` and `p_cpu_pkg_w`, and they are real workload variation.

Both programs open a window on the desktop, so the workstation must be logged in and left alone during collection. Nothing else should be running.

**Adding a kind.** A new kind needs a `_run_<kind>` method in `workloads.py`, a parser in `workload_core.py` and an entry in `KINDS` (and in `HELD_OUT_KINDS` if it must never reach training data).

## Running one block by name

```powershell
C:\cooling\telemetry\.venv\Scripts\python.exe workstation\scheduler\run_block.py --block llm --minutes 15
C:\cooling\telemetry\.venv\Scripts\python.exe workstation\scheduler\run_block.py --block furmark --minutes 5 --repeat 2 --gap-min 5
```

It publishes the same `cooling/jobs/block` and `cooling/jobs/perf` messages (gaps as an `idle` block) and sends no actuator commands. `--dry-run` prints them instead. The commissioning scripts use its `BlockSession` class.

## Topics

All are QoS 1, not retained, sent as MQTT user `workstation`. The actuator topics carry `mode` `excitation`:

| Topic | Payload | When |
| --- | --- | --- |
| `cooling/fans/cmd` | `{"ts", "seq", "mode", "chassis", "cpu", "gpu"}` | on change and every 5 s (after 15 s of silence the plugin sets every offset to its fallback, 100: full cooling) |
| `cooling/levoit/cmd` | `{"ts", "seq", "mode", "level"}` | on change and every 60 s (re-asserts the target after a missed command or a press on the remote) |
| `cooling/jobs/excitation` | `{"ts", "seq", "mode", "levoit", "chassis", "cpu", "gpu", "stock", "seed"}` | on change and every 5 s: the commanded schedule, stored as measurement `jobs`, device `excitation` |
| `cooling/jobs/block` | `{"ts", "seq", "label", "class", "block_id", "active": 1, "start": 1, "planned_s"}` at the start, `{..., "active": 1, "elapsed_s"}` every 5 s, `{..., "active": 0, "duration_s", "runs", "scored"}` at the end | the block running now (measurement `jobs`, device `block`) |
| `cooling/jobs/perf` | `{"ts", "seq", "label", "block_id", "run", "run_s", <throughput fields>}`; `ts` is the run's end | after each scored run (device `perf`) |

Actuator commands carry a 15 s MQTT 5 message expiry and are only sent while connected, so a stale command is never delivered late after a reconnect. The model's inputs are still what the actuators actually did: `cooling/fans/state` (applied offsets) and `level` in `cooling/levoit/state`, not these commands.

The scheduler sets no last will. `cooling/status/workstation` belongs to the telemetry publisher, and the ACL gives each user only one status topic. Its liveness shows in the 5 s commands and in the plugin's `stale` flag.

Every setpoint change, block start and end, and scored run is also appended to `C:\cooling\scheduler\session-<start>-seed<n>.jsonl`, an offline record of the session.

## Running a collection session

Prerequisites: the telemetry setup (`C:\cooling\telemetry\.env` with `WS_MQTT_PASS`, `ca.crt`, the venv), FanControl running with the plugin and the Mix curves, the ESP32 online, and the hub ACL letting `workstation` write `cooling/levoit/cmd` (see below).

```powershell
C:\cooling\telemetry\.venv\Scripts\python.exe workstation\scheduler\excite.py --hours 3.5 --seed <n> --log-file C:\cooling\scheduler\excite.log
```

Sessions are 3.5 h (design: two sessions on different days); choose the seed first (below). Run it in a terminal, not as a scheduled task: collection sessions are started on purpose. **Never run it while the MPC controller is running**, since both write the same command topics. `--no-workloads` runs the actuator excitation only, and `--no-excitation` runs the blocks only.

**Stopping.** Ctrl+C, Ctrl+Break or the end of `--hours` kills a running benchmark, ends the block, sends all offsets 0 and releases the Levoit to manual (`on_exit_levoit = -1`; set 0 to switch it off instead). About 15 s later the plugin sees no more commands and sets every offset to 100, so the fans run at full until FanControl is switched off the Experiment configuration (or a controller publishes again). The same happens within 15 s if the process is killed or the hub is unreachable, but the Levoit keeps its last level until a new command arrives or someone uses the remote.

**Seed.** `--seed n` reproduces a schedule exactly. By default the seed is the start time. It is always logged, published in `cooling/jobs/excitation` and put in the record file name.

## Choosing a seed

```powershell
python workstation\scheduler\excite.py --pick-seed 3.5
```

Random draws can give a lopsided session: in session 1, 7 of 14 blocks were CPU-only. `--pick-seed` plans the workload for seeds 1–2000 (`--seed-start`, `--seed-count`) and lists the best ten. A plan passes if Cinebench and 7-Zip together take at most 15 % of the session and its last hour holds at least 8 min each of FurMark and training: the last hour of the last session is the model's validation data, so it needs GPU load and the T3 workload. Passing plans are ranked by how close they come to FurMark 20 %, training 30 %, combo 15 % and idle 10 %, plus 0.1 per distinct block in the last hour (`workload_core.seed_score`). The actuator schedule uses a separate random stream of the same seed, so choosing a seed by its workload plan does not shape the actuator excitation. Check the chosen seed with `--plan 3.5 --seed <n>`.

## Checking a schedule offline

```powershell
python workstation\scheduler\excite.py --plan 10 --seed 1
```

This simulates 10 h without MQTT. It prints the workload blocks and each one's share of the time, then every actuator change, the stock share, the mean hold per actuator, the time spent at each value, and the correlation between the commanded inputs. With seed 1: stock share 21%, mean holds about 5 min (stock periods cut holds short), and correlations within excited periods of about ±0.1 or less.

Measured over all time, including stock, the inputs correlate at about +0.3. That is the price of the design's 20% stock-only time, because all four inputs drop to 0 together. Within excited periods they are independent. If identifiability analysis is sensitive to this, lower `stock_fraction`, or fit on excited periods and use the stock periods as the C0 reference.

`--dry-run` runs live but prints the payloads instead of publishing them, and writes no record. It still runs the benchmarks; add `--no-workloads` to avoid that.

## Hub ACL

The scheduler needs `topic write cooling/levoit/cmd` under `user workstation` in `/etc/mosquitto/acl`. The repo copy is [`hub/config/mosquitto/acl`](../../hub/config/mosquitto/acl). To apply it on the hub:

```bash
sudo cp /etc/mosquitto/acl /etc/mosquitto/acl.bak-$(date +%Y%m%d-%H%M%S)
sudo sed -i '/^user workstation$/a topic write cooling/levoit/cmd' /etc/mosquitto/acl
sudo systemctl reload mosquitto
```

Without it, the broker drops the Levoit commands without the scheduler noticing; the fans are still excited. Check that `target` in `cooling/levoit/state` follows the schedule.

## Tests

```bash
python -m unittest discover -s tests
```

`tests/test_sched_core.py` checks the value sets, hold times, stock share, reproducibility, independence within excited periods, payload formats against the plugin and firmware, and the repo config. `tests/test_workload_core.py` checks the block draws, the command lines, and the payloads, runs the parsers on real Cinebench, FurMark 2, 7-Zip and training output captured on the workstation (including a real llama-bench capture), and proves the held-out LLM block can never be drawn.
