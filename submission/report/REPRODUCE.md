# Reproducing the workstation cooling report

The submitted report is `submission/report/v3.typ`, at the commit tagged `submission`. Run every command from the repository root.

## Building the PDF

```powershell
typst compile --root . submission/report/v3.typ submission/report/v3.pdf
```

The build uses only checked-in material: the figures in `evaluation/figures/` and `submission/figures/`, the bibliography `submission/report/v2-refs.bib` and the paired simulation CSV, which Typst reads directly for Appendix B. It does not contact the testbed. The charged-ieee 0.1.4 template uses TeX Gyre Termes for prose and TeX Gyre Cursor for code. The main text ends on PDF page 7 and references begin on page 8.

The opening comparison uses the FurMark rows in `commissioning/results/pilot.csv` and `pilot_effects.csv`.

## Offline analysis

Use Python with the processing dependencies in processing/requirements.txt and the scientific packages imported by the analysis, model and evaluation modules, including NumPy, pandas, SciPy, Matplotlib, PyArrow and PyTorch. Keep the raw exports unchanged. The commands below write derived products, so use a separate checkout when comparing against saved outputs.

Unpack the dataset under data/raw with the original directory names. For the hardware records, use only the six directories listed below. The original manifest contains machine-specific absolute paths. Resolve those by their directory names when moving a dataset. The earlier C3 shakedown and interrupted C4 run are excluded.

```powershell
$trials = @(
  'data/raw/eval/C3_T4-20261209-063116',
  'data/raw/eval/C4_T4-20261209-071553',
  'data/raw/eval/C0_T4-20261209-074646',
  'data/raw/eval/C4_T1-20261209-081751',
  'data/raw/eval/C0_T1-20261209-084847',
  'data/raw/eval/C3_T1-20261209-091954'
)
python -m processing.blocks5s data/raw/excite1
python -m processing.blocks5s data/raw/excite2
python -m analysis.sensors data/raw/commissioning/offsets-20261207-220356 --passive data/raw/passive-20261208
python -m analysis.sampling data/raw/excite1 data/raw/excite2 --name excite12
python -m analysis.xcorr data/raw/excite1 data/raw/excite2 --name excite12
python -m analysis.quality data/raw/excite1 data/raw/excite2 @trials
python -m evaluation.figures --report --run fit3_rc --matrix full_fit3rc_tj
```

The passive export supplies a quiet interval for the Allan deviation. The sensor analysis also reads the saved commissioning lag fit. The throughput plot uses commissioning/pilot-20261208-043312 and both excitation sessions. Keep the stored commissioning results, model bundle and evaluation outputs alongside the dataset. Check the figure generator output for skipped inputs. These commands reuse the fitted model and completed trials and do not launch hardware experiments.

## Evidence map

| Report item | Source and selection |
| --- | --- |
| Installation and controller | firmware/esp32/README.md, controller/config.toml, controller/mpc/forecast.py, controller/run.py and model/signals.toml |
| Sensor agreement, bandwidth and lags | analysis/results/sensors and analysis/results/excite12. Repeat xcorr with --ar-order 30 and a distinct --name to check sensitivity |
| Thermal network | model/thermal.py and model/runs/fit3_rc/meta.json. The figure omits secondary paths for legibility |
| Validation errors | model/runs/fit3_rc/horizon.csv with split val, output gpu_die, segments all and horizons 1, 12 and 60 |
| Filter checks | model/runs/fit3_rc/ekf_checks.json |
| Controller and workload labels | C0 stock, C3 reactive, C4 forecast. T1 FurMark, T3 training, T4 inference. See evaluation/traces.py |
| Pre-trial predictions | evaluation/results/quick_fit3rc_k0 and the dated technical design log |
| Hardware table | evaluation/results/hw/runs.csv and paired.csv. Use throttle_gpu_s, throttle_cpu_s, peak_gpu_c, fan_duty_mean, work_rate_cont and j_per_unit_cont. Multiply rel_change by 100 before rounding. Metric definitions are in evaluation/metrics.py and evaluation/hw.py (_continuous_rate) |
| Absolute hardware values and room temperature | evaluation/results/hw/runs.csv: work_rate_cont, j_per_unit_cont, energy_wh and amb_mean_c |
| Simulation intervals | evaluation/results/full_fit3rc_tj/paired.csv: ci_lo and ci_hi for j_per_unit, divided by baseline_mean |
| Weather and grid context | evaluation/figures/fig4_passive.pdf and rp_carbon_busy.pdf, from the passive exports |
| Closed-loop plot and replay checks | evaluation/results/hw/steps.parquet, model_check.csv and sim_gap.csv |
| Ingest tests | evaluation/results/loadtest/README.md |
| Simulation appendix | evaluation/results/full_fit3rc_tj/paired.csv, read directly by Typst. Filter j_per_unit and multiply rel_change by 100. The assumed CPU work model excludes T2 from interpretation |

The deployed fit3_rc bundle selects rc_multistep in meta.json. When reproducing the paper use that bundle, including its class profiles.
