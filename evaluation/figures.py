"""Report figures and tables for the model, the controller and the evaluation (design: "Report plan",
figures 5-8), rebuilt from saved results with fixed seeds.

    python -m evaluation.figures --run main --matrix sim1 [--hw] [--out evaluation/figures]
    python -m evaluation.figures --report --run fit3_rc --matrix full_fit3rc_tj   (report figure set)

Figure 5  model error vs horizon (persistence, N4SID, RC-only, RC + residual; one-step vs
          multi-step training), from model/runs/<run>/horizon.csv
Figure 6  EKF innovation checks (autocorrelation with its 95 % band, NIS against χ²), from
          model/runs/<run>/ekf_innovations.parquet (python -m model.ekf <run> <session>)
Figure 7  one closed-loop trace, C0 vs C4 on T1: temperatures, Levoit, fan duty, wall power
          (hardware if --hw and present, else the simulation matrix)
Table 8   paired differences against C0 (hardware and simulation), with the sim-to-real gap

Figures 2-4 and the data-quality panel of figure 9 (Component 1) are drawn by the analysis scripts
(`python -m analysis.<sensors|sampling|xcorr|passive|quality> ...`, see analysis/); this command
copies their latest output here under the report numbering (COMPONENT1 below), if it exists.

Anything missing is skipped with a note, so the command works at every stage of the project.
Colours: a fixed categorical order (series 1-8), the same model always the same colour.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_ORDER = ["persistence", "n4sid", "rc_onestep", "rc_multistep", "rcres_onestep", "rcres_multistep"]
MODEL_LABEL = {"persistence": "Persistence", "n4sid": "N4SID", "rc_onestep": "RC, one-step",
               "rc_multistep": "RC, multi-step", "rcres_onestep": "RC + residual, one-step",
               "rcres_multistep": "RC + residual, multi-step"}
# Component 1 figures: report name -> analysis/results/<dataset>/<file stem>
COMPONENT1 = {"fig2_sensors": "sensors/sensors", "fig3a_sampling_psd": "excite12/sampling",
              "fig3b_xcorr": "excite12/xcorr", "fig4_passive": "passive-20261209/passive",
              "fig9a_data_quality": "datasets/quality"}
# One colour per controller in every report figure (r3-r7 below). C0, C3, C4 and C7 are checked
# all-pairs with the dataviz validator (light surface): worst CVD dE 10.0 (C0 grey vs C7 green,
# protan), worst normal-vision dE 15.9; C7 is a dark green because the brighter #008a17 fails
# protan against the C4 orange (dE 3.6). C1 and C2 are muted and only appear on labelled rows.
CTRL_COLOR = {"C0": "#5a5a5a", "C1": "#a596cc", "C2": "#c2a36b", "C3": "#257de0", "C4": "#f47230",
              "C5": "#ee7fac", "C6": "#6a4ce2", "C7": "#00704a"}
CTRL_NAME = {"C0": "Stock", "C1": "Stock + tower max", "C2": "Temperature rule", "C3": "Reactive MPC",
             "C4": "Announced MPC", "C7": "MPC, fans only"}
CTRL_SHORT = {"C0": "Stock", "C3": "Reactive", "C4": "Announced"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.5, "savefig.dpi": 300, "savefig.bbox": "tight",
        "legend.frameon": False,
    })
    return plt


def copy_component1(out: Path) -> str:
    import shutil
    done = []
    for name, stem in COMPONENT1.items():
        for ext in (".png", ".pdf"):
            src = REPO / "analysis" / "results" / (stem + ext)
            if src.is_file():
                shutil.copyfile(src, out / (name + ext))
                done.append(name) if ext == ".png" else None
    return "component 1: " + (", ".join(done) if done else "no analysis/results yet")


def fig_horizon(run_dir: Path, out: Path, plt) -> str:
    f = run_dir / "horizon.csv"
    if not f.is_file():
        return f"skip figure 5: no {f}"
    hz = pd.read_csv(f)
    hz = hz[(hz["segments"] == "all")]
    split = "test" if (hz["split"] == "test").any() else "val"
    hz = hz[hz["split"] == split]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
    for ax, (out_name, title) in zip(axes, (("gpu_die", "GPU die"), ("cpu_die", "CPU package"))):
        for i, m in enumerate(MODEL_ORDER):
            g = hz[(hz["model"] == m) & (hz["output"] == out_name)].sort_values("horizon")
            if g.empty:
                continue
            ls = "--" if "onestep" in m else "-"
            ax.plot(g["minutes"], g["rmse"], ls, marker="o", markersize=3.5, color=SERIES[i], label=MODEL_LABEL[m])
        ax.set_xscale("log")
        ax.set_xticks([5 / 60, 1, 5, 30], ["5 s", "1 min", "5 min", "30 min"])
        ax.minorticks_off()
        ax.axhline(1.0, color=TEXT2, lw=0.8, ls=":")
        ax.axvline(5, color=TEXT2, lw=0.8, ls="--")
        ax.set_yscale("log")                         # persistence reaches 30-40 C; the models sit at 1-5 C
        ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
        ax.set_ylim(0.5, 60)
        ax.text(5, 0.55, " MPC horizon", color=TEXT2, fontsize=6, va="bottom")
        ax.set_title(f"{title} ({'validation' if split == 'val' else split})", color=TEXT)
        ax.set_xlabel("Free-run horizon")
        ax.set_ylabel("RMSE (°C, log)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.savefig(out / "fig5_error_vs_horizon.pdf")
    fig.savefig(out / "fig5_error_vs_horizon.png")
    plt.close(fig)
    return f"figure 5 from {f} ({split} split)"


def fig_ekf(run_dir: Path, out: Path, plt) -> str:
    f = run_dir / "ekf_innovations.parquet"
    if not f.is_file():
        return f"skip figure 6: no {f} (python -m model.ekf <run> <session>)"
    from scipy import stats
    d = pd.read_parquet(f)
    names = [("gpu_die", "GPU die"), ("cpu_die", "CPU package"), ("exh", "Exhaust"), ("stbd", "Starboard intake")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    fig.subplots_adjust(wspace=0.32)
    ax = axes[0]
    n_eff = None
    for i, (k, lab) in enumerate(names):
        v = (d[f"innov_{k}"] / np.sqrt(d[f"S_{k}"])).dropna().to_numpy()[24:]
        if len(v) < 50:
            continue
        lags = np.arange(1, 21)
        ac = [np.corrcoef(v[:-l], v[l:])[0, 1] for l in lags]
        ax.plot(lags, ac, marker="o", markersize=3, color=SERIES[i], label=lab)
        n_eff = len(v)
    if n_eff:
        band = 1.96 / np.sqrt(n_eff)
        ax.axhspan(-band, band, color=GRID, zorder=0, label="95% band (white)")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("Lag (steps of 5 s)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("(a) Innovation autocorrelation (validation)", color=TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3)
    ax = axes[1]
    ok = d["dof"] > 0
    nis = d.loc[ok, "nis"].to_numpy()
    dof = int(d.loc[ok, "dof"].mode().iloc[0]) if ok.any() else 6
    nis = nis[np.isfinite(nis)]
    tail = 100 * float(np.mean(nis > 4 * dof)) if len(nis) else 0.0
    # density over all steps, so the bars integrate to the share inside the plotted range
    w = np.full(len(nis), 1.0 / max(len(nis), 1) / (4 * dof / 40))
    ax.hist(nis, bins=40, range=(0, 4 * dof), weights=w, color=SERIES[0],
            edgecolor="white", linewidth=0.5, label=f"NIS (mean {np.mean(nis):.1f}; {tail:.0f}% > {4 * dof})")
    x = np.linspace(0, 4 * dof, 200)
    ax.plot(x, stats.chi2.pdf(x, dof), color=TEXT, lw=1.2, label=f"χ² ({dof} dof)")
    ax.set_xlabel("Normalised innovation squared")
    ax.set_ylabel("Density")
    ax.set_title("(b) NIS against its χ² distribution", color=TEXT)
    ax.legend()
    fig.savefig(out / "fig6_ekf_checks.pdf")
    fig.savefig(out / "fig6_ekf_checks.png")
    plt.close(fig)
    return f"figure 6 from {f}"


def fig_trace(steps: pd.DataFrame, out: Path, plt, source: str, trace: str = "T1", ctrls=("C0", "C4")) -> str:
    if not (steps["trace"] == trace).any() and len(steps):
        trace = sorted(steps["trace"].unique())[0]          # T1 preferred; else what there is
    g = steps[(steps["trace"] == trace) & steps["controller"].isin(ctrls)]
    if g.empty:
        return f"skip figure 7: no {trace} runs of {ctrls} in {source}"
    run_col = "run" if "run" in g else "session"
    first = g[run_col].min()
    g = g[g[run_col] == first]
    fig, axes = plt.subplots(4, 1, figsize=(3.5, 5.2), sharex=True)
    for c in ctrls:
        r = g[g["controller"] == c]
        if r.empty:
            continue
        t = (r["t"] if "t" in r else np.arange(len(r)) * 5) / 60
        col = CTRL_COLOR[c]
        axes[0].plot(t, r["t_gpu_die"], color=col, label=f"{c} GPU")
        axes[0].plot(t, r["t_cpu_die"], color=col, ls="--", lw=1.0, label=f"{c} CPU")
        axes[1].step(t, r["levoit"], where="post", color=col, label=c)
        duty = r[[c_ for c_ in ("duty_chassis", "duty_cpu", "duty_gpu") if c_ in r]].mean(axis=1)
        axes[2].plot(t, duty, color=col, label=c)
        axes[3].plot(t, r["p_wall"] + r["p_lev"], color=col, label=c)
    lab = g[g["controller"] == ctrls[0]]
    loads = lab["label"].to_numpy() if "label" in lab else []
    tt = (lab["t"] if "t" in lab else np.arange(len(lab)) * 5).to_numpy() / 60
    for ax in axes:
        i = 0
        while i < len(loads):
            j = i
            while j < len(loads) and loads[j] == loads[i]:
                j += 1
            if loads[i] not in ("idle", ""):
                ax.axvspan(tt[i], tt[min(j, len(tt) - 1)], color="#f2f2f2", zorder=0)
            i = j
    axes[0].set_ylabel("Die (°C)")
    axes[1].set_ylabel("Levoit level")
    axes[1].set_ylim(-0.5, 12.5)
    axes[2].set_ylabel("Mean fan duty (%)")
    axes[3].set_ylabel("Wall power (W)")
    axes[3].set_xlabel("Time in trace (min); shaded: load")
    axes[0].legend(ncol=2, loc="upper left", fontsize=6)
    axes[1].legend(loc="upper left", fontsize=6)
    axes[0].set_title(f"{' vs '.join(ctrls)} on {trace} ({source})", color=TEXT)
    fig.savefig(out / "fig7_closed_loop.pdf")
    fig.savefig(out / "fig7_closed_loop.png")
    plt.close(fig)
    return f"figure 7 from {source}"


T2_NOTE = ("**T2 (Cinebench, simulation only) is a model artefact, excluded from the conclusions** (design: "
           "deviation \"T2 TjMax clamp\"). Its rows come from the simulator with the CPU die clamped at TjMax "
           "(100 °C); the remaining throughput gain rests on the assumed, unfitted CPU throttle factor (0.85 at "
           "TjMax) and the model's overstated Levoit coupling. The hardware pilot (Levoit max vs off, Stock fans) "
           "found no score change beyond noise and the CPU at 100 °C either way.")


def table_results(sim_dir: Path | None, hw_dir: Path, out: Path) -> str:
    """Paired differences against C0: GPU throttle, throughput and energy per unit (as % of C0),
    peak GPU, time above T_ref, energy, fan duty. Hardware throughput and energy per unit use the
    continuous rate (work_rate_cont, j_per_unit_cont: the rule fixed on 9 Dec 2026 before any
    paired difference, since whole llm iterations are 2.7 % steps); the simulator has no such
    quantisation and uses work_rate, j_per_unit. With one run per cell (hardware) the CI is
    omitted. Then the C4 - C3 and C4 - C7 simulation rows (workload awareness; the Levoit on top of
    model-based fans), the
    sim-to-real gap, and the model's free-run GPU error on the hardware runs."""
    cols = [("throttle_gpu_s", "GPU throttle (s)", False), ("work_rate", "throughput (%)", True),
            ("j_per_unit", "J per unit (%)", True), ("peak_gpu_c", "peak GPU (°C)", False),
            ("above_ref_s", "above T_ref (s)", False), ("energy_wh", "energy (Wh)", False),
            ("fan_duty_mean", "fan duty (pts)", False)]

    def cell(r, rel):
        v = 100 * r["rel_change"] if rel else r["mean_diff"]
        if r["n"] < 2:
            return f"{v:+.3g}"
        k = 100 / r["baseline_mean"] if rel else 1.0
        return f"{v:+.3g} [{r['ci_lo'] * k:+.3g}, {r['ci_hi'] * k:+.3g}]"

    def pivot(p: pd.DataFrame, hw: bool) -> pd.DataFrame:
        rows = {}
        for (trace, ctrl), g in p.groupby(["trace", "controller"]):
            g = g.set_index("metric")
            row = {}
            for m, label, rel in cols:
                src = f"{m}_cont" if hw and m in ("work_rate", "j_per_unit") and f"{m}_cont" in g.index else m
                if src in g.index:
                    row[label] = cell(g.loc[src], rel)
            row["n"] = int(g["n"].max())
            rows[(trace, ctrl)] = row
        t = pd.DataFrame.from_dict(rows, orient="index")
        t.index = pd.MultiIndex.from_tuples(t.index, names=["trace", "controller"])
        return t

    parts = []
    for name, d in (("hardware", hw_dir), ("simulation", sim_dir)):
        if d is None or not (d / "paired.csv").is_file():
            continue
        head = ("paired difference vs C0; one run per cell, so no CI" if name == "hardware"
                else "paired difference vs C0, mean [95 % CI]")
        parts.append(f"### {name} ({head})\n\n" + pivot(pd.read_csv(d / "paired.csv"), name == "hardware").to_markdown())
    if sim_dir is not None and (sim_dir / "runs.csv").is_file():
        from evaluation.metrics import paired
        r = pd.read_csv(sim_dir / "runs.csv")
        for a, b, what in (("C4", "C3", "workload awareness: forecast against reactive MPC"),
                           ("C4", "C7", "the Levoit on top of model-based fan control")):
            if {a, b} <= set(r["controller"]):
                p = paired(r[r["controller"].isin([a, b])], baseline=b,
                           metrics=[m for m, _, _ in cols if m in r])
                parts.append(f"### simulation, {a} - {b} ({what}), mean [95 % CI]\n\n" + pivot(p, False).to_markdown())
    gap = hw_dir / "sim_gap.csv"
    if gap.is_file():
        g = pd.read_csv(gap)
        parts.append("### sim-to-real gap (simulated minus measured, per run)\n\n" +
                     g[[c for c in g.columns if not c.endswith(("_hw", "_sim"))]].round(3).to_markdown(index=False))
    mc = hw_dir / "model_check.csv"
    if mc.is_file():
        m = pd.read_csv(mc)
        m = m[(m["segments"] == "all") & (m["output"] == "gpu_die") & m["horizon"].isin([1, 12, 60])]
        m["value"] = m.apply(lambda r: f"{r['rmse']:.2f} ({r['bias']:+.2f})", axis=1)
        t = m.pivot_table(index=["model", "trace", "controller"], columns="horizon", values="value", aggfunc="first")
        t.columns = [f"{h * 5} s" if h < 12 else f"{h * 5 // 60} min" for h in t.columns]
        parts.append("### model free-run GPU-die error on the hardware runs, RMSE (bias) °C "
                     "(python -m evaluation.hw modelcheck)\n\n" + t.to_markdown())
    if not parts:
        return "skip table 8: no paired.csv yet"
    if sim_dir is not None:
        parts.append(T2_NOTE)
    (out / "table8_results.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return "table 8 written"


# =================================================================================================
# Report figure set (python -m evaluation.figures --report). Drawn at final size for the IEEE
# two-column A4 paper (charged-ieee: column 88.2 mm, text width 180.7 mm), 8 pt text, vector PDF,
# no titles, legends off the data, one colour per controller (CTRL_COLOR). Typst includes them at
# natural size. New file names (r3_ ... r7_, rp_), so the older fig* files stay as they were.
# =================================================================================================
MM = 1 / 25.4
COL_W, TEXT_W = 88.0, 180.0                     # mm; a hair under the template's 88.2 / 180.7
INK, INK2, GRID_R, BASE = "#000000", "#3a3a3a", "#dcdcdc", "#4d4d4d"
SHADE = "#efefef"
EXCITE = ("excite1", "excite2")
PILOT = "commissioning/pilot-20261208-043312"
T_REF_GPU, T_LIM_GPU = 78.0, 84.0


def report_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "axes.titlesize": 8,
        "axes.edgecolor": BASE, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": BASE, "ytick.color": BASE, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "axes.grid": True, "grid.color": GRID_R, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.0,
        "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None, "savefig.pad_inches": 0,
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 1 / 72,
        "figure.constrained_layout.w_pad": 1 / 72, "figure.constrained_layout.hspace": 0.02,
        "figure.constrained_layout.wspace": 0.02, "axes.unicode_minus": True,
    })
    return plt


def _fig(plt, w_mm, h_mm, **kw):
    return plt.figure(figsize=(w_mm * MM, h_mm * MM), **kw)


def _save(fig, out: Path, name: str, plt) -> str:
    fig.align_ylabels()
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    return name


def _panel(ax, label: str, x=-0.02, y=1.02, **kw):
    ax.text(x, y, label, transform=ax.transAxes, ha="right", va="bottom", fontweight="bold", **kw)


def _minus(v: float, fmt: str = "{:+.1f}") -> str:
    return fmt.format(v).replace("-", "\u2212")


def r3_sampling_xcorr(out: Path, plt) -> str:
    """F3. (a) cumulative variance fraction against frequency (Welch, both excitation sessions);
    (b) prewhitened CCF against lag for four paths with the simultaneous 95 % band."""
    from analysis.common import AIR, DIE, load_raw, signals
    from analysis.core import ccf_summary, share_above
    from analysis.sampling import NYQ_5S, session_psd
    from analysis.xcorr import pooled_ccf, session_frames
    folders = [REPO / "data" / "raw" / d for d in EXCITE]
    if not all(f.is_dir() for f in folders):
        return "skip r3: no data/raw/excite1, excite2"
    shown = [("t_gpu", "GPU die", INK, "-"), ("t_cpu_pkg", "CPU package", INK2, "--"),
             ("t_top_front", "Case air (exhaust)", "#777777", "-.")]
    pooled: dict[str, list] = {}
    for d in folders:
        df = signals(load_raw(d), {k: DIE[k] for k in ("t_gpu", "t_cpu_pkg")}, ["t_top_front"])
        for c, (f, ps, n) in session_psd(df, 1024).items():
            if c in pooled:
                pooled[c][1] += ps
                pooled[c][2] += n
            else:
                pooled[c] = [f, ps, n]
    frames = session_frames(folders, 5.0)
    paths = [("p_gpu", "t_gpu", "GPU power \u2192 GPU die"),
             ("p_gpu", "t_cpu_front", "GPU power \u2192 CPU front"),
             ("levoit", "t_cpu_back", "Levoit \u2192 CPU back"),
             ("fan_gpu", "t_top_front", "GPU fan \u2192 exhaust")]
    fig = _fig(plt, COL_W, 98)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    notes = []
    for c, lab, col, ls in shown:
        f, ps, n = pooled[c]
        p = ps / n
        cum = 100 * np.cumsum(p[1:]) / np.sum(p[1:])
        ax.plot(f[1:], cum, color=col, ls=ls, lw=1.5, label=lab)
        above = 100 * share_above(f, p, NYQ_5S)
        notes.append(f"{lab} {above:.2g} % above 0.1 Hz")
    ax.set_xscale("log")
    ax.set_xlim(1 / 1024, 0.5)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 50, 100])
    ax.axvline(NYQ_5S, color=INK, lw=0.8, ls=":")
    ax.text(NYQ_5S * 1.08, 4, "0.1 Hz: Nyquist\nof 5 s blocks", color=INK2, va="bottom", ha="left")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Variance below (%)")
    # legend in the empty band under the curves (left of the 0.1 Hz line), not over the 100 % plateau
    ax.legend(loc="lower left", bbox_to_anchor=(0.2, 0.02), ncol=1, handlelength=2.2, borderaxespad=0.0,
              labelspacing=0.25)
    _panel(ax, "a", x=-0.16, y=1.04)
    axes = [fig.add_subplot(gs[1 + i // 2, i % 2]) for i in range(4)]
    for i, (ax, (x, y, lab)) in enumerate(zip(axes, paths)):
        lags, r, n, _ = pooled_ccf(frames, x, y, 120, True, 10)
        s = ccf_summary(lags, r, n, 5.0)
        k = lags >= 0
        lag_s = lags[k] * 5.0
        ax.axhspan(-s.band_sim, s.band_sim, color=SHADE, lw=0, zorder=0)
        ax.axhline(0, color=BASE, lw=0.6)
        ax.plot(lag_s, r[k], color=INK, lw=1.1)
        ax.set_xlim(0, 600)
        ax.set_xticks([0, 200, 400, 600])
        lo, hi = np.nanmin(r[k]), np.nanmax(r[k])
        pad = 0.15 * (hi - lo)
        ax.set_ylim(min(lo - pad, -2 * s.band_sim), max(hi + pad, 2 * s.band_sim))
        if np.isfinite(s.delay_s) and s.delay_s > 0:
            ax.axvline(s.delay_s, color=INK2, lw=0.6, ls=":")
        txt = f"{_minus(s.peak_r, '{:+.2f}')} at {s.peak_lag_s:.0f} s"
        if np.isfinite(s.delay_s) and s.delay_s > 0:
            txt += f", delay {s.delay_s:.0f} s"
        ax.set_title(lab, loc="left", pad=11, color=INK)
        ax.text(0, 1.02, txt, transform=ax.transAxes, ha="left", va="bottom", color=INK2)
        if i >= 2:
            ax.set_xlabel("Lag (s), input leads")
        else:
            ax.set_xticklabels([])
        if i % 2 == 0:
            ax.set_ylabel("Prewhitened r")
        notes.append(f"{x}->{y} r {s.peak_r:+.3f} at {s.peak_lag_s:.0f} s, delay {s.delay_s}, band {s.band_sim:.3f}")
    _panel(axes[0], "b", x=-0.33, y=1.13)
    # the right-hand stats lines ("..., delay 120 s") are not in the layout: keep 3 % free on the right
    fig.get_layout_engine().set(rect=(0, 0, 0.97, 1))
    _save(fig, out, "r3_sampling_xcorr", plt)
    return "r3_sampling_xcorr: " + "; ".join(notes)


def r4_horizon(run_dir: Path, out: Path, plt) -> str:
    """F4. GPU-die free-run RMSE against horizon on the validation hour, log y; the closed-loop
    hardware check at 5 min as points per controller (pooled over T1 and T4)."""
    f = run_dir / "horizon.csv"
    mc_f = REPO / "evaluation" / "results" / "hw" / "model_check.csv"
    if not f.is_file():
        return f"skip r4: no {f}"
    hz = pd.read_csv(f)
    hz = hz[(hz["segments"] == "all") & (hz["split"] == "val") & (hz["output"] == "gpu_die")]
    models = [("persistence", "Persistence", "#b0b0b0", ":", "s"), ("n4sid", "N4SID", INK2, "-.", "^"),
              ("rc_onestep", "RC, one-step trained", INK, "--", "o"),
              ("rc_multistep", "RC, multi-step trained", INK, "-", "o")]
    fig = _fig(plt, COL_W, 58)
    ax = fig.add_subplot()
    for m, lab, col, ls, mk in models:
        g = hz[hz["model"] == m].sort_values("minutes")
        ax.plot(g["minutes"], g["rmse"], ls=ls, color=col, marker=mk, ms=3.5,
                mfc="white" if m == "rc_onestep" else col, mec=col, lw=1.1, label=lab)
    notes = []
    if mc_f.is_file():
        mc = pd.read_csv(mc_f)
        mc = mc[(mc["segments"] == "all") & (mc["output"] == "gpu_die") & (mc["horizon"] == 60)
                & mc["model"].str.startswith("rc")]
        # spread the three diamonds across the 5 min line; labels placed clear of each other and the lines
        place = {"C0": (0.66, 1.12, 1.0, "left"), "C3": (1.0, 0.9, 1.0, "right"), "C4": (1.35, 1.1, 1.22, "left")}
        for c in ("C0", "C3", "C4"):
            dx, lx, ly, ha = place[c]
            g = mc[mc["controller"] == c]
            if g.empty:
                continue
            pooled = float(np.sqrt(np.sum(g["n"] * g["rmse"] ** 2) / g["n"].sum()))
            ax.plot(5 * dx, pooled, ls="none", marker="D", ms=4.5, color=CTRL_COLOR[c], mec="white", mew=0.6,
                    zorder=5)
            ax.text(5 * dx * lx, pooled * ly, CTRL_SHORT[c], ha=ha, va="center", color=INK)
            notes.append(f"{c} {pooled:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([5 / 60, 1, 5, 30], ["5 s", "1 min", "5 min", "30 min"])
    ax.minorticks_off()
    ax.set_yticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"])
    ax.set_ylim(0.8, 45)
    ax.set_xlim(5 / 60 / 1.5, 30 * 1.5)
    ax.axvline(5, color=INK2, lw=0.6, ls=":", zorder=0)
    ax.text(5 * 1.06, 0.85, "MPC horizon", color=INK2, va="bottom", ha="left")
    ax.set_xlabel("Free-run horizon")
    ax.set_ylabel("GPU-die RMSE (\u00b0C)")
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], ls="none", marker="D", ms=4.5, color=INK2, mec="white"))
    l.append("Hardware, closed loop")
    order = [0, 2, 4, 1, 3]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower left", bbox_to_anchor=(-0.17, 1.0),
              ncol=2, borderaxespad=0.0)
    _save(fig, out, "r4_horizon", plt)
    return "r4_horizon: hardware pooled 5 min RMSE " + ", ".join(notes)


def _hw_steps() -> pd.DataFrame | None:
    f = REPO / "evaluation" / "results" / "hw" / "steps.parquet"
    if not f.is_file():
        return None
    s = pd.read_parquet(f)
    s["time"] = pd.to_datetime(s["time"], utc=True)
    s["t_min"] = s.groupby(["session", "controller", "trace"])["time"].transform(lambda t: (t - t.min()).dt.total_seconds() / 60)
    return s


def _hw_dirs() -> dict[tuple[str, str], Path]:
    import json as _json
    man = REPO / "evaluation" / "results" / "hw" / "manifest.jsonl"
    out = {}
    for line in man.read_text(encoding="utf-8").splitlines():
        r = _json.loads(line)
        if r.get("accepted"):
            out[(r["controller"], r["trace"])] = REPO / "data" / "raw" / "eval" / Path(r["dir"].replace("\\", "/")).name
    return out


def _spans(t: np.ndarray, mask: np.ndarray, dt: float):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(t[a], t[b - 1] + dt) for a, b in zip(edges[::2], edges[1::2])]


def _gpu_duty(r: pd.DataFrame) -> np.ndarray:
    """GPU fan duty for plotting. steps.parquet derives duty from RPM through the signals table, whose
    first two points are 0 % at 1084 rpm and 30 % at 1085 rpm: the fan's 30 % floor. 1-3 rpm of jitter
    at the floor then reads as 0 % although the fan keeps turning (HWiNFO reports 32-33 % there). Map
    RPM over the table from its 30 % point, so the floor reads as 30 %; a stopped fan (< 500 rpm) is 0."""
    from model.data import load_signals
    tab = load_signals().fans["gpu"].duty_rpm[1:]
    rpm = r["rpm_gpu"].to_numpy(dtype=float)
    return np.where(rpm < 500, 0.0, np.interp(rpm, tab[:, 1], tab[:, 0]))


def r5_closed_loop(out: Path, plt) -> str:
    """F5. Hardware T1, C0 / C3 / C4: GPU die with T_ref and the limit, C0's throttle intervals;
    GPU fan duty with the job announcements (120 s before each pulse)."""
    s = _hw_steps()
    if s is None:
        return "skip r5: no hardware steps"
    ctrls = ("C0", "C3", "C4")
    g = s[(s["trace"] == "T1") & s["controller"].isin(ctrls)]
    dirs = _hw_dirs()
    dt = 5 / 60
    fig = _fig(plt, TEXT_W, 66)
    ax0, ax1 = fig.subplots(2, 1, sharex=True, height_ratios=[1.15, 1])
    ref = g[g["controller"] == "C4"]
    loads = _spans(ref["t_min"].to_numpy(), (ref["label"] != "idle").to_numpy(), dt)
    for ax in (ax0, ax1):
        for a, b in loads:
            ax.axvspan(a, b, color=SHADE, lw=0, zorder=0)
    ax1.text(loads[0][1] - 0.1, 4, "FurMark, 450 W", color=INK2, va="bottom", ha="right")
    for c in ctrls:
        r = g[g["controller"] == c]
        ax0.plot(r["t_min"] + dt / 2, r["t_gpu_die"], color=CTRL_COLOR[c], lw=1.5, label=CTRL_NAME[c], zorder=3)
        ax1.plot(r["t_min"] + dt / 2, _gpu_duty(r), color=CTRL_COLOR[c], lw=1.5, label=CTRL_NAME[c], zorder=3)
    c0 = g[g["controller"] == "C0"]
    thr = _spans(c0["t_min"].to_numpy(), (c0["thr_gpu"] > 0).to_numpy(), dt)
    for a, b in thr:
        ax0.plot([a, b], [87.3, 87.3], color=CTRL_COLOR["C0"], lw=3.0, solid_capstyle="butt", zorder=4)
    if thr:
        ax0.text(thr[0][0] - 0.12, 87.3, "Stock throttling", color=INK2, va="center", ha="right")
    ax0.axhline(T_LIM_GPU, color=INK, lw=0.7, zorder=2)
    ax0.axhline(T_REF_GPU, color=INK, lw=0.7, ls="--", zorder=2)
    ax0.text(20.1, T_LIM_GPU, "limit 84 \u00b0C", va="center", ha="left", color=INK2, clip_on=False)
    ax0.text(20.1, T_REF_GPU, "T$_\\mathrm{ref}$ 78 \u00b0C", va="center", ha="left", color=INK2, clip_on=False)
    ax0.set_ylim(25, 90)
    ax0.set_yticks([30, 50, 70, 90])
    ax0.set_ylabel("GPU die (\u00b0C)")
    # job announcements: from the C4 run's jobs.announce (every run gets them; only C4 uses them)
    ann = []
    d = dirs.get(("C4", "T1"))
    if d is not None and (d / "jobs.announce.parquet").is_file():
        a = pd.read_parquet(d / "jobs.announce.parquet")
        t0 = ref["time"].min()
        ann = ((pd.to_datetime(a["time"], utc=True) - t0).dt.total_seconds() / 60).tolist()
    for i, ta in enumerate(ann):
        for ax in (ax0, ax1):
            ax.axvline(ta, color=INK, lw=0.7, ls=":", zorder=2)
        ax1.annotate("job announced" if i == 0 else "", xy=(ta, 98), xytext=(ta - 0.15, 98), ha="right",
                     va="center", color=INK2)
    ax1.set_ylim(0, 105)
    ax1.set_yticks([0, 50, 100])
    ax1.set_ylabel("GPU fan duty (%)")
    ax1.set_xlabel("Time in trace T1 (min)")
    ax1.set_xlim(0, 20)
    ax1.set_xticks(range(0, 21, 2))
    ax0.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.0)
    # numbers behind the caption: die at pulse start, time for C3 to reach its pulse fan level
    notes = []
    for c in ctrls:
        r = g[g["controller"] == c]
        on = r[r["label"] != "idle"]
        late = on[on.groupby((on["label"] != on["label"].shift()).cumsum())["t_min"].transform(lambda t: t >= t.max() - 2)]
        notes.append(f"{c} die last 2 min of pulses {late['t_gpu_die'].mean():.1f} C, peak {r['t_gpu_die'].max():.1f}")
    _save(fig, out, "r5_closed_loop", plt)
    return "r5_closed_loop: " + "; ".join(notes) + f"; announcements at {[round(a, 2) for a in ann]} min"


def _sim_contrast(sim_dir: Path, a: str, b: str) -> pd.DataFrame:
    from evaluation.metrics import paired
    r = pd.read_csv(sim_dir / "runs.csv")
    return paired(r[r["controller"].isin([a, b])], baseline=b, metrics=["throttle_gpu_s", "work_rate", "j_per_unit"])


def r6_forest(sim_dir: Path, out: Path, plt) -> str:
    """F6. Effects on T1 and T4: Cx - C0 for C1, C2, C3, C4, C7, plus C4 - C3 and C4 - C7.
    Simulation mean with bootstrap 95 % CI (50 paired seeds), hardware as diamonds (one run per
    cell; continuous throughput), the +-6 % hardware detection band, GPU throttle change in s."""
    if sim_dir is None or not (sim_dir / "paired.csv").is_file():
        return "skip r6: no simulation matrix"
    hw_dir = REPO / "evaluation" / "results" / "hw"
    sp = pd.read_csv(sim_dir / "paired.csv")
    sp["vs"] = "C0"
    extra = []
    for a, b in (("C4", "C3"), ("C4", "C7")):
        p = _sim_contrast(sim_dir, a, b)
        p["vs"] = b
        extra.append(p)
    sp = pd.concat([sp, *extra], ignore_index=True)
    hp = pd.read_csv(hw_dir / "paired.csv")
    hr = pd.read_csv(hw_dir / "runs.csv")
    rows = [("C1", "C0"), ("C2", "C0"), ("C3", "C0"), ("C4", "C0"), ("C7", "C0"), ("C4", "C3"), ("C4", "C7")]
    traces = [("T1", "T1 FurMark pulses"), ("T4", "T4 LLM inference")]
    metrics = [("work_rate", "Throughput (%)", (-7.5, 7.5)), ("j_per_unit", "J per unit (%)", (-7.5, 10.5))]

    def sim_val(c, vs, tr, m):
        r = sp[(sp["controller"] == c) & (sp["vs"] == vs) & (sp["trace"] == tr) & (sp["metric"] == m)]
        if r.empty:
            return None
        r = r.iloc[0]
        if m == "throttle_gpu_s":
            return r["mean_diff"], r["ci_lo"], r["ci_hi"]
        k = 100 / r["baseline_mean"]
        return 100 * r["rel_change"], r["ci_lo"] * k, r["ci_hi"] * k

    def hw_val(c, vs, tr, m):
        if vs == "C0":
            src = f"{m}_cont" if m != "throttle_gpu_s" else m
            r = hp[(hp["controller"] == c) & (hp["trace"] == tr) & (hp["metric"] == src)]
            if r.empty:
                return None
            r = r.iloc[0]
            return r["mean_diff"] if m == "throttle_gpu_s" else 100 * r["rel_change"]
        x = hr[(hr["controller"] == c) & (hr["trace"] == tr)]
        y = hr[(hr["controller"] == vs) & (hr["trace"] == tr)]
        if x.empty or y.empty:
            return None
        col = m if m == "throttle_gpu_s" else f"{m}_cont"
        xv, yv = float(x[col].iloc[0]), float(y[col].iloc[0])
        return xv - yv if m == "throttle_gpu_s" else 100 * (xv - yv) / yv

    ypos, labels, ymap = [], [], {}
    y = 0.0
    group_y = {}
    for tr, _ in traces:
        group_y[tr] = y
        y += 1.0
        for c, vs in rows:
            ymap[(tr, c, vs)] = y
            ypos.append(y)
            labels.append(f"{c} \u2212 {vs}")
            y += 1.0
        y += 0.4
    fig = _fig(plt, COL_W, 86)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.78, 1, 1])
    axt = fig.add_subplot(gs[0, 0])
    axes = [fig.add_subplot(gs[0, 1], sharey=axt), fig.add_subplot(gs[0, 2], sharey=axt)]
    ymax = y - 0.4
    for ax in (axt, *axes):
        ax.set_ylim(ymax + 0.2, -0.6)
        ax.grid(False)
    axt.set_yticks(ypos, labels)
    axt.tick_params(axis="y", length=0, labelcolor=INK)
    axt.set_xticks([])
    for sp_ in ("left", "bottom"):
        axt.spines[sp_].set_visible(False)
    axt.set_xlim(0, 1)
    axt.text(0.55, -0.9, "Throttle \u0394 (s)\nsim (hw)", ha="center", va="bottom", color=INK)
    for tr, name in traces:
        axt.text(-0.05, group_y[tr], name, ha="right", va="center", fontweight="bold", color=INK,
                 transform=axt.get_yaxis_transform(), clip_on=False)
        for c, vs in rows:
            yy = ymap[(tr, c, vs)]
            s_ = sim_val(c, vs, tr, "throttle_gpu_s")
            h_ = hw_val(c, vs, tr, "throttle_gpu_s")
            txt = _minus(s_[0], "{:+.0f}") if s_ else ""
            if abs(s_[0]) < 0.5 if s_ else False:
                txt = "0"
            if h_ is not None:
                txt += " (" + ("0" if abs(h_) < 0.5 else _minus(h_, "{:+.0f}")) + ")"
            axt.text(0.55, yy, txt, ha="center", va="center", color=INK)
    notes = []
    for ax, (m, xlabel, xlim) in zip(axes, metrics):
        ax.axvspan(-6, 6, color=SHADE, lw=0, zorder=0)
        ax.axvline(0, color=BASE, lw=0.6, zorder=1)
        for tr, _ in traces:
            ax.axhline(group_y[tr], color="none")
            for c, vs in rows:
                yy = ymap[(tr, c, vs)]
                col = CTRL_COLOR[c] if vs == "C0" else INK
                v = sim_val(c, vs, tr, m)
                if v is not None:
                    ax.plot([v[1], v[2]], [yy, yy], color=col, lw=1.2, solid_capstyle="butt", zorder=3)
                    ax.plot(v[0], yy, "o", ms=3.6, color=col, mec="white", mew=0.5, zorder=4)
                    notes.append(f"{tr} {c}-{vs} {m} sim {v[0]:+.2f}")
                h = hw_val(c, vs, tr, m)
                if h is not None:
                    ax.plot(h, yy + 0.32, "D", ms=3.6, mfc="white", mec=col, mew=1.0, zorder=5)
                    notes.append(f"hw {h:+.2f}")
        ax.set_xlim(*xlim)
        ax.set_xticks([-6, 0, 6])
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID_R, lw=0.4)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=INK, marker="o", ms=3.6, lw=1.2, label="simulation, mean, 95 % CI"),
               Line2D([], [], color=INK, marker="D", ms=3.6, mfc="white", ls="none", label="hardware, n = 1"),
               Patch(color=SHADE, label="\u00b16 % hardware detection limit")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, borderaxespad=0.0)
    _save(fig, out, "r6_effects", plt)
    return "r6_effects: " + "; ".join(notes)


def r7_work_model(out: Path, plt) -> str:
    """F7. FurMark throughput against GPU die temperature at the 450 W limit, one point per 60 s
    FurMark loop (FPS is logged per loop, not per 5 s block), pilot and both excitation sessions.
    Each session is scaled to its own level at 55 C with the work-model slope (the pilot's FPS level
    is ~8 % above the later sessions'), so only the temperature dependence is compared."""
    from analysis.common import load_raw
    wm = json.loads((REPO / "commissioning" / "results" / "work_model.json").read_text(encoding="utf-8"))
    slope, knee = wm["gpu_slope"], wm["gpu_knee_c"]
    pts, notes = [], []
    for name in (PILOT, *EXCITE):
        d = REPO / "data" / "raw" / name
        if not (d / "jobs.perf.parquet").is_file():
            continue
        raw = load_raw(d)
        p = pd.read_parquet(d / "jobs.perf.parquet")
        p["time"] = pd.to_datetime(p["time"], utc=True)
        p = p[(p["label"] == "furmark") & p["fps_avg"].notna() & (p["bench_ms"] >= 59000)]
        nv = raw["ws_nvml"]
        rows = []
        for _, r in p.iterrows():
            w = nv[(nv["time"] > r["time"] - pd.Timedelta(milliseconds=r["bench_ms"])) & (nv["time"] <= r["time"])]
            rows.append((r["fps_avg"], w["t_gpu"].mean(), w["p_gpu_w"].mean()))
        a = pd.DataFrame(rows, columns=["fps", "t", "p"]).dropna()
        a = a[a["p"] >= 435]                                  # at the 450 W power limit
        level = np.median(a["fps"] / (1 - slope * (a["t"] - knee).clip(lower=0)))
        a["rel"] = 100 * (a["fps"] / level - 1)
        a["session"] = Path(name).name
        b = np.polyfit(a["t"], a["fps"], 1)
        notes.append(f"{Path(name).name}: n {len(a)}, free slope {100 * b[0] / a['fps'].mean():+.3f} %/K, "
                     f"r {np.corrcoef(a['t'], a['fps'])[0, 1]:+.2f}")
        pts.append(a)
    if not pts:
        return "skip r7: no FurMark perf data"
    a = pd.concat(pts)
    s = _hw_steps()
    marks = {}
    if s is not None:
        g = s[(s["trace"] == "T1") & (s["label"] != "idle")]
        for c in ("C0", "C3", "C4"):
            r = g[g["controller"] == c]
            late = r[r.groupby((r["t_min"].diff() > 0.1).cumsum())["t_min"].transform(lambda t: t >= t.max() - 2)]
            marks[c] = float(late["t_gpu_die"].mean())
    def model(t):
        return -100 * slope * (np.asarray(t, float) - knee)
    fig = _fig(plt, COL_W, 54)
    ax = fig.add_subplot()
    ax.plot(a["t"], a["rel"], "o", ms=2.8, mfc="#8a8a8a", mec="none", alpha=0.7, zorder=2,
            label=f"60 s FurMark loop (n = {len(a)}, 3 sessions)")
    tt = np.linspace(60, 88, 50)
    ax.plot(tt, model(tt), color=INK, lw=1.5, zorder=3,
            label=f"work model, {_minus(-100 * slope, '{:+.2f}')} %/K")
    ax.set_xlim(60, 88)
    ax.set_ylim(-5.5, 1.2)
    if "C0" in marks:
        mpc = np.mean([marks[c] for c in ("C3", "C4") if c in marks])
        y0, y1 = float(model(marks["C0"])), float(model(mpc))
        xa = 87.0
        ax.axvspan(mpc, marks["C0"], color=SHADE, lw=0, zorder=0)
        for x, y, lab, col, ha, dx in ((mpc, y1, f"MPC\n{mpc:.0f} °C", CTRL_COLOR["C3"], "right", -0.4),
                                      (marks["C0"], y0, f"Stock\n{marks['C0']:.0f} °C", CTRL_COLOR["C0"], "left", 0.4)):
            ax.axvline(x, color=col, lw=1.0, ls="--", zorder=1)
            ax.plot([x, xa], [y, y], color=INK2, lw=0.6, ls=":", zorder=1)
            ax.plot(x, y, "o", ms=5.5, mfc=col, mec="white", mew=0.9, zorder=5)
            ax.text(x + dx, 1.1, lab, ha=ha, va="top", color=col, fontweight="bold", linespacing=1.0)
        ax.annotate("", xy=(xa, y0), xytext=(xa, y1),
                    arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, shrinkA=0, shrinkB=0))
        ax.text(xa - 0.3, (y0 + y1) / 2, f"{y1 - y0:.1f} %", va="center", ha="right", color=INK)
        notes.append(f"T1 die last 2 min of pulses: C0 {marks['C0']:.1f}, MPC {mpc:.1f}; ceiling {y1 - y0:.2f} %")
    ax.set_xlabel("GPU die (°C), mean over each 60 s loop")
    ax.set_ylabel("Throughput vs 55 °C (%)")
    ax.legend(loc="lower left", borderaxespad=0.3, handlelength=1.4)
    _save(fig, out, "r7_work_model", plt)
    return "r7_work_model: " + "; ".join(notes)


def rp_carbon(out: Path, plt) -> str:
    """Optional passive panel: daily carbon-intensity profile (mean, IQR over the days) above the
    share of each hour the workstation was busy, 3-9 Dec 2026."""
    f = REPO / "analysis" / "results" / "passive-20261209" / "carbon_profile.csv"
    if not f.is_file():
        return f"skip rp: no {f}"
    c = pd.read_csv(f)
    fig = _fig(plt, COL_W, 52)
    ax0, ax1 = fig.subplots(2, 1, sharex=True, height_ratios=[1.3, 1])
    h = c["hour_utc"].to_numpy()
    ax0.fill_between(h, c["ci_q25"], c["ci_q75"], color=SHADE, lw=0, step="mid")
    ax0.plot(h, c["ci_mean"], color=INK, lw=1.2, drawstyle="steps-mid")
    ax0.set_ylim(220, 330)
    ax0.set_ylabel("gCO$_2$/kWh")
    ax0.text(23.4, 322, "mean, interquartile range over 6 days", ha="right", va="top", color=INK2)
    ax1.bar(h, 100 * c["busy_share"], width=0.8, color=INK2, lw=0)
    ax1.set_ylabel("Busy (%)")
    ax1.set_ylim(0, 60)
    ax1.set_xlim(-0.6, 23.6)
    ax1.set_xticks(range(0, 24, 3))
    ax1.set_xlabel("Hour of day (UTC)")
    _save(fig, out, "rp_carbon_busy", plt)
    return "rp_carbon_busy"


def build_report(run_dir: Path, sim_dir: Path | None, out: Path) -> list[str]:
    plt = report_style()
    notes = []
    for fn in (lambda: r3_sampling_xcorr(out, plt), lambda: r4_horizon(run_dir, out, plt),
               lambda: r5_closed_loop(out, plt), lambda: r6_forest(sim_dir, out, plt),
               lambda: r7_work_model(out, plt), lambda: rp_carbon(out, plt)):
        notes.append(fn())
        print(notes[-1])
    return notes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="main")
    ap.add_argument("--matrix", help="evaluation/results/<name> of the simulation matrix")
    ap.add_argument("--hw", action="store_true", help="prefer hardware runs for figure 7")
    ap.add_argument("--out", default=str(REPO / "evaluation" / "figures"))
    ap.add_argument("--report", action="store_true",
                    help="build only the report figure set (r3_ ... r7_, rp_) at final size")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(a.run) if Path(a.run).is_dir() else REPO / "model" / "runs" / a.run
    sim_dir = REPO / "evaluation" / "results" / a.matrix if a.matrix else None
    if a.report:
        notes = build_report(run_dir, sim_dir, out)
        (out / "report_figures.json").write_text(json.dumps({"run": str(run_dir), "matrix": str(sim_dir),
                                                             "notes": notes}, indent=2), encoding="utf-8")
        return
    plt = _style()
    hw_dir = REPO / "evaluation" / "results" / "hw"
    notes = [copy_component1(out), fig_horizon(run_dir, out, plt), fig_ekf(run_dir, out, plt)]
    steps, source = None, ""
    if a.hw and (hw_dir / "steps.parquet").is_file():
        steps, source = pd.read_parquet(hw_dir / "steps.parquet"), "hardware"
        steps["t"] = steps.groupby(["session", "controller", "trace"]).cumcount() * 5.0
    elif sim_dir is not None and (sim_dir / "traces.parquet").is_file():
        steps, source = pd.read_parquet(sim_dir / "traces.parquet"), "simulation"
    notes.append(fig_trace(steps, out, plt, source) if steps is not None else "skip figure 7: no runs")
    notes.append(table_results(sim_dir, hw_dir, out))
    meta = {"run": str(run_dir), "matrix": str(sim_dir) if sim_dir else None, "notes": notes}
    (out / "figures.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n".join(notes))


if __name__ == "__main__":
    main()
