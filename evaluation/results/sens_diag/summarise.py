import sys, numpy as np, pandas as pd
pd.set_option("display.width", 250)
R = pd.read_csv(sys.argv[1])
rows = []
for (v, t), g in R.groupby(["variant", "trace"], sort=False):
    P = g.pivot_table(index="seed", columns="controller", values=["j_per_unit", "work_rate", "throttle_gpu_s", "peak_gpu_c", "gpu_at_start", "levoit_mean", "above_ref_s", "duty_gpu_pre"])
    r = {"variant": v, "trace": t}
    for m, lab in (("j_per_unit", "J"), ("work_rate", "W")):
        for a, b in (("C3", "C0"), ("C4", "C0"), ("C4", "C3"), ("C4", "C7")):
            d = (P[m][a] - P[m][b]) / P[m][b] * 100
            r[f"{lab}{a[1]}-{b[1]}"] = f"{d.mean():+.2f}"
    for a, b in (("C4", "C3"), ("C4", "C7")):
        d = P["work_rate"][a] - P["work_rate"][b]
        se = (P["work_rate"][a] / P["work_rate"][b] * 100 - 100).std(ddof=1) / 2
        r[f"se W{a[1]}-{b[1]}"] = f"{se:.2f}"
    r["thr0"] = P["throttle_gpu_s"]["C0"].mean(); r["thr3/4/7"] = "/".join(f"{P['throttle_gpu_s'][c].mean():.0f}" for c in ("C3", "C4", "C7"))
    r["Tstart3/4"] = f"{P['gpu_at_start']['C3'].mean():.1f}/{P['gpu_at_start']['C4'].mean():.1f}"
    r["pk0/3/4/7"] = "/".join(f"{P['peak_gpu_c'][c].mean():.0f}" for c in ("C0", "C3", "C4", "C7"))
    r["lev3/4"] = f"{P['levoit_mean']['C3'].mean():.1f}/{P['levoit_mean']['C4'].mean():.1f}"
    r["aboveRef3/4"] = f"{P['above_ref_s']['C3'].mean():.0f}/{P['above_ref_s']['C4'].mean():.0f}"
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
