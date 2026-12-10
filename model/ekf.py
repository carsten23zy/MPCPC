"""Extended Kalman filter on the grey-box model (design: "State estimation").

    python -m model.ekf <run> data/processed/excite2 [--tune] [--out folder]

Every 5 s: predict with the model (RC plus residual), F the Jacobian of one step at the current
estimate (PyTorch autograd); update with the measured nodes present in that block (a missing
source skips its rows; the prediction continues). H selects cpu_die, gpu_die and the four
array-sensor states, which lag their air nodes, so the filter estimates the air and not the probe.

R is diagonal, from the measured sensor noise (signals.toml [noise_sd]). Q is diagonal: for the
measured nodes, the variance of the model's one-step errors on training data minus R; for latent
nodes a fraction of their neighbours'. With --tune, Q (and the die sensors' R, an upper bound) is
matched per channel on the training data so each normalised innovation variance is 1; the checks
then run on validation data the tuning never saw.

Checks (one figure each): innovations zero mean and white (autocorrelation within the 95 % band),
normalised innovation squared (NIS) inside its χ² bounds, and the EKF's latent states predicting
the next 60 steps better than starting from the measurements with the latent states at their
quasi-equilibrium values.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from .data import Y_NAMES, load_session
from .fit import Tensors, to_tensors
from .thermal import NX, SENSOR_OF, Y_IDX, ThermalModel

LATENT_Q_FRACTION = 0.5
NB = 2              # bias states: CPU die, GPU die (offset-free estimation)
Q_BIAS = 1e-3       # default random-walk variance of each die bias per 5 s step, °C²
P0_BIAS = 4.0       # initial bias variance, °C²


def default_q(model: ThermalModel, R: np.ndarray, train: list[Tensors] | None = None, burn: int = 12) -> np.ndarray:
    """Diagonal Q (per 5 s step) from one-step errors of the measured nodes, minus R."""
    q_meas = np.array([0.3, 0.2, 0.02, 0.01, 0.01, 0.005]) ** 2
    if train:
        errs = []
        with torch.no_grad():
            for d in train:
                n = len(d.dy)
                if n < burn + 2:
                    continue
                x = model.init_state(d.dy[:1], d.u[:1], d.w[:1])
                xs = []
                P = model.params_now()
                for k in range(n - 1):
                    yk = d.dy[k]
                    m = torch.isfinite(yk)
                    xi = x[0].clone()
                    xi[list(Y_IDX)] = torch.where(m, yk, xi[list(Y_IDX)])
                    for j, (node, _) in enumerate(SENSOR_OF.values()):
                        if m[2 + j]:
                            xi[node] = yk[2 + j]
                    x = model.step(xi[None], d.u[k:k + 1], d.w[k:k + 1], P)
                    if k >= burn:
                        xs.append((x[0, list(Y_IDX)] - d.dy[k + 1]).numpy())
                errs.append(np.asarray(xs))
        e = np.concatenate([a for a in errs if len(a)])
        q_meas = np.maximum(np.nanvar(e, axis=0) - R, 1e-4 * np.nanvar(e, axis=0) + 1e-6)
    return q_from_meas(q_meas)


def q_from_meas(q_meas: np.ndarray) -> np.ndarray:
    """Diagonal Q from the process variances of the six measured nodes; latent nodes take a fixed
    fraction of their neighbours'."""
    Q = np.full(NX, 1e-4)
    Q[0], Q[1] = q_meas[0], q_meas[1]
    for j, (node, s) in enumerate(SENSOR_OF.values()):
        Q[node] = q_meas[2 + j]
        Q[s] = 1e-6                                 # the probe follows its air node (no own noise)
    Q[2] = LATENT_Q_FRACTION * Q[0] * 0.05          # heatsinks move slowly
    Q[3] = LATENT_Q_FRACTION * Q[1] * 0.05
    Q[4] = LATENT_Q_FRACTION * Q[6]
    Q[5] = LATENT_Q_FRACTION * Q[6]
    Q[10] = 1e-4                                    # Levoit airflow (0-1)
    return Q


@dataclass
class EKFResult:
    x: np.ndarray            # (n, NX) posterior ΔT states
    bias: np.ndarray         # (n, 2) posterior die biases (measured die = model die + bias), °C
    innov: np.ndarray        # (n, 6) innovations (NaN where not measured)
    S_diag: np.ndarray       # (n, 6) predicted innovation variances
    nis: np.ndarray          # (n,) normalised innovation squared
    dof: np.ndarray          # (n,) measured rows
    loglik: float


class EKF:
    """Batched over B independent runs (B = 1 for one session). Missing measurements get an
    effectively infinite R, which is the same as skipping their rows in the update.

    Offset-free estimation: besides the model state x the filter carries a bias d per die, a
    random walk (variance q_bias per step) with measured die = model die + d. It absorbs the
    model's slow errors, which otherwise leave the die innovations biased and coloured (run fit3:
    autocorrelation 0.2-0.5 out to 100 s), and the MPC adds it to its predicted die temperatures.
    x and d share one covariance P (NX + 2)."""

    BIG = 1e12

    def __init__(self, model: ThermalModel, R_sd: np.ndarray, Q: np.ndarray, P0_scale: float = 4.0,
                 use: np.ndarray | None = None, q_bias: float = Q_BIAS):
        self.model = model
        # outputs used in the update; one that is the ambient reference itself (its rise is 0 by
        # construction) carries no information and is left out
        self.use = np.ones(6, bool) if use is None else np.asarray(use, bool)
        self.R = np.asarray(R_sd, float) ** 2
        self.q_bias = float(q_bias)         # < 0: no bias states (they stay 0)
        NA = NX + NB
        self.Q = np.diag(np.concatenate([np.asarray(Q, float), np.full(NB, max(self.q_bias, 0.0))]))
        self.H = np.zeros((6, NA))
        for i, j in enumerate(Y_IDX):
            self.H[i, j] = 1.0
        self.H[0, NX] = self.H[1, NX + 1] = 1.0     # die readings include their bias
        self.P0_scale = P0_scale
        self.x: np.ndarray | None = None      # (B, NX) model state
        self.d: np.ndarray | None = None      # (B, 2) die biases
        self.P: np.ndarray | None = None      # (B, NX + 2, NX + 2)
        self._params = model.params_now()

    def refresh_params(self) -> None:
        self._params = self.model.params_now()

    def reset(self, dy: np.ndarray, u: np.ndarray, w: np.ndarray) -> None:
        """dy, u, w: (B, ·) or (·) for one run."""
        t = lambda a: torch.as_tensor(np.atleast_2d(np.asarray(a, float)), dtype=torch.float64)  # noqa: E731
        with torch.no_grad():
            self.x = self.model.init_state(t(dy), t(u), t(w)).numpy()
        self.d = np.zeros((len(self.x), NB))
        P = np.diag(np.concatenate([np.full(NX, self.P0_scale), np.full(NB, P0_BIAS if self.q_bias >= 0 else 0.0)]))
        P[10, 10] = 0.05
        self.P = np.repeat(P[None], len(self.x), axis=0)

    def _f(self, x: np.ndarray, u: np.ndarray, w: np.ndarray):
        ut = torch.as_tensor(np.atleast_2d(np.asarray(u, float)), dtype=torch.float64)
        wt = torch.as_tensor(np.atleast_2d(np.asarray(w, float)), dtype=torch.float64)
        xt = torch.as_tensor(x, dtype=torch.float64)
        P = {k: v.detach() for k, v in self._params.items()}

        def step_sum(xx):              # runs are independent: d(sum_b f_b)/dx_b = df_b/dx_b
            return self.model.step(xx, ut, wt, P).sum(0)
        J = torch.autograd.functional.jacobian(step_sum, xt, vectorize=True)   # (NX, B, NX)
        with torch.no_grad():
            xn = self.model.step(xt, ut, wt, P)
        return xn.numpy(), J.permute(1, 0, 2).numpy()

    def predict(self, u, w) -> None:
        self.x, F = self._f(self.x, u, w)
        Fa = np.zeros((len(F), NX + NB, NX + NB))
        Fa[:, :NX, :NX] = F
        Fa[:, NX:, NX:] = np.eye(NB)                # biases: random walk
        self.P = Fa @ self.P @ Fa.transpose(0, 2, 1) + self.Q
        self.x[:, 10] = np.clip(self.x[:, 10], 0, 1.2)

    def update(self, dy: np.ndarray):
        """dy: (B, 6) rise above ambient, NaN = not measured. Returns innovations, their predicted
        variances, NIS, measured-row count and log-likelihood per run."""
        dy = np.atleast_2d(np.asarray(dy, float)).copy()
        dy[:, ~self.use] = np.nan
        m = np.isfinite(dy)
        B = len(dy)
        Rb = np.where(m, self.R, self.BIG)
        S = np.einsum("ij,bjk,lk->bil", self.H, self.P, self.H) + np.eye(6)[None] * Rb[:, None, :]
        xa = np.concatenate([self.x, self.d], axis=1)
        v = np.where(m, dy - xa @ self.H.T, 0.0)
        Sinv = np.linalg.inv(S)
        K = self.P @ self.H.T @ Sinv                                   # (B, NX + 2, 6)
        xa = xa + np.einsum("bij,bj->bi", K, v)
        self.x, self.d = xa[:, :NX], xa[:, NX:]
        IKH = np.eye(NX + NB)[None] - K @ self.H
        self.P = IKH @ self.P @ IKH.transpose(0, 2, 1) + K @ (np.eye(6)[None] * Rb[:, None, :]) @ K.transpose(0, 2, 1)
        innov = np.where(m, v, np.nan)
        S_diag = np.where(m, np.diagonal(S, axis1=1, axis2=2), np.nan)
        nis = np.einsum("bi,bij,bj->b", v, Sinv, v)
        dof = m.sum(1)
        logdet = np.array([np.sum(np.log(np.diagonal(S[b])[m[b]])) if m[b].any() else 0.0 for b in range(B)])
        ll = np.where(dof > 0, -0.5 * (nis + logdet + dof * np.log(2 * np.pi)), 0.0)
        nis = np.where(dof > 0, nis, np.nan)
        return innov, S_diag, nis, dof, ll

    def run(self, d: Tensors) -> EKFResult:
        n = len(d.dy)
        dy, u, w = d.dy.numpy(), d.u.numpy(), d.w.numpy()
        self.reset(dy[0], u[0], w[0])
        X = np.zeros((n, NX)); D = np.zeros((n, NB)); I = np.full((n, 6), np.nan); Sd = np.full((n, 6), np.nan)
        nis = np.full(n, np.nan); dof = np.zeros(n, int); ll = 0.0
        X[0] = self.x[0]
        for k in range(1, n):
            self.predict(u[k - 1], w[k - 1])
            i_, s_, n_, d_, l_ = self.update(dy[k][None])
            I[k], Sd[k], nis[k], dof[k] = i_[0], s_[0], n_[0], d_[0]
            ll += float(l_[0])
            X[k], D[k] = self.x[0], self.d[0]
        return EKFResult(X, D, I, Sd, nis, dof, ll)


def innovation_checks(res: EKFResult, skip: int = 24, max_lag: int = 20) -> dict:
    """Zero mean (t-test), whiteness (share of autocorrelations within ±1.96/√n), NIS consistency."""
    out = {}
    for j, name in enumerate(Y_NAMES):
        v = res.innov[skip:, j] / np.sqrt(res.S_diag[skip:, j])
        v = v[np.isfinite(v)]
        if len(v) < 30:
            continue
        ac = [float(np.corrcoef(v[:-k], v[k:])[0, 1]) for k in range(1, max_lag + 1)]
        band = 1.96 / np.sqrt(len(v))
        out[name] = {"n": len(v), "mean": float(v.mean()), "sd": float(v.std()),
                     "p_zero_mean": float(stats.ttest_1samp(v, 0).pvalue),
                     "acf": ac, "band": band, "white_share": float(np.mean(np.abs(ac) <= band))}
    nis, dof = res.nis[skip:], res.dof[skip:]
    ok = np.isfinite(nis) & (dof > 0)
    if ok.any():
        N, tot = int(ok.sum()), int(dof[ok].sum())
        lo, hi = stats.chi2.ppf(0.025, tot) / N, stats.chi2.ppf(0.975, tot) / N
        out["nis"] = {"mean": float(nis[ok].mean()), "expected": tot / N, "lo95": float(lo), "hi95": float(hi),
                      "consistent": bool(lo <= nis[ok].mean() <= hi),
                      "share_inside_95": float(np.mean((nis[ok] >= stats.chi2.ppf(0.025, dof[ok]))
                                                       & (nis[ok] <= stats.chi2.ppf(0.975, dof[ok]))))}
    return out


def latent_check(model: ThermalModel, d: Tensors, res: EKFResult, horizon: int = 60, every: int = 24) -> dict:
    """60-step free-run RMSE starting from the EKF state (with and without its die biases held over
    the horizon, as the MPC does) vs from the measurements alone (latent states at
    quasi-equilibrium)."""
    starts = list(range(max(48, every), len(d.dy) - horizon, every))
    if not starts:
        return {}
    with torch.no_grad():
        U = torch.stack([d.u[s: s + horizon] for s in starts])
        W = torch.stack([d.w[s: s + horizon] for s in starts])
        x_ekf = torch.as_tensor(res.x[starts], dtype=torch.float64)
        x_meas = model.init_state(d.dy[starts], d.u[starts], d.w[starts])
        tgt = torch.stack([d.dy[s + 1: s + horizon + 1] for s in starts])
        bias = np.zeros((len(starts), 1, 6))
        bias[:, 0, :NB] = res.bias[starts]
        out = {}
        for name, x0, off in (("ekf_bias", x_ekf, bias), ("ekf", x_ekf, 0.0), ("measured_equilibrium", x_meas, 0.0)):
            Y = model.rollout(x0, U, W)
            e = Y.numpy() + off - tgt.numpy()
            out[name] = {n: float(np.sqrt(np.nanmean(e[:, :, j] ** 2))) for j, n in enumerate(Y_NAMES)}
    out["starts"] = len(starts)
    return out


def used_outputs(sig) -> np.ndarray:
    """False for an output measured by the same columns as the ambient reference."""
    amb = list(sig.columns.get("t_amb", []))
    return np.array([list(sig.columns.get(n, [])) != amb for n in Y_NAMES])


def build(bundle, train: list[Tensors] | None = None) -> EKF:
    R_sd = np.array([bundle.sig.noise_sd[k] for k in Y_NAMES])
    q_path = bundle.path / "ekf_q.json"
    if q_path.is_file():
        d = json.loads(q_path.read_text())
        Q = np.asarray(d["Q"], float)
        R_sd = np.asarray(d.get("R_sd", R_sd), float)
        q_bias = float(d.get("q_bias", -1.0))        # files written before the bias states: none
    else:
        Q = default_q(bundle.model, R_sd ** 2, train)
        q_bias = Q_BIAS
    return EKF(bundle.model, R_sd, Q, use=used_outputs(bundle.sig), q_bias=q_bias)


DIE = (0, 1)        # die sensors: their R (signals.toml) is an upper bound, so tuning may lower it


def tune(bundle, train: list[Tensors], val: list[Tensors], iters: int = 5, skip: int = 24,
         q_bias_grid=(-1.0, 0.0, 1e-4, 1e-3, 1e-2)) -> dict:
    """Covariance matching (match_q) for each die-bias variance in q_bias_grid (-1 = no bias
    states, 0 = a constant offset estimated from the data, > 0 = a random walk). Keeps the one
    whose 60-step GPU die prediction on the training data, starting from the EKF with its bias held
    over the horizon as the MPC does, is best; ties within 0.02 °C go to the earlier (slower) grid
    entry. The one-step log-likelihood is recorded but not used: on run fit3 it picked the fastest
    bias (0.01), which tracks short-lived errors and made the 60-step predictions worse. Writes
    ekf_q.json with Q, R and q_bias; the validation log-likelihood is recorded, not used."""
    use = used_outputs(bundle.sig)
    runs = {}
    for qb in q_bias_grid:
        r = match_q(bundle, train, iters, skip, qb)
        f = EKF(bundle.model, r["R_sd"], r["Q"], use=use, q_bias=qb)
        se, n = 0.0, 0
        for d in train:
            lc = latent_check(bundle.model, d, f.run(d), every=12)
            if lc:
                se += lc["ekf_bias"]["gpu_die"] ** 2 * lc["starts"]; n += lc["starts"]
        r["gpu60"] = float(np.sqrt(se / n)) if n else float("inf")
        runs[qb] = r
        print(f"  q_bias {qb:g}: train loglik {r['train_loglik']:.0f}  GPU 60-step {r['gpu60']:.3f}  v {r['history'][-1]['v']}")
    lo = min(r["gpu60"] for r in runs.values())
    best = next(k for k in q_bias_grid if runs[k]["gpu60"] <= lo + 0.02)
    r = runs[best]
    f = EKF(bundle.model, r["R_sd"], r["Q"], use=use, q_bias=best)
    val_ll = sum(f.run(d).loglik for d in val)
    (bundle.path / "ekf_q.json").write_text(json.dumps({
        "Q": r["Q"].tolist(), "R_sd": r["R_sd"].tolist(), "q_bias": best,
        "method": "per-channel covariance matching on train; q_bias by train log-likelihood",
        "train_loglik": {str(k): v["train_loglik"] for k, v in runs.items()},
        "train_gpu60": {str(k): v["gpu60"] for k, v in runs.items()}, "val_loglik": val_ll,
        "history": r["history"]}, indent=2))
    return {"q_bias": best, "R_sd": np.round(r["R_sd"], 3).tolist(),
            "train_loglik": {k: round(v["train_loglik"]) for k, v in runs.items()},
            "train_gpu60": {k: round(v["gpu60"], 3) for k, v in runs.items()}, "val_loglik": val_ll}


def match_q(bundle, train: list[Tensors], iters: int = 5, skip: int = 24, q_bias: float = 0.0) -> dict:
    """Per-channel covariance matching on the training data (validation stays independent for the
    checks): each pass runs the filter and rescales every measured node's process variance so its
    normalised innovation variance moves to 1 (S = HPH' + R, so q_j <- (v_j S_j - R_j) times the
    share of S_j that is not R_j). A die sensor whose innovations are smaller than its R alone gets
    its R lowered instead (its R is an upper bound)."""
    use = used_outputs(bundle.sig)
    R_sd = np.array([bundle.sig.noise_sd[k] for k in Y_NAMES])
    R = R_sd ** 2
    Q0 = default_q(bundle.model, R, train)
    q = np.array([Q0[0], Q0[1]] + [Q0[node] for node, _ in SENSOR_OF.values()])
    hist = []
    for it in range(iters):
        f = EKF(bundle.model, np.sqrt(R), q_from_meas(q), use=use, q_bias=q_bias)
        I, S, ll = [], [], 0.0
        for d in train:
            res = f.run(d)
            I.append(res.innov[skip:]); S.append(res.S_diag[skip:]); ll += res.loglik
        I, S = np.concatenate(I), np.concatenate(S)
        v = np.nanmean(I ** 2 / S, axis=0)                 # normalised innovation variance
        Sm = np.nanmean(S, axis=0)
        hist.append({"iter": it, "v": np.round(v, 3).tolist(), "train_loglik": ll})
        for j in range(6):
            if not use[j] or not np.isfinite(v[j]):
                continue
            target = v[j] * Sm[j]                          # the innovation variance actually seen
            if j in DIE and target < R[j]:
                R[j] = max(0.8 * target, 0.01)             # sensor quieter than assumed
            share = max(Sm[j] - R[j], 1e-9) / Sm[j]
            q[j] = float(np.clip(q[j] * max(target - R[j], 1e-6) / max(Sm[j] - R[j], 1e-9), 1e-6, 25.0))                 if share > 1e-6 else q[j]
    Q = q_from_meas(q)
    ll = sum(EKF(bundle.model, np.sqrt(R), Q, use=use, q_bias=q_bias).run(d).loglik for d in train)
    return {"Q": Q, "R_sd": np.sqrt(R), "q_meas": q, "history": hist, "train_loglik": ll}


def main() -> None:
    from .bundle import load_bundle
    from .data import split_sessions
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="model run folder or name under model/runs")
    ap.add_argument("session", nargs="?", help="data/processed/<session> to check on (a held-out one); "
                                               "default: the run's validation data")
    ap.add_argument("--tune", action="store_true", help="tune the Q scale on the run's validation data first")
    ap.add_argument("--out", help="folder for ekf_checks.json and ekf_innovations.parquet (default: the run)")
    a = ap.parse_args()
    b = load_bundle(a.run)
    sessions = [load_session(p, b.sig) for p in b.meta["sessions"]]
    sp = split_sessions(sessions, b.meta["split"]["val_last_s"], b.meta["split"]["buffer_s"], b.sig.period_s)
    va = [to_tensors(s) for s in sp.val]
    if a.tune:
        tr = [to_tensors(s) for s in sp.train]
        print("Q tuning:", tune(b, tr, va))
    f = build(b)
    segs = [to_tensors(s) for s in load_session(a.session, b.sig)] if a.session else va
    print("checking on", a.session or "the validation data (Q and R are tuned on the training data)")
    out = Path(a.out) if a.out else b.path
    out.mkdir(parents=True, exist_ok=True)
    checks, frames = [], []
    for i, d in enumerate(segs):
        res = f.run(d)
        c = innovation_checks(res)
        c["latent"] = latent_check(b.model, d, res)
        checks.append(c)
        df = pd.DataFrame(res.innov, columns=[f"innov_{n}" for n in Y_NAMES])
        df[[f"S_{n}" for n in Y_NAMES]] = res.S_diag
        df["nis"], df["dof"], df["segment"] = res.nis, res.dof, i
        df[["hs_cpu", "hs_gpu", "air_cpu", "air_gpu", "q_lev"]] = res.x[:, [2, 3, 4, 5, 10]]
        df[["bias_cpu", "bias_gpu"]] = res.bias
        frames.append(df)
    (out / "ekf_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    pd.concat(frames).to_parquet(out / "ekf_innovations.parquet")
    for i, c in enumerate(checks):
        print(f"segment {i}: NIS {c.get('nis', {})}")
        for n in Y_NAMES:
            if n in c:
                print(f"  {n:8s} mean {c[n]['mean']:+.3f} sd {c[n]['sd']:.2f} white {c[n]['white_share']:.0%}")
        print("  latent check (60-step RMSE):", c["latent"])


if __name__ == "__main__":
    main()
