"""Training and free-run evaluation of the dynamics models (design: "Multi-step accuracy").

Windows: each training window starts with `burn` steps of teacher forcing (the measured nodes are
set from the measurements, so the latent heatsink and air states settle), then runs free for L
steps; the loss is on the free-run outputs only. One-step training is L = 1; multi-step training
follows a curriculum from 5 to 60 steps. Outputs are scored as rise above ambient, normalised by
each output's training spread; missing measurements are masked.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .data import Norm, Segment, Y_NAMES
from .n4sid import LinearSS
from .thermal import ThermalModel

HORIZONS = (1, 12, 60, 360)


@dataclass
class Tensors:
    dy: torch.Tensor      # (n, 6) rise above ambient, NaN where missing
    u: torch.Tensor       # (n, 4)
    w: torch.Tensor       # (n, 3)
    p_change: np.ndarray  # (n,) |Δ(p_cpu + p_gpu)| over the previous 5 min, W (transient flag)


def to_tensors(s: Segment, period_s: float = 5.0) -> Tensors:
    """Row k holds dy of block k and the inputs of block k+1, the ones that drive the step from
    block k to block k+1. A 5 s block's mean die temperature follows the same block's power (the
    die responds within seconds): on the excitation sessions the change of the GPU die from block k
    to k+1 correlates 0.91 with the power change into block k+1 and -0.09 with the one before it.
    The last block (no next inputs) is dropped. The controller and the simulator follow the same
    convention: the EKF predicts block k from the inputs measured during block k."""
    dy = s.y - s.w[:, 2:3]
    p = s.w[:, 0] + s.w[:, 1]
    lag = int(300 / period_s)
    roll_max = pd.Series(p).rolling(lag, min_periods=1).max().to_numpy()
    roll_min = pd.Series(p).rolling(lag, min_periods=1).min().to_numpy()
    t = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
    return Tensors(t(dy[:-1]), t(s.u[1:]), t(s.w[1:]), (roll_max - roll_min)[:-1])


def _windows(data: list[Tensors], burn: int, L: int, n: int, rng: np.random.Generator):
    lens = np.array([len(d.dy) for d in data])
    ok = np.flatnonzero(lens >= burn + L + 1)
    if not len(ok):
        return None
    wts = lens[ok] - burn - L
    pick = rng.choice(ok, size=n, p=wts / wts.sum())
    starts = [int(rng.integers(burn, lens[i] - L + 1)) for i in pick]
    idx = [(i, s) for i, s in zip(pick, starts)]
    U = torch.stack([data[i].u[s - burn: s + L - 1] for i, s in idx])
    W = torch.stack([data[i].w[s - burn: s + L - 1] for i, s in idx])
    Yf = torch.stack([data[i].dy[s - burn: s] for i, s in idx])
    Yt = torch.stack([data[i].dy[s: s + L] for i, s in idx])
    x0dy = torch.stack([data[i].dy[s - burn] for i, s in idx])
    return U, W, Yf, Yt, x0dy


def window_loss(model: ThermalModel, batch, burn: int, y_std: torch.Tensor, res_l2: float = 0.0):
    U, W, Yf, Yt, x0dy = batch
    x0 = model.init_state(x0dy, U[:, 0], W[:, 0])
    Y = model.rollout(x0, U, W, Y_force=Yf, n_force=burn)
    pred = Y[:, burn - 1:]
    m = torch.isfinite(Yt)
    err = torch.where(m, (pred - torch.nan_to_num(Yt)) / y_std, torch.zeros_like(pred))
    loss = (err ** 2).sum() / m.sum().clamp(min=1)
    if res_l2 and model.res is not None:
        loss = loss + res_l2 * (model.residual_out(x0, U[:, 0], W[:, 0]) ** 2).mean()
    return loss


def train(model: ThermalModel, train: list[Tensors], val: list[Tensors], norm: Norm, mode: str = "multistep",
          iters: int = 400, batch: int = 64, burn: int = 12, lr: float = 0.03, lr_res: float = 2e-3,
          res_l2: float = 1.0, max_L: int = 60, seed: int = 0, log=print, train_rc: bool = True,
          loss_scale=None) -> dict:
    """mode: 'onestep' (L = 1) or 'multistep' (curriculum 5 -> max_L). Keeps the parameters with
    the best validation loss at the final horizon."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    # error scale per output: loss_scale (°C, signals.toml [loss_scale_c]) or, without it, the
    # training spread of each output
    y_std = torch.as_tensor(norm.dy_std if loss_scale is None else loss_scale, dtype=torch.float64)
    groups = []
    if train_rc:
        groups.append({"params": list(model.rc.parameters()), "lr": lr})
    if model.res is not None:
        groups.append({"params": list(model.res.parameters()), "lr": lr_res, "weight_decay": 1e-4})
    opt = torch.optim.Adam(groups)
    val_L = 1 if mode == "onestep" else max_L
    vrng = np.random.default_rng(seed + 99)
    vbatch = _windows(val, burn, val_L, 128, vrng) if val else None
    best, best_state, hist = float("inf"), None, []
    t0 = time.time()
    for it in range(iters):
        if mode == "onestep":
            L = 1
        else:
            L = int(round(5 + (max_L - 5) * min(1.0, it / max(1, 0.6 * iters))))
        b = _windows(train, burn, L, batch, rng)
        if b is None:
            raise ValueError(f"no training segment is longer than {burn + L + 1} blocks")
        opt.zero_grad()
        loss = window_loss(model, b, burn, y_std, res_l2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 10.0)
        opt.step()
        if it % 25 == 0 or it == iters - 1:
            with torch.no_grad():
                vl = float(window_loss(model, vbatch, burn, y_std)) if vbatch else float(loss)
            hist.append({"iter": it, "L": L, "train": float(loss), "val": vl})
            if (mode == "onestep" or L == max_L) and vl < best:
                best = vl
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            log(f"  iter {it:4d}  L={L:2d}  train {float(loss):.4f}  val {vl:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"mode": mode, "iters": iters, "best_val": best, "seconds": round(time.time() - t0, 1), "history": hist}


# --- free-run evaluation ------------------------------------------------------------------------

def starts_for(data: list[Tensors], h_max: int, every: int, burn: int):
    out = []
    for i, d in enumerate(data):
        n = len(d.dy)
        for s in range(max(burn, 60), n - 1, every):
            out.append((i, s, min(h_max, n - s)))
    return out


def freerun_errors(predict, data: list[Tensors], horizons=HORIZONS, every: int = 6, burn: int = 12,
                   transient_w: float = 50.0) -> pd.DataFrame:
    """predict(data, starts, H) -> (len(starts), H, 6) ΔT predictions of dy[s .. s+H-1] made from
    information up to s-1. Returns one row per (horizon, output, segment type) with RMSE, max |e|."""
    H = max(horizons)
    st = starts_for(data, H, every, burn)
    if not st:
        return pd.DataFrame()
    pred = predict(data, st, H)
    rows = []
    for h in horizons:
        errs = {name: {"transient": [], "steady": [], "all": []} for name in Y_NAMES}
        for b, (i, s, avail) in enumerate(st):
            if avail < h:
                continue
            d = data[i]
            tgt = d.dy[s + h - 1].numpy()
            e = pred[b, h - 1] - tgt
            kind = "transient" if d.p_change[s + h - 1] > transient_w else "steady"
            for j, name in enumerate(Y_NAMES):
                if np.isfinite(e[j]):
                    errs[name][kind].append(e[j]); errs[name]["all"].append(e[j])
        for name, kinds in errs.items():
            for kind, v in kinds.items():
                if v:
                    a = np.asarray(v)
                    rows.append({"horizon": h, "minutes": h * 5 / 60, "output": name, "segments": kind,
                                 "rmse": float(np.sqrt(np.mean(a ** 2))), "max_abs": float(np.max(np.abs(a))),
                                 "bias": float(np.mean(a)), "n": len(a)})
    return pd.DataFrame(rows)


def predict_persistence(data, starts, H):
    out = np.full((len(starts), H, 6), np.nan)
    for b, (i, s, _) in enumerate(starts):
        last = data[i].dy[s - 1].numpy()
        # carry the last valid value of each output
        if not np.isfinite(last).all():
            prev = data[i].dy[:s].numpy()
            for j in range(6):
                ok = np.flatnonzero(np.isfinite(prev[:, j]))
                last[j] = prev[ok[-1], j] if len(ok) else np.nan
        out[b] = last
    return out


def predict_greybox(model: ThermalModel, burn: int = 12):
    def f(data, starts, H):
        out = np.full((len(starts), H, 6), np.nan)
        by_len: dict[int, list[int]] = {}
        for b, (i, s, avail) in enumerate(starts):
            by_len.setdefault(min(H, len(data[i].dy) - s), []).append(b)
        with torch.no_grad():
            for h, bs in by_len.items():
                sel = [starts[b] for b in bs]
                U = torch.stack([data[i].u[s - burn: s + h - 1] for i, s, _ in sel])
                W = torch.stack([data[i].w[s - burn: s + h - 1] for i, s, _ in sel])
                Yf = torch.stack([data[i].dy[s - burn: s] for i, s, _ in sel])
                x0dy = torch.stack([data[i].dy[s - burn] for i, s, _ in sel])
                x0 = model.init_state(x0dy, U[:, 0], W[:, 0])
                Y = model.rollout(x0, U, W, Y_force=Yf, n_force=burn)
                out[bs, :h] = Y[:, burn - 1:].numpy()
        return out
    return f


def n4sid_inputs(d: Tensors) -> np.ndarray:
    return np.column_stack([d.u.numpy(), d.w[:, :2].numpy()])


def predict_n4sid(ss: LinearSS, past: int = 60):
    def f(data, starts, H):
        out = np.full((len(starts), H, 6), np.nan)
        for b, (i, s, avail) in enumerate(starts):
            d = data[i]
            v = n4sid_inputs(d)
            a = max(0, s - past)
            x = ss.init_from_past(v[a:s], d.dy[a:s].numpy())
            h = min(H, len(v) - s)
            out[b, :h] = ss.simulate(x, v[s - 1: s + h])
        return out
    return f


def n4sid_pieces(data: list[Tensors], max_gap: int = 6):
    """Segments for N4SID: outputs interpolated over short gaps, split where they stay missing."""
    pieces = []
    for d in data:
        dy = pd.DataFrame(d.dy.numpy()).interpolate(limit=max_gap, limit_area="inside").to_numpy()
        v = n4sid_inputs(d)
        ok = np.isfinite(dy).all(1)
        i, n = 0, len(ok)
        while i < n:
            if not ok[i]:
                i += 1
                continue
            j = i
            while j < n and ok[j]:
                j += 1
            if j - i >= 120:
                pieces.append((v[i:j], dy[i:j]))
            i = j
    return pieces
