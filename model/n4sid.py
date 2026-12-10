"""Linear state-space baseline identified with N4SID (subspace identification).

    x_{k+1} = A x_k + B v_k,   dy_k = C x_k + D v_k,   v = (levoit, rpm x3, p_cpu, p_gpu)

on outputs as rise above ambient (the same ΔT the grey-box model predicts). Inputs and outputs are
standardised with the training statistics before identification.

Algorithm (Van Overschee & De Moor): block Hankel matrices of past and future inputs and outputs;
the oblique projection of future outputs along future inputs onto the past, O_i = Y_f /_{U_f} W_p,
computed as the W_p part of a least-squares regression of Y_f on [W_p; U_f]; an SVD of O_i
projected onto the orthogonal complement of U_f (MOESP-type weighting) gives the order and the
extended observability matrix Γ_i; the state sequence is X = Γ_i^+ O_i, and (A, B, C, D) follow by
least squares on consecutive states. Several segments contribute Hankel columns side by side.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _hankel(a: np.ndarray, start: int, rows: int, cols: int) -> np.ndarray:
    """Block Hankel: block row r holds a[start + r + j] for j < cols, stacked over channels."""
    return np.vstack([a[start + r: start + r + cols].T for r in range(rows)])


@dataclass
class LinearSS:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    v_mean: np.ndarray
    v_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray
    sv: np.ndarray                    # singular values (order selection evidence)

    @property
    def n(self) -> int:
        return self.A.shape[0]

    def _v(self, v):
        return (np.asarray(v, float) - self.v_mean) / self.v_std

    def init_from_past(self, v_past: np.ndarray, dy_past: np.ndarray) -> np.ndarray:
        """State at the END of a past window, from that window's inputs and outputs only
        (least squares for the state at its start, then propagated)."""
        vs = self._v(v_past)
        ys = (np.asarray(dy_past, float) - self.y_mean) / self.y_std
        m = len(vs)
        rows, rhs = [], []
        Ak = np.eye(self.n)
        forced = np.zeros(self.n)
        for t in range(m):
            yt = ys[t]
            pred_forced = self.C @ forced + self.D @ vs[t]
            ok = np.isfinite(yt)
            if ok.any():
                rows.append((self.C @ Ak)[ok])
                rhs.append((yt - pred_forced)[ok])
            forced = self.A @ forced + self.B @ vs[t]
            Ak = self.A @ Ak
        if not rows:
            x0 = np.zeros(self.n)
        else:
            x0, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
        x = x0
        for t in range(m - 1):
            x = self.A @ x + self.B @ vs[t]
        return x                      # state at the window's last sample

    def simulate(self, x0: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Free run from the state at time k (x0) with inputs v[0] = v_k ... v[N] = v_{k+N}:
        returns dy_{k+1} ... dy_{k+N} (N = len(v) - 1)."""
        vs = self._v(v)
        x = np.asarray(x0, float)
        out = []
        for t in range(len(vs) - 1):
            x = self.A @ x + self.B @ vs[t]
            out.append(self.C @ x + self.D @ vs[t + 1])
        return np.asarray(out).reshape(-1, len(self.y_mean)) * self.y_std + self.y_mean

    def to_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("A", "B", "C", "D", "v_mean", "v_std", "y_mean", "y_std", "sv")}

    @staticmethod
    def from_dict(d: dict) -> "LinearSS":
        return LinearSS(*(np.asarray(d[k], float) for k in ("A", "B", "C", "D", "v_mean", "v_std",
                                                            "y_mean", "y_std", "sv")))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @staticmethod
    def load(path) -> "LinearSS":
        return LinearSS.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def n4sid(pieces: list[tuple[np.ndarray, np.ndarray]], order: int | None = None, i: int = 15,
         max_order: int = 12, energy: float = 0.995) -> LinearSS:
    """pieces: [(v (N, m), dy (N, l)), ...] with no NaNs. order None: smallest order whose singular
    values hold `energy` of the total (capped at max_order)."""
    V = np.concatenate([p[0] for p in pieces])
    Y = np.concatenate([p[1] for p in pieces])
    vm, vs = V.mean(0), V.std(0)
    vs = np.where(vs > 1e-9, vs, 1.0)
    ym, ys = Y.mean(0), Y.std(0)
    ys = np.where(ys > 1e-9, ys, 1.0)
    Up, Uf, Yp, Yf = [], [], [], []
    for v, y in pieces:
        vn, yn = (v - vm) / vs, (y - ym) / ys
        cols = len(vn) - 2 * i + 1
        if cols < 1:
            continue
        Up.append(_hankel(vn, 0, i, cols)); Uf.append(_hankel(vn, i, i, cols))
        Yp.append(_hankel(yn, 0, i, cols)); Yf.append(_hankel(yn, i, i, cols))
    if not Up:
        raise ValueError("segments too short for N4SID")
    Up, Uf, Yp, Yf = (np.hstack(a) for a in (Up, Uf, Yp, Yf))
    Wp = np.vstack([Up, Yp])
    R = np.vstack([Wp, Uf])
    L, *_ = np.linalg.lstsq(R.T, Yf.T, rcond=None)       # Yf ≈ L.T @ R
    L = L.T
    Lw = L[:, : Wp.shape[0]]
    O = Lw @ Wp
    # project out the future inputs (MOESP weighting) for the SVD
    G = Uf @ Uf.T
    Opi = O - (O @ Uf.T) @ np.linalg.solve(G + 1e-9 * np.eye(len(G)), Uf)
    Uo, S, _ = np.linalg.svd(Opi, full_matrices=False)
    if order is None:
        c = np.cumsum(S ** 2) / np.sum(S ** 2)
        order = int(min(max_order, np.searchsorted(c, energy) + 1))
    Gam = Uo[:, :order] * np.sqrt(S[:order])
    X = np.linalg.pinv(Gam) @ O
    # consecutive columns within each piece are consecutive time steps
    xs0, xs1, vv, yy = [], [], [], []
    col = 0
    for v, y in pieces:
        cols = len(v) - 2 * i + 1
        if cols < 2:
            col += max(cols, 0)
            continue
        Xs = X[:, col: col + cols]
        vn = ((v - vm) / vs)[i: i + cols]
        yn = ((y - ym) / ys)[i: i + cols]
        xs0.append(Xs[:, :-1]); xs1.append(Xs[:, 1:]); vv.append(vn[:-1].T); yy.append(yn[:-1].T)
        col += cols
    X0, X1, VV, YY = (np.hstack(a) for a in (xs0, xs1, vv, yy))
    Z = np.vstack([X0, VV])
    Th, *_ = np.linalg.lstsq(Z.T, np.vstack([X1, YY]).T, rcond=None)
    Th = Th.T
    n = order
    A, B = Th[:n, :n], Th[:n, n:]
    C, D = Th[n:, :n], Th[n:, n:]
    return LinearSS(A, B, C, D, vm, vs, ym, ys, S[: max(order, 20)])
