"""Grey-box RC thermal network with an optional neural residual (design: "Learned dynamics model").

States are temperature rises above room ambient (°C), except the Levoit airflow state:

    0 cpu_die  1 gpu_die  2 cpu_hs  3 gpu_hs  4 air_cpu  5 air_gpu  6 exh  7 port  8 stbd  9 lev
    10 q_lev (effective Levoit airflow, 0-1)
    11-14 s_exh, s_port, s_stbd, s_lev: first-order sensor states of the array boards

Measured outputs (H): cpu_die, gpu_die, s_exh, s_port, s_stbd, s_lev. Latent: both heatsinks, both
halves' case air, the Levoit airflow (and the true air temperatures behind the lagged sensors).

Each node is an RC energy balance. Conductances to moving air follow the forced-convection prior
h ∝ q^0.8; each fan's airflow q is a learned monotone map of its RPM (q = (rpm/rpm_max)^β), the
Levoit's a learned monotone 13-entry lookup on its level followed by a first-order lag. The
chassis fan sets case-air exchange with the exhaust, the CPU-cooler fan the CPU heatsink-to-air
conductance and the GPU fan the GPU heatsink-to-air conductance (and some GPU-side exchange).

Integration: 5 s steps split into substeps, each a linearly implicit (semi-implicit) Euler update
x_i <- (x_i + dt a_i / C_i) / (1 + dt b_i / C_i), where a node's balance is C dT/dt = a - b T.
It is unconditionally stable for these diagonally dominant networks, so fast die nodes cannot
blow up the rollout.
"""
from __future__ import annotations

import math

import torch
from torch import nn

STATE_NAMES = ("cpu_die", "gpu_die", "cpu_hs", "gpu_hs", "air_cpu", "air_gpu", "exh", "port", "stbd",
               "lev", "q_lev", "s_exh", "s_port", "s_stbd", "s_lev")
NX = len(STATE_NAMES)
NT = 10                          # physical temperature nodes (the residual acts on these)
Y_IDX = (0, 1, 11, 12, 13, 14)   # measured: cpu_die, gpu_die and the four array sensor states
SENSOR_OF = {"exh": (6, 11), "port": (7, 12), "stbd": (8, 13), "lev": (9, 14)}
LATENT = (2, 3, 4, 5, 10)

# Physically sized initial values (W/K, J/K, 1/s); see the docstring of RCParams.
_INIT = {
    # capacities, J/K
    "C_cd": 10.0, "C_gd": 60.0, "C_ch": 400.0, "C_gh": 1200.0, "C_ac": 300.0, "C_ag": 400.0, "C_e": 150.0,
    # die -> heatsink, W/K. The CPU's grows with its power, G_dhc (1 + G_dhc_p P_cpu / 100 W): the
    # package sensor reads the hottest core, and the same watts on more cores give a lower peak
    # (excitation: 0.9-1.0 K/W above the room at 30-50 W on a few cores, 0.55 K/W at 130 W all-core).
    "G_dhc": 3.5, "G_dhc_p": 1.0, "G_dhg": 40.0,
    # heatsink -> case air: still-air part and fan-driven part (times q^0.8)
    "G_hac0": 0.8, "G_hac1": 4.0, "G_hag0": 3.0, "G_hag1": 30.0,
    # case-air exchange with the intake air: still part, chassis-fan part, GPU-fan part (GPU side)
    "V_c0": 2.0, "V_c1": 12.0, "V_g0": 5.0, "V_g1": 25.0, "V_g2": 15.0,
    # air between the two halves, panel loss of each half to the room
    "G_x": 2.0, "G_pan": 1.0,
    # exhaust: from the case air (chassis-fan driven) and to the room
    "E_0": 4.0, "E_1": 20.0, "E_amb": 3.0,
    # outside nodes, rates 1/s: panel coupling, loss to room, Levoit stream on the port and the
    # starboard panel (separate: the solid front panel splits the stream unevenly; in the excitation
    # sessions it cooled the port side's air by up to 9 K and barely moved the starboard side's)
    "k_pc": 1 / 300, "k_pa": 1 / 120, "k_lvp": 1 / 60, "k_lvs": 1 / 60, "k_lev": 1 / 40,
    # Levoit airflow lag, s
    "tau_q": 10.0,
}


# Optional physical bounds (RCParams(bounded=True), recorded as "bounded" in a run's meta.json).
# fit3_rc, unbounded, put the exhaust node at 1100 J/K, the CPU-side case air at 2.9 J/K (less than
# the air in it) and coupled the Levoit stream 14x more strongly to the starboard (GPU) side than to
# the port (CPU) side, the reverse of the pooled data (the Levoit cools the port side's air by up to
# 9 K and barely moves the starboard side's). A bounded parameter is lo + (hi - lo) sigmoid(raw);
# k_lvs is k_lvp times a share in (0, 1).
BOUNDS = {"C_e": (50.0, 500.0), "C_ac": (30.0, 1000.0)}
SHARE_OF = {"k_lvs": ("k_lvp", 0.3)}      # name -> (reference parameter, initial share)


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def _inv_softplus(x: float) -> float:
    return x + math.log(-math.expm1(-x))


class RCParams(nn.Module):
    """Positive parameters stored as log values; shares and recirculation as logits."""

    def __init__(self, sensor_tau_s: dict[str, float] | None = None, bounded: bool = False):
        super().__init__()
        self.bounded = bounded
        init = {k: math.log(v) for k, v in _INIT.items()}
        if bounded:      # the same slots hold the unconstrained value of a bounded parameter
            for k, (lo, hi) in BOUNDS.items():
                init[k] = _logit((_INIT[k] - lo) / (hi - lo))
            for k, (_, share) in SHARE_OF.items():
                init[k] = _logit(share)
        self.log = nn.ParameterDict({k: nn.Parameter(torch.tensor(v, dtype=torch.float64))
                                     for k, v in init.items()})
        self.w_cpu_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))     # exhaust mix share
        self.recirc_logit = nn.Parameter(torch.tensor(-3.0, dtype=torch.float64))   # exhaust -> Levoit intake
        self.fan_beta_log = nn.Parameter(torch.zeros(3, dtype=torch.float64))        # q = r^beta per fan
        # Levoit level map: 12 positive increments, normalised so m(0) = 0 and m(12) = 1.
        self.lev_inc = nn.Parameter(torch.full((12,), _inv_softplus(1.0), dtype=torch.float64))
        tau = sensor_tau_s or {}
        self.register_buffer("sensor_tau", torch.tensor([float(tau.get(k, 30.0)) for k in SENSOR_OF],
                                                        dtype=torch.float64))

    def p(self, name: str) -> torch.Tensor:
        if self.bounded:
            if name in BOUNDS:
                lo, hi = BOUNDS[name]
                return lo + (hi - lo) * torch.sigmoid(self.log[name])
            if name in SHARE_OF:
                return self.p(SHARE_OF[name][0]) * torch.sigmoid(self.log[name])
        return torch.exp(self.log[name])

    def lev_map(self, level: torch.Tensor) -> torch.Tensor:
        inc = nn.functional.softplus(self.lev_inc)
        m = torch.cat([inc.new_zeros(1), torch.cumsum(inc, 0)]) / inc.sum()
        lv = level.clamp(0, 12)
        lo = lv.floor().long().clamp(0, 11)
        frac = lv - lo
        return m[lo] * (1 - frac) + m[lo + 1] * frac

    def as_dict(self) -> dict:
        d = {k: float(self.p(k)) for k in _INIT}
        d["w_cpu"] = float(torch.sigmoid(self.w_cpu_logit))
        d["recirc"] = float(torch.sigmoid(self.recirc_logit))
        d["fan_beta"] = torch.exp(self.fan_beta_log).tolist()
        d["lev_map"] = self.lev_map(torch.arange(13, dtype=torch.float64)).tolist()
        return d


class Residual(nn.Module):
    """g_phi: 2x64 MLP on normalised (x, u, w) -> correction of the 10 temperature nodes per step.
    The last layer starts at zero, so an untrained residual changes nothing."""

    def __init__(self, hidden: int = 64, scale: float = 0.2):
        super().__init__()
        n_in = NT + 1 + 4 + 3
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, NT)).double()
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.scale = scale

    def forward(self, xn: torch.Tensor) -> torch.Tensor:
        return self.scale * self.net(xn)


class ThermalModel(nn.Module):
    """x_{k+1} = RC(x_k, u_k, w_k) + g(x_k, u_k, w_k). Batched over the leading dimension.

    u: (B, 4) Levoit level 0-12, RPM of chassis, CPU-cooler and GPU fans.
    w: (B, 3) CPU package power (W), GPU board power (W), room ambient (°C; residual input only).
    """

    def __init__(self, rpm_max=(2006.0, 1652.0, 2994.0), sensor_tau_s: dict | None = None,
                 residual: bool = False, period_s: float = 5.0, substeps: int = 5, norm=None,
                 bounded: bool = False):
        super().__init__()
        self.rc = RCParams(sensor_tau_s, bounded)
        self.res = Residual() if residual else None
        self.period_s = period_s
        self.substeps = substeps
        self.register_buffer("rpm_max", torch.tensor(rpm_max, dtype=torch.float64))
        # Normalisation for the residual's inputs (from training data; identity until set).
        self.register_buffer("x_scale", torch.full((NT,), 10.0, dtype=torch.float64))
        self.register_buffer("u_mean", torch.zeros(4, dtype=torch.float64))
        self.register_buffer("u_std", torch.ones(4, dtype=torch.float64))
        self.register_buffer("w_mean", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("w_std", torch.ones(3, dtype=torch.float64))
        if norm is not None:
            self.set_norm(norm)

    def set_norm(self, norm) -> None:
        t = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
        sc = torch.full((NT,), 10.0, dtype=torch.float64)
        dy = t(norm.dy_std)
        for i, idx in enumerate((0, 1)):
            sc[idx] = dy[i]
        for k, (node, _) in zip(("exh", "port", "stbd", "lev"), SENSOR_OF.values()):
            sc[node] = dy[2 + list(SENSOR_OF).index(k)]
        self.x_scale.copy_(sc.clamp(min=0.5))
        self.u_mean.copy_(t(norm.u_mean)); self.u_std.copy_(t(norm.u_std))
        self.w_mean.copy_(t(norm.w_mean)); self.w_std.copy_(t(norm.w_std))

    # -- airflows ---------------------------------------------------------------------------------
    def fan_q(self, u: torch.Tensor) -> torch.Tensor:
        r = (u[..., 1:4] / self.rpm_max).clamp(1e-4, 1.3)
        return r ** torch.exp(self.rc.fan_beta_log)

    # -- one substep ------------------------------------------------------------------------------
    def _substep(self, x: torch.Tensor, P: dict, qf: torch.Tensor, m_lev: torch.Tensor,
                 pc: torch.Tensor, pg: torch.Tensor, dt: float) -> torch.Tensor:
        T = [x[..., i] for i in range(NX)]
        cd, gd, ch, gh, ac, ag, ex, po, sb, lv, ql = T[:11]
        q8 = qf.clamp(min=1e-6) ** 0.8        # clamp: d(q^0.8)/dq is infinite at 0
        qch, qcp, qgp = q8[..., 0], q8[..., 1], q8[..., 2]
        ql8 = ql.clamp(min=1e-6) ** 0.8
        G_hac = P["G_hac0"] + P["G_hac1"] * qcp
        G_hag = P["G_hag0"] + P["G_hag1"] * qgp
        V_c = P["V_c0"] + P["V_c1"] * qch
        V_g = P["V_g0"] + P["V_g1"] * qch + P["V_g2"] * qgp
        E = P["E_0"] + P["E_1"] * qch
        w = P["w_cpu"]
        r = P["recirc"]
        klp = P["k_lvp"] * ql8
        kls = P["k_lvs"] * ql8

        def upd(xi, a, b, C):
            return (xi + dt * a / C) / (1 + dt * b / C)

        G_dhc = P["G_dhc"] * (1 + P["G_dhc_p"] * pc.clamp(min=0) / 100)
        n_cd = upd(cd, pc + G_dhc * ch, G_dhc, P["C_cd"])
        n_gd = upd(gd, pg + P["G_dhg"] * gh, P["G_dhg"], P["C_gd"])
        n_ch = upd(ch, G_dhc * cd + G_hac * ac, G_dhc + G_hac, P["C_ch"])
        n_gh = upd(gh, P["G_dhg"] * gd + G_hag * ag, P["G_dhg"] + G_hag, P["C_gh"])
        n_ac = upd(ac, G_hac * ch + V_c * po + P["G_x"] * ag, G_hac + V_c + P["G_x"] + P["G_pan"], P["C_ac"])
        n_ag = upd(ag, G_hag * gh + V_g * sb + P["G_x"] * ac, G_hag + V_g + P["G_x"] + P["G_pan"], P["C_ag"])
        n_ex = upd(ex, E * (w * ac + (1 - w) * ag), E + P["E_amb"], P["C_e"])
        n_po = upd(po, P["k_pc"] * ac + klp * lv, P["k_pc"] + P["k_pa"] + klp, 1.0)
        n_sb = upd(sb, P["k_pc"] * ag + kls * lv, P["k_pc"] + P["k_pa"] + kls, 1.0)
        n_lv = upd(lv, P["k_lev"] * r * ex, P["k_lev"], 1.0)
        n_ql = upd(ql, m_lev / P["tau_q"], 1 / P["tau_q"], 1.0)
        out = [n_cd, n_gd, n_ch, n_gh, n_ac, n_ag, n_ex, n_po, n_sb, n_lv, n_ql]
        tau = self.rc.sensor_tau
        for j, (node, s) in enumerate(SENSOR_OF.values()):
            out.append(upd(T[s], out[node] / tau[j], 1 / tau[j], 1.0))
        return torch.stack(out, dim=-1)

    def params_now(self) -> dict:
        P = {k: self.rc.p(k) for k in _INIT}
        P["w_cpu"] = torch.sigmoid(self.rc.w_cpu_logit)
        P["recirc"] = torch.sigmoid(self.rc.recirc_logit)
        return P

    def step(self, x: torch.Tensor, u: torch.Tensor, w: torch.Tensor, P: dict | None = None) -> torch.Tensor:
        P = P if P is not None else self.params_now()
        qf = self.fan_q(u)
        m_lev = self.rc.lev_map(u[..., 0])
        dt = self.period_s / self.substeps
        xn = x
        for _ in range(self.substeps):
            xn = self._substep(xn, P, qf, m_lev, w[..., 0], w[..., 1], dt)
        if self.res is not None:
            feat = torch.cat([x[..., :NT] / self.x_scale, x[..., 10:11],
                              (u - self.u_mean) / self.u_std, (w - self.w_mean) / self.w_std], dim=-1)
            corr = self.res(feat)
            xn = torch.cat([xn[..., :NT] + corr, xn[..., NT:]], dim=-1)
        return xn

    def residual_out(self, x, u, w) -> torch.Tensor:
        if self.res is None:
            return x.new_zeros(x.shape[:-1] + (NT,))
        feat = torch.cat([x[..., :NT] / self.x_scale, x[..., 10:11],
                          (u - self.u_mean) / self.u_std, (w - self.w_mean) / self.w_std], dim=-1)
        return self.res(feat)

    # -- states from measurements ----------------------------------------------------------------
    def init_state(self, dy: torch.Tensor, u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Full state from one measurement (dy: (B, 6) rise above ambient, NaN allowed), with the
        latent states at their quasi-equilibrium: heatsink = die - P / G_die-hs, case air between
        heatsink and intake, Levoit airflow at its level's steady value."""
        P = self.params_now()
        dy = torch.nan_to_num(dy, nan=0.0)
        cd, gd, ex, po, sb, lv = (dy[..., i] for i in range(6))
        ch = (cd - w[..., 0] / (P["G_dhc"] * (1 + P["G_dhc_p"] * w[..., 0].clamp(min=0) / 100))).clamp(min=0)
        gh = (gd - w[..., 1] / P["G_dhg"]).clamp(min=0)
        ac = torch.maximum(ex, po)
        ag = torch.maximum(ex, sb)
        ql = self.rc.lev_map(u[..., 0])
        return torch.stack([cd, gd, ch, gh, ac, ag, ex, po, sb, lv, ql, ex, po, sb, lv], dim=-1)

    def outputs(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., list(Y_IDX)]

    def rollout(self, x0: torch.Tensor, U: torch.Tensor, W: torch.Tensor, Y_force: torch.Tensor | None = None,
                n_force: int = 0, return_states: bool = False):
        """Free run from x0 over U, W (B, N, ·). For the first n_force steps the measured nodes are
        replaced by Y_force (teacher forcing, a burn-in that lets the latent states settle)."""
        P = self.params_now()
        x = x0
        ys, xs = [], []
        yi = list(Y_IDX)
        for k in range(U.shape[1]):
            if k < n_force and Y_force is not None:
                yf = Y_force[:, k]
                m = torch.isfinite(yf)
                xm = x[..., yi]
                x = x.clone()
                x[..., yi] = torch.where(m, yf, xm)
                # forced sensor states: keep the true air node consistent with the reading
                for j, (node, s) in enumerate(SENSOR_OF.values()):
                    x[..., node] = torch.where(m[..., 2 + j], yf[..., 2 + j], x[..., node])
            x = self.step(x, U[:, k], W[:, k], P)
            ys.append(x[..., yi])
            if return_states:
                xs.append(x)
        Y = torch.stack(ys, dim=1)
        return (Y, torch.stack(xs, dim=1)) if return_states else Y

    def describe(self) -> dict:
        return {"params": self.rc.as_dict(), "residual": self.res is not None, "bounded": self.rc.bounded,
                "period_s": self.period_s, "substeps": self.substeps}
