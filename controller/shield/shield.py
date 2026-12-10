"""Safety layer 3, in the controller (design: "Safety, in three layers").

Per chip: if a die temperature comes within margin_c of its hard limit, that chip's cooling goes
to full until it is release_c further below that point for release_steps steps; each activation is
counted and logged.

- GPU trip: all three offsets 100 and the Levoit at 12 (the Levoit measurably cools the GPU).
- CPU trip: the chassis and CPU-cooler offsets 100 only. The Levoit had no measurable effect on
  the CPU in the commissioning pilot (it sits at TjMax under all-core load whatever the intake
  air), so a CPU trip leaves the Levoit and the GPU fan to the controller.
- levoit=False (C7, the fans-only MPC): a GPU trip leaves the Levoit off, so the variant measures
  the fans alone.

Layers 1 (FanControl's safety curve) and 2 (the plugin's 15 s stale-command fallback) sit outside
the controller and also cover the scheduler.
"""
from __future__ import annotations

import numpy as np

from ..core import Action, Limits, ShieldConfig

CPU_FANS = (0, 1)      # chassis, CPU cooler (offset columns)


class _Latch:
    """Trip at `trip`, release after release_steps steps below trip - release_c."""

    def __init__(self, B: int):
        self.active = np.zeros(B, bool)
        self.calm = np.zeros(B, int)
        self.activations = np.zeros(B, int)

    def update(self, t: np.ndarray, trip: float, c: ShieldConfig) -> np.ndarray:
        hot = t >= trip
        cool = t < trip - c.release_c
        self.activations += hot & ~self.active
        self.calm = np.where(self.active & cool, self.calm + 1, 0)
        release = self.active & (self.calm >= c.release_steps)
        self.active = (self.active | hot) & ~release
        return self.active


class Shield:
    def __init__(self, limits: Limits, cfg: ShieldConfig, B: int = 1, levoit: bool = True):
        self.lim = limits
        self.cfg = cfg
        self.levoit = levoit
        self.cpu = _Latch(B)
        self.gpu = _Latch(B)
        self.active = np.zeros(B, bool)          # either chip
        self.activations = np.zeros(B, int)      # both chips
        self.active_steps = np.zeros(B, int)

    def reset(self, B: int) -> None:
        self.__init__(self.lim, self.cfg, B, self.levoit)

    def apply(self, t_cpu: np.ndarray, t_gpu: np.ndarray, a: Action) -> Action:
        c = self.cfg
        tc = np.nan_to_num(np.asarray(t_cpu, float), nan=-1e9)
        tg = np.nan_to_num(np.asarray(t_gpu, float), nan=-1e9)
        cpu = self.cpu.update(tc, self.lim.cpu_max - c.margin_c, c)
        gpu = self.gpu.update(tg, self.lim.gpu_max - c.margin_c, c)
        self.active = cpu | gpu
        self.activations = self.cpu.activations + self.gpu.activations
        self.active_steps += self.active
        if not self.active.any():
            return a
        out = a.copy()
        if self.levoit:
            out.levoit = np.where(gpu, 12, out.levoit)
        off = out.offsets.copy()
        off = np.where(gpu[:, None], 100.0, off)
        for j in CPU_FANS:
            off[:, j] = np.where(cpu, 100.0, off[:, j])
        out.offsets = off
        out.stock = np.where(self.active, False, out.stock)
        return out
