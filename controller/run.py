"""The live controller on the workstation (design: "MPC controller", "Real time").

    python -m controller.run --mode C3 --minutes 30 --log-file C:\\cooling\\controller\\c3.jsonl
    python -m controller.run --mode C4            # MPC with the job hook (cool-run announcements)
    python -m controller.run --mode C2            # rule-based baseline
    python -m controller.run --mode C0            # Stock config: holds the Levoit off (C1: at 12)
    python -m controller.run --mode C3 --dry-run  # listen, plan and print, publish nothing

Every 5 s, 1.5 s after each epoch-aligned block ends (late 1 Hz messages), the block is averaged
exactly as processing does it, the EKF updates, the controller plans, the shield checks, and the
commands go out: cooling/fans/cmd every step (the plugin falls back to full cooling after 15 s of
silence) and cooling/levoit/cmd on change or every 60 s, both with a 15 s MQTT expiry. A state
message per step goes to cooling/controller/state (solve time, shield, EKF latent states).

C0 and C1 need FanControl's Stock configuration loaded; C2-C4 the Experiment configuration.
On exit the Levoit is released to manual and fan commands stop, so the plugin goes to full cooling.
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import threading
import time
from pathlib import Path

import numpy as np

from .core import Action, Obs, load_config
from .live_core import (BlockAccumulator, CarbonWeight, Hold, JobBook, TOPIC_SOURCE, block_of, carbon_value,
                        fans_cmd, levoit_cmd, signals_from_block, state_msg)
from .mqtt_io import Link

log = logging.getLogger("controller")
REPO = Path(__file__).resolve().parents[1]


def build_controller(mode: str, cfg):
    from controller.baselines.rules import RuleController, StockController
    if mode == "C0":
        return StockController(0), None
    if mode == "C1":
        return StockController(12), None
    if mode == "C2":
        return RuleController(cfg.limits, cfg.rule, cfg.mpc.offset_max, cfg.mpc.offset_rate,
                              cfg.mpc.levoit_dwell_steps), None
    from controller.mpc.cem import MPCController
    from controller.mpc.forecast import JobProfiles
    from model.bundle import load_bundle
    b = load_bundle(cfg.model_run)
    prof = JobProfiles.load(REPO / cfg.forecast.profiles)
    if not prof.p:
        prof = JobProfiles.load(b.path / "job_profiles.json")
    m = {"C3": ("reactive", False), "C4": ("forecast", False), "C6": ("forecast", True)}
    if mode not in m:
        raise SystemExit(f"mode {mode}: C5 (oracle) is simulation only")
    return MPCController(b, cfg, *m[mode], prof, seed=None), b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["C0", "C1", "C2", "C3", "C4", "C6"])
    ap.add_argument("--minutes", type=float, default=0, help="stop after this long (0 = until Ctrl+C)")
    ap.add_argument("--config", default=str(REPO / "controller" / "config.toml"))
    ap.add_argument("--log-file", help="JSON lines, one per step")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--on-exit-levoit", type=int, default=-1, help="-1 release to manual, 0 off")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(a.config)
    run = cfg.raw.get("run", {})
    period = float(run.get("period_s", 5))
    delay = float(run.get("block_delay_s", 1.5))
    lev_refresh = float(run.get("levoit_refresh_s", 60))
    state_topic = run.get("state_topic", "cooling/controller/state")
    announce_topic = run.get("announce_topic", "cooling/jobs/announce")

    from model.data import load_signals
    from processing.proc_core import load_offsets
    offsets = load_offsets(REPO / "processing" / "sensor_offsets.toml").sensors
    ctrl, bundle = build_controller(a.mode, cfg)
    sig = bundle.sig if bundle is not None else load_signals()   # the model's ambient reference
    from controller.shield.shield import Shield
    shield = Shield(cfg.limits, cfg.shield, levoit=ctrl.uses_levoit) if ctrl.uses_experiment_config else None

    acc = BlockAccumulator(period, offsets)
    jobs = JobBook()
    carbon = CarbonWeight()
    lock = threading.Lock()

    def on_message(topic, msg):
        with lock:
            if topic in TOPIC_SOURCE:
                acc.add(topic, msg)
            elif topic == announce_topic:
                jobs.add(msg)
            elif topic == "cooling/ext/carbon":
                v = carbon_value(msg)
                if v is not None and "ts" in msg:
                    carbon.add(float(msg["ts"]), v)

    link = Link(cfg.raw["mqtt"], on_message=on_message, subscribe=list(TOPIC_SOURCE) + [announce_topic, "cooling/ext/carbon"],
                expiry_s=int(cfg.raw["mqtt"].get("cmd_expiry_s", 15)), dry_run=a.dry_run)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    rec = open(a.log_file, "a", encoding="utf-8") if a.log_file else None
    hold_u, hold_w = Hold(4), Hold(3)
    p_hist: list[np.ndarray] = []
    seq = 0
    started = False
    last_lev_sent, last_lev_ts = None, 0.0
    t_end = time.time() + a.minutes * 60 if a.minutes else float("inf")
    log.info("controller %s running (%s)", ctrl.name, "dry run" if a.dry_run else "live")
    while not stop.is_set() and time.time() < t_end:
        now = time.time()
        nxt = block_of(now, period) + period + delay
        if stop.wait(max(0.0, nxt - now)):
            break
        blk = block_of(time.time() - delay, period) - period      # the block that just ended
        with lock:
            row = acc.pop(blk)
            jlist = jobs.active(time.time())
            ck = carbon.weight()
        s = signals_from_block(row, sig)
        u, w = hold_u.update(s["u"]), hold_w.update(s["w"])
        missing = [k for k, v in zip(("levoit", "rpm_chassis", "rpm_cpu", "rpm_gpu", "p_cpu", "p_gpu", "t_amb"),
                                     np.concatenate([u, w])) if not np.isfinite(v)]
        if np.isfinite(w[:2]).all():
            p_hist = (p_hist + [w[:2]])[-cfg.forecast.smoothing_window:]
        if missing:
            log.warning("block %s: no %s; sending nothing (the plugin falls back to full cooling)", blk, missing)
            continue
        obs = Obs(blk + period, s["y"][None], u[None], w[None], np.asarray(p_hist)[None], [jlist], None,
                  np.full((1, cfg.mpc.horizon), ck))
        if not started:
            ctrl.reset(obs)
            started = True
        t0 = time.perf_counter()
        act = ctrl.act(obs)
        solve_s = time.perf_counter() - t0
        if shield is not None:
            act = shield.apply(obs.y[:, 0], obs.y[:, 1], act)
            if hasattr(ctrl, "note_applied"):
                ctrl.note_applied(act)
        ts = time.time()
        seq += 1
        if not act.stock[0]:
            link.send("cooling/fans/cmd", fans_cmd(ts, seq, act), command=True)
        lev = int(act.levoit[0])
        if lev != last_lev_sent or ts - last_lev_ts >= lev_refresh:
            if link.send("cooling/levoit/cmd", levoit_cmd(ts, seq, lev), command=True):
                last_lev_sent, last_lev_ts = lev, ts
        info = ctrl.info()
        x_hat = np.asarray(info["x_hat"])[0] if "x_hat" in info else None
        sh = bool(shield.active[0]) if shield is not None else False
        link.send(state_topic, state_msg(ts, seq, ctrl.name, act, info, sh, solve_s, x_hat, missing))
        log.info("%s lev %d off %s solve %.0f ms%s", ctrl.name, lev, act.offsets[0].astype(int).tolist(),
                 solve_s * 1000, "  SHIELD" if sh else "")
        if rec:
            rec.write(json.dumps({"ts": ts, "block": blk, "y": s["y"].tolist(), "u": u.tolist(), "w": w.tolist(),
                                  "levoit": lev, "offsets": act.offsets[0].tolist(), "stock": bool(act.stock[0]),
                                  "shield": sh, "solve_s": solve_s, "jobs": [j.__dict__ for j in jlist],
                                  "c_k": ck, "info": {k: v for k, v in info.items() if k != "x_hat"},
                                  "x_hat": None if x_hat is None else x_hat.tolist()}) + "\n")
            rec.flush()
    # stop: release the Levoit, stop fan commands (plugin -> full cooling after 15 s)
    link.send("cooling/levoit/cmd", levoit_cmd(time.time(), seq + 1, a.on_exit_levoit), command=True)
    if hasattr(ctrl, "solve_stats"):
        log.info("solve times: %s", ctrl.solve_stats())
    if shield is not None:
        log.info("shield activations: %d", int(shield.activations[0]))
    link.close()
    if rec:
        rec.close()


if __name__ == "__main__":
    main()
