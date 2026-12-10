"""Workload block runner (Windows): runs blocks drawn from the library and logs them to MQTT.

Logic and parsers: workload_core.py. Started from excite.py as a second thread, alongside the
actuator excitation; on its own:

    python workstation/scheduler/excite.py --no-excitation --hours 1

One named block, including the eval-only (held-out) LLM block, is run by run_block.py.

Each block publishes cooling/jobs/block at its start, every heartbeat_s and at its end, and
cooling/jobs/perf after each scored run (Cinebench pass, FurMark loop, 7-Zip pass) or training
window. A combo block runs FurMark in the block's thread and 7-Zip in a second one; both publish. A run still going at the block's end (or at stop) is killed, together with its child
processes.
"""
from __future__ import annotations

import logging
import queue
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from workload_core import (
    TOPIC_BLOCK, TOPIC_PERF, Block, BlockSpec, WorkloadConfig, block_end, block_heartbeat,
    block_start, cinebench_args, draw_block, drawn_threads, furmark_args, furmark_max_time, parse_cinebench,
    llama_bench_args, parse_furmark, parse_llama_bench, parse_sevenzip, parse_train_line, perf,
    sevenzip_args, train_args,
)

log = logging.getLogger("ws-scheduler")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

TRAIN_SCRIPT = str(Path(__file__).resolve().parent / "train_synth.py")


def kill_tree(p: subprocess.Popen) -> None:
    if p.poll() is not None:
        return
    subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True,
                   creationflags=NO_WINDOW)
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        p.kill()


class WorkloadRunner:
    """Runs blocks until `stop` is set. publish(topic, msg) sends one message; record(dict) logs it."""

    def __init__(self, cfg: WorkloadConfig, rng, stop: threading.Event,
                 publish: Callable[[str, dict], None], seq: Callable[[str], int],
                 record: Callable[[dict], None]):
        self.cfg, self.rng, self.stop = cfg, rng, stop
        self.publish, self.seq, self.record = publish, seq, record
        self.block: Block | None = None
        self.next_heartbeat = 0.0
        self.last_rc: int | None = None
        self.lock = threading.RLock()    # a combo block publishes from two threads

    # -- helpers --

    def _heartbeat(self) -> None:
        with self.lock:
            now = time.time()
            if self.block is not None and now >= self.next_heartbeat:
                self.publish(TOPIC_BLOCK, block_heartbeat(now, self.seq("block"), self.block))
                self.next_heartbeat = now + self.cfg.heartbeat_s

    def _wait(self, until: float, proc: subprocess.Popen | None = None) -> bool:
        """Sleep until `until`, the process exits or stop; heartbeats meanwhile. True if stopped."""
        while time.time() < until:
            if self.stop.is_set():
                return True
            if proc is not None and proc.poll() is not None:
                return False
            self._heartbeat()
            self.stop.wait(min(1.0, max(0.0, until - time.time())))
        return self.stop.is_set()

    def _start(self, args: list[str], cwd: str | None = None):
        """Start a process with stdout (and stderr) read line by line into a queue."""
        p = subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL)
        lines: queue.Queue[str] = queue.Queue()

        def read() -> None:
            for raw in iter(p.stdout.readline, b""):
                lines.put(raw.decode("utf-8", errors="replace"))
        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        return p, lines, reader

    def _run_once(self, args: list[str], until: float, cwd: str | None = None) -> str:
        """Run one process until it exits or `until` (or stop), killing it then; its output."""
        p, lines, reader = self._start(args, cwd)
        self._wait(until, p)
        if p.poll() is None:
            kill_tree(p)          # block over or stopping: an unfinished run has no score
        reader.join(5)
        out = []
        while not lines.empty():
            out.append(lines.get_nowait())
        self.last_rc = p.returncode
        return "".join(out)

    def _perf(self, run_s: float, values: dict) -> None:
        with self.lock:
            b = self.block
            assert b is not None
            b.scored += 1
            msg = perf(time.time(), self.seq("perf"), b, run_s, values)
            self.publish(TOPIC_PERF, msg)
            self.record({"event": "perf", **msg})
        log.info("%s run %d: %s in %.0f s", b.spec.label, b.runs,
                 ", ".join(f"{k} {v}" for k, v in values.items()), run_s)

    # -- kinds --

    def _run_idle(self, deadline: float) -> None:
        self._wait(deadline)

    def _run_cinebench(self, deadline: float) -> None:
        while not self.stop.is_set() and time.time() < deadline:
            assert self.block is not None
            self.block.runs += 1
            t0 = time.time()
            score = parse_cinebench(self._run_once(cinebench_args(self.cfg), deadline))
            if score is not None:
                self._perf(time.time() - t0, {"score": score})
            elif not self.stop.is_set() and time.time() < deadline:
                log.warning("Cinebench exited (rc %s) without a score; waiting 30 s", self.last_rc)
                self._wait(min(deadline, time.time() + 30))

    def _run_furmark(self, deadline: float) -> None:
        spec = self.block.spec if self.block else None
        assert spec is not None
        cwd = str(Path(self.cfg.furmark_exe).parent)
        while not self.stop.is_set():
            # FurMark 2 adds ~3 s start-up, ~4 s warm-up (under load, not timed) and ~1 s
            # shutdown to --max-time, so a loop takes about max_time + 8 s of wall time.
            remaining = deadline - time.time()
            if remaining < 25:           # too short for a loop: idle out the block
                self._wait(deadline)
                return
            run_s = furmark_max_time(min(spec.loop_s, remaining - 10))
            with self.lock:
                self.block.runs += 1
            t0 = time.time()
            # FurMark exits by itself; the deadline only bounds a hung run.
            out = self._run_once(furmark_args(self.cfg, run_s),
                                 min(deadline + 5, t0 + run_s + self.cfg.furmark_overhead_s), cwd)
            result = parse_furmark(out)
            if result is not None:
                self._perf(time.time() - t0, result)
            elif not self.stop.is_set():
                log.warning("FurMark loop %d gave no result (rc %s): %s", self.block.runs,
                            self.last_rc, out.strip()[-300:])
                self._wait(min(deadline, time.time() + 10))

    def _run_sevenzip(self, deadline: float, threads: int | None = None) -> None:
        while not self.stop.is_set() and time.time() < deadline:
            assert self.block is not None
            with self.lock:
                self.block.runs += 1
            t0 = time.time()
            result = parse_sevenzip(self._run_once(sevenzip_args(self.cfg, threads), deadline))
            if result is not None:
                self._perf(time.time() - t0, result)
            elif not self.stop.is_set() and time.time() < deadline:
                log.warning("7z b exited (rc %s) without a result; waiting 30 s", self.last_rc)
                self._wait(min(deadline, time.time() + 30))

    def _run_combo(self, deadline: float) -> None:
        """FurMark loops here and 7-Zip passes on the block's thread count in a second thread,
        both until the deadline. The 7-Zip thread is joined before the block ends."""
        assert self.block is not None
        threads = drawn_threads(self.block.spec)
        log.info("combo: FurMark + 7-Zip on %s threads", threads)

        def cpu_side() -> None:
            try:
                self._run_sevenzip(deadline, threads)
            except Exception:
                log.exception("combo: the 7-Zip side failed; FurMark carries on")
        t = threading.Thread(target=cpu_side, name="combo-7z", daemon=True)
        t.start()
        try:
            self._run_furmark(deadline)
        finally:
            t.join(max(0.0, deadline - time.time()) + 30)
            if t.is_alive():
                log.warning("combo: the 7-Zip side did not finish within 30 s of the block's end")

    def _run_llm(self, deadline: float) -> None:
        """Held-out workload (T4): only reachable through run_block.py, never through draw_block.
        llama-bench runs back to back; a run still going at the deadline is killed, unscored."""
        missing = [p for p in (self.cfg.llama_bench_exe, self.cfg.llm_model) if not Path(p).is_file()]
        if missing:
            log.error("LLM block: missing %s (see llama_bench_exe / llm_model in scheduler.toml); idling",
                      ", ".join(missing))
            self._wait(deadline)
            return
        cwd = str(Path(self.cfg.llama_bench_exe).parent)      # the CUDA runtime DLLs sit next to it
        while not self.stop.is_set() and time.time() < deadline:
            assert self.block is not None
            self.block.runs += 1
            t0 = time.time()
            out = self._run_once(llama_bench_args(self.cfg), deadline, cwd)
            result = parse_llama_bench(out)
            if result is not None:
                self._perf(time.time() - t0, result)
            elif not self.stop.is_set() and time.time() < deadline:
                log.warning("llama-bench exited (rc %s) without a result: %s", self.last_rc, out.strip()[-300:])
                self._wait(min(deadline, time.time() + 30))

    def _run_train(self, deadline: float) -> None:
        """One training process for the whole block; it stops itself 5 s before the deadline and
        is killed if still running 60 s after it. Each PERF window is one perf message."""
        b = self.block
        assert b is not None
        duration = deadline - time.time() - 5
        if duration < 30:
            self._wait(deadline)
            return
        p, lines, reader = self._start(train_args(self.cfg, b.spec, duration, TRAIN_SCRIPT))
        tail: list[str] = []

        def drain() -> None:
            while not lines.empty():
                line = lines.get_nowait()
                vals = parse_train_line(line)
                if vals is not None:
                    b.runs += 1
                    self._perf(vals.pop("window_s"), vals)
                elif line.strip():
                    tail.append(line.strip())
                    del tail[:-5]
        hard_stop = deadline + 60
        while p.poll() is None and not self.stop.is_set() and time.time() < hard_stop:
            self._wait(min(hard_stop, time.time() + 1), p)
            drain()
        if p.poll() is None:
            kill_tree(p)
        reader.join(5)
        drain()
        if p.returncode not in (0, None) and not self.stop.is_set():
            log.warning("training exited with rc %s: %s", p.returncode, " | ".join(tail))
        self._wait(deadline)

    # -- main loop --

    def run(self) -> None:
        block_id = 0
        try:
            while not self.stop.is_set():
                spec, dur = draw_block(self.rng, self.cfg.blocks)
                block_id += 1
                self._run_block(block_id, spec, dur)
        except Exception:
            log.exception("workload runner failed; no more blocks this session")
            raise

    def run_one(self, spec: BlockSpec, dur: float, block_id: int = 1) -> Block:
        """Run one given block (any block, eval-only included) for dur seconds. For evaluation
        and commissioning (run_block.py); the excitation loop above never calls it."""
        return self._run_block(block_id, spec, dur)

    def _run_block(self, block_id: int, spec: BlockSpec, dur: float) -> Block:
        now = time.time()
        b = self.block = Block(block_id, spec, dur, now)
        log.info("block %d: %s for %.1f min", block_id, spec.label, dur / 60)
        msg = block_start(now, self.seq("block"), b)
        self.publish(TOPIC_BLOCK, msg)
        self.record({"event": "block_start", **msg})
        self.next_heartbeat = now + self.cfg.heartbeat_s
        deadline = now + dur
        try:
            getattr(self, f"_run_{spec.kind}")(deadline)
        finally:
            msg = block_end(time.time(), self.seq("block"), b)
            self.publish(TOPIC_BLOCK, msg)
            self.record({"event": "block_end", **msg})
            self.block = None
        return b

