"""Pure logic for the workload blocks: the block library, random draws, output parsers, payloads.

No processes, windows or MQTT here, so it can be unit-tested on any machine
(tests/test_workload_core.py). The runner is workloads.py.

Design (docs/Workload-Aware Cooling — Technical Design.md, "Workload schedule"): blocks are drawn
at random from a fixed library, each for a random duration, and every block's start, end and label
go to MQTT. Each workload logs its throughput per run, so performance is a time series that lines
up with the thermal data.

Kinds implemented:
- idle       nothing runs.
- cinebench  Cinebench R23 multi-core, repeated single passes (about 49 s each on this machine,
             including about 8 s of start-up). Its score is printed to stdout: "CB 18797.71 (0.00)".
- furmark    FurMark 2 (furmark.exe, the command-line program behind FurMark_GUI.exe) in timed
             benchmark mode, repeated loops of loop_s. With --no-score-box it exits by itself and
             prints a "[ Demo Quick Stats ]" block to stdout (SCORE, duration, FPS min/avg/max).
             In a custom-resolution run SCORE is the number of frames rendered in the timed
             window (it equals `frames` in FurMark's own _scores_maxtime.csv), so J per frame
             comes straight from it.
- train      PyTorch training on synthetic data (train_synth.py, ResNet-50 by default) for the
             whole block, in a separate Python that has torch with CUDA. Every log_every
             iterations it prints "PERF {json}" with images/s for that window.
- sevenzip   7-Zip's built-in benchmark (`7z b 1`), one pass after another; MIPS per pass from
             the "Tot:" line. A CPU-bursty excitation block.
- combo      FurMark loops and 7-Zip passes at the same time, 7-Zip on a thread count drawn once
             per block from `threads` (`7z b 1 -mmt<n>`). Loads both chips at once so CPU and GPU
             power vary independently (in session 1 every block loaded one chip or the other, and
             the two powers correlated at -0.6). The thread count grades the CPU load (with FurMark
             running: about 93 W at 4 threads, 114 W at 8; all 20 threads give ~145 W at TjMax),
             so the CPU mostly stays below its safety ramp and the chassis and CPU fans stay
             excited. Both programs share the block's `run` counter. Both programs publish perf messages
             under the block's label; FurMark's carry `frames`, 7-Zip's `mips`.
- llm        LLM inference: llama.cpp `llama-bench` (CUDA build, a GGUF model) in a loop, prompt
             processing and generation tokens/s per run from its JSON-lines output. HELD OUT: the
             unseen evaluation workload T4. An llm block must be marked eval_only, and draw_block
             never returns an eval_only block, so the excitation scheduler cannot run it; only
             run_block.py runs it, by name. TODO: MLPerf Client (not installed here).
"""
from __future__ import annotations

import json
import random
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

TOPIC_BLOCK = "cooling/jobs/block"
TOPIC_PERF = "cooling/jobs/perf"
KINDS = ("idle", "cinebench", "furmark", "train", "sevenzip", "combo", "llm")
# Kinds held out of all training data (design: LLM inference is the unseen workload T4).
HELD_OUT_KINDS = frozenset({"llm"})


# --- config -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockSpec:
    label: str                      # e.g. "cinebench"; the block's name in InfluxDB
    kind: str                       # one of KINDS: how to run it
    cls: str                        # load class: idle, cpu, gpu, ...
    min_s: float
    max_s: float
    weight: float = 1.0
    loop_s: float = 60.0            # furmark: length of one benchmark loop
    log_every: int = 50             # train: iterations per throughput message
    eval_only: bool = False         # never drawn by the excitation scheduler; run by name only
    threads: tuple[int, ...] = ()   # combo: 7-Zip thread counts to draw from; a drawn spec has one

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"block {self.label!r}: unknown kind {self.kind!r} (use {', '.join(KINDS)})")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.label):
            raise ValueError(f"block label {self.label!r}: use lower-case letters, digits and _")
        if not 0 < self.min_s <= self.max_s:
            raise ValueError(f"block {self.label!r}: need 0 < min_s <= max_s")
        if self.weight < 0:
            raise ValueError(f"block {self.label!r}: weight must be >= 0")
        if self.loop_s < 15:
            raise ValueError(f"block {self.label!r}: loop_s must be at least 15 s")
        if self.log_every < 1:
            raise ValueError(f"block {self.label!r}: log_every must be at least 1")
        if self.kind == "combo" and (not self.threads or any(n < 1 for n in self.threads)):
            raise ValueError(f"block {self.label!r}: combo needs threads, a list of counts >= 1")
        if self.kind != "combo" and self.threads:
            raise ValueError(f"block {self.label!r}: threads is only for kind combo")
        if self.kind in HELD_OUT_KINDS and not self.eval_only:
            raise ValueError(f"block {self.label!r}: kind {self.kind!r} is held out of training "
                             "data and must be eval_only = true")


@dataclass(frozen=True)
class WorkloadConfig:
    blocks: tuple[BlockSpec, ...] = ()
    cinebench_exe: str = r"C:\Programs (Others)\CinebenchR23\Cinebench.exe"
    furmark_exe: str = r"C:\Programs (Others)\FurMark\furmark.exe"   # FurMark 2 command line
    furmark_demo: str = "furmark-gl"       # furmark --demolist; furmark-vk is the Vulkan variant
    furmark_width: int = 1280
    furmark_height: int = 720
    furmark_overhead_s: float = 30.0       # start-up + warm-up + shutdown allowed beyond max_time
    python_exe: str = "python"             # a Python with torch + CUDA (not the telemetry venv)
    train_model: str = "resnet50"          # torchvision model name
    train_batch: int = 64
    sevenzip_exe: str = "7z"               # 7-Zip or NanaZip console (`7z b`)
    llama_bench_exe: str = r"C:\Programs (Others)\llama.cpp\llama-bench.exe"   # CUDA build
    llm_model: str = r"C:\Programs (Others)\llama.cpp\models\model.gguf"
    llm_prompt_tokens: int = 8192          # llama-bench -p: prompt-processing test
    llm_gen_tokens: int = 32               # llama-bench -n: generation test
    llm_reps: int = 20                     # llama-bench -r: repetitions per run
    llm_gpu_layers: int = 99               # llama-bench -ngl: all layers on the GPU
    heartbeat_s: float = 5.0

    def __post_init__(self) -> None:
        if self.blocks:
            labels = [b.label for b in self.blocks]
            if len(set(labels)) != len(labels):
                raise ValueError("block labels must be unique")
            if sum(b.weight for b in excitation_blocks(self.blocks)) <= 0:
                raise ValueError("at least one block that is not eval_only needs a positive weight")

    def block(self, label: str) -> BlockSpec:
        for b in self.blocks:
            if b.label == label:
                return b
        raise KeyError(f"no block {label!r} (have {', '.join(b.label for b in self.blocks)})")


def load_workload_config(path: str | Path) -> WorkloadConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f).get("workload", {})
    raw = dict(raw)
    blocks = []
    for b in raw.pop("blocks", []):
        b = dict(b)
        b["cls"] = b.pop("class")
        if "threads" in b:
            b["threads"] = tuple(int(n) for n in b["threads"])
        blocks.append(BlockSpec(**b))
    return WorkloadConfig(blocks=tuple(blocks), **raw)


# --- schedule -----------------------------------------------------------------------------------

def excitation_blocks(blocks: tuple[BlockSpec, ...]) -> tuple[BlockSpec, ...]:
    """The blocks the excitation scheduler may draw: every block that is not eval_only."""
    return tuple(b for b in blocks if not b.eval_only and b.kind not in HELD_OUT_KINDS)


def draw_block(rng: random.Random, blocks: tuple[BlockSpec, ...]) -> tuple[BlockSpec, float]:
    """A block by weight, and its duration, uniform over [min_s, max_s]. Eval-only (held-out)
    blocks are removed first, whatever their weight, so they can never be drawn."""
    pool = excitation_blocks(blocks)
    if not pool or sum(b.weight for b in pool) <= 0:
        raise ValueError("no drawable block: every block is eval_only or has weight 0")
    spec = rng.choices(pool, weights=[b.weight for b in pool])[0]
    dur = rng.uniform(spec.min_s, spec.max_s)
    if spec.kind == "combo":                # one thread count for the whole block
        spec = replace(spec, threads=(rng.choice(spec.threads),))
    return spec, dur


def drawn_threads(spec: BlockSpec) -> int | None:
    """The 7-Zip thread count of a drawn combo block (run by name: the first in its list)."""
    return spec.threads[0] if spec.kind == "combo" else None


def plan_blocks(cfg: WorkloadConfig, rng: random.Random, hours: float) -> list[tuple[float, BlockSpec, float]]:
    """(start offset s, block, duration s) covering `hours`, as the runner would draw them."""
    t, out = 0.0, []
    while t < hours * 3600:
        spec, dur = draw_block(rng, cfg.blocks)
        out.append((t, spec, dur))
        t += dur
    return out


def plan_summary(plan: list[tuple[float, BlockSpec, float]], hours: float,
                 last_min: float = 60.0) -> dict:
    """Share of the session per label, and minutes per label in its last `last_min` (the
    validation hour, when this is the last excitation session), both clipped at `hours`."""
    end = hours * 3600
    total: dict[str, float] = {}
    last: dict[str, float] = {}
    for t, spec, dur in plan:
        a, b = min(t, end), min(t + dur, end)
        total[spec.label] = total.get(spec.label, 0.0) + (b - a)
        la, lb = max(a, end - last_min * 60), b
        if lb > la:
            last[spec.label] = last.get(spec.label, 0.0) + (lb - la) / 60
    return {"share": {k: v / end for k, v in total.items()}, "last_min": last}


# Seed choice for a session (excite.py --pick-seed). Random draws can give a lopsided session: in
# session 1 (8 Dec 2026) 7 of 14 blocks were CPU-only. A seed fixes the whole workload plan, so the
# plan is checked before the session. The actuator schedule uses a separate stream of the same seed
# (workload_rng), so choosing a seed on its workload plan does not shape the actuator excitation.
SEED_TARGETS = {"furmark": 0.20, "train": 0.30, "combo": 0.15, "idle": 0.10}   # share wanted
SEED_MAX_CPU_ONLY = 0.15        # cinebench + sevenzip; session 1 already holds 1.8 h of them
SEED_LAST_HOUR_MIN = {"furmark": 8.0, "train": 8.0}  # the validation hour needs GPU load and T3's kind


def seed_score(summary: dict) -> float | None:
    """None if a plan fails the checks above; else the sum over SEED_TARGETS of min(1, share /
    target) plus 0.1 per distinct block in the last hour (higher is better, at most 4 + 0.1 n)."""
    share, last = summary["share"], summary["last_min"]
    if share.get("cinebench", 0) + share.get("sevenzip", 0) > SEED_MAX_CPU_ONLY:
        return None
    if any(last.get(k, 0) < m for k, m in SEED_LAST_HOUR_MIN.items()):
        return None
    return (sum(min(1.0, share.get(k, 0) / t) for k, t in SEED_TARGETS.items())
            + 0.1 * len(last))


def pick_seeds(cfg: WorkloadConfig, hours: float, seeds) -> list[tuple[int, float, dict]]:
    """(seed, score, plan_summary) for every seed that passes, best first."""
    out = []
    for seed in seeds:
        s = plan_summary(plan_blocks(cfg, workload_rng(seed), hours), hours)
        sc = seed_score(s)
        if sc is not None:
            out.append((seed, sc, s))
    return sorted(out, key=lambda r: (-r[1], r[0]))


def workload_rng(seed: int) -> random.Random:
    """A stream separate from the excitation's, so the two schedules are independent."""
    return random.Random(f"{seed}-workload")


# --- command lines ------------------------------------------------------------------------------

def cinebench_args(cfg: WorkloadConfig) -> list[str]:
    # One multi-core pass: the minimum duration (s) is shorter than a pass, so it stops after one.
    return [cfg.cinebench_exe, "g_CinebenchCpuXTest=true", "g_CinebenchMinimumTestDuration=1"]


def furmark_max_time(run_s: float) -> int:
    """FurMark 2's --max-time is whole seconds."""
    return max(1, int(round(run_s)))


def furmark_args(cfg: WorkloadConfig, run_s: float) -> list[str]:
    # --benchmark times the run and prints the stats; --no-score-box makes it exit by itself
    # instead of waiting on a result window. --max-time excludes the ~4 s warm-up before it.
    return [cfg.furmark_exe, "--demo", cfg.furmark_demo, "--benchmark",
            "--width", str(cfg.furmark_width), "--height", str(cfg.furmark_height),
            "--max-time", str(furmark_max_time(run_s)), "--no-score-box"]


def train_args(cfg: WorkloadConfig, spec: BlockSpec, duration_s: float, script: str) -> list[str]:
    """The training process for a whole block; it stops by itself after duration_s."""
    return [cfg.python_exe, "-u", script, "--duration-s", f"{duration_s:.0f}",
            "--log-every", str(spec.log_every), "--batch", str(cfg.train_batch),
            "--model", cfg.train_model]


def llama_bench_args(cfg: WorkloadConfig) -> list[str]:
    """One llama-bench run: a prompt-processing and a generation test, llm_reps times each,
    results as JSON lines on stdout."""
    return [cfg.llama_bench_exe, "-m", cfg.llm_model, "-p", str(cfg.llm_prompt_tokens),
            "-n", str(cfg.llm_gen_tokens), "-r", str(cfg.llm_reps), "-ngl", str(cfg.llm_gpu_layers),
            "-o", "jsonl"]


def sevenzip_args(cfg: WorkloadConfig, threads: int | None = None) -> list[str]:
    # One benchmark pass (dictionary sizes 22-25, ~21 s here) at all threads, or `threads`.
    return [cfg.sevenzip_exe, "b", "1"] + ([f"-mmt{threads}"] if threads else [])


# --- output parsers -----------------------------------------------------------------------------

_CB = re.compile(r"^CB\s+([0-9]+(?:\.[0-9]+)?)\s", re.M)
_FM_SCORE = re.compile(r"^-\s*SCORE\s*:\s*(\d+)", re.M)
_FM_DUR = re.compile(r"^-\s*duration\s*:\s*(\d+)\s*ms", re.M)
_FM_FPS = re.compile(r"^-\s*FPS \(min/avg/max\)\s*:\s*(\d+)\s*/\s*(\d+)\s*/\s*(\d+)", re.M)
_FM_TEMP = re.compile(r"^\s*\.max temperature:\s*(-?\d+)", re.M)
_7Z_TOT = re.compile(r"^Tot:\s+(\d+)\s+(\d+)\s+(\d+)\s*$", re.M)
_7Z_AVR = re.compile(r"^Avr:\s+\d+\s+\d+\s+\d+\s+(\d+)\s*\|\s*\d+\s+\d+\s+\d+\s+(\d+)\s*$", re.M)
_TRAIN = re.compile(r"^PERF\s+(\{.*\})\s*$")


def parse_cinebench(output: str) -> float | None:
    """The score of a Cinebench R23 run from its stdout, or None (killed, failed)."""
    m = _CB.search(output.replace("\r\n", "\n") + "\n")
    return float(m.group(1)) if m else None


def parse_furmark(output: str) -> dict | None:
    """Frames, FPS and duration from FurMark 2's stdout ("[ Demo Quick Stats ]"), or None if the
    run did not finish (killed, crashed). `frames` is SCORE: frames rendered in the timed window."""
    text = output.replace("\r\n", "\n")
    m = _FM_SCORE.search(text)
    f = _FM_FPS.search(text)
    if not m or not f:
        return None
    score = int(m.group(1))
    out = {"frames": score, "score": score, "fps_min": int(f.group(1)), "fps_avg": int(f.group(2)),
           "fps_max": int(f.group(3))}
    d = _FM_DUR.search(text)
    if d:
        out["bench_ms"] = int(d.group(1))
    t = _FM_TEMP.search(text)
    if t:
        out["t_gpu_max"] = int(t.group(1))
    return out


def parse_sevenzip(output: str) -> dict | None:
    """MIPS of one `7z b` pass: total rating (the headline 7-Zip number), the compress and
    decompress ratings, and CPU usage (% of one thread). None if the pass did not finish."""
    text = output.replace("\r\n", "\n")
    m = _7Z_TOT.search(text)
    if not m:
        return None
    out = {"mips": int(m.group(3)), "usage_pct": int(m.group(1)), "mips_per_thread": int(m.group(2))}
    a = _7Z_AVR.search(text)
    if a:
        out.update(mips_comp=int(a.group(1)), mips_decomp=int(a.group(2)))
    return out


def parse_llama_bench(output: str) -> dict | None:
    """Throughput of one llama-bench run from its `-o jsonl` output: pp_tps (prompt processing,
    tokens/s), tg_tps (generation, tokens/s), ttft_ms (time to process the prompt, the time to
    first token without sampling), and tokens (all tokens processed, reps included, for J per
    token). None if either test is missing (killed, failed to load the model)."""
    pp = tg = None
    for line in output.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if not isinstance(d, dict) or "avg_ts" not in d:
            continue
        n_p, n_g = int(d.get("n_prompt", 0)), int(d.get("n_gen", 0))
        reps = len(d.get("samples_ts") or []) or 1
        if n_p > 0 and n_g == 0:
            pp = (float(d["avg_ts"]), n_p, reps)
        elif n_g > 0 and n_p == 0:
            tg = (float(d["avg_ts"]), n_g, reps)
    if pp is None or tg is None:
        return None
    return {"pp_tps": round(pp[0], 2), "tg_tps": round(tg[0], 2), "ttft_ms": round(pp[1] / pp[0] * 1000, 1),
            "tokens": pp[1] * pp[2] + tg[1] * tg[2], "reps": max(pp[2], tg[2])}


def parse_train_line(line: str) -> dict | None:
    """One "PERF {json}" line from train_synth.py -> its numeric fields, else None."""
    m = _TRAIN.match(line.strip())
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
    except ValueError:
        return None
    out = {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return out if "images_per_s" in out and "window_s" in out else None


# --- payloads (hub payload rule: ts, seq, numeric fields; strings only label/class/mode) -------

@dataclass
class Block:
    """A block being run."""
    block_id: int
    spec: BlockSpec
    planned_s: float
    start_ts: float
    runs: int = 0
    scored: int = 0


def block_start(ts: float, seq: int, b: Block) -> dict:
    msg = {"ts": round(ts, 3), "seq": seq, "label": b.spec.label, "class": b.spec.cls,
           "block_id": b.block_id, "active": 1, "start": 1, "planned_s": round(b.planned_s, 1)}
    n = drawn_threads(b.spec)
    if n is not None:
        msg["threads"] = n
    return msg


def block_heartbeat(ts: float, seq: int, b: Block) -> dict:
    msg = {"ts": round(ts, 3), "seq": seq, "label": b.spec.label, "class": b.spec.cls,
           "block_id": b.block_id, "active": 1, "elapsed_s": round(ts - b.start_ts, 1)}
    n = drawn_threads(b.spec)
    if n is not None:
        msg["threads"] = n          # on every heartbeat too, so a lost start message loses nothing
    return msg


def block_end(ts: float, seq: int, b: Block) -> dict:
    return {"ts": round(ts, 3), "seq": seq, "label": b.spec.label, "class": b.spec.cls,
            "block_id": b.block_id, "active": 0, "duration_s": round(ts - b.start_ts, 1),
            "runs": b.runs, "scored": b.scored}


def perf(ts: float, seq: int, b: Block, run_s: float, values: dict) -> dict:
    """One finished run: ts is its end, run_s its wall time, values its throughput."""
    return {"ts": round(ts, 3), "seq": seq, "label": b.spec.label, "block_id": b.block_id,
            "run": b.runs, "run_s": round(run_s, 2), **values}
