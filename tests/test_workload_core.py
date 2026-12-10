"""Unit tests for workstation/scheduler/workload_core.py (stdlib unittest: `python -m unittest discover tests`).

The parser inputs are real outputs captured on the workstation on 7 Dec 2026: the tail of Cinebench
R23.2's stdout for one multi-core pass, FurMark 2.11's stdout for a 6 s benchmark
(`furmark --demo furmark-gl --benchmark --max-time 6 --no-score-box`), `7z b 1` from NanaZip 7.0,
and train_synth.py's PERF lines. LLAMA_BENCH_OUT (tests/data/llama_bench_sample.txt) is llama.cpp
b13056's stdout and stderr for `llama-bench -p 512 -n 128 -r 3 -ngl 99 -o jsonl` with
Llama 3.1 8B Q4_K_M on the RTX 4090, the exact command the llm block runs.
"""
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workstation" / "scheduler"))
from workload_core import (  # noqa: E402
    HELD_OUT_KINDS, SEED_MAX_CPU_ONLY, Block, BlockSpec, WorkloadConfig, block_end, block_heartbeat,
    block_start, cinebench_args, draw_block, drawn_threads, excitation_blocks, furmark_args,
    load_workload_config, llama_bench_args, parse_cinebench, parse_furmark, parse_llama_bench,
    parse_sevenzip, parse_train_line, perf, pick_seeds, plan_blocks, plan_summary, seed_score,
    sevenzip_args, train_args, workload_rng,
)

REPO_CONFIG = ROOT / "workstation" / "config" / "scheduler.toml"

CINEBENCH_TAIL = (
    "CINEBENCH AUTORUN\r\nPlease wait until all tests are done!\r\n\r\n"
    "Running Multiple CPU Render Test...\r\nMinimum test duration: 1000.0 ms seconds.\r\n"
    "Rendering...\r\nFinalizing for 59.3 ms\r\nFinalizing for 40555.4 ms\r\n"
    "Values: {18797.707} -> Avg/Deviation: 18797.707/0.000\r\nCB 18797.71 (0.00)\r\n \r\n"
)
FURMARK_OUT = (
    "frame 8477 ; FPS: 974 ; dt: 1.050 ms ; time: 4.0 sec\r\n"
    "frame 9445 ; FPS: 968 ; dt: 1.035 ms ; time: 5.0 sec\r\n"
    "[ Demo Quick Stats ]\r\n"
    "- demo                 : FurMark (GL) (built-in: YES)\r\n"
    "- renderer             : NVIDIA GeForce RTX 4090/PCIe/SSE2\r\n"
    "- 3D API               : OpenGL 3.2.0 NVIDIA 616.64\r\n"
    "- resolution           : 640x360\r\n"
    "- antialiasing         : Off\r\n"
    "- SCORE                : 5810\r\n"
    "- duration             : 6000 ms (0d 00:00:06)\r\n"
    "- FPS (min/avg/max)    : 912 / 944 / 974\r\n"
    "- GPU 0: NVIDIA GeForce RTX 4090 [10DE-2684]\r\n"
    "  .max temperature: 57\ufffdC\r\n"
    "  .max usage: 100%\r\n"
    "  .max core clock: 2760 MHz\r\n"
)
SEVENZIP_OUT = """
RAM size:   65220 MB,  # CPU hardware threads:  20
RAM usage:   4449 MB,  # Benchmark threads:     20

                       Compressing  |                  Decompressing
Dict     Speed Usage    R/U Rating  |      Speed Usage    R/U Rating
         KiB/s     %   MIPS   MIPS  |      KiB/s     %   MIPS   MIPS

22:     105034  1619   6312 102177  |    1416738  1776   6801 120785
23:     100314  1633   6260 102208  |    1423642  1837   6706 123156
24:     101177  1751   6212 108786  |    1352358  1792   6624 118666
25:      83431  1597   5966  95259  |    1268385  1732   6516 112853
----------------------------------  | ------------------------------
Avr:     97489  1650   6188 102107  |    1365281  1784   6662 118865
Tot:            1717   6425 110486
""".replace("\n", "\r\n")
TRAIN_LINE = 'PERF {"it":300,"iters":50,"images":3200,"window_s":2.288,"images_per_s":1398.32,"loss":6.9838}\r\n'

LLAMA_BENCH_OUT = (Path(__file__).parent / "data" / "llama_bench_sample.txt").read_text(encoding="utf-8")

LIB = (
    BlockSpec("idle", "idle", "idle", 300, 1800),
    BlockSpec("cinebench", "cinebench", "cpu", 300, 1200),
    BlockSpec("furmark", "furmark", "gpu", 300, 1200, loop_s=60),
)


class ParserTests(unittest.TestCase):
    def test_cinebench_score(self):
        self.assertEqual(parse_cinebench(CINEBENCH_TAIL), 18797.71)

    def test_cinebench_killed_run_has_no_score(self):
        self.assertIsNone(parse_cinebench("Rendering...\r\nFinalizing for 59.3 ms\r\n"))
        self.assertIsNone(parse_cinebench(""))

    def test_furmark2_result(self):
        self.assertEqual(parse_furmark(FURMARK_OUT), {
            "frames": 5810, "score": 5810, "fps_min": 912, "fps_avg": 944, "fps_max": 974,
            "bench_ms": 6000, "t_gpu_max": 57})

    def test_furmark2_frames_match_fps_times_duration(self):
        r = parse_furmark(FURMARK_OUT)        # SCORE is the frame count of the timed window
        self.assertAlmostEqual(r["frames"] / (r["bench_ms"] / 1000), r["fps_avg"], delta=0.05 * r["fps_avg"])

    def test_furmark2_killed_run_has_no_result(self):
        self.assertIsNone(parse_furmark("frame 843 ; FPS: 843 ; dt: 1.011 ms ; time: 1.0 sec\r\n"))
        self.assertIsNone(parse_furmark(""))

    def test_sevenzip_pass(self):
        self.assertEqual(parse_sevenzip(SEVENZIP_OUT), {
            "mips": 110486, "usage_pct": 1717, "mips_per_thread": 6425,
            "mips_comp": 102107, "mips_decomp": 118865})

    def test_sevenzip_killed_pass(self):
        self.assertIsNone(parse_sevenzip(SEVENZIP_OUT.split("Avr:")[0]))

    def test_llama_bench_run(self):
        self.assertEqual(parse_llama_bench(LLAMA_BENCH_OUT), {
            "pp_tps": 12198.08, "tg_tps": 171.1, "ttft_ms": 42.0, "tokens": 3 * 512 + 3 * 128, "reps": 3})

    def test_llama_bench_killed_run_has_no_result(self):
        # Killed after the prompt test, or the model failed to load: no generation record.
        self.assertIsNone(parse_llama_bench(LLAMA_BENCH_OUT.rsplit("{", 1)[0]))
        self.assertIsNone(parse_llama_bench("error: failed to load model 'x.gguf'\r\n"))

    def test_train_line(self):
        self.assertEqual(parse_train_line(TRAIN_LINE), {
            "it": 300, "iters": 50, "images": 3200, "window_s": 2.288, "images_per_s": 1398.32,
            "loss": 6.9838})
        self.assertIsNone(parse_train_line("START model=resnet50 batch=64"))
        self.assertIsNone(parse_train_line("PERF {not json"))
        self.assertIsNone(parse_train_line('PERF {"it": 3}'))       # no throughput: not a window


class ScheduleTests(unittest.TestCase):
    def test_draws_by_weight_within_ranges(self):
        rng = random.Random(1)
        counts = {b.label: 0 for b in LIB}
        for _ in range(3000):
            spec, dur = draw_block(rng, LIB)
            counts[spec.label] += 1
            self.assertTrue(spec.min_s <= dur <= spec.max_s)
        for n in counts.values():
            self.assertAlmostEqual(n / 3000, 1 / 3, delta=0.04)

    def test_zero_weight_never_drawn(self):
        lib = (LIB[0], BlockSpec("cinebench", "cinebench", "cpu", 300, 1200, weight=0))
        rng = random.Random(2)
        self.assertTrue(all(draw_block(rng, lib)[0].label == "idle" for _ in range(200)))

    def test_plan_covers_the_hours_and_is_reproducible(self):
        cfg = WorkloadConfig(blocks=LIB)
        a = plan_blocks(cfg, workload_rng(5), 10)
        self.assertEqual(a, plan_blocks(cfg, workload_rng(5), 10))
        self.assertNotEqual(a, plan_blocks(cfg, workload_rng(6), 10))
        self.assertEqual(a[0][0], 0.0)
        last_t, _, last_dur = a[-1]
        self.assertGreaterEqual(last_t + last_dur, 10 * 3600)
        for (t, _, d), (t2, _, _) in zip(a, a[1:]):
            self.assertAlmostEqual(t + d, t2)

    def test_separate_from_the_excitation_stream(self):
        self.assertNotEqual(workload_rng(1).random(), random.Random(1).random())

    def test_bad_specs_rejected(self):
        for args, kw in ((("x", "prime95", "cpu", 1, 2), {}), (("Bad Label", "idle", "idle", 1, 2), {}),
                         (("x", "idle", "idle", 5, 2), {}), (("x", "furmark", "gpu", 60, 90), {"loop_s": 5}),
                         (("x", "train", "mixed", 60, 90), {"log_every": 0}),
                         (("x", "idle", "idle", 1, 2), {"weight": -1})):
            with self.assertRaises(ValueError, msg=args):
                BlockSpec(*args, **kw)
        with self.assertRaises(ValueError):
            WorkloadConfig(blocks=(LIB[0], LIB[0]))


class CommandTests(unittest.TestCase):
    def test_cinebench_one_multicore_pass(self):
        args = cinebench_args(WorkloadConfig())
        self.assertTrue(args[0].endswith("Cinebench.exe"))
        self.assertIn("g_CinebenchCpuXTest=true", args)
        self.assertIn("g_CinebenchMinimumTestDuration=1", args)

    def test_furmark2_timed_benchmark(self):
        args = furmark_args(WorkloadConfig(), 59.6)
        self.assertTrue(args[0].lower().endswith(r"furmark\furmark.exe"))   # the CLI, not the GUI
        self.assertIn("--benchmark", args)
        self.assertIn("--no-score-box", args)       # exits by itself instead of waiting on a window
        self.assertEqual(args[args.index("--max-time") + 1], "60")      # whole seconds
        self.assertEqual(args[args.index("--demo") + 1], "furmark-gl")
        self.assertEqual(args[args.index("--width") + 1], "1280")

    def test_train_command(self):
        spec = BlockSpec("train", "train", "mixed", 900, 3600, log_every=100)
        args = train_args(WorkloadConfig(python_exe="py.exe"), spec, 1234.4, "train_synth.py")
        self.assertEqual(args[:3], ["py.exe", "-u", "train_synth.py"])
        self.assertEqual(args[args.index("--duration-s") + 1], "1234")
        self.assertEqual(args[args.index("--log-every") + 1], "100")

    def test_llama_bench_command(self):
        cfg = WorkloadConfig(llama_bench_exe="lb.exe", llm_model="m.gguf")
        self.assertEqual(llama_bench_args(cfg), ["lb.exe", "-m", "m.gguf", "-p", "8192", "-n", "32",
                                                 "-r", "20", "-ngl", "99", "-o", "jsonl"])

    def test_sevenzip_one_pass(self):
        self.assertEqual(sevenzip_args(WorkloadConfig()), ["7z", "b", "1"])

    def test_sevenzip_thread_count(self):
        self.assertEqual(sevenzip_args(WorkloadConfig(), 8), ["7z", "b", "1", "-mmt8"])


COMBO = BlockSpec("combo", "combo", "mixed", 300, 900, threads=(2, 4, 6, 8))


class ComboTests(unittest.TestCase):
    """FurMark + 7-Zip at once, 7-Zip on one thread count drawn per block."""

    def test_spec_checks(self):
        for kw in ({}, {"threads": ()}, {"threads": (0, 4)}):
            with self.assertRaises(ValueError, msg=kw):
                BlockSpec("combo", "combo", "mixed", 300, 900, **kw)
        with self.assertRaises(ValueError):                 # threads only for combo
            BlockSpec("sevenzip", "sevenzip", "cpu", 300, 900, threads=(4,))

    def test_draw_fixes_one_thread_count_per_block(self):
        rng = random.Random(7)
        seen = set()
        for _ in range(400):
            spec, dur = draw_block(rng, (COMBO,))
            self.assertEqual(len(spec.threads), 1)
            self.assertIn(spec.threads[0], COMBO.threads)
            self.assertEqual(drawn_threads(spec), spec.threads[0])
            self.assertTrue(300 <= dur <= 900)
            seen.add(spec.threads[0])
        self.assertEqual(seen, set(COMBO.threads))

    def test_draws_of_other_blocks_unchanged(self):
        # Only a drawn combo consumes an extra random number.
        rng_a, rng_b = random.Random(3), random.Random(3)
        for _ in range(50):
            self.assertEqual(draw_block(rng_a, LIB), draw_block(rng_b, LIB))
        self.assertIsNone(drawn_threads(LIB[1]))

    def test_payloads_carry_the_thread_count(self):
        b = Block(5, BlockSpec("combo", "combo", "mixed", 300, 900, threads=(8,)), 600.0, 1000.0)
        self.assertEqual(block_start(1000.0, 1, b)["threads"], 8)
        self.assertEqual(block_heartbeat(1005.0, 2, b)["threads"], 8)
        self.assertNotIn("threads", block_start(1000.0, 1, Block(1, LIB[1], 600.0, 1000.0)))


class SeedTests(unittest.TestCase):
    def test_plan_summary_clips_at_the_end(self):
        plan = [(0.0, LIB[0], 1800.0), (1800.0, LIB[2], 3600.0)]      # idle 30 min, furmark 60 min
        s = plan_summary(plan, hours=1.0, last_min=20)
        self.assertAlmostEqual(s["share"]["idle"], 0.5)
        self.assertAlmostEqual(s["share"]["furmark"], 0.5)
        self.assertEqual(s["last_min"], {"furmark": 20.0})

    def test_seed_score_checks(self):
        ok = {"share": {"furmark": .2, "train": .3, "combo": .15, "idle": .1, "cinebench": .1},
              "last_min": {"furmark": 10, "train": 10}}
        self.assertAlmostEqual(seed_score(ok), 4.2)
        cpu = {**ok, "share": {**ok["share"], "sevenzip": SEED_MAX_CPU_ONLY}}
        self.assertIsNone(seed_score(cpu))                               # too much CPU-only load
        self.assertIsNone(seed_score({**ok, "last_min": {"furmark": 30}}))   # no training at the end

    def test_repo_config_has_passing_seeds(self):
        cfg = load_workload_config(REPO_CONFIG)
        rows = pick_seeds(cfg, 3.5, range(1, 300))
        self.assertTrue(rows)
        scores = [sc for _, sc, _ in rows]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for _, _, s in rows:
            self.assertNotIn("llm", s["share"])


class PayloadTests(unittest.TestCase):
    def setUp(self):
        self.b = Block(3, LIB[1], 600.0, 1000.0, runs=2, scored=1)

    def assert_hub_rule(self, msg):
        self.assertIsInstance(msg["seq"], int)
        strings = {k for k, v in msg.items() if isinstance(v, str)}
        self.assertTrue(strings <= {"label", "class", "mode"}, strings)

    def test_block_messages(self):
        s = block_start(1000.0, 1, self.b)
        self.assertEqual((s["label"], s["class"], s["active"], s["start"], s["block_id"]),
                         ("cinebench", "cpu", 1, 1, 3))
        h = block_heartbeat(1012.5, 2, self.b)
        self.assertEqual((h["active"], h["elapsed_s"]), (1, 12.5))
        e = block_end(1600.04, 3, self.b)
        self.assertEqual((e["active"], e["duration_s"], e["runs"], e["scored"]), (0, 600.0, 2, 1))
        for m in (s, h, e):
            self.assert_hub_rule(m)

    def test_perf(self):
        m = perf(1050.0, 4, self.b, 46.321, {"score": 18797.71})
        self.assertEqual(m, {"ts": 1050.0, "seq": 4, "label": "cinebench", "block_id": 3, "run": 2,
                             "run_s": 46.32, "score": 18797.71})
        self.assert_hub_rule(m)


class HeldOutTests(unittest.TestCase):
    """LLM inference is the unseen workload T4: the excitation scheduler must never run it."""

    LLM = BlockSpec("llm", "llm", "gpu", 600, 1200, weight=1000, eval_only=True)

    def test_held_out_kind_must_be_eval_only(self):
        self.assertEqual(HELD_OUT_KINDS, {"llm"})
        with self.assertRaises(ValueError):
            BlockSpec("llm", "llm", "gpu", 600, 1200)
        with self.assertRaises(ValueError):
            BlockSpec("llm_renamed", "llm", "gpu", 600, 1200, eval_only=False)

    def test_never_drawn_whatever_its_weight(self):
        lib = LIB + (self.LLM,)
        rng = random.Random(3)
        self.assertFalse(any(draw_block(rng, lib)[0].kind == "llm" for _ in range(20000)))
        self.assertNotIn(self.LLM, excitation_blocks(lib))

    def test_any_eval_only_block_is_never_drawn(self):
        fm_eval = BlockSpec("furmark_eval", "furmark", "gpu", 300, 600, weight=1000, eval_only=True)
        rng = random.Random(4)
        self.assertFalse(any(draw_block(rng, LIB + (fm_eval,))[0].eval_only for _ in range(5000)))

    def test_eval_only_does_not_shift_the_excitation_draws(self):
        # Adding the held-out block leaves the excitation schedule exactly as it was.
        a = plan_blocks(WorkloadConfig(blocks=LIB), workload_rng(9), 8)
        b = plan_blocks(WorkloadConfig(blocks=LIB + (self.LLM,)), workload_rng(9), 8)
        self.assertEqual(a, b)

    def test_only_eval_only_blocks_is_not_a_schedule(self):
        with self.assertRaises(ValueError):
            WorkloadConfig(blocks=(self.LLM,))
        with self.assertRaises(ValueError):
            draw_block(random.Random(1), (self.LLM,))

    def test_repo_plan_never_contains_llm(self):
        cfg = load_workload_config(REPO_CONFIG)
        self.assertTrue(cfg.block("llm").eval_only)
        seen = set()
        for seed in range(20):
            labels = {spec.label for _, spec, _ in plan_blocks(cfg, workload_rng(seed), 24)}
            self.assertNotIn("llm", labels)
            seen |= labels
        # 7-Zip is an ordinary excitation block again, and is drawn; so is the combo block.
        self.assertEqual(seen, {"idle", "cinebench", "furmark", "train", "sevenzip", "combo"})


class ConfigTests(unittest.TestCase):
    def test_repo_config_loads(self):
        cfg = load_workload_config(REPO_CONFIG)
        self.assertEqual([b.label for b in cfg.blocks],
                         ["idle", "cinebench", "furmark", "train", "sevenzip", "combo", "llm"])
        self.assertEqual([b.cls for b in cfg.blocks], ["idle", "cpu", "gpu", "mixed", "cpu", "mixed", "gpu"])
        self.assertEqual((cfg.block("cinebench").weight, cfg.block("sevenzip").weight), (0.25, 0.25))
        cb = cfg.block("combo")
        self.assertEqual((cb.kind, cb.threads, cb.loop_s, cb.eval_only), ("combo", (2, 4, 6, 8), 60, False))
        sz = cfg.block("sevenzip")
        self.assertEqual((sz.min_s, sz.max_s, sz.eval_only), (300, 900, False))
        self.assertTrue(cfg.llama_bench_exe.endswith("llama-bench.exe"))
        self.assertTrue(cfg.llm_model.endswith(".gguf"))
        fm = cfg.blocks[2]
        self.assertEqual((fm.min_s, fm.max_s, fm.loop_s), (300, 1200, 60))
        tr = cfg.block("train")
        self.assertEqual((tr.kind, tr.min_s, tr.max_s, tr.eval_only), ("train", 900, 3600, False))
        self.assertEqual([b.label for b in excitation_blocks(cfg.blocks)],
                         ["idle", "cinebench", "furmark", "train", "sevenzip", "combo"])
        self.assertTrue(cfg.cinebench_exe.endswith(r"CinebenchR23\Cinebench.exe"))
        self.assertTrue(cfg.furmark_exe.lower().endswith(r"furmark\furmark.exe"))


if __name__ == "__main__":
    unittest.main()
