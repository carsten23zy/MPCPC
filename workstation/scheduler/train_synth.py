"""PyTorch training on synthetic data: the `train` workload block (excitation) and trace T3.

Trains a torchvision model (ResNet-50 by default) on random images with mixed precision, for a
fixed wall time, then exits cleanly. Synthetic data keeps the load reproducible and needs no
dataset; batches come from a small pool of pinned host buffers and are copied to the GPU each
iteration, as a data loader would, and the Python training loop keeps one CPU core busy.

Every --log-every iterations it prints one line to stdout, which workloads.py publishes on
cooling/jobs/perf:

    PERF {"it": 200, "iters": 50, "images": 3200, "window_s": 2.41, "images_per_s": 1327.8, "loss": 6.9}

and finally "DONE {...}" with the totals. Exit codes: 0 done, 2 no CUDA, 3 torch missing.
Ctrl+C / Ctrl+Break (or the scheduler stopping) ends it after the current iteration.

    python workstation/scheduler/train_synth.py --duration-s 60
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration-s", type=float, required=True, help="wall time to train for")
    ap.add_argument("--log-every", type=int, default=50, help="iterations per PERF line")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--model", default="resnet50", help="torchvision.models name")
    ap.add_argument("--size", type=int, default=224, help="image side in pixels")
    ap.add_argument("--data", choices=("cpu", "gpu"), default="cpu",
                    help="where each synthetic batch is generated (cpu = like a data loader)")
    ap.add_argument("--no-amp", action="store_true", help="train in fp32 instead of fp16 autocast")
    args = ap.parse_args()
    t_start = time.time()

    try:
        import torch
        import torchvision
    except ImportError as e:
        print(f"ERROR torch/torchvision not importable: {e}", flush=True)
        return 3
    if not torch.cuda.is_available():
        print("ERROR torch.cuda.is_available() is False", flush=True)
        return 2

    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _stop)

    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    model = getattr(torchvision.models, args.model)(weights=None, num_classes=1000)
    # Plain NCHW: channels_last ran 6x slower here (238 vs 1376 img/s, torch 2.6 + cuDNN 9.1).
    model = model.to(dev).train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    amp = not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
    shape = (args.batch, 3, args.size, args.size)
    gpu_batch = torch.randint(0, 256, shape, dtype=torch.uint8, device=dev)
    # A pool of pinned host batches copied in turn: host-to-device traffic like a real loader,
    # without making a fresh random batch on the CPU each step (that starved the GPU at ~220 img/s).
    pool = [torch.randint(0, 256, shape, dtype=torch.uint8).pin_memory() for _ in range(8)] \
        if args.data == "cpu" else []
    step = 0

    def batch():
        nonlocal step
        if args.data == "gpu":
            raw = gpu_batch
        else:
            raw = pool[step % len(pool)].to(dev, non_blocking=True)
            step += 1
        x = (raw.float() - mean) / std
        y = torch.randint(0, 1000, (args.batch,), device=dev)
        return x, y

    print(f"START model={args.model} batch={args.batch} size={args.size} amp={int(amp)} "
          f"data={args.data} torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}", flush=True)
    end = t_start + args.duration_s
    it = 0
    total_images = 0
    w_t0, w_it0 = time.time(), 0
    loss_v = float("nan")
    while not stop and time.time() < end:
        x, y = batch()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        it += 1
        total_images += args.batch
        if it - w_it0 >= args.log_every:
            torch.cuda.synchronize()
            loss_v = float(loss.detach())
            now = time.time()
            n = it - w_it0
            print("PERF " + json.dumps({
                "it": it, "iters": n, "images": n * args.batch, "window_s": round(now - w_t0, 3),
                "images_per_s": round(n * args.batch / (now - w_t0), 2), "loss": round(loss_v, 4)},
                separators=(",", ":")), flush=True)
            w_t0, w_it0 = now, it
    torch.cuda.synchronize()
    now = time.time()
    if it > w_it0:          # the last, partial window still counts as work done
        n = it - w_it0
        print("PERF " + json.dumps({
            "it": it, "iters": n, "images": n * args.batch, "window_s": round(now - w_t0, 3),
            "images_per_s": round(n * args.batch / max(now - w_t0, 1e-6), 2), "partial": 1},
            separators=(",", ":")), flush=True)
    print("DONE " + json.dumps({"iters": it, "images": total_images, "wall_s": round(now - t_start, 1),
                                "stopped": int(stop)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
