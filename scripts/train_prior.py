"""Train the picture prior that ships in src/deus/prior.pt.

    python scripts/train_prior.py --out src/deus/prior.pt

Every batch is drawn afresh from the picture generator, so nothing is ever shown twice and there is
no training set on disk to memorise. The run checkpoints every 100 steps and continues from the
checkpoint when started again.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from deus.pictures import batch
from deus.prior import PictureDenoiser, denoising_loss

STREAM = 10_000_000
"""Training pictures use seeds from here up. Test worlds use seeds below one million."""


def learning_rate(step: int, steps: int, peak: float) -> float:
    warm = min(1.0, (step + 1) / 100)
    return peak * warm * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / steps)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("src/deus/prior.pt"))
    parser.add_argument("--checkpoint", type=Path, default=Path("build/prior-checkpoint.pt"))
    parser.add_argument("--log", type=Path, default=Path("results/training.json"))
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--pictures", type=int, default=32, help="fresh pictures per step")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    model = PictureDenoiser()
    average = copy.deepcopy(model).requires_grad_(False)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.99))
    start, seconds, history = 0, 0.0, []
    if args.checkpoint.exists():
        saved = torch.load(args.checkpoint, weights_only=True)
        model.load_state_dict(saved["model"])
        average.load_state_dict(saved["average"])
        optimiser.load_state_dict(saved["optimiser"])
        start, seconds, history = saved["step"], saved["seconds"], saved["history"]
    # Half precision roughly halves the time on processors with AMX and is skipped elsewhere.
    half = bool(
        getattr(torch.backends.cpu, "get_cpu_capability", lambda: "")().startswith("AVX512")
    )

    clock, running = time.perf_counter(), 0.0
    for step in range(start, args.steps):
        generator = torch.Generator().manual_seed(STREAM + step)
        clean = batch(args.pictures, STREAM + step)[0].repeat(2, 1, 1)
        sigma = torch.exp(-1.0 + 1.5 * torch.randn(len(clean), generator=generator))
        noise = torch.randn(clean.shape, generator=generator)
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, args.steps, 2e-3)
        with torch.autocast("cpu", torch.bfloat16, enabled=half):
            loss = denoising_loss(model, clean, sigma, noise)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        decay = min(0.995, (step + 1) / (step + 10))
        with torch.no_grad():
            for kept, fresh in zip(average.parameters(), model.parameters(), strict=True):
                kept.lerp_(fresh, 1 - decay)
        running += float(loss.detach())
        if (step + 1) % 100 == 0 or step + 1 == args.steps:
            seconds += time.perf_counter() - clock
            clock = time.perf_counter()
            history.append({"step": step + 1, "loss": running / 100, "seconds": round(seconds, 1)})
            running = 0.0
            print(history[-1], flush=True)
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "average": average.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "step": step + 1,
                    "seconds": seconds,
                    "history": history,
                },
                args.checkpoint,
            )
    torch.save({k: v.half() for k, v in average.state_dict().items()}, args.out)
    summary = {
        "steps": args.steps,
        "pictures_seen": args.steps * args.pictures,
        "parameters": sum(p.numel() for p in model.parameters()),
        "threads": args.threads,
        "bfloat16": half,
        "history": history,
    }
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
