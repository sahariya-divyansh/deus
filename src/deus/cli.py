"""Command line: watch the past, ask for many of them, or find out how far back it goes."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

from deus.forest import GaussianPosterior, GaussianPrior
from deus.horizon import SpectrumObserver, blur_tensors, cutoff, shells
from deus.machines import QUIETEST, Hindsight, look_back
from deus.metrics import distortion
from deus.pictures import CANVAS, KNOWN, STRANGERS
from deus.render import rewind, save_gif, worlds_sheet
from deus.world import Physics, aged, make_stirring


def _positive(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {text}")
    return value


def _share(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(
            f"must be a share of full dye, above 0 and up to 1: {text}"
        )
    return value


def _seed(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative, got {text}")
    return value


def _count(text: str) -> int:
    value = int(text)
    if not 2 <= value <= 200:
        raise argparse.ArgumentTypeError(f"must be between 2 and 200, got {text}")
    return value


def _clock() -> Callable[[str], None]:
    start = time.perf_counter()

    def say(message: str) -> None:
        print(f"[{time.perf_counter() - start:5.1f}s] {message}", file=sys.stderr, flush=True)

    return say


def _physics(args: argparse.Namespace) -> Physics:
    return Physics(duration=args.back, diffusivity=args.diffusivity, noise=args.noise)


def _destination(chosen: Path | None, default: str) -> Path:
    path = chosen or Path(default)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _report(sight: Hindsight) -> None:
    """Errors as a share of the variance of pictures: 0 is perfect, 1 is a blind guess."""
    variance = float(GaussianPrior.shipped().factor.pow(2).sum()) / CANVAS**2
    truth = sight.world.truth
    single = distortion(sight.worlds, truth, variance)
    rows = [
        ("naive reversal", float(distortion(sight.naive.double(), truth.double(), variance))),
        ("Forest, one past", float(distortion(sight.forest, truth, variance))),
        ("Lyndon, one world", float(single.mean())),
        ("Lyndon, average world", float(distortion(sight.average, truth, variance))),
    ]
    print("error against what happened (0 perfect, 1 blind guess)")
    for label, value in rows:
        print(f"  {label:22s} {value:.3g}" if value > 100 else f"  {label:22s} {value:.3f}")


def watch(args: argparse.Namespace) -> None:
    say = _clock()
    sight = look_back(args.world, args.seed, _physics(args), 24, say)
    out = _destination(args.out, f"{args.world}.gif")
    say("running the film backwards")
    save_gif(rewind(sight), out)
    _report(sight)
    print(f"wrote {out}")


def worlds(args: argparse.Namespace) -> None:
    say = _clock()
    sight = look_back(args.world, args.seed, _physics(args), args.samples, say)
    out = _destination(args.out, f"{args.world}-worlds.png")
    worlds_sheet(sight).save(out)
    _report(sight)
    print(f"wrote {out}")


def horizon(args: argparse.Namespace) -> None:
    physics = _physics(args)
    stirring = make_stirring(args.seed, physics)
    prior = GaussianPrior.shipped()
    observer = SpectrumObserver.of_prior(prior)
    film = stirring.film
    every = max(1, film.steps // 10)
    blur = blur_tensors(film)[every - 1 :: every]
    seen = aged(prior.pictures(), film, physics.diffusivity, every)
    before = shells(prior.pictures()[1:])
    print(f"diffusivity {physics.diffusivity:g}, sensor noise {physics.noise:g}, seed {args.seed}")
    print("        finest ripple half recovered (cycles per box)      share of the")
    print("  back      spectrum alone, bound       Forest           picture recovered")
    for i, (frames, tensor) in enumerate(zip(seen, blur, strict=True), start=1):
        doubt = GaussianPosterior(prior, frames.flatten(1).T, physics.noise).doubt()
        forest = cutoff(1 - shells(doubt) / before)
        bound = cutoff(observer.bound(tensor, physics.diffusivity, physics.noise))
        share = float(1 - shells(doubt).sum() / before.sum())
        when = i * every * film.duration / film.steps
        print(f"  {when:4.1f}{bound:17.1f}{forest:21.1f}{share:23.0%}")


def parser() -> argparse.ArgumentParser:
    physics = Physics()
    top = argparse.ArgumentParser(
        prog="deus",
        description="Take the last frame of a stirred fluid and look back at what was drawn in it.",
    )
    top.add_argument("--threads", type=int, help="processor threads (default: all)")
    commands = top.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--back", type=_positive, default=physics.duration, help="time to undo")
    common.add_argument("--seed", type=_seed, default=0, help="which flow, picture and noise")
    common.add_argument("--diffusivity", type=_positive, default=physics.diffusivity)
    common.add_argument("--noise", type=_share, default=physics.noise, help="sensor noise")
    drawn = argparse.ArgumentParser(add_help=False)
    drawn.add_argument(
        "--world",
        choices=[*KNOWN, *STRANGERS],
        default="cross",
        metavar="NAME",
        help=f"known to the prior: {', '.join(KNOWN)}; strangers to it: {', '.join(STRANGERS)}",
    )
    drawn.add_argument("--out", type=Path, help="where to write the picture")

    command = commands.add_parser(
        "watch", parents=[common, drawn], help="a GIF of the mixed fluid running backwards"
    )
    command.set_defaults(run=watch)
    command = commands.add_parser(
        "worlds", parents=[common, drawn], help="many pasts that fit the same last frame"
    )
    command.add_argument("--samples", type=_count, default=9, help="how many worlds to show")
    command.set_defaults(run=worlds)
    command = commands.add_parser(
        "horizon", parents=[common], help="how fine a detail survives, against time"
    )
    command.set_defaults(run=horizon)
    return top


def main(argv: list[str] | None = None) -> None:
    top = parser()
    args = top.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    if args.run is not horizon and args.noise < QUIETEST:
        top.error(
            f"Lyndon's prior needs a sensor noise of at least {QUIETEST:g}, got {args.noise:g}; "
            "deus horizon has no such limit"
        )
    args.run(args)


if __name__ == "__main__":
    main()
