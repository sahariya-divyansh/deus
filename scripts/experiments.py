"""Run the experiments behind the README and write their raw numbers to results/.

    python scripts/experiments.py worlds --back 6 --flows 8

Every finished world is appended to a file at once, and a run started again with the same command
carries on where it stopped. Large arrays go to build/, which is not committed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from deus.exact import axes, taylor_green, whirl
from deus.fluid import BOX, Film, Grid, carry, resample, stir
from deus.forest import GaussianPosterior, GaussianPrior
from deus.history import LinearHistory
from deus.horizon import SpectrumObserver, blur_tensors, cutoff, shells
from deus.lyndon import Schedule, draw_worlds
from deus.metrics import Realism, covered, distortion, greyness, ranks
from deus.mixture import MixturePrior
from deus.pictures import CANVAS, NAMES, STRANGERS, TRAINING_STREAM, batch
from deus.prior import load_prior
from deus.world import (
    MACHINE_GRID,
    Physics,
    Stirring,
    aged,
    make_stirring,
    make_worlds,
)

BUILD, RESULTS = Path("build"), Path("results")
PER_FLOW = 6
POPULATION = 32
MEMBERS = 19
"""Worlds used for calibration: with 19, the span from lowest to highest is exactly a 90% band."""
BANDS = {"90": 1, "80": 2, "50": 5}
READER_SEED = 30_000_000
REFERENCE_SEED = 40_000_000
AVERAGED = (1, 2, 4, 8, 16, 32)
SCHEDULES = {
    "annealed": Schedule(resample=False, roam=0),
    "weighted": Schedule(roam=0),
    "full": Schedule(),
}
DIFFUSIVITIES = (0.002, 0.004, 0.008, 0.016)
NOISES = (0.5, 0.05, 0.005, 0.0005, 0.00005)


def reader() -> MixturePrior:
    """The judge of what a picture shows: a closed-form classifier, not the network under test."""
    path = BUILD / "reader.pt"
    if not path.exists():
        BUILD.mkdir(exist_ok=True)
        torch.save(vars(MixturePrior.fit(*batch(6000, READER_SEED), rank=40, slack=1e-3)), path)
    return MixturePrior(**torch.load(path, weights_only=True))


def record(flow: int, stirring: Stirring) -> LinearHistory:
    """The history of a flow, from build/ if it was written down before."""
    physics = stirring.physics
    path = BUILD / f"history-{flow}-{physics.duration:g}-{physics.diffusivity:g}.pt"
    if not path.exists():
        BUILD.mkdir(exist_ok=True)
        fresh = LinearHistory.record(stirring.film, physics.diffusivity, physics.noise)
        torch.save(vars(fresh), path)
    history = LinearHistory.__new__(LinearHistory)
    vars(history).update(torch.load(path, weights_only=True))
    return history


def blocks(pictures: Tensor) -> Tensor:
    """Mean dye in each 4 x 4 square of the canvas, flattened."""
    return torch.nn.functional.avg_pool2d(pictures[:, None], 4).flatten(1)


def questions(prior: GaussianPrior) -> tuple[Tensor, Tensor]:
    """Which squares to ask about, and the 20 main directions in which pictures differ.

    Squares where pictures hardly ever hold dye are left out: any ensemble gets those right. The
    choice depends on the prior alone, never on the world being judged.
    """
    spread = blocks(prior.factor.T.reshape(-1, CANVAS, CANVAS)).pow(2).sum(0).sqrt()
    main = prior.factor[:, -20:]
    return spread > 0.05, main / main.norm(dim=0)


def judge(worlds: Tensor, truth: Tensor, prior: GaussianPrior, seed: int) -> dict[str, object]:
    """Ranks of the truth among the worlds for local and global questions."""
    asked, axes = questions(prior)
    both = torch.cat((truth[None], worlds[:MEMBERS]))
    # Half a percent of dither on truth and worlds alike: smaller differences do not count.
    generator = torch.Generator().manual_seed(seed)
    local = blocks(both)[:, asked]
    local = local + 0.005 * torch.randn(local.shape, generator=generator)
    overall = both.flatten(1) @ axes
    out: dict[str, object] = {}
    for name, values in (("squares", local), ("directions", overall)):
        rank = ranks(values[1:], values[0])
        out[f"{name}_ranks"] = torch.bincount(rank, minlength=MEMBERS + 1).tolist()
        for band, tails in BANDS.items():
            out[f"{name}_{band}"] = round(float(covered(rank, MEMBERS, tails).float().mean()), 4)
    return out


def run_worlds(
    back: float,
    flows: Sequence[int],
    physics: Physics,
    cast: Sequence[str] = NAMES,
    title: str = "worlds",
) -> None:
    """Score every machine on pictures from ``cast``, a few for each stirring."""
    physics = Physics(back, physics.diffusivity, physics.viscosity, physics.noise, physics.speed)
    log = RESULTS / f"{title}-{back:g}.jsonl"
    per_flow = min(PER_FLOW, len(cast))
    done = set()
    if log.exists():
        done = {(r["flow"], r["index"]) for r in map(json.loads, log.read_text().splitlines())}
    prior, judge_kind = GaussianPrior.shipped(), reader()
    variance = float(prior.factor.pow(2).sum()) / CANVAS**2
    denoiser = load_prior()
    for flow in flows:
        if all((flow, i) in done for i in range(per_flow)):
            continue
        stirring = make_stirring(flow, physics)
        history = record(flow, stirring)
        kinds = [cast[(flow * per_flow + i) % len(cast)] for i in range(per_flow)]
        worlds = make_worlds(kinds, 1000 + flow, stirring)
        frames = torch.stack([w.frame for w in worlds])
        mismatch = history.frames(torch.stack([w.truth for w in worlds]))
        mismatch = mismatch - torch.stack([w.final for w in worlds])
        seen = history.frames(prior.pictures()).flatten(1).T
        forest = GaussianPosterior(prior, seen, physics.noise).mean(frames)
        undone = carry(
            resample(frames, MACHINE_GRID), stirring.film.reversed(), -physics.diffusivity
        )
        naive = resample(undone, CANVAS)
        for i, world in enumerate(worlds):
            if (flow, i) in done:
                continue
            generator = torch.Generator().manual_seed(100_000 + 100 * flow + i)
            drawn = draw_worlds(history, world.frame, POPULATION, denoiser, generator)
            named = judge_kind.classify(torch.cat((drawn, forest[i : i + 1], world.truth[None])))
            truth_kind = NAMES.index(world.name) if world.name in NAMES else -1
            grey = greyness(torch.stack((forest[i], drawn.mean(0), world.truth)))
            row = {
                "flow": flow,
                "index": i,
                "kind": world.name,
                "solver_mismatch": float(mismatch[i].pow(2).mean().sqrt()),
                "naive": float(distortion(naive[i].double(), world.truth.double(), variance)),
                "forest": float(distortion(forest[i], world.truth, variance)),
                "one_world": float(distortion(drawn, world.truth, variance).mean()),
                "mean_of_worlds": float(distortion(drawn.mean(0), world.truth, variance)),
                "spread": float(distortion(drawn, drawn.mean(0), variance).mean()),
                "forest_blur": float(grey[0] / grey[2]),
                "one_blur": float(greyness(drawn).mean() / grey[2]),
                "mean_blur": float(grey[1] / grey[2]),
                "worlds_right_kind": float((named[:POPULATION] == truth_kind).float().mean()),
                "forest_right_kind": bool(named[POPULATION] == truth_kind),
                "truth_right_kind": bool(named[-1] == truth_kind),
                "kinds": torch.bincount(named[:POPULATION], minlength=len(NAMES)).tolist(),
                **judge(drawn, world.truth, prior, 200_000 + 100 * flow + i),
            }
            arrays = BUILD / f"{title}-{back:g}"
            arrays.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                arrays / f"{flow}-{i}.npz",
                truth=world.truth.half(),
                frame=world.frame.half(),
                forest=forest[i].half(),
                worlds=drawn.half(),
            )
            RESULTS.mkdir(exist_ok=True)
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"back {back:g} flow {flow} {world.name:7s} forest {row['forest']:.3f} "
                f"one {row['one_world']:.3f} mean {row['mean_of_worlds']:.3f} "
                f"right {row['worlds_right_kind']:.2f} squares90 {row['squares_90']:.2f}",
                flush=True,
            )


def run_misfit(back: float) -> None:
    """How well the worlds explain the last frame they were made from, for both casts.

    In units of the sensor noise, and per pixel: the picture that was really drawn scores one, give
    or take three percent.
    """
    physics = Physics(back)
    found: dict[str, list[float]] = {}
    for title in ("worlds", "strangers"):
        for path in sorted((BUILD / f"{title}-{back:g}").glob("*.npz")):
            history = record(flow := int(path.stem.split("-")[0]), make_stirring(flow, physics))
            arrays = np.load(path)
            worlds, frame = (torch.from_numpy(arrays[k]).float() for k in ("worlds", "frame"))
            missed = history.frames(worlds) - frame
            found.setdefault(title, []).append(float(missed.pow(2).mean()) / physics.noise**2)
    known, strange = found["worlds"], found["strangers"]
    out = {
        "known": {"low": min(known), "high": max(known), "all": sorted(known)},
        "strangers": {"low": min(strange), "high": max(strange), "all": sorted(strange)},
        "strangers_above_every_known": sum(value > max(known) for value in strange),
    }
    (RESULTS / f"misfit-{back:g}.json").write_text(json.dumps(out, indent=2) + "\n")
    print({k: v if isinstance(v, int) else (v["low"], v["high"]) for k, v in out.items()})


def run_horizon(flows: Sequence[int], diffusivities: Sequence[float], back: float) -> None:
    """What Forest recovers and what the spectrum allows, against time, diffusivity and noise."""
    log = RESULTS / "horizon.jsonl"
    done = set()
    if log.exists():
        rows = map(json.loads, log.read_text().splitlines())
        done = {(r["flow"], r["diffusivity"]) for r in rows}
    prior = GaussianPrior.shipped()
    observer = SpectrumObserver.of_prior(prior)
    before = shells(prior.pictures()[1:])
    for flow in flows:
        stirring = make_stirring(flow, Physics(duration=back))
        per_unit = round(stirring.film.steps / back)
        blur = blur_tensors(stirring.film)[per_unit - 1 :: per_unit]
        for diffusivity in diffusivities:
            if (flow, diffusivity) in done:
                continue
            seen = aged(prior.pictures(), stirring.film, diffusivity, per_unit)
            lines = []
            for time, (frames, tensor) in enumerate(zip(seen, blur, strict=True), start=1):
                for noise in NOISES:
                    doubt = GaussianPosterior(prior, frames.flatten(1).T, noise).doubt()
                    exact = 1 - shells(doubt) / before
                    bound = observer.bound(tensor, diffusivity, noise)
                    row = {
                        "flow": flow,
                        "diffusivity": diffusivity,
                        "noise": noise,
                        "back": time,
                        "recovered": round(float(1 - shells(doubt).sum() / before.sum()), 4),
                        "cutoff": round(cutoff(exact), 3),
                        "cutoff_bound": round(cutoff(bound), 3),
                    }
                    if noise == Physics().noise:
                        row["exact"] = [round(v, 4) for v in exact.tolist()]
                        row["bound"] = [round(v, 4) for v in bound.tolist()]
                    lines.append(json.dumps(row) + "\n")
            with log.open("a") as f:
                f.writelines(lines)
            print(f"flow {flow} diffusivity {diffusivity:g} done", flush=True)


def interval(values: Sequence[float]) -> dict[str, float]:
    """Mean over worlds with a 95% bootstrap interval."""
    data = np.asarray(values, dtype=float)
    draws = np.random.default_rng(0).choice(data, (4000, len(data))).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"mean": float(data.mean()), "low": float(low), "high": float(high)}


def run_summary(back: float) -> None:
    """Boil the per-world rows and pictures down to the numbers the README quotes."""
    rows = [json.loads(x) for x in (RESULTS / f"worlds-{back:g}.jsonl").read_text().splitlines()]
    prior = GaussianPrior.shipped()
    variance = float(prior.factor.pow(2).sum()) / CANVAS**2
    stacks: dict[str, list[Tensor]] = {}
    curves: dict[int, list[float]] = {n: [] for n in AVERAGED}
    blur: dict[str, list[float]] = {"forest": [], **{f"average_of_{n}": [] for n in AVERAGED}}
    for row in rows:
        saved = np.load(BUILD / f"worlds-{back:g}" / f"{row['flow']}-{row['index']}.npz")
        truth, forest = (torch.as_tensor(saved[k]).float() for k in ("truth", "forest"))
        drawn = torch.as_tensor(saved["worlds"]).float()
        stacks.setdefault("truth", []).append(truth)
        stacks.setdefault("forest", []).append(forest)
        blur["forest"].append(float(greyness(forest) / greyness(truth)))
        for n in AVERAGED:
            groups = drawn.reshape(-1, n, CANVAS, CANVAS).mean(1)
            blur[f"average_of_{n}"].append(float(greyness(groups).mean() / greyness(truth)))
            curves[n].append(float(distortion(groups, truth, variance).mean()))
            stacks.setdefault(f"average_of_{n}", []).append(groups[0])
    judge_look = Realism(batch(2000, REFERENCE_SEED)[0])
    rng = np.random.default_rng(0)
    realism = {}
    for name, pictures in stacks.items():
        full = torch.stack(pictures)
        draws = []
        for _ in range(100):
            picked = torch.as_tensor(rng.integers(len(full), size=len(full)))
            draws.append(judge_look.distance(full[picked]))
        # A bootstrap set repeats pictures, which adds distance of its own, so the interval is
        # centred on the estimate from the whole set.
        value, half = judge_look.distance(full), 1.96 * float(np.std(draws))
        realism[name] = {"mean": value, "low": max(0.0, value - half), "high": value + half}
    # Paired: the same resampled worlds, averaged or not.
    average, single = (torch.stack(stacks[f"average_of_{n}"]) for n in (POPULATION, 1))
    gaps = []
    for _ in range(200):
        picked = torch.as_tensor(rng.integers(len(rows), size=len(rows)))
        gaps.append(judge_look.distance(average[picked]) - judge_look.distance(single[picked]))
    report = {
        "back": back,
        "patch_cost_of_averaging": {
            "mean": realism[f"average_of_{POPULATION}"]["mean"] - realism["average_of_1"]["mean"],
            "low": float(np.quantile(gaps, 0.025)),
            "high": float(np.quantile(gaps, 0.975)),
        },
        "worlds": len(rows),
        "flows": len({r["flow"] for r in rows}),
        "solver_mismatch_rms": float(np.mean([r["solver_mismatch"] for r in rows])),
        "naive_median": float(np.median([r["naive"] for r in rows])),
        "distortion": {
            "forest": interval([r["forest"] for r in rows]),
            **{f"average_of_{n}": interval(v) for n, v in curves.items()},
        },
        "blur": {name: interval(values) for name, values in blur.items()},
        "blur_cost_of_averaging": interval(
            np.subtract(blur[f"average_of_{POPULATION}"], blur["average_of_1"]).tolist()
        ),
        "patch_distance": realism,
        "coverage": {
            f"{what}_{band}": interval([r[f"{what}_{band}"] for r in rows])
            for what in ("squares", "directions")
            for band in BANDS
        },
        "ranks": {
            what: np.sum([r[f"{what}_ranks"] for r in rows], axis=0).tolist()
            for what in ("squares", "directions")
        },
        "one_world_over_average": float(np.mean(curves[1]) / np.mean(curves[POPULATION])),
        "worlds_right_kind": interval([r["worlds_right_kind"] for r in rows]),
        "forest_right_kind": float(np.mean([r["forest_right_kind"] for r in rows])),
        "truth_right_kind": float(np.mean([r["truth_right_kind"] for r in rows])),
    }
    (RESULTS / f"summary-{back:g}.json").write_text(json.dumps(report, indent=1) + "\n")
    for name, value in report["distortion"].items():
        look = 1000 * realism[name]["mean"]
        band = f"[{value['low']:.3f}, {value['high']:.3f}]"
        grey = report["blur"][name]["mean"]
        print(f"{name:14s} error {value['mean']:.3f} {band}  blur {grey:.2f}  patches {look:.1f}")
    print(f"real pictures  patch distance {1000 * realism['truth']['mean']:.1f}")
    print({k: round(v["mean"], 3) for k, v in report["coverage"].items()})


def run_solver() -> None:
    """Errors against exact solutions, the adjoint identity and the fading of plain ripples."""
    wind, duration, viscosity = (0.7, 0.3), 2.0, 0.02
    double = torch.float64

    def vortex_error(steps: int, breeze: tuple[float, float]) -> float:
        film = stir(taylor_green(32, 0, viscosity, breeze), viscosity, duration, steps, breeze)
        grid = Grid(32, double)
        end = grid.inverse(grid.curl(film.frames[-1]))
        return float((end - taylor_green(32, duration, viscosity, breeze)).abs().max())

    def whirl_error(n: int, steps: int) -> float:
        film, before, after = whirl(n, steps, duration)
        return float((carry(before, film, 0.0) - after).abs().max())

    x, y = axes(32)
    still = Film(torch.zeros(11, 2, 32, 32, dtype=double), 1.5)
    mode = torch.cos(3 * x + 2 * y)
    diffusion = float((carry(mode, still, 0.05) - math.exp(-0.05 * 13 * 1.5) * mode).abs().max())
    fine = make_stirring(0, Physics()).film
    film = Film(fine.frames.double(), fine.duration)
    generator = torch.Generator().manual_seed(0)
    a, b = torch.randn(2, film.n, film.n, generator=generator, dtype=double)
    there = float((carry(a, film, 8e-3) * b).sum())
    back = float((a * carry(b, film.reversed(), 8e-3)).sum())
    report = {
        "still_vortex_error": vortex_error(4, (0.0, 0.0)),
        "moving_vortex_error": {n: vortex_error(n, wind) for n in (4, 8, 16, 32)},
        "single_mode_diffusion_error": diffusion,
        "turning_dye_error_by_steps": {n: whirl_error(96, n) for n in (40, 80)},
        "turning_dye_error_by_grid": {n: whirl_error(n, 160) for n in (24, 36, 48, 64)},
        "adjoint_mismatch": abs(there - back) / float(a.norm() * b.norm()),
    }
    (RESULTS / "solver.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def run_ripples(flows: Sequence[int]) -> None:
    """Fade plain ripples through the solver and through the trajectories, with no prior at all."""
    shells_asked, directions = (1, 2, 3, 4, 6, 8, 10, 12, 16), 12
    generator = torch.Generator().manual_seed(0)
    waves = []
    for k in shells_asked:
        for angle in torch.rand(directions, generator=generator) * math.pi:
            waves.append((round(k * math.cos(angle)), round(k * math.sin(angle))))
    axis = torch.arange(CANVAS) * BOX / CANVAS
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    ripples = torch.stack([math.sqrt(2) * torch.cos(a * x + b * y + 1) for a, b in waves])
    vectors = torch.tensor(waves, dtype=torch.float32)
    diffusivity, rows = Physics().diffusivity, []
    for flow in flows:
        stirring = make_stirring(flow, Physics())
        per_unit = round(stirring.film.steps / stirring.film.duration)
        blur = blur_tensors(stirring.film)[per_unit - 1 :: per_unit]
        seen = aged(ripples, stirring.film, diffusivity, per_unit)
        for back, (frames, tensor) in enumerate(zip(seen, blur, strict=True), start=1):
            exponent = torch.einsum("wi,pij,wj->wp", vectors, tensor, vectors)
            predicted = torch.exp(-2 * diffusivity * exponent).mean(1).reshape(-1, directions)
            solved = frames.pow(2).mean((1, 2)).reshape(-1, directions)
            for i, k in enumerate(shells_asked):
                rows.append(
                    {
                        "flow": flow,
                        "back": back,
                        "wavenumber": k,
                        "solver": float(solved[i].mean()),
                        "trajectories": float(predicted[i].mean()),
                    }
                )
    (RESULTS / "ripples.json").write_text(json.dumps(rows, indent=0) + "\n")
    print(f"{len(rows)} fading measurements over {len(flows)} flows")


def run_spectral(flows: Sequence[int], back: float) -> None:
    """The bound against dense linear algebra for the observer it is about."""
    log = RESULTS / "spectral.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(line)["flow"] for line in log.read_text().splitlines()}
    observer, physics = SpectrumObserver.of_prior(GaussianPrior.shipped()), Physics(duration=back)
    prior = observer.prior()
    before = shells(prior.pictures()[1:])
    for flow in flows:
        if flow in done:
            continue
        stirring = make_stirring(flow, physics)
        every = round(2 * stirring.film.steps / back)
        blur = blur_tensors(stirring.film)[every - 1 :: every]
        seen = aged(prior.pictures(), stirring.film, physics.diffusivity, every)
        lines = []
        for i, (frames, tensor) in enumerate(zip(seen, blur, strict=True), start=1):
            doubt = GaussianPosterior(prior, frames.flatten(1).T, physics.noise).doubt()
            bound = observer.bound(tensor, physics.diffusivity, physics.noise)
            row = {
                "flow": flow,
                "back": 2 * i,
                "exact": round(cutoff(1 - shells(doubt) / before), 3),
                "bound": round(cutoff(bound), 3),
            }
            lines.append(json.dumps(row) + "\n")
            print(row, flush=True)
        with log.open("a") as f:
            f.writelines(lines)


def run_memory(back: float) -> None:
    """Could Lyndon be reciting? Find the training picture nearest to every test picture."""
    log = json.loads((RESULTS / "training.json").read_text())
    rows = [json.loads(x) for x in (RESULTS / f"worlds-{back:g}.jsonl").read_text().splitlines()]
    truths = []
    for row in rows:
        saved = np.load(BUILD / f"worlds-{back:g}" / f"{row['flow']}-{row['index']}.npz")
        truths.append(torch.as_tensor(saved["truth"]).float().flatten())
    truth = torch.stack(truths)
    nearest = torch.full((len(truth),), torch.inf)
    each = log["pictures_seen"] // log["steps"]
    for step in range(log["steps"]):
        seen = batch(each, TRAINING_STREAM + step)[0].flatten(1)
        nearest = torch.minimum(nearest, torch.cdist(truth, seen).amin(dim=1))
    variance = float(GaussianPrior.shipped().factor.pow(2).sum())
    report = {
        "training_pictures": log["pictures_seen"],
        "nearest_training_picture": interval((nearest**2 / variance).tolist()),
        "one_world": interval([row["one_world"] for row in rows]),
        "worlds_closer_than_any_training_picture": int(
            (torch.tensor([row["one_world"] for row in rows]) < nearest**2 / variance).sum()
        ),
        "of": len(rows),
    }
    (RESULTS / "memory.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def run_sampler(flows: Sequence[int], back: float) -> None:
    """Lyndon with a prior whose posterior is known exactly, on real stirring."""
    log = RESULTS / "sampler.jsonl"
    done = set()
    if log.exists():
        rows = map(json.loads, log.read_text().splitlines())
        done = {(r["flow"], r["index"], r["back"]) for r in rows}
    prior = MixturePrior.fit(*batch(6000, READER_SEED), rank=40, slack=1e-4)
    physics = Physics(duration=back)
    for flow in flows:
        if all((flow, i, back) in done for i in range(PER_FLOW)):
            continue
        history = record(flow, make_stirring(flow, physics))
        generator = torch.Generator().manual_seed(300_000 + flow)
        pictures = prior.sample(PER_FLOW, generator)[0]
        for i, truth in enumerate(pictures):
            noise = physics.noise * torch.randn(CANVAS, CANVAS, generator=generator)
            frame = history.frames(truth[None])[0] + noise
            exact = prior.posterior(history, frame)
            ideal, _ = exact.sample(400, generator)
            row = {
                "flow": flow,
                "index": i,
                "back": back,
                "best_odds": float(exact.weights.max()),
                "exact_spread": float((ideal - exact.mean()).pow(2).mean()),
            }
            for name, schedule in SCHEDULES.items():
                worlds = draw_worlds(history, frame, POPULATION, prior, generator, schedule)
                seen = torch.bincount(prior.classify(worlds), minlength=len(NAMES)) / POPULATION
                centre = worlds.mean(0)
                row[f"{name}_odds_error"] = float((seen - exact.weights).abs().sum() / 2)
                row[f"{name}_spread"] = float(worlds.var(0).mean())
                row[f"{name}_offset"] = float((centre - exact.mean()).pow(2).mean())
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print({k: round(v, 5) for k, v in row.items()}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    worlds = commands.add_parser("worlds", help="every machine on many random worlds")
    worlds.add_argument("--back", type=float, default=6.0)
    worlds.add_argument("--flows", type=int, default=8)
    worlds.add_argument("--first", type=int, default=0, help="number of the first flow")
    strangers = commands.add_parser("strangers", help="the same for pictures no prior has seen")
    strangers.add_argument("--back", type=float, default=6.0)
    strangers.add_argument("--flows", type=int, default=4)
    misfit = commands.add_parser("misfit", help="do the worlds explain the last frame?")
    misfit.add_argument("--back", type=float, default=6.0)
    horizon = commands.add_parser("horizon", help="what survives, against time and noise")
    horizon.add_argument("--back", type=float, default=10.0)
    horizon.add_argument("--flows", type=int, default=3)
    commands.add_parser("solver", help="the solver against exact solutions")
    ripples = commands.add_parser("ripples", help="the fading law against the solver")
    ripples.add_argument("--flows", type=int, default=3)
    spectral = commands.add_parser("spectral", help="the bound against linear algebra")
    spectral.add_argument("--back", type=float, default=10.0)
    spectral.add_argument("--flows", type=int, default=2)
    sampler = commands.add_parser("sampler", help="Lyndon against an exact posterior")
    sampler.add_argument("--back", type=float, default=6.0)
    sampler.add_argument("--flows", type=int, default=4)
    memory = commands.add_parser("memory", help="is there a training picture near the truth?")
    memory.add_argument("--back", type=float, default=6.0)
    summary = commands.add_parser("summary", help="boil the worlds down to a few numbers")
    summary.add_argument("--back", type=float, default=6.0)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    if args.command == "worlds":
        run_worlds(args.back, range(args.first, args.first + args.flows), Physics())
    elif args.command == "strangers":
        run_worlds(args.back, range(args.flows), Physics(), tuple(STRANGERS), "strangers")
    elif args.command == "misfit":
        run_misfit(args.back)
    elif args.command == "horizon":
        run_horizon(range(args.flows), DIFFUSIVITIES, args.back)
    elif args.command == "summary":
        run_summary(args.back)
    elif args.command == "solver":
        run_solver()
    elif args.command == "ripples":
        run_ripples(range(args.flows))
    elif args.command == "memory":
        run_memory(args.back)
    elif args.command == "spectral":
        run_spectral(range(args.flows), args.back)
    elif args.command == "sampler":
        run_sampler(range(args.flows), args.back)


if __name__ == "__main__":
    main()
