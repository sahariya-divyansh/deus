"""Draw every figure in the README from results/, plus the pictures of worlds themselves.

python scripts/figures.py            # charts only, a few seconds
python scripts/figures.py --worlds   # also the hero strip and the worlds sheet, a few minutes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotstyle as ps
import torch

from deus.fluid import carry_steps, resample
from deus.machines import look_back
from deus.render import lineup, worlds_sheet
from deus.world import MACHINE_GRID, Physics, make_stirring, make_worlds

RESULTS, ASSETS = Path("results"), Path("assets")


def tradeoff() -> None:
    """Error against realism, with the number of averaged worlds as the knob between them."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), sharex=True, sharey=True)
    counts = [1, 2, 4, 8, 16, 32]
    for ax, back in zip(axes, (6, 10), strict=True):
        data = json.loads((RESULTS / f"summary-{back}.json").read_text())
        error, look = data["distortion"], data["patch_distance"]
        groups = (
            ("Lyndon, average of N worlds", ps.ORANGE, [f"average_of_{n}" for n in counts]),
            ("Forest", ps.BLUE, ["forest"]),
        )
        for label, colour, names in groups:
            x = np.array([error[n]["mean"] for n in names])
            y = np.array([1000 * look[n]["mean"] for n in names])
            ax.plot(x, y, color=colour, marker="o", label=label, zorder=3)
            for i in {0, len(names) - 1}:
                name = names[i]
                across = [[x[i] - error[name]["low"]], [error[name]["high"] - x[i]]]
                up = [[y[i] - 1000 * look[name]["low"]], [1000 * look[name]["high"] - y[i]]]
                ax.errorbar(x[i], y[i], xerr=across, yerr=up, color=colour, elinewidth=1.3)
            if len(names) > 1:
                for i, text, shift in ((0, "one world", (8, -14)), (-1, "32", (-4, 9))):
                    ax.annotate(
                        text,
                        (x[i], y[i]),
                        xytext=shift,
                        textcoords="offset points",
                        color=ps.INK,
                        ha="left" if shift[0] > 0 else "right",
                    )
        ps.reference_line(ax, 1000 * look["truth"]["mean"], "real pictures")
        ax.set_title(f"Looking back {back} time units")
        ax.set_xlabel("error against what happened (share of variance)")
    axes[0].set(xlim=(0, None), ylim=(0, None))
    axes[0].set_ylabel("patch distance from real pictures (x 1000)")
    axes[0].legend(loc="upper left")
    fig.tight_layout(w_pad=2.5)
    ps.save(fig, ASSETS / "tradeoff.png", dpi=150)


def calibration() -> None:
    """How often a band that claims a given probability holds the truth."""
    data = json.loads((RESULTS / "summary-6.json").read_text())["coverage"]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    claimed = [50, 80, 90]
    ax.plot([40, 100], [40, 100], color=ps.MUTED, linestyle=(0, (6, 4)), linewidth=1.5)
    for what, label, colour, shift in (
        ("squares", "dye in one square", ps.BLUE, -0.6),
        ("directions", "whole-picture directions", ps.ORANGE, 0.6),
    ):
        mean = np.array([100 * data[f"{what}_{c}"]["mean"] for c in claimed])
        low = np.array([100 * data[f"{what}_{c}"]["low"] for c in claimed])
        high = np.array([100 * data[f"{what}_{c}"]["high"] for c in claimed])
        at = np.array(claimed) + shift
        ax.errorbar(at, mean, yerr=[mean - low, high - mean], color=colour, marker="o", label=label)
    ax.set(xlim=(40, 100), ylim=(20, 100), xlabel="probability claimed by the band (%)")
    ax.set_ylabel("truth inside the band (%)")
    ax.set_title("How honest is the ensemble?")
    ax.legend(loc="upper left")
    ps.save(fig, ASSETS / "calibration.png", dpi=160)


def horizon() -> None:
    """The fading law against the solver, and what each observer can still make out."""
    ripples = json.loads((RESULTS / "ripples.json").read_text())
    rows = [json.loads(line) for line in (RESULTS / "horizon.jsonl").read_text().splitlines()]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    for back, colour in ((2, ps.BLUE), (4, ps.ORANGE), (6, ps.AQUA)):
        some = [r for r in ripples if r["back"] == back]
        ks = sorted({r["wavenumber"] for r in some})
        for source, style in (("trajectories", "-"), ("solver", "o")):
            y = [np.mean([r[source] for r in some if r["wavenumber"] == k]) for k in ks]
            left.plot(
                ks,
                y,
                style,
                color=colour,
                markersize=6,
                label=f"t = {back}" if style == "-" else None,
            )
    left.set(yscale="log", xlabel="ripples across the box", ylabel="power left")
    left.set_title("Fading follows from trajectories alone")
    left.legend(title="line: trajectories, dot: solver", title_fontsize=9.5)
    physics = Physics()
    for diffusivity, colour in ((0.002, ps.BLUE), (0.008, ps.ORANGE)):
        some = [r for r in rows if r["diffusivity"] == diffusivity and r["noise"] == physics.noise]
        times = sorted({r["back"] for r in some})
        for source, style in (("cutoff", "-"), ("cutoff_bound", (0, (4, 3)))):
            y = [np.mean([r[source] for r in some if r["back"] == t]) for t in times]
            label = "Forest" if source == "cutoff" else "spectrum alone, bound"
            right.plot(
                times,
                y,
                color=colour,
                linestyle=style,
                label=f"{label}, diffusivity {diffusivity:g}",
            )
    dense = [json.loads(line) for line in (RESULTS / "spectral.jsonl").read_text().splitlines()]
    times = sorted({r["back"] for r in dense})
    exact = [np.mean([r["exact"] for r in dense if r["back"] == t]) for t in times]
    right.plot(times, exact, "o", color=ps.ORANGE, label="spectrum alone, exact")
    right.set(ylim=(0, None), xlabel="time undone", ylabel="finest ripple half recovered")
    right.set_title("Knowing what pictures look like moves the horizon")
    right.legend(fontsize=9)
    fig.tight_layout(w_pad=3)
    ps.save(fig, ASSETS / "horizon.png", dpi=150)


def explosion() -> None:
    """Error of the naive reversal on its way back, for sensors of very different quality."""
    physics = Physics()
    stirring = make_stirring(0, physics)
    world = make_worlds(["cross"], 1000, stirring)[0]
    film, double = stirring.film, torch.float64
    exact = type(film)(film.frames.to(double), film.duration)
    start = resample(world.truth.to(double), MACHINE_GRID)
    path = [start, *carry_steps(start, exact, physics.diffusivity)]
    noise = torch.randn(
        MACHINE_GRID, MACHINE_GRID, generator=torch.Generator().manual_seed(0), dtype=double
    )
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    table = {}
    levels = ((5e-2, ps.ORANGE), (5e-5, ps.BLUE), (5e-8, ps.AQUA), (0.0, ps.MUTED))
    for sensor, colour in levels:
        run = carry_steps(path[-1] + sensor * noise, exact.reversed(), -physics.diffusivity)
        gaps = [float((x - y).pow(2).mean().sqrt()) for x, y in zip(run, path[-2::-1], strict=True)]
        times = physics.duration * np.arange(1, film.steps + 1) / film.steps
        label = f"sensor noise {sensor:g}" if sensor else "no sensor noise at all"
        ax.plot(times, gaps, color=colour, label=label)
        lost = next((t for t, g in zip(times, gaps, strict=True) if g > 0.274), None)
        table[f"{sensor:g}"] = {"lost_at": lost, "final_error": gaps[-1]}
    ps.reference_line(ax, 0.274, "error as large as the picture")
    ax.set(yscale="log", xlabel="time undone", ylabel="rms error", ylim=(1e-8, 1e16))
    ax.set_title("Better sensors only postpone the explosion")
    ax.legend(loc="upper left")
    ps.save(fig, ASSETS / "explosion.png", dpi=160)
    (RESULTS / "explosion.json").write_text(json.dumps(table, indent=1) + "\n")


def worlds() -> None:
    """The default world of the command line, then a hand from further back. Neither was picked."""
    lineup(look_back("cross", 0, Physics(), 9)).save(ASSETS / "hero.png", optimize=True)
    longer = look_back("hand", 0, Physics(duration=10.0), 10)
    worlds_sheet(longer).save(ASSETS / "worlds.png", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worlds", action="store_true", help="draw only the pictures of worlds")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    ASSETS.mkdir(exist_ok=True)
    ps.use()
    for draw in (worlds,) if args.worlds else (tradeoff, calibration, horizon, explosion):
        draw()


if __name__ == "__main__":
    main()
