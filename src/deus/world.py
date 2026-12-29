"""Worlds: a picture, a stirring, and the one noisy frame that is left at the end.

The data are made on a finer grid with smaller steps than the machines are allowed to use, from a
picture with more detail than their canvas can hold. Inverting a simulation with the same
simulation is the classic way to fool yourself in this subject.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from deus.fluid import Film, Grid, carry, carry_steps, resample, stir
from deus.pictures import CANVAS, draw, paint

DATA_GRID = 144
"""Grid that makes the data."""

MACHINE_GRID = 72
"""Grid the machines think on. Its resolved band is exactly the band of the canvas."""

DATA_STEP = 0.025
MACHINE_STEP = 0.05


@dataclass(frozen=True)
class Physics:
    """Everything the machines are told about the fluid, apart from how it was stirred."""

    duration: float = 6.0
    diffusivity: float = 8e-3
    viscosity: float = 2e-3
    noise: float = 0.05
    speed: float = 0.5

    def __post_init__(self) -> None:
        for name in ("duration", "diffusivity", "viscosity", "noise", "speed"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")


@dataclass(frozen=True)
class Stirring:
    """One velocity history, on the data grid and as the machines see it."""

    physics: Physics
    fine: Film
    film: Film


@dataclass(frozen=True)
class World:
    """What happened (``truth``), and what is left of it (``frame``). Both are canvas-sized."""

    name: str
    truth: Tensor
    final: Tensor
    frame: Tensor


def random_vorticity(seed: int, n: int, speed: float) -> Tensor:
    """A smooth random flow with eddies about a third of the box wide and a given rms speed."""
    generator = torch.Generator().manual_seed(seed)
    grid = Grid(n, torch.float64)
    # Noise is drawn on a fixed coarse grid so that a seed means the same flow at every resolution.
    noise = resample(torch.randn(CANVAS, CANVAS, generator=generator, dtype=torch.float64), n)
    k = grid.k2.sqrt()
    spectrum = grid.forward(noise) * k**2 * torch.exp(-((k / 3) ** 2))
    velocity = grid.velocity(spectrum)
    rms = velocity.pow(2).sum(0).mean().sqrt()
    return (grid.inverse(spectrum) * speed / rms).float()


def steps_for(duration: float, step: float) -> int:
    return max(1, math.ceil(duration / step - 1e-9))


def make_stirring(seed: int, physics: Physics) -> Stirring:
    """Simulate a random flow and record it."""
    coarse = steps_for(physics.duration, MACHINE_STEP)
    ratio = round(MACHINE_STEP / DATA_STEP)
    vorticity = random_vorticity(seed, DATA_GRID, physics.speed)
    fine = stir(vorticity, physics.viscosity, physics.duration, coarse * ratio)
    return Stirring(physics, fine, fine.resampled(MACHINE_GRID, every=ratio))


def make_worlds(names: list[str], seed: int, stirring: Stirring) -> list[World]:
    """Draw pictures, stir them all with the same flow and photograph the result.

    The picture, its deformation and the sensor noise all follow from ``seed``.
    """
    physics = stirring.physics
    rng = np.random.default_rng(seed)
    pictures = [draw(name, rng) for name in names]
    drawn = paint(pictures, DATA_GRID)
    final = resample(carry(drawn, stirring.fine, physics.diffusivity), CANVAS)
    generator = torch.Generator().manual_seed(int(rng.integers(2**62)))
    frame = final + physics.noise * torch.randn(final.shape, generator=generator)
    truth = resample(drawn, CANVAS)
    return [World(*row) for row in zip(names, truth, final, frame, strict=True)]


def aged(pictures: Tensor, film: Film, diffusivity: float, every: int, chunk: int = 16) -> Tensor:
    """Canvas pictures as the sensor sees them, once every ``every`` steps: (times, b, m, m)."""
    seen = []
    for i in range(0, len(pictures), chunk):
        run = carry_steps(resample(pictures[i : i + chunk], film.n), film, diffusivity)
        seen.append(
            torch.stack([resample(x, CANVAS) for j, x in enumerate(run, 1) if not j % every])
        )
    return torch.cat(seen, dim=1)


def propagator(film: Film, diffusivity: float, chunk: int = 12) -> Tensor:
    """The whole history as one matrix: canvas pixels in, sensor pixels out.

    Dye in a known flow is linear, so running the solver once per canvas pixel says everything there
    is to say about it. The canvas is small enough for that to beat iterating with the adjoint.
    """
    size = CANVAS * CANVAS
    basis = torch.eye(size).reshape(size, CANVAS, CANVAS)
    return aged(basis, film, diffusivity, film.steps, chunk)[0].flatten(1).T.contiguous()
