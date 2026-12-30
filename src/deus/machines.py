"""One world, all three machines."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from deus.fluid import carry, resample
from deus.forest import GaussianPosterior, GaussianPrior
from deus.history import LinearHistory
from deus.lyndon import draw_worlds
from deus.pictures import CANVAS
from deus.prior import load_prior
from deus.world import (
    MACHINE_GRID,
    Physics,
    Stirring,
    World,
    make_stirring,
    make_worlds,
)

POPULATION = 24
"""Fewest chains Lyndon runs, however few worlds are asked for. Resampling needs company."""

QUIETEST = 0.02
"""Least sensor noise Lyndon can handle. The network saw few pictures with less noise than this."""


@dataclass(frozen=True)
class Hindsight:
    """What each machine makes of the last frame. All pictures are canvas-sized."""

    stirring: Stirring
    world: World
    naive: Tensor
    forest: Tensor
    worlds: Tensor
    """In the order they were drawn. Nothing has been picked."""

    @property
    def average(self) -> Tensor:
        return self.worlds.mean(0)

    @property
    def disagreement(self) -> Tensor:
        """Standard deviation across the worlds at every pixel."""
        return self.worlds.std(0)


def reverse_naively(frame: Tensor, stirring: Stirring) -> Tensor:
    """Run the fluid backwards, diffusion included."""
    start = resample(frame, MACHINE_GRID)
    end = carry(start, stirring.film.reversed(), -stirring.physics.diffusivity)
    return resample(end, CANVAS)


def look_back(
    name: str,
    seed: int,
    physics: Physics,
    samples: int,
    say: Callable[[str], None] = lambda _: None,
) -> Hindsight:
    """Make a world, forget everything but the last frame, and try to get the picture back."""
    say(f"drawing a {name} and stirring it for {physics.duration:g} time units")
    stirring = make_stirring(seed, physics)
    world = make_worlds([name], 1000 + seed, stirring)[0]
    say("writing the stirring down as a matrix")
    history = LinearHistory.record(stirring.film, physics.diffusivity, physics.noise)
    prior = GaussianPrior.shipped()
    seen = history.frames(prior.pictures()).flatten(1).T
    forest = GaussianPosterior(prior, seen, physics.noise).mean(world.frame[None])[0]
    count = max(samples, POPULATION)
    say(f"asking Lyndon for {count} worlds")
    worlds = draw_worlds(
        history,
        world.frame,
        count,
        load_prior(),
        torch.Generator().manual_seed(2000 + seed),
    )
    return Hindsight(
        stirring, world, reverse_naively(world.frame, stirring), forest, worlds[:samples]
    )
