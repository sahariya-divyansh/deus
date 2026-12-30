"""The history as a matrix, and the claim that most ripples need not be simulated."""

from __future__ import annotations

import pytest
import torch

from deus.history import LinearHistory, ripples, visible_shells
from deus.pictures import CANVAS, NAMES
from deus.world import Physics, Stirring, aged, make_stirring, make_worlds


@pytest.fixture(scope="module")
def setting() -> tuple[Stirring, LinearHistory]:
    physics = Physics(duration=2.0, diffusivity=0.02)
    stirring = make_stirring(0, physics)
    return stirring, LinearHistory.record(stirring.film, physics.diffusivity, physics.noise)


@pytest.mark.parametrize(("shells", "count"), [(1, 1), (3, 21), (CANVAS // 2, 47**2)])
def test_ripples_are_orthonormal(shells: int, count: int) -> None:
    flat = ripples(shells).flatten(1)
    assert len(flat) == count
    assert torch.allclose(flat @ flat.T, torch.eye(count), atol=1e-4)


def test_fewer_ripples_are_visible_through_more_blur() -> None:
    film = make_stirring(0, Physics(duration=2.0)).film
    counts = [visible_shells(film, d, 0.05) for d in (0.001, 0.01, 0.1)]
    assert CANVAS // 2 >= counts[0] > counts[1] > counts[2] > 1


def test_skipped_ripples_do_not_matter(setting: tuple[Stirring, LinearHistory]) -> None:
    """The short history gives the frames of the full solver, to well below the sensor noise."""
    stirring, history = setting
    physics = stirring.physics
    assert len(history.power) < 47**2 / 2
    pictures = torch.stack([w.truth for w in make_worlds(list(NAMES), 3, stirring)])
    solved = aged(pictures, stirring.film, physics.diffusivity, stirring.film.steps)[0]
    gap = (history.frames(pictures) - solved).pow(2).sum((1, 2)) / physics.noise**2
    assert gap.mean() < 0.3


def test_the_data_come_from_another_solver(setting: tuple[Stirring, LinearHistory]) -> None:
    """Close to the world that made the data, but not the same thing."""
    stirring, history = setting
    world = make_worlds(["cross"], 5, stirring)[0]
    gap = (history.frames(world.truth[None])[0] - world.final).pow(2).mean().sqrt()
    assert 1e-6 < gap < stirring.physics.noise / 10
    assert float((world.frame - world.final).std()) == pytest.approx(0.05, rel=0.05)


def test_singular_basis_is_consistent(setting: tuple[Stirring, LinearHistory]) -> None:
    _, history = setting
    generator = torch.Generator().manual_seed(0)
    x, y = torch.randn(2, CANVAS, CANVAS, generator=generator)
    there = (history.frames(x[None])[0] * y).sum()
    back = x.flatten() @ history.basis @ history.data(y)
    assert float(there) == pytest.approx(float(back), abs=1e-3)
    ones = torch.ones(len(history.power))
    assert torch.allclose(history.scale(x.reshape(1, -1), ones, 1.0), x.reshape(1, -1))
