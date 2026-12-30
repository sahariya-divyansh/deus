from __future__ import annotations

import math

import pytest
import torch

from deus.fluid import BOX, Film
from deus.forest import GaussianPosterior, GaussianPrior
from deus.horizon import SpectrumObserver, blur_tensors, cutoff, shells
from deus.pictures import CANVAS
from deus.world import Physics, aged, make_stirring


def test_still_water_blurs_evenly() -> None:
    blur = blur_tensors(Film(torch.zeros(9, 2, 48, 48), 2.0), side=4)
    assert torch.allclose(blur[-1], 2 * torch.eye(2).expand(16, 2, 2), atol=1e-6)


def test_shear_matches_the_closed_form() -> None:
    """For u = (0, sin x) the blur is [[T, -c T^2/2], [-c T^2/2, T + c^2 T^3/3]] with c = cos x."""
    time, side = 1.5, 8
    x = torch.arange(72) * BOX / 72
    frame = torch.stack((torch.zeros(72, 72), x.sin()[:, None].expand(72, 72)))
    blur = blur_tensors(Film(frame.expand(41, 2, 72, 72), time), side)[-1]
    c = (torch.arange(side) * BOX / side).cos().repeat_interleave(side)
    across = -c * time**2 / 2
    expected = torch.stack(
        (torch.full_like(c, time), across, across, time + c**2 * time**3 / 3), dim=1
    )
    assert torch.allclose(blur.reshape(-1, 4), expected, atol=3e-3)


def test_ripples_fade_as_the_trajectories_say() -> None:
    """The blur tensors never touch the dye solver, yet they predict what it does."""
    physics = Physics(duration=2.0)
    stirring = make_stirring(1, physics)
    axis = torch.arange(CANVAS) * BOX / CANVAS
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    waves = [(3, 1), (-2, 5), (6, -4), (0, 9)]
    ripples = torch.stack([math.sqrt(2) * torch.cos(a * x + b * y) for a, b in waves])
    left = aged(ripples, stirring.film, physics.diffusivity, stirring.film.steps)[0]
    blur = blur_tensors(stirring.film)[-1]
    k = torch.tensor(waves, dtype=torch.float32)
    predicted = torch.exp(-2 * physics.diffusivity * torch.einsum("wi,pij,wj->wp", k, blur, k))
    ratio = left.pow(2).mean((1, 2)) / predicted.mean(1)
    assert torch.all((ratio - 1).abs() < 0.15), ratio


def test_nobody_sees_past_the_bound_who_knows_only_the_spectrum() -> None:
    """Dense linear algebra for that observer, against a bound that comes from trajectories."""
    physics = Physics(duration=0.5, diffusivity=0.08)
    film = make_stirring(2, physics).film
    observer = SpectrumObserver.of_prior(GaussianPrior.shipped())
    prior = observer.prior()
    seen = aged(prior.pictures(), film, physics.diffusivity, film.steps)[0].flatten(1).T
    doubt = GaussianPosterior(prior, seen, physics.noise).doubt()
    exact = 1 - shells(doubt) / shells(prior.pictures()[1:])
    bound = observer.bound(blur_tensors(film)[-1], physics.diffusivity, physics.noise)
    assert torch.all(exact[1:16] < bound[1:16] + 0.02)
    assert 0.75 * cutoff(bound) < cutoff(exact) <= cutoff(bound)


def test_cutoff_interpolates_between_shells() -> None:
    assert cutoff(torch.tensor([1.0, 0.9, 0.6, 0.4, 0.1])) == pytest.approx(2.5)
    assert cutoff(torch.tensor([1.0, 0.2, 0.1])) == 1.0
    assert cutoff(torch.tensor([1.0, 0.9, 0.8])) == 2.0
