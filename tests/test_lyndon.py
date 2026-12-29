"""Lyndon against posteriors that are known exactly."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from deus.lyndon import LinearHistory, ReverseDiffusion, Schedule, draw_worlds
from deus.mixture import MixturePrior
from deus.pictures import CANVAS, batch

SIZE = CANVAS * CANVAS
NOISE = 0.05


@pytest.fixture(scope="module")
def history() -> LinearHistory:
    """Something like stirring: random orthogonal mixing whose modes fade at every rate."""
    generator = torch.Generator().manual_seed(0)
    left = torch.linalg.qr(torch.randn(SIZE, SIZE, generator=generator)).Q
    right = torch.linalg.qr(torch.randn(SIZE, SIZE, generator=generator)).Q
    return LinearHistory((left * torch.logspace(0, -4, SIZE)) @ right.T, NOISE)


class WhiteNoisePictures:
    """The prior N(0, size^2 I), whose denoising step has an exact answer."""

    def __init__(self, size: float) -> None:
        self.size = size

    def __call__(self, noisy: Tensor, rho: float, generator: torch.Generator) -> Tensor:
        shrink = self.size**2 / (self.size**2 + rho**2)
        noise = torch.randn(noisy.shape, generator=generator)
        return shrink * noisy + rho * math.sqrt(shrink) * noise


def test_no_bias_from_the_noisy_copy(history: LinearHistory) -> None:
    """At rho = sigma the plain split sampler sees twice the noise variance. This one does not."""
    size, generator = 0.3, torch.Generator().manual_seed(1)
    frame = NOISE * torch.randn(CANVAS, CANVAS, generator=generator)
    worlds = draw_worlds(
        history, frame, 48, WhiteNoisePictures(size), generator, Schedule(2.0, 40, 40)
    )
    precision = 1 / size**2 + history.power / NOISE**2
    x = worlds.flatten(1) @ history.basis
    centre = history.data(frame) / NOISE**2 / precision
    scaled = (x - centre) ** 2 * precision
    sharp = history.power > 0.25
    assert float(scaled[:, sharp].mean()) == pytest.approx(1, abs=0.05)
    assert float(scaled[:, ~sharp].mean()) == pytest.approx(1, abs=0.03)


def test_finds_every_past_in_the_right_proportion(history: LinearHistory) -> None:
    """Four pasts, far apart in directions the sensor cannot see.

    What tells them apart is a small shift in a direction it sees sharply, and an annealed chain has
    committed to one past long before it can notice a shift that small. Only the weights save it.
    """
    generator = torch.Generator().manual_seed(4)
    dark, bright = history.basis[:, :3].T, history.basis[:, -1]
    means = torch.zeros(4, SIZE)
    means[1:] = 6 * dark + torch.tensor([0.05, 0.1, 0.25])[:, None] * bright
    prior = MixturePrior(
        means.double(),
        history.basis[:, 1000:1002].double().expand(4, SIZE, 2),
        torch.ones(4, 2),
        1e-4,
    )
    frame = NOISE * torch.randn(CANVAS, CANVAS, generator=generator)
    exact = prior.posterior(history, frame)
    assert exact.weights.max() < 0.8
    assert exact.weights.min() < 0.01
    worlds = draw_worlds(history, frame, 100, ReverseDiffusion(prior), generator)
    seen = torch.bincount(prior.classify(worlds), minlength=4) / len(worlds)
    assert float((seen - exact.weights).abs().sum()) / 2 < 0.15


def test_draws_are_as_varied_as_the_exact_posterior(history: LinearHistory) -> None:
    generator = torch.Generator().manual_seed(5)
    prior = MixturePrior.fit(*batch(400, 8), rank=15, slack=1e-4)
    ours = theirs = 0.0
    for picture in prior.sample(3, generator)[0]:
        mixed = history._back.T @ (picture.flatten() @ history.basis)
        noise = NOISE * torch.randn(CANVAS, CANVAS, generator=generator)
        exact = prior.posterior(history, mixed.reshape(CANVAS, CANVAS) + noise)
        worlds = draw_worlds(
            history, mixed.reshape(CANVAS, CANVAS) + noise, 24, ReverseDiffusion(prior), generator
        )
        ours += float((worlds - exact.mean()).pow(2).mean())
        theirs += float((exact.sample(200, generator)[0] - exact.mean()).pow(2).mean())
    assert 0.7 < ours / theirs < 1.3


def test_schedule_ends_with_exact_sweeps() -> None:
    levels = Schedule(start=4.0, sweeps=5, settle=3).levels(NOISE)
    assert levels[0] == 4.0
    assert levels[-3:] == [NOISE] * 3
    assert sorted(levels, reverse=True) == levels
