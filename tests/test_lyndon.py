"""Lyndon against posteriors that are known exactly."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from deus.history import LinearHistory
from deus.lyndon import Schedule, blurred, draw_worlds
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
    frames = ((left * torch.logspace(0, -4, SIZE)) @ right.T).T
    pixels = torch.eye(SIZE)
    return LinearHistory(
        pixels.reshape(-1, CANVAS, CANVAS), frames.reshape(-1, CANVAS, CANVAS), NOISE
    )


def test_no_bias_from_the_noisy_copy(history: LinearHistory) -> None:
    """The plain split sampler adds rho^2 to the noise variance. This one must not.

    The prior is N(0, size^2 I), so both the denoiser and the posterior are known.
    """
    size, generator = 0.3, torch.Generator().manual_seed(1)

    def denoiser(noisy: Tensor, sigma: Tensor) -> Tensor:
        return noisy * (size**2 / (size**2 + sigma**2))[:, None, None]

    frame = NOISE * torch.randn(CANVAS, CANVAS, generator=generator)
    worlds = draw_worlds(history, frame, 32, denoiser, generator)
    precision = 1 / size**2 + history.power / NOISE**2
    centre = history.data(frame) / NOISE**2 / precision
    spread = (worlds.flatten(1) @ history.basis - centre) ** 2
    # Finite steps and a last step that returns a mean cost a little spread, never add any. Data
    # blurred by the extra rho would push the first ratio up to about 1.8.
    for seen in (history.power > 0.25, history.power < 0.25):
        ratio = float((spread * precision)[:, seen].mean())
        assert 0.7 < ratio < 1.05, ratio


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
    worlds = draw_worlds(history, frame, 100, prior, generator)
    seen = torch.bincount(prior.classify(worlds), minlength=4) / len(worlds)
    assert float((seen - exact.weights).abs().sum()) / 2 < 0.15


def test_draws_are_as_varied_as_the_exact_posterior(history: LinearHistory) -> None:
    generator = torch.Generator().manual_seed(5)
    prior = MixturePrior.fit(*batch(400, 8), rank=15, slack=1e-5)
    ours = theirs = 0.0
    for picture in prior.sample(2, generator)[0]:
        frame = history.frames(picture[None])[0]
        frame = frame + NOISE * torch.randn(CANVAS, CANVAS, generator=generator)
        exact = prior.posterior(history, frame)
        worlds = draw_worlds(history, frame, 24, prior, generator)
        ours += float((worlds - exact.mean()).pow(2).mean())
        theirs += float((exact.sample(200, generator)[0] - exact.mean()).pow(2).mean())
    assert 0.8 < ours / theirs < 1.2


def test_schedule_ends_where_the_data_are_unblurred(history: LinearHistory) -> None:
    levels = Schedule(start=4.0, sweeps=5).levels(NOISE)
    assert len(levels) == 6
    assert sorted(levels, reverse=True) == levels
    assert torch.all(blurred(history, levels[-1]) <= NOISE**2 * (1 + 1e-6))
    assert torch.any(blurred(history, levels[-2]) > NOISE**2 * 1.01)
