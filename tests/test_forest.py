"""Forest against textbook linear algebra."""

from __future__ import annotations

import pytest
import torch

from deus.forest import GaussianPosterior, GaussianPrior
from deus.pictures import CANVAS, batch

SIZE = CANVAS * CANVAS
NOISE = 0.3


@pytest.fixture(scope="module")
def setting() -> tuple[GaussianPrior, torch.Tensor, GaussianPosterior]:
    generator = torch.Generator().manual_seed(0)
    prior = GaussianPrior(
        torch.randn(SIZE, generator=generator), torch.randn(SIZE, 12, generator=generator)
    )
    matrix = torch.randn(SIZE, SIZE, generator=generator) / CANVAS
    seen = matrix @ prior.pictures().flatten(1).T
    return prior, matrix, GaussianPosterior(prior, seen, NOISE)


def test_posterior_matches_the_dense_formula(
    setting: tuple[GaussianPrior, torch.Tensor, GaussianPosterior],
) -> None:
    prior, matrix, posterior = setting
    a, m, c = matrix.double(), prior.mean.double(), (prior.factor @ prior.factor.T).double()
    frame = torch.randn(SIZE, generator=torch.Generator().manual_seed(1)).double()
    inner = a @ c @ a.T + NOISE**2 * torch.eye(SIZE, dtype=torch.float64)
    gain = torch.linalg.solve(inner, a @ c).T
    mean = m + gain @ (frame - a @ m)
    ours = posterior.mean(frame.float().reshape(1, CANVAS, CANVAS)).flatten()
    assert torch.allclose(ours.double(), mean, atol=2e-3)
    doubt = posterior.doubt().flatten(1).double()
    assert torch.allclose(doubt.T @ doubt, c - gain @ a @ c, atol=2e-3)


def test_samples_have_the_posterior_moments(
    setting: tuple[GaussianPrior, torch.Tensor, GaussianPosterior],
) -> None:
    _, _, posterior = setting
    generator = torch.Generator().manual_seed(2)
    frame = torch.randn(CANVAS, CANVAS, generator=generator)
    draws = posterior.sample(frame, 4000, generator)
    spread = posterior.doubt().pow(2).sum(0)
    assert (draws.mean(0) - posterior.mean(frame[None])[0]).pow(2).mean() < 2 * spread.mean() / 4000
    assert float(draws.var(0).mean() / spread.mean()) == pytest.approx(1, abs=0.05)


def test_shipped_prior_describes_pictures_it_was_not_fitted_to() -> None:
    prior = GaussianPrior.shipped()
    fresh = batch(400, 99)[0].flatten(1)
    variance = float(prior.factor.pow(2).sum())
    assert float((fresh - prior.mean).pow(2).sum(1).mean()) == pytest.approx(variance, rel=0.05)
    drawn = prior.sample(400, torch.Generator().manual_seed(0)).flatten(1)
    assert float((drawn - prior.mean).pow(2).sum(1).mean()) == pytest.approx(variance, rel=0.05)
