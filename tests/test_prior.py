from __future__ import annotations

import pytest
import torch

from deus.forest import GaussianPrior
from deus.pictures import CANVAS, batch
from deus.prior import DATA_MEAN, DATA_STD, load_prior


def test_scaling_constants_match_the_pictures() -> None:
    pictures = batch(600, 77)[0]
    assert float(pictures.mean()) == pytest.approx(DATA_MEAN, abs=0.01)
    assert float(pictures.std()) == pytest.approx(DATA_STD, abs=0.01)


@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.8])
def test_network_beats_the_best_linear_denoiser(sigma: float) -> None:
    """Otherwise it would know nothing that Forest does not."""
    clean = batch(48, 78)[0]
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(0))
    noisy = clean + sigma * noise
    network = load_prior()(noisy, torch.full((48,), sigma))
    prior = GaussianPrior.shipped()
    gram = prior.factor.T @ prior.factor + sigma**2 * torch.eye(prior.factor.shape[1])
    weights = torch.linalg.solve(gram, prior.factor.T @ (noisy.flatten(1) - prior.mean).T)
    linear = (prior.mean + (prior.factor @ weights).T).reshape(-1, CANVAS, CANVAS)
    assert (network - clean).pow(2).mean() < 0.6 * (linear - clean).pow(2).mean()
