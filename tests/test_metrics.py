from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from deus.metrics import Realism, covered, distortion, greyness, ranks
from deus.pictures import batch


def test_distortion_is_a_share_of_variance() -> None:
    truth = torch.zeros(48, 48)
    assert distortion(torch.full((2, 48, 48), 0.5), truth, 0.25).tolist() == [1.0, 1.0]


def test_realism_sees_blur_but_not_identity() -> None:
    first, second = batch(60, 1)[0], batch(60, 2)[0]
    blurred = F.avg_pool2d(first[:, None], 5, stride=1, padding=2)[:, 0]
    judge = Realism(second)
    assert judge.distance(second) == 0
    assert judge.distance(blurred) > 3 * judge.distance(first)


def test_greyness_is_zero_without_edges_and_grows_with_blur() -> None:
    halves = torch.zeros(1, 48, 48)
    halves[:, 24:] = 1
    assert float(greyness(halves)) == 0
    pictures = batch(8, 3)[0]
    blurred = F.avg_pool2d(pictures[:, None], 3, stride=1, padding=1)[:, 0]
    assert torch.all(greyness(blurred) > 1.2 * greyness(pictures))


@pytest.mark.parametrize(("tails", "nominal"), [(1, 0.9), (2, 0.8), (5, 0.5)])
def test_bands_hold_the_truth_as_often_as_they_claim(tails: int, nominal: float) -> None:
    draws = torch.randn(20, 40_000, generator=torch.Generator().manual_seed(0))
    inside = covered(ranks(draws[1:], draws[0]), 19, tails).float().mean()
    assert float(inside) == pytest.approx(nominal, abs=0.01)
