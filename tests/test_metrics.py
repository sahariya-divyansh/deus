from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from deus.metrics import covered, distortion, patch_distance, ranks
from deus.pictures import batch


def test_distortion_is_a_share_of_variance() -> None:
    truth = torch.zeros(48, 48)
    assert distortion(torch.full((2, 48, 48), 0.5), truth, 0.25).tolist() == [1.0, 1.0]


def test_patch_distance_sees_blur_but_not_identity() -> None:
    first, second = batch(60, 1)[0], batch(60, 2)[0]
    blurred = F.avg_pool2d(first[:, None], 5, stride=1, padding=2)[:, 0]
    same_kind = patch_distance(first, second)
    assert patch_distance(first, first) == 0
    assert patch_distance(blurred, second) > 3 * same_kind


@pytest.mark.parametrize(("tails", "nominal"), [(1, 0.9), (2, 0.8), (5, 0.5)])
def test_bands_hold_the_truth_as_often_as_they_claim(tails: int, nominal: float) -> None:
    draws = torch.randn(20, 40_000, generator=torch.Generator().manual_seed(0))
    inside = covered(ranks(draws[1:], draws[0]), 19, tails).float().mean()
    assert float(inside) == pytest.approx(nominal, abs=0.01)
