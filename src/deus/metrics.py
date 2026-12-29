"""How wrong, how fake and how honest a reconstruction is."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

PATCH = 7


def distortion(estimates: Tensor, truth: Tensor, variance: float) -> Tensor:
    """Squared error per picture as a share of the variance of pictures.

    Zero is perfect. One is what you get by always answering with the average picture.
    """
    return (estimates - truth).pow(2).mean(dim=(-2, -1)) / variance


def _patches(pictures: Tensor) -> Tensor:
    """Every other PATCH x PATCH window, except those that are blank in effect."""
    windows = F.unfold(pictures[:, None], PATCH, stride=2).transpose(1, 2).reshape(-1, PATCH**2)
    return windows[windows.amax(dim=1) - windows.amin(dim=1) > 0.1]


def patch_distance(a: Tensor, b: Tensor, directions: int = 128, seed: int = 0) -> float:
    """Sliced Wasserstein distance between the patches of two sets of pictures.

    It asks whether small windows of ``a`` look like small windows of ``b``: edges as sharp, strokes
    as thick, no speckle. It knows nothing about which picture belongs to which world.
    """
    generator = torch.Generator().manual_seed(seed)
    axes = F.normalize(torch.randn(PATCH**2, directions, generator=generator), dim=0)
    levels = (torch.arange(512) + 0.5) / 512
    first, second = (torch.quantile((_patches(x) @ axes)[:200_000], levels, dim=0) for x in (a, b))
    return float((first - second).abs().mean())


def ranks(ensemble: Tensor, truth: Tensor) -> Tensor:
    """How many of the (n, q) ensemble values lie below each of the (q,) true ones."""
    return (ensemble < truth).sum(dim=0)


def covered(rank: Tensor, members: int, tails: int) -> Tensor:
    """Whether the truth lies inside the band that leaves out ``tails`` slots on each side.

    If truth and ensemble are draws from the same distribution, every rank from 0 to ``members`` is
    equally likely and the band holds the truth with probability 1 - 2 * tails / (members + 1).
    """
    return (rank >= tails) & (rank <= members - tails)
