"""Lyndon: many worlds.

Draws whole pictures from the posterior p(x | y) for y = A x + noise, given any denoiser as prior.

The core is a Gibbs sampler on the picture x and a noisy copy z = x + rho n (the split Gibbs sampler
of Vono et al., 2019, with a diffusion model as its prior step). It alternates between

    z | x, y    Gaussian, exact in the singular basis of A
    x | z       "denoise a picture with noise level rho", which is a reverse diffusion from rho to 0

The usual version of this scheme blurs the data by an extra rho and is only right as rho -> 0. That
bias is avoidable. The sensor noise is itself a sum of two parts, sigma^2 I = rho^2 A A^T + (the
rest), whenever rho s <= sigma for every singular value s of A. Charging the first part to z leaves
exactly p(x | y) as the marginal of x, with no small parameter. Stirring never amplifies dye, so
s <= 1 and rho = sigma is always allowed.

Starting there would leave every chain stuck in the first pasts it finds, so rho comes down from a
large value. On the way, directions with rho s > sigma are blurred, and a chain can commit to a past
that the sharp data would have ruled out. The population of chains is therefore treated as a
sequential Monte Carlo sampler (Del Moral et al., 2006): each world carries a weight, the likelihood
ratio between successive noise levels, and when the weights grow uneven the unlikely worlds are
replaced by copies of likely ones, which then drift apart again.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from deus.pictures import CANVAS
from deus.prior import Denoiser


class PriorStep(Protocol):
    """Draws x given z = x + rho n."""

    def __call__(self, noisy: Tensor, rho: float, generator: torch.Generator) -> Tensor: ...


@dataclass(frozen=True)
class ReverseDiffusion:
    """x | z by running the reverse stochastic process from noise level rho to zero.

    The deterministic flow would be wrong here: it reproduces the prior but not the conditional.
    Steps follow the second-order multistep scheme of Lu et al. (2022) for the stochastic process.
    Longer strides than the default ratio make the draws noticeably too alike.
    """

    denoiser: Denoiser
    ratio: float = 0.65
    floor: float = 0.02

    def levels(self, rho: float) -> list[float]:
        """Geometric noise levels from rho to the floor. The last denoising step goes to zero."""
        steps = max(1, math.ceil(math.log(max(rho / self.floor, 1.0)) / -math.log(self.ratio)))
        return [rho * (self.floor / rho) ** (i / steps) for i in range(steps)] + (
            [self.floor] if rho > self.floor else []
        )

    def __call__(self, noisy: Tensor, rho: float, generator: torch.Generator) -> Tensor:
        levels = self.levels(rho)
        x, previous, last_stride = noisy, None, 1.0
        for here, there in itertools.pairwise(levels):
            clean = self.denoiser(x, torch.full((len(x),), here))
            stride = math.log(here / there)
            ahead = clean
            if previous is not None:
                ahead = clean + (clean - previous) * stride / (2 * last_stride)
            keep = (there / here) ** 2
            noise = torch.randn(x.shape, generator=generator)
            x = keep * x + (1 - keep) * ahead + there * math.sqrt(1 - keep) * noise
            previous, last_stride = clean, stride
        return self.denoiser(x, torch.full((len(x),), levels[-1]))


@dataclass(frozen=True)
class Schedule:
    """Noise levels of the sweeps: a geometric descent, then ``settle`` exact ones."""

    start: float = 4.0
    sweeps: int = 20
    settle: int = 6
    resample: bool = True
    """Weigh the worlds on the way down. Turning this off shows what the weights are for."""

    def levels(self, noise: float) -> list[float]:
        ratio = (noise / self.start) ** (1 / self.sweeps)
        return [self.start * ratio**i for i in range(self.sweeps)] + [noise] * self.settle


class LinearHistory:
    """A propagator in its singular basis, which turns the z step into arithmetic."""

    def __init__(self, matrix: Tensor, noise: float) -> None:
        wide = matrix.double()
        values, vectors = torch.linalg.eigh(wide.T @ wide)
        self.noise = noise
        self.basis = vectors.float()
        self.power = values.clamp(0, 1).float()
        """Squared singular values. Rounding can push them past one; physics cannot."""
        self._back = (vectors.T @ wide.T).float()

    def data(self, frame: Tensor) -> Tensor:
        """The frame seen through A^T, in the singular basis."""
        return self._back @ frame.reshape(-1)

    def _blurred(self, rho: float) -> Tensor:
        """Effective noise variance of each data direction at level rho."""
        return (rho**2 * self.power).clamp(min=self.noise**2)

    def noisy_copy(
        self, pictures: Tensor, data: Tensor, rho: float, generator: torch.Generator
    ) -> Tensor:
        """Draw z | x, y at level rho."""
        x = pictures.reshape(len(pictures), -1) @ self.basis
        total = self._blurred(rho)
        mean = x + rho**2 * (data - self.power * x) / total
        spread = rho * (1 - rho**2 * self.power / total).clamp(min=0).sqrt()
        z = mean + spread * torch.randn(x.shape, generator=generator)
        return (z @ self.basis.T).reshape(-1, CANVAS, CANVAS)

    def evidence_gain(self, pictures: Tensor, data: Tensor, rho: float, lower: float) -> Tensor:
        """Log likelihood ratio of each picture between level ``lower`` and level ``rho``."""
        x = pictures.reshape(len(pictures), -1) @ self.basis
        sharpening = 1 / self._blurred(lower) - 1 / self._blurred(rho)
        return (data * x - self.power * x**2 / 2) @ sharpening


def _survivors(weights: Tensor, generator: torch.Generator) -> Tensor:
    """Systematic resampling, in random order so that any few worlds are a fair sample."""
    count = len(weights)
    ticks = (torch.arange(count) + torch.rand((), generator=generator)) / count
    chosen = torch.searchsorted(weights.cumsum(0), ticks).clamp(max=count - 1)
    return chosen[torch.randperm(count, generator=generator)]


def draw_worlds(
    history: LinearHistory,
    frame: Tensor,
    count: int,
    prior: PriorStep,
    generator: torch.Generator,
    schedule: Schedule | None = None,
    progress: Callable[[float], None] | None = None,
) -> Tensor:
    """Draw ``count`` pasts (count, m, m) that could have led to the frame.

    Worlds in one call share a population, so the resampling works better with 20 or more of them.
    """
    schedule = schedule or Schedule()
    levels = schedule.levels(history.noise)
    data = history.data(frame)
    x = torch.zeros(count, CANVAS, CANVAS)
    log_weights = torch.zeros(count)
    for i, (rho, lower) in enumerate(itertools.pairwise([*levels, levels[-1]])):
        x = prior(history.noisy_copy(x, data, rho, generator), rho, generator)
        if schedule.resample and lower < rho:
            log_weights = log_weights + history.evidence_gain(x, data, rho, lower)
            weights = torch.softmax(log_weights, dim=0)
            if 1 / weights.pow(2).sum() < count / 2 or lower == levels[-1]:
                x = x[_survivors(weights, generator)]
                log_weights = torch.zeros(count)
        if progress is not None:
            progress((i + 1) / len(levels))
    return x
