"""Lyndon: many worlds.

Draws whole pictures from the posterior p(x | y) for y = A x + noise, given any denoiser as prior.

Everything happens on a pair: the picture x and a noisy copy z = x + rho n. Given z, the picture is
a denoising problem at level rho, which a reverse diffusion solves. Given x and the data, z is
Gaussian and easy in the singular basis of A. (This is the split Gibbs sampler of Vono et al., 2019,
with a diffusion model as its prior step.)

The usual version blurs the data by an extra rho and is only right as rho -> 0. That bias is
avoidable. The sensor noise is itself a sum of two parts, sigma^2 I = rho^2 A A^T + (the rest),
whenever rho s <= sigma for every singular value s of A. Charging the first part to z leaves exactly
p(x | y) as the marginal of x. Stirring never amplifies dye, so s <= 1 and rho < sigma is allowed.

Working at rho near sigma from the start would leave every chain stuck in the first past it finds.
So rho comes down from a large value in small steps, and three things happen at each level.

1. A Gibbs step draws z. Directions with rho s > sigma have to be blurred for now.
2. Underdamped Langevin dynamics moves z through what the sensor cannot see. The marginal of z is
   known up to a constant and the denoiser supplies its gradient, so this is cheap, and coasting
   covers ground that a random walk of small steps would take far longer to cover.
3. A reverse diffusion draws x, and x is weighed by how well it explains the data as the blur comes
   off. A chain can commit to a past that the sharp data would have ruled out; when the weights grow
   uneven, such worlds are replaced by copies of likelier ones. This is a sequential Monte Carlo
   sampler (Del Moral et al., 2006), and the Langevin moves are what make the copies differ again.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch
from torch import Tensor

from deus.history import LinearHistory
from deus.pictures import CANVAS
from deus.prior import Denoiser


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
    """How rho comes down, and how much each level moves the worlds."""

    start: float = 4.0
    sweeps: int = 20
    roam: int = 6
    """Langevin steps per level."""
    roam_below: float = 1.0
    """Above this level a Gibbs step already forgets the past."""
    resample: bool = True
    """Weigh the worlds on the way down. Turning this off shows what the weights are for."""

    def levels(self, noise: float) -> list[float]:
        """Noise levels from ``start`` down to the largest one that leaves the data unblurred."""
        end = noise / math.sqrt(SLACK)
        ratio = (end / self.start) ** (1 / self.sweeps)
        return [self.start * ratio**i for i in range(self.sweeps)] + [end]


SLACK = 1.25
"""Blurred directions get a quarter more noise than they need, so that z keeps some freedom."""


def blurred(history: LinearHistory, rho: float) -> Tensor:
    """Effective noise variance of each singular direction at level rho."""
    return (SLACK * rho**2 * history.power).clamp(min=history.noise**2)


def _noisy_copy(
    history: LinearHistory, x: Tensor, data: Tensor, rho: float, generator: torch.Generator
) -> Tensor:
    """Draw z | x, y at level rho, for flat pictures."""
    total = blurred(history, rho)
    pull = rho**2 * (data - history.power * (x @ history.basis)) / total
    spread = rho * (1 - rho**2 * history.power / total).sqrt()
    noise = torch.randn(x.shape, generator=generator)
    return x + pull @ history.basis.T + history.scale(noise, spread, rho)


def _evidence_gain(
    history: LinearHistory, x: Tensor, data: Tensor, rho: float, lower: float
) -> Tensor:
    """Log likelihood ratio of flat pictures between level ``lower`` and level ``rho``."""
    along = x @ history.basis
    sharpening = 1 / blurred(history, lower) - 1 / blurred(history, rho)
    return (data * along - history.power * along**2 / 2) @ sharpening


def _survivors(weights: Tensor, generator: torch.Generator) -> Tensor:
    """Systematic resampling, in random order so that any few worlds are a fair sample."""
    count = len(weights)
    ticks = (torch.arange(count) + torch.rand((), generator=generator)) / count
    chosen = torch.searchsorted(weights.cumsum(0), ticks).clamp(max=count - 1)
    return chosen[torch.randperm(count, generator=generator)]


def _roam(
    history: LinearHistory,
    data: Tensor,
    z: Tensor,
    rho: float,
    denoiser: Denoiser,
    steps: int,
    generator: torch.Generator,
) -> Tensor:
    """Underdamped Langevin dynamics on the marginal of z at level rho, for flat pictures.

    Its log density is log p_rho(z) plus a Gaussian in the data that z leaves unexplained, and the
    gradient of log p_rho is (denoiser(z) - z) / rho^2. Rescaling each singular direction by its
    stiffness gives the fastest motion unit frequency; the BAOAB splitting of Leimkuhler and
    Matthews (2013) is then accurate at a step of one. The friction suits directions several times
    looser than rho, which is what the unseen parts of a picture are.
    """
    step, friction = 1.0, 0.15
    rest = blurred(history, rho) - rho**2 * history.power
    stiff = (1 / rho**2 + history.power / rest).sqrt()
    level = torch.full((len(z),), rho)

    def pictures(q: Tensor) -> Tensor:
        return history.scale(q, 1 / stiff, rho)

    def force(q: Tensor) -> Tensor:
        z = pictures(q)
        clean = denoiser(z.reshape(-1, CANVAS, CANVAS), level).flatten(1)
        push = (data - history.power * (z @ history.basis)) / rest
        return pictures((clean - z) / rho**2 + push @ history.basis.T)

    q = history.scale(z, stiff, 1 / rho)
    v = torch.randn(q.shape, generator=generator)
    keep = math.exp(-friction * step)
    pull = force(q)
    for _ in range(steps):
        v = v + step / 2 * pull
        q = q + step / 2 * v
        v = keep * v + math.sqrt(1 - keep**2) * torch.randn(q.shape, generator=generator)
        q = q + step / 2 * v
        pull = force(q)
        v = v + step / 2 * pull
    return pictures(q)


def draw_worlds(
    history: LinearHistory,
    frame: Tensor,
    count: int,
    denoiser: Denoiser,
    generator: torch.Generator,
    schedule: Schedule | None = None,
) -> Tensor:
    """Draw ``count`` pasts (count, m, m) that could have led to the frame.

    Worlds in one call share a population, so the resampling works better with 20 or more of them.
    """
    schedule = schedule or Schedule()
    levels = schedule.levels(history.noise)
    denoise = ReverseDiffusion(denoiser)
    data = history.data(frame)
    x = torch.zeros(count, CANVAS * CANVAS)
    log_weights = torch.zeros(count)
    for rho, lower in itertools.pairwise([*levels, levels[-1]]):
        z = _noisy_copy(history, x, data, rho, generator)
        if schedule.roam and rho < schedule.roam_below:
            z = _roam(history, data, z, rho, denoiser, schedule.roam, generator)
        x = denoise(z.reshape(-1, CANVAS, CANVAS), rho, generator).flatten(1)
        if schedule.resample and lower < rho:
            log_weights = log_weights + _evidence_gain(history, x, data, rho, lower)
            weights = torch.softmax(log_weights, dim=0)
            if 1 / weights.pow(2).sum() < count / 2 or lower == levels[-1]:
                x = x[_survivors(weights, generator)]
                log_weights = torch.zeros(count)
    return x.reshape(count, CANVAS, CANVAS)
