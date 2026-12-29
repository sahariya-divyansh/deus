"""Flows and dyes whose future is known in closed form, for checking the solver."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from deus.fluid import BOX, Film


def axes(n: int) -> tuple[Tensor, Tensor]:
    """Double-precision coordinates of an n x n grid."""
    a = torch.arange(n, dtype=torch.float64) * BOX / n
    x, y = torch.meshgrid(a, a, indexing="ij")
    return x, y


def taylor_green(n: int, t: float, viscosity: float, wind: tuple[float, float]) -> Tensor:
    """Vorticity of the Taylor-Green vortex riding on a uniform wind.

    Standing still, its nonlinear term vanishes and any integrating-factor scheme is exact. The wind
    makes the solver work for its living without spoiling the solution.
    """
    x, y = axes(n)
    fade = math.exp(-2 * viscosity * t)
    return 2 * fade * torch.cos(x - wind[0] * t) * torch.cos(y - wind[1] * t)


def whirl(n: int, steps: int, duration: float) -> tuple[Film, Tensor, Tensor]:
    """Undiffusing dye in a round vortex, where every ring of fluid turns rigidly at its own rate.

    The centre turns as a solid body and the rate fades to nothing before the box ends. Returns the
    film and the dye before and after.
    """
    x, y = axes(n)
    x, y = x - math.pi, y - math.pi
    r2 = x**2 + y**2
    rate = torch.exp(-((r2 / 3) ** 2))
    frames = torch.stack((-y * rate, x * rate)).expand(2 * steps + 1, 2, n, n)

    def blob(angle: Tensor) -> Tensor:
        u = x * angle.cos() + y * angle.sin()
        v = y * angle.cos() - x * angle.sin()
        return torch.exp(-((u - 0.6) ** 2 + v**2) / 0.12)

    return Film(frames, duration), blob(torch.zeros_like(r2)), blob(rate * duration)
