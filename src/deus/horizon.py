"""How far back can anyone see?

Ride along with the fluid and advection disappears. In coordinates a that label each parcel by where
it started, the dye only diffuses, with a tensor set by the deformation gradient F = dX/da:

    d(theta)/dt = kappa div( F^-1 F^-T grad theta )

A ripple exp(i k.a) in the picture therefore fades by exp(-kappa k.M(a).k), with
M(a) = integral of F^-1 F^-T over the run. Unmixing the parcels costs nothing when the flow is
known; the blur 2 kappa M is what is really lost. The fading follows from trajectories alone and
never calls the dye solver, so comparing the two is a real test.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch
from torch import Tensor

from deus.fluid import BOX, Film, Grid, resample
from deus.forest import GaussianPrior
from deus.pictures import CANVAS

FINE = 144
"""Grid on which velocities are interpolated linearly."""


def _at(field: Tensor, points: Tensor) -> Tensor:
    """Periodic bilinear interpolation of (c, n, n) at (p, 2) positions, as (p, c)."""
    n = field.shape[-1]
    place = points / BOX * n
    corner = place.floor()
    t = place - corner
    i, j = (corner.long() % n).unbind(-1)
    i1, j1 = (i + 1) % n, (j + 1) % n
    s, r = t.unbind(-1)
    top = field[:, i, j] * (1 - r) + field[:, i, j1] * r
    bottom = field[:, i1, j] * (1 - r) + field[:, i1, j1] * r
    return (top * (1 - s) + bottom * s).T


def _flow(frame: Tensor) -> Tensor:
    """Velocity and its gradient (u, v, du/dx, du/dy, dv/dx, dv/dy) on the fine grid."""
    grid = Grid(int(frame.shape[-1]), frame.dtype)
    spectrum = grid.forward(frame)
    dx = grid.inverse(1j * grid.kx * spectrum)
    dy = grid.inverse(1j * grid.ky * spectrum * grid.resolved)
    return resample(torch.stack((frame[0], frame[1], dx[0], dy[0], dx[1], dy[1])), FINE)


def blur_tensors(film: Film, side: int = CANVAS) -> Tensor:
    """M(a) after every step, shape (steps, side * side, 2, 2), for a square grid of parcels."""
    axis = torch.arange(side, dtype=film.frames.dtype) * BOX / side
    points = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)
    stretch = torch.eye(2, dtype=points.dtype).repeat(len(points), 1, 1)
    blur = torch.zeros_like(stretch)

    def slope(flow: Tensor, x: Tensor, f: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        values = _at(flow, x)
        inverse = torch.linalg.inv(f)
        return values[:, :2], values[:, 2:].reshape(-1, 2, 2) @ f, inverse @ inverse.mT

    h = film.duration / film.steps
    history = []
    end = _flow(film.frames[0])
    for i in range(film.steps):
        start, middle, end = end, _flow(film.frames[2 * i + 1]), _flow(film.frames[2 * i + 2])
        a = slope(start, points, stretch)
        b = slope(middle, points + h / 2 * a[0], stretch + h / 2 * a[1])
        c = slope(middle, points + h / 2 * b[0], stretch + h / 2 * b[1])
        d = slope(end, points + h * c[0], stretch + h * c[1])
        points, stretch, blur = (
            now + h / 6 * (a[j] + 2 * b[j] + 2 * c[j] + d[j])
            for j, now in enumerate((points, stretch, blur))
        )
        history.append(blur)
    return torch.stack(history)


def shells(pictures: Tensor) -> Tensor:
    """Total power of a stack of canvas pictures in each integer wavenumber shell."""
    grid = Grid(CANVAS, pictures.dtype)
    power = grid.forward(pictures).abs() ** 2 / CANVAS**2
    power = power.sum(0) * torch.where((grid.ky > 0) & (grid.ky < CANVAS / 2), 2.0, 1.0)
    shell = grid.k2.sqrt().round().long()
    total = torch.zeros(CANVAS // 2, dtype=pictures.dtype)
    keep = shell < len(total)
    return total.index_add(0, shell[keep], power[keep])


def modes_per_shell() -> Tensor:
    """Number of Fourier modes in each shell of the canvas."""
    grid = Grid(CANVAS)
    weight = torch.where((grid.ky > 0) & (grid.ky < CANVAS / 2), 2.0, 1.0).expand_as(grid.k2)
    shell = grid.k2.sqrt().round().long()
    total = torch.zeros(CANVAS // 2)
    keep = shell < len(total)
    return total.index_add(0, shell[keep], weight[keep])


@dataclass(frozen=True)
class SpectrumObserver:
    """Someone who knows the average power spectrum of pictures and nothing else about them.

    To this observer ripples are independent. Real pictures are not like that: one stroke explains
    many ripples at once, which is how Forest and Lyndon see further.
    """

    power: Tensor
    """Expected power per mode in each shell, in units where sensor noise has noise**2 per mode."""

    @classmethod
    def of(cls, pictures: Tensor) -> SpectrumObserver:
        """Measure the spectrum of a stack of pictures."""
        return cls(shells(pictures - pictures.mean(0)) / len(pictures) / modes_per_shell())

    @classmethod
    def of_prior(cls, prior: GaussianPrior) -> SpectrumObserver:
        """The spectrum implied by a Gaussian prior."""
        return cls(shells(prior.pictures()[1:]) / modes_per_shell())

    def prior(self) -> GaussianPrior:
        """The same knowledge as a full Gaussian prior, for checking the bound."""
        grid = Grid(CANVAS)
        shell = grid.k2.sqrt().round().long().clamp(max=len(self.power) - 1)
        noise = torch.eye(CANVAS * CANVAS).reshape(-1, CANVAS, CANVAS)
        coloured = grid.inverse(grid.forward(noise) * self.power[shell].sqrt())
        return GaussianPrior(torch.zeros(CANVAS * CANVAS), coloured.flatten(1).T)

    def _left(self, blur: Tensor, diffusivity: float) -> Tensor:
        """Average power per mode that reaches the last frame, by shell of the picture."""
        angles = torch.arange(16) * math.pi / 16
        across = torch.stack((angles.cos(), angles.sin()), dim=-1)
        strain = torch.einsum("di,pij,dj->pd", across, blur.float(), across)
        k = torch.arange(len(self.power), dtype=torch.float32)
        faded = torch.exp(-2 * diffusivity * k[:, None, None] ** 2 * strain)
        return self.power * faded.mean(dim=(1, 2))

    def energy_left(self, blur: Tensor, diffusivity: float) -> Tensor:
        """What each whole shell of a typical picture still adds to the last frame."""
        return self._left(blur, diffusivity) * modes_per_shell()

    def bound(self, blur: Tensor, diffusivity: float, noise: float) -> Tensor:
        """The most this observer can recover of each shell, from the blur tensors M(a) alone.

        In a Gaussian posterior the variance of one ripple is at least the reciprocal of its own
        entry in the precision matrix, which is what it would be if every other ripple were known.
        That entry is 1 / power + (what is left of the ripple) / noise^2, so a ripple is lost once
        its remains are weaker than the noise.
        """
        left = self._left(blur, diffusivity)
        return left / (left + noise**2)


def cutoff(recovered: Tensor, level: float = 0.5) -> float:
    """The wavenumber at which the recovered share first falls through ``level``."""
    values = recovered[1:].tolist()
    if values[0] < level:
        return 1.0
    for k, (here, there) in enumerate(itertools.pairwise(values), start=1):
        if there < level <= here:
            return k + (here - level) / (here - there)
    return float(len(values))
