"""A pseudo-spectral fluid: 2D incompressible Navier-Stokes carrying a dye.

The box is the periodic square [0, 2 pi)^2. Fields are real tensors of shape (..., n, n); products
are dealiased with the two-thirds rule, so the resolved band is |k| < n / 3 on each axis. Time
stepping is classical RK4 with an integrating factor, which treats diffusion exactly.

Dye in a known flow obeys a linear equation, and on the resolved band the advection operator is
exactly skew-symmetric. RK4 inherits a useful symmetry from that: transposing a run gives the same
scheme with the velocity film reversed and negated. All three uses of the dye solver are therefore
one function with a different film and a different sign on the diffusivity:

    forward          carry(x, film, +kappa)
    adjoint          carry(x, film.reversed(), +kappa)
    naive reversal   carry(x, film.reversed(), -kappa)
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

BOX = 2 * math.pi


class Grid:
    """Wavenumbers and transforms for an n x n periodic grid."""

    def __init__(self, n: int, dtype: torch.dtype = torch.float32) -> None:
        if n < 8 or n % 2:
            raise ValueError(f"the grid needs an even size of at least 8, got {n}")
        self.n = n
        self.dtype = dtype
        self.kx = torch.fft.fftfreq(n, 1 / n, dtype=dtype)[:, None]
        self.ky = torch.fft.rfftfreq(n, 1 / n, dtype=dtype)[None, :]
        self.k2 = self.kx**2 + self.ky**2
        self.resolved = (self.kx.abs() < n / 3) & (self.ky.abs() < n / 3)
        self._dx = 1j * self.kx * self.resolved
        self._dy = 1j * self.ky * self.resolved
        self._inverse_laplacian = torch.where(self.k2 > 0, 1 / self.k2.clamp(min=1), 0)

    def forward(self, field: Tensor) -> Tensor:
        return torch.fft.rfft2(field)

    def inverse(self, spectrum: Tensor) -> Tensor:
        return torch.fft.irfft2(spectrum, s=(self.n, self.n))

    def velocity(self, vorticity: Tensor, drift: tuple[float, float] = (0.0, 0.0)) -> Tensor:
        """Velocity (..., 2, n, n) from the vorticity spectrum, plus a uniform mean flow.

        The stream function cannot represent a mean flow, hence the separate drift.
        """
        stream = vorticity * self._inverse_laplacian * self.resolved
        field = self.inverse(torch.stack((1j * self.ky * stream, -1j * self.kx * stream), dim=-3))
        if drift != (0.0, 0.0):
            field = field + torch.tensor(drift, dtype=self.dtype)[:, None, None]
        return field

    def advect(self, spectrum: Tensor, velocity: Tensor) -> Tensor:
        """Spectrum of -div(u q). The flux form conserves total dye to rounding."""
        q = self.inverse(spectrum)
        flux_x = self.forward(velocity[..., 0, :, :] * q)
        flux_y = self.forward(velocity[..., 1, :, :] * q)
        return -(self._dx * flux_x + self._dy * flux_y)

    def curl(self, velocity: Tensor) -> Tensor:
        """Vorticity spectrum of a velocity field."""
        u, v = self.forward(velocity[..., 0, :, :]), self.forward(velocity[..., 1, :, :])
        return self._dx * v - self._dy * u


@dataclass(frozen=True)
class Film:
    """The velocity at every half step of a run: everything that ever stirred the dye.

    ``frames`` has shape (2 * steps + 1, 2, n, n). RK4 needs the velocity at the ends and the middle
    of each step, and storing all three keeps the dye solver independent of how the flow was made.
    """

    frames: Tensor
    duration: float

    def __post_init__(self) -> None:
        if self.frames.ndim != 4 or self.frames.shape[1] != 2 or self.frames.shape[0] % 2 == 0:
            raise ValueError("a film needs shape (2 * steps + 1, 2, n, n)")

    @property
    def n(self) -> int:
        return int(self.frames.shape[-1])

    @property
    def steps(self) -> int:
        return (int(self.frames.shape[0]) - 1) // 2

    def reversed(self) -> Film:
        """The same stirring undone: last frame first, every velocity turned around."""
        return Film(-self.frames.flip(0), self.duration)

    def until(self, step: int) -> Film:
        """The first ``step`` steps."""
        return Film(self.frames[: 2 * step + 1], self.duration * step / self.steps)

    def resampled(self, n: int, every: int = 1) -> Film:
        """The film on another grid, keeping one half-step frame in ``every``."""
        frames = resample(self.frames[::every], n)
        grid = Grid(n, frames.dtype)
        return Film(grid.inverse(grid.forward(frames) * grid.resolved), self.duration)


def resample(field: Tensor, n: int) -> Tensor:
    """Fourier interpolation onto an n x n grid.

    Modes up to the smaller of the two grids survive, Nyquist excluded. Up- and downsampling are
    adjoint to each other under the pixel-mean inner product.
    """
    m = int(field.shape[-1])
    if m == n:
        return field
    spectrum = torch.fft.rfft2(field)
    top = min(m, n) // 2
    out = torch.zeros(*field.shape[:-2], n, n // 2 + 1, dtype=spectrum.dtype)
    out[..., :top, :top] = spectrum[..., :top, :top]
    out[..., -top + 1 :, :top] = spectrum[..., -top + 1 :, :top]
    return torch.fft.irfft2(out, s=(n, n)) * (n / m) ** 2


def stir(
    vorticity: Tensor,
    viscosity: float,
    duration: float,
    steps: int,
    drift: tuple[float, float] = (0.0, 0.0),
) -> Film:
    """Run Navier-Stokes from an initial vorticity and record the velocity.

    The flow takes two RK4 steps per dye step, so the recorded half-step frames are themselves
    fourth-order accurate.
    """
    grid = Grid(int(vorticity.shape[-1]), vorticity.dtype)
    h = duration / (2 * steps)
    half = torch.exp(-viscosity * grid.k2 * h / 2)
    full = half * half

    def slope(w: Tensor) -> Tensor:
        return grid.advect(w, grid.velocity(w, drift))

    w = grid.forward(vorticity) * grid.resolved
    frames = [grid.velocity(w, drift)]
    for _ in range(2 * steps):
        a = slope(w)
        b = slope(half * (w + h / 2 * a))
        c = slope(half * w + h / 2 * b)
        d = slope(full * w + h * half * c)
        w = full * w + h / 6 * (full * a + 2 * half * (b + c) + d)
        frames.append(grid.velocity(w, drift))
    return Film(torch.stack(frames), duration)


def carry_steps(dye: Tensor, film: Film, diffusivity: float) -> Iterator[Tensor]:
    """Yield the dye after every step of the film."""
    grid = Grid(film.n, film.frames.dtype)
    h = film.duration / film.steps
    half = torch.exp(-diffusivity * grid.k2 * h / 2)
    full = half * half
    q = grid.forward(dye) * grid.resolved
    for i in range(film.steps):
        start, middle, end = film.frames[2 * i], film.frames[2 * i + 1], film.frames[2 * i + 2]
        a = grid.advect(q, start)
        b = grid.advect(half * (q + h / 2 * a), middle)
        c = grid.advect(half * q + h / 2 * b, middle)
        d = grid.advect(full * q + h * half * c, end)
        q = full * q + h / 6 * (full * a + 2 * half * (b + c) + d)
        yield grid.inverse(q)


def carry(dye: Tensor, film: Film, diffusivity: float) -> Tensor:
    """Carry dye through the film: advection by the recorded velocity plus diffusion."""
    grid = Grid(film.n, film.frames.dtype)
    out = grid.inverse(grid.forward(dye) * grid.resolved)
    for out in carry_steps(dye, film, diffusivity):  # noqa: B007
        pass
    return out
