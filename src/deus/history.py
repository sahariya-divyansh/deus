"""The whole history of a stirring, written down once.

Dye in a known flow is linear, so running the solver on a set of basis pictures says everything
there is to say about it. The basis here is made of plain ripples, for a reason: the fading law in
``deus.horizon`` tells in advance which ripples are gone before the last frame is taken, and those
never have to be simulated. At the default settings that spares about two thirds of the work.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from deus.fluid import BOX, Film
from deus.horizon import SpectrumObserver, blur_tensors
from deus.pictures import CANVAS, batch
from deus.world import aged

SPECTRUM_SEED = 60_000_000


def ripples(shells: int) -> Tensor:
    """Cosines and sines of the canvas below a wavenumber, as orthonormal pictures (b, m, m).

    ``shells`` counts the integer wavenumbers kept. Asking for every shell the canvas has also
    includes the corners of its square band.
    """
    top = CANVAS // 2
    every = shells >= top
    axis = torch.arange(CANVAS) * BOX / CANVAS
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    waves = [torch.full((CANVAS, CANVAS), 1 / CANVAS)]
    for a in range(top):
        for b in range(-top + 1, top):
            if (a, b) <= (0, 0) or not (every or round(math.hypot(a, b)) < shells):
                continue
            phase = a * x + b * y
            waves += [math.sqrt(2) / CANVAS * phase.cos(), math.sqrt(2) / CANVAS * phase.sin()]
    return torch.stack(waves)


def visible_shells(film: Film, diffusivity: float, noise: float, tolerance: float = 0.1) -> int:
    """How many shells of ripples can matter to the last frame.

    The rest, taken together, would change the frame of a typical picture by less than
    ``tolerance`` times the noise energy of a single sensor pixel.
    """
    observer = SpectrumObserver.of(batch(256, SPECTRUM_SEED)[0])
    lost = observer.energy_left(blur_tensors(film)[-1], diffusivity) / noise**2
    beyond = lost.flip(0).cumsum(0).flip(0)
    return int((beyond > tolerance).sum())


class LinearHistory:
    """The map from picture to frame, y = A x, in its singular basis."""

    def __init__(self, basis: Tensor, seen: Tensor, noise: float) -> None:
        """``seen`` holds the frame that each of the orthonormal ``basis`` pictures leads to."""
        response = seen.flatten(1).double()
        values, vectors = torch.linalg.eigh(response @ response.T)
        self.noise = noise
        self.basis = (basis.flatten(1).double().T @ vectors).float()
        """Orthonormal columns: the pictures that turn into orthogonal frames."""
        self.power = values.clamp(0, 1).float()
        """Squared singular values. Rounding can push them past one; physics cannot."""
        self._back = (vectors.T @ response).float()

    @classmethod
    def record(cls, film: Film, diffusivity: float, noise: float) -> LinearHistory:
        """Run the solver on every ripple that can reach the sensor."""
        basis = ripples(visible_shells(film, diffusivity, noise))
        return cls(basis, aged(basis, film, diffusivity, film.steps)[0], noise)

    def frames(self, pictures: Tensor) -> Tensor:
        """The noiseless last frames of pictures (b, m, m)."""
        return (pictures.flatten(1) @ self.basis @ self._back).reshape(-1, CANVAS, CANVAS)

    def data(self, frame: Tensor) -> Tensor:
        """A frame seen through A^T, in the singular basis."""
        return self._back @ frame.reshape(-1)

    def scale(self, flat: Tensor, seen: Tensor, unseen: float) -> Tensor:
        """Stretch flat pictures by ``seen`` along each singular direction, ``unseen`` elsewhere."""
        return unseen * flat + (flat @ self.basis * (seen - unseen)) @ self.basis.T
