"""Forest: one past.

If pictures were Gaussian, with the mean and covariance that real pictures have, then the posterior
given the last frame would be Gaussian too and its mean would have a closed form. That mean is also
the best linear reconstruction for pictures that are not Gaussian. Nothing is tuned: the noise level
is known and the covariance comes from the training stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import torch
from torch import Tensor

from deus.pictures import CANVAS


@dataclass(frozen=True)
class GaussianPrior:
    """Mean and low-rank covariance factor (covariance = factor @ factor.T) of flat pictures."""

    mean: Tensor
    factor: Tensor

    @classmethod
    def fit(cls, pictures: Tensor, rank: int) -> GaussianPrior:
        flat = pictures.reshape(len(pictures), -1).double()
        mean = flat.mean(0)
        centred = flat - mean
        values, vectors = torch.linalg.eigh(centred.T @ centred / len(flat))
        top = vectors[:, -rank:] * values[-rank:].clamp(min=0).sqrt()
        return cls(mean.float(), top.float())

    @classmethod
    def shipped(cls) -> GaussianPrior:
        with resources.as_file(resources.files("deus") / "gaussian.pt") as path:
            state = torch.load(path, map_location="cpu", weights_only=True)
        return cls(state["mean"].float(), state["factor"].float())

    def sample(self, count: int, generator: torch.Generator) -> Tensor:
        weights = torch.randn(count, self.factor.shape[1], generator=generator)
        return (self.mean + weights @ self.factor.T).reshape(count, CANVAS, CANVAS)


class GaussianPosterior:
    """Everything a Gaussian prior and a linear history say about the past."""

    def __init__(self, prior: GaussianPrior, matrix: Tensor, noise: float) -> None:
        self.prior = prior
        seen = (matrix @ prior.factor).double()
        self._gain = seen.T / noise**2
        self._offset = matrix @ prior.mean
        precision = torch.eye(seen.shape[1], dtype=torch.float64) + self._gain @ seen
        self._cholesky = torch.linalg.cholesky(precision)

    def _weights(self, frames: Tensor) -> Tensor:
        residual = frames.reshape(len(frames), -1) - self._offset
        return torch.cholesky_solve(self._gain @ residual.double().T, self._cholesky)

    def mean(self, frames: Tensor) -> Tensor:
        """Forest's answer for each frame (b, m, m)."""
        flat = self.prior.mean + (self.prior.factor @ self._weights(frames).float()).T
        return flat.reshape(-1, CANVAS, CANVAS)

    def covariance(self) -> Tensor:
        """Posterior covariance of the flat picture. It does not depend on the frame."""
        root = torch.linalg.solve_triangular(
            self._cholesky, self.prior.factor.double().T, upper=False
        )
        return root.T @ root

    def sample(self, frame: Tensor, count: int, generator: torch.Generator) -> Tensor:
        """Exact posterior draws for one frame (m, m)."""
        noise = torch.randn(self._cholesky.shape[0], count, generator=generator).double()
        spread = torch.linalg.solve_triangular(self._cholesky.T, noise, upper=True)
        weights = (self._weights(frame[None]) + spread).float()
        flat = self.prior.mean + (self.prior.factor @ weights).T
        return flat.reshape(count, CANVAS, CANVAS)
