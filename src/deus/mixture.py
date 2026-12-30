"""A picture prior simple enough to have an exact posterior: a mixture of Gaussians.

One component per pictogram, each with its own mean, a few dozen directions of deformation and a
little isotropic slack. Under a linear history and Gaussian noise the posterior is again a mixture,
with known weights, means and covariances. The sampler in ``deus.lyndon`` only ever sees a denoiser,
so handing it this one shows exactly how far its draws are from the truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from deus.history import LinearHistory
from deus.pictures import CANVAS


class MixturePosterior:
    """The exact answer: again a mixture, with known weights, means and covariances."""

    def __init__(self, prior: MixturePrior, history: LinearHistory, frame: Tensor) -> None:
        power, noise2 = history.power.double(), history.noise**2
        data = history.data(frame).double()
        self._basis = history.basis.double()
        self._means = prior.means
        self._factors = prior.bases * prior.spread.sqrt()[:, None]
        # Given its place in the deformation space, a component is isotropic. Its slack passes
        # through the history as extra noise, and that sum is diagonal in the singular basis.
        self._slack = prior.slack
        self._pull = 1 / (1 / prior.slack + power / noise2)
        self._data = data / noise2
        inflated = prior.slack * power + noise2
        stiffness, target = power / inflated, data / inflated
        means = self._means @ self._basis
        factors = torch.einsum("kdr,de->ker", self._factors, self._basis)
        slope = torch.einsum("ker,ke->kr", factors, target - stiffness * means)
        curve = torch.einsum("ker,e,kes->krs", factors, stiffness, factors)
        self._chol = torch.linalg.cholesky(curve + torch.eye(curve.shape[-1], dtype=torch.float64))
        self._centre = torch.cholesky_solve(slope[..., None], self._chol)[..., 0]
        evidence = (target * means - stiffness * means**2 / 2).sum(-1)
        evidence = evidence + (slope * self._centre).sum(-1) / 2
        evidence = evidence - self._chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        self.weights = torch.softmax(evidence, dim=0)

    def _settle(self, where: Tensor) -> Tensor:
        """Let the slack of flat pictures take up what the data still ask for."""
        along = where @ self._basis
        return where + (self._pull * (along / self._slack + self._data) - along) @ self._basis.T

    def mean(self) -> Tensor:
        """Posterior mean picture."""
        where = self._means + torch.einsum("kdr,kr->kd", self._factors, self._centre)
        return (self.weights @ self._settle(where)).reshape(CANVAS, CANVAS).float()

    def sample(self, count: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
        """Exact draws and the component each one came from."""
        which = torch.multinomial(self.weights, count, replacement=True, generator=generator)
        size, rank = self._factors.shape[1:]
        inner = torch.randn(count, rank, 1, generator=generator, dtype=torch.float64)
        inner = torch.linalg.solve_triangular(self._chol[which].mT, inner, upper=True)[..., 0]
        where = self._means[which] + torch.einsum(
            "bdr,br->bd", self._factors[which], self._centre[which] + inner
        )
        rough = math.sqrt(self._slack) * torch.randn(
            count, size, generator=generator, dtype=torch.float64
        )
        smoother = (self._pull / self._slack).sqrt() - 1
        rough = rough + (rough @ self._basis * smoother) @ self._basis.T
        return (self._settle(where) + rough).reshape(count, CANVAS, CANVAS).float(), which


@dataclass(frozen=True)
class MixturePrior:
    """Equal-weight components with covariance basis diag(spread) basis^T + slack I."""

    means: Tensor
    bases: Tensor
    spread: Tensor
    slack: float

    @classmethod
    def fit(cls, pictures: Tensor, labels: Tensor, rank: int, slack: float) -> MixturePrior:
        flat = pictures.reshape(len(pictures), -1).double()
        means, bases, spread = [], [], []
        for label in range(int(labels.max()) + 1):
            group = flat[labels == label]
            means.append(group.mean(0))
            _, s, vh = torch.linalg.svd(group - group.mean(0), full_matrices=False)
            bases.append(vh[:rank].T)
            spread.append(s[:rank] ** 2 / len(group))
        return cls(torch.stack(means), torch.stack(bases), torch.stack(spread), slack)

    def _responsibilities(self, flat: Tensor, sigma2: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Posterior component probabilities (b, k), offsets (b, k, d), coordinates (b, k, r)."""
        offset = flat[:, None] - self.means
        inside = torch.einsum("bkd,kdr->bkr", offset, self.bases)
        floor = (self.slack + sigma2)[:, None]
        variances = self.spread + floor[..., None]
        size, rank = self.bases.shape[1:]
        energy = (offset.pow(2).sum(-1) - inside.pow(2).sum(-1)) / floor
        energy = energy + (inside**2 / variances).sum(-1)
        volume = variances.log().sum(-1) + (size - rank) * floor.log()
        return torch.softmax(-(energy + volume) / 2, dim=1), offset, inside

    def __call__(self, noisy: Tensor, sigma: Tensor) -> Tensor:
        """The exact denoiser of this prior."""
        flat, s2 = noisy.reshape(len(noisy), -1).double(), sigma.double() ** 2
        weights, offset, inside = self._responsibilities(flat, s2)
        s2 = s2[:, None, None]
        plain = self.slack / (self.slack + s2)
        extra = (self.spread + self.slack) / (self.spread + self.slack + s2) - plain
        shifted = self.means + plain * offset
        shifted = shifted + torch.einsum("bkr,kdr->bkd", extra * inside, self.bases)
        return torch.einsum("bk,bkd->bd", weights, shifted).to(noisy.dtype).reshape(noisy.shape)

    def sample(self, count: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
        """Pictures and the component each came from."""
        which = torch.randint(len(self.means), (count,), generator=generator)
        size, rank = self.bases.shape[1:]
        inner = torch.randn(count, rank, 1, generator=generator, dtype=torch.float64)
        outer = torch.randn(count, size, generator=generator, dtype=torch.float64)
        flat = self.means[which] + math.sqrt(self.slack) * outer
        flat = flat + (self.bases[which] @ (self.spread[which].sqrt()[..., None] * inner))[..., 0]
        return flat.reshape(count, CANVAS, CANVAS).float(), which

    def posterior(self, history: LinearHistory, frame: Tensor) -> MixturePosterior:
        """Condition every component on the frame and reweigh by how well it explains it."""
        return MixturePosterior(self, history, frame)

    def classify(self, pictures: Tensor) -> Tensor:
        """The most likely component of each picture."""
        flat = pictures.reshape(len(pictures), -1).double()
        clean = torch.zeros(len(flat), dtype=torch.float64)
        return self._responsibilities(flat, clean)[0].argmax(dim=1)
