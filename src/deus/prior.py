"""A learned prior over pictures: a small denoising network.

The network estimates E[x | x + sigma * noise] for any noise level sigma, which is all a diffusion
model is. Input and output scalings follow Karras et al. (2022). Pictures are folded 2 x 2 into
channels first, so the widest convolutions run on a 24 x 24 grid and a laptop core can keep up.
"""

from __future__ import annotations

import math
from importlib import resources
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DATA_MEAN = 0.111
DATA_STD = 0.274
"""Pixel mean and standard deviation over the training stream, used only for scaling."""


class Denoiser(Protocol):
    """Anything that can say what a noisy picture probably was."""

    def __call__(self, noisy: Tensor, sigma: Tensor) -> Tensor:
        """Posterior mean of the picture given (b, m, m) noisy pictures and (b,) noise levels."""


class _Block(nn.Module):
    def __init__(self, inputs: int, outputs: int, condition: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, inputs)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.modulation = nn.Linear(condition, 2 * outputs)
        self.norm2 = nn.GroupNorm(8, outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1)
        self.bypass = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.modulation(condition)[:, :, None, None].chunk(2, dim=1)
        h = self.conv2(F.silu(self.norm2(h) * (1 + scale) + shift))
        return self.bypass(x) + h


class PictureDenoiser(nn.Module):
    """A three-level U-Net wrapped in the usual noise-dependent scalings."""

    def __init__(self, widths: tuple[int, int, int] = (48, 96, 128), condition: int = 128) -> None:
        super().__init__()
        a, b, c = widths
        self.coarse = False
        """Run the convolutions in bfloat16."""
        self.frequencies: Tensor
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, math.log(200.0), 16)))
        self.embed = nn.Sequential(
            nn.Linear(32, condition), nn.SiLU(), nn.Linear(condition, condition), nn.SiLU()
        )
        self.enter = nn.Conv2d(4, a, 3, padding=1)
        self.down1 = _Block(a, a, condition)
        self.shrink1 = nn.Conv2d(a, b, 2, stride=2)
        self.down2 = _Block(b, b, condition)
        self.shrink2 = nn.Conv2d(b, c, 2, stride=2)
        self.middle = nn.ModuleList([_Block(c, c, condition) for _ in range(3)])
        self.grow2 = nn.Conv2d(c, b, 1)
        self.up2 = _Block(2 * b, b, condition)
        self.grow1 = nn.Conv2d(b, a, 1)
        self.up1 = _Block(2 * a, a, condition)
        self.leave = nn.Conv2d(a, 4, 3, padding=1)
        nn.init.zeros_(self.leave.weight)
        if self.leave.bias is not None:
            nn.init.zeros_(self.leave.bias)

    def _network(self, x: Tensor, noise: Tensor) -> Tensor:
        angles = noise[:, None] * self.frequencies
        condition = self.embed(torch.cat((angles.sin(), angles.cos()), dim=1))
        x1 = self.down1(self.enter(F.pixel_unshuffle(x[:, None], 2)), condition)
        x2 = self.down2(self.shrink1(x1), condition)
        x3 = self.shrink2(x2)
        for block in self.middle:
            x3 = block(x3, condition)
        y2 = self.up2(torch.cat((x2, self.grow2(F.interpolate(x3, scale_factor=2))), 1), condition)
        y1 = self.up1(torch.cat((x1, self.grow1(F.interpolate(y2, scale_factor=2))), 1), condition)
        return F.pixel_shuffle(self.leave(F.silu(y1)), 2)[:, 0]

    def forward(self, noisy: Tensor, sigma: Tensor) -> Tensor:
        s = sigma[:, None, None]
        total = torch.sqrt(s**2 + DATA_STD**2)
        centred = noisy - DATA_MEAN
        with torch.autocast("cpu", torch.bfloat16, enabled=self.coarse):
            guess = self._network(centred / total, sigma.log() / 4).float()
        return DATA_MEAN + centred * (DATA_STD / total) ** 2 + guess * s * DATA_STD / total


def denoising_loss(model: nn.Module, clean: Tensor, sigma: Tensor, noise: Tensor) -> Tensor:
    """Squared error weighted so that every noise level contributes about equally."""
    estimate = model(clean + sigma[:, None, None] * noise, sigma)
    weight = (sigma**2 + DATA_STD**2) / (sigma * DATA_STD) ** 2
    return (weight[:, None, None] * (estimate - clean) ** 2).mean()


def has_bfloat16_units() -> bool:
    """Whether the processor multiplies bfloat16 matrices in hardware (Intel AMX)."""
    capabilities: dict[str, bool] = getattr(torch.cpu, "get_capabilities", dict)()
    return capabilities.get("amx_bf16", False)


def load_prior(path: Path | None = None) -> PictureDenoiser:
    """The trained prior that ships with the package, or one from ``path``.

    It runs in bfloat16 where the hardware makes that two or three times faster. The rounding is
    below a thousandth of full dye.
    """
    if path is None:
        with resources.as_file(resources.files("deus") / "prior.pt") as shipped:
            state = torch.load(shipped, map_location="cpu", weights_only=True)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    model = PictureDenoiser()
    model.load_state_dict({name: value.float() for name, value in state.items()})
    model.coarse = has_bfloat16_units()
    return model.eval().requires_grad_(False)
