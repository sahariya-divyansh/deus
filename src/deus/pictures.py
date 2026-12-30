"""The pictures that get drawn in the fluid.

A picture is a function, not a bitmap: a set of tapered strokes whose edge falls off smoothly over
about one canvas pixel. The same picture can be sampled on the fine grid that makes the data and on
the coarse canvas that the machines reconstruct. Every draw is a fresh deformation of a pictogram,
so training pictures come from an endless stream and are thrown away after use.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

CANVAS = 48
"""Pixels per side of the reconstructed picture."""

REACH = 0.62
"""Half-width of a pictogram as a fraction of half the box."""

EDGE = 0.026
"""Edge softness in picture units, about 0.4 canvas pixels."""

TRAINING_STREAM = 10_000_000
"""Pictures for training the network use seeds from here up. Test worlds stay below one million."""

Array = NDArray[np.float64]
Stroke = Array
"""Rows of (x, y, radius), x to the right and y up, joined in order."""


def _line(*points: tuple[float, float], r: float) -> Stroke:
    return np.array([(x, y, r) for x, y in points])


def _arc(
    cx: float, cy: float, rx: float, ry: float, start: float, stop: float, r: float, n: int = 14
) -> Stroke:
    t = np.radians(np.linspace(start, stop, n))
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t), np.full(n, r)], axis=1)


def _cross() -> list[Stroke]:
    return [_line((0, -1), (0, 1), r=0.15), _line((-0.62, 0.36), (0.62, 0.36), r=0.15)]


def _ankh() -> list[Stroke]:
    return [
        _arc(0, 0.55, 0.32, 0.4, -90, 270, 0.11),
        _line((-0.62, 0.02), (0.62, 0.02), r=0.12),
        _line((0, 0.1), (0, -1), r=0.12),
    ]


def _ring() -> list[Stroke]:
    return [_arc(0, 0, 0.8, 0.8, 0, 360, 0.14, n=22)]


def _moon() -> list[Stroke]:
    arc = _arc(0.15, 0, 0.72, 0.8, 55, 305, 0, n=18)
    arc[:, 2] = 0.04 + 0.27 * np.sin(np.linspace(0, math.pi, len(arc)))
    return [arc]


def _eye() -> list[Stroke]:
    x = np.linspace(-0.95, 0.95, 11)
    lid = 0.5 * (1 - (x / 0.95) ** 2)
    r = np.full_like(x, 0.09)
    return [np.stack([x, lid, r], 1), np.stack([x, -lid, r], 1), _line((0, 0), (0, 0.01), r=0.24)]


def _sun() -> list[Stroke]:
    rays = []
    for angle in np.arange(8) * math.pi / 4:
        c, s = math.cos(angle), math.sin(angle)
        rays.append(_line((0.68 * c, 0.68 * s), (0.98 * c, 0.98 * s), r=0.08))
    return [_line((0, 0), (0, 0.01), r=0.42), *rays]


def _star() -> list[Stroke]:
    angles = np.radians(90 + 36 * np.arange(11))
    radii = np.where(np.arange(11) % 2 == 0, 1.0, 0.42)
    points = np.stack([radii * np.cos(angles), radii * np.sin(angles)], 1)
    return [np.concatenate([points, np.full((11, 1), 0.09)], axis=1)]


def _tree() -> list[Stroke]:
    strokes = [_line((0, -1), (0, 0.9), r=0.11)]
    for y, reach in ((-0.45, 0.68), (0.0, 0.52), (0.42, 0.32)):
        strokes.append(_line((-reach, y + 0.8 * reach), (0, y), (reach, y + 0.8 * reach), r=0.09))
    return strokes


def _house() -> list[Stroke]:
    return [
        _line((-0.62, 0.1), (-0.62, -0.85), (0.62, -0.85), (0.62, 0.1), r=0.1),
        _line((-0.9, 0.0), (0, 0.85), (0.9, 0.0), r=0.11),
        _line((0, -0.85), (0, -0.4), r=0.13),
    ]


def _fish() -> list[Stroke]:
    x = np.linspace(-0.95, 0.4, 10)
    belly = 0.46 * np.sqrt(np.clip(1 - ((x + 0.275) / 0.675) ** 2, 0, 1))
    r = np.full_like(x, 0.09)
    return [
        np.stack([x, belly, r], 1),
        np.stack([x, -belly, r], 1),
        _line((0.4, 0), (0.9, 0.42), (0.78, 0), (0.9, -0.42), (0.4, 0), r=0.08),
        _line((-0.55, 0.1), (-0.55, 0.11), r=0.09),
    ]


def _hand() -> list[Stroke]:
    fingers = [
        _line((-0.24, -0.1), (-0.42, 0.62), r=0.1),
        _line((-0.08, 0.0), (-0.13, 0.9), r=0.1),
        _line((0.1, 0.0), (0.16, 0.88), r=0.1),
        _line((0.26, -0.1), (0.44, 0.6), r=0.1),
        _line((-0.2, -0.45), (-0.78, 0.02), r=0.11),
    ]
    palm = np.array([(0.02, -0.25, 0.36), (0.02, -0.55, 0.32), (0.02, -0.95, 0.24)])
    return [palm, *fingers]


def _figure() -> list[Stroke]:
    return [
        _line((0, 0.75), (0, 0.76), r=0.2),
        _line((0, 0.5), (0, -0.2), r=0.13),
        _line((-0.65, 0.55), (0, 0.25), (0.65, 0.55), r=0.09),
        _line((-0.45, -0.98), (0, -0.2), (0.45, -0.98), r=0.1),
    ]


def _mouse() -> list[Stroke]:
    body = np.array([(-0.6, -0.3, 0.1), (-0.25, -0.2, 0.28), (0.2, -0.15, 0.38), (0.4, -0.2, 0.3)])
    ears = [_line((-0.3, 0.18), (-0.3, 0.19), r=0.18), _line((-0.02, 0.32), (-0.02, 0.33), r=0.18)]
    t = np.linspace(0, 1, 8)
    tail = np.stack([0.6 + 0.35 * t, -0.35 + 0.9 * t**2, np.full(8, 0.06)], 1)
    return [body, *ears, tail]


def _key() -> list[Stroke]:
    return [
        _arc(0, 0.58, 0.34, 0.34, 0, 360, 0.11),
        _line((0, 0.24), (0, -0.95), r=0.1),
        _line((0, -0.9), (0.4, -0.9), r=0.1),
        _line((0, -0.5), (0.32, -0.5), r=0.1),
    ]


def _spiral() -> list[Stroke]:
    t = np.linspace(0.0, 2.25 * 2 * math.pi, 34)
    radius = 0.06 + 0.86 * t / t[-1]
    return [np.stack([radius * np.cos(t), radius * np.sin(t), np.full(34, 0.085)], 1)]


KNOWN: dict[str, Callable[[], list[Stroke]]] = {
    "ankh": _ankh,
    "cross": _cross,
    "eye": _eye,
    "figure": _figure,
    "fish": _fish,
    "hand": _hand,
    "house": _house,
    "moon": _moon,
    "ring": _ring,
    "star": _star,
    "sun": _sun,
    "tree": _tree,
}
"""Pictograms the priors are fitted to."""

STRANGERS: dict[str, Callable[[], list[Stroke]]] = {
    "key": _key,
    "mouse": _mouse,
    "spiral": _spiral,
}
"""Pictograms that no prior has ever seen."""

NAMES = tuple(KNOWN)


def _segments(strokes: Sequence[Stroke]) -> Array:
    """Rows of (x0, y0, r0, x1, y1, r1)."""
    return np.concatenate([np.concatenate([s[:-1], s[1:]], axis=1) for s in strokes])


def draw(name: str, rng: np.random.Generator, wobble: float = 1.0) -> Array:
    """A fresh deformation of a pictogram, as stroke segments in picture units.

    ``wobble`` scales every random change; zero gives the pictogram as designed.
    """
    maker = KNOWN.get(name) or STRANGERS.get(name)
    if maker is None:
        raise KeyError(f"unknown world {name!r}; choose from {', '.join([*KNOWN, *STRANGERS])}")
    segments = _segments(maker())
    points = segments.reshape(-1, 3)
    xy, radius = points[:, :2].copy(), points[:, 2].copy()
    # A smooth warp keeps strokes connected; an affine change covers pose.
    for k in (1.6, 3.1):
        phase = rng.uniform(0, 2 * math.pi, (2, 2))
        size = wobble * rng.normal(0, 0.09 / k, 2)
        xy = xy + size * np.sin(k * xy[:, ::-1] + phase[0]) * np.cos(k * xy + phase[1])
    angle = wobble * rng.normal(0, 0.16)
    scale = 1 + wobble * rng.uniform(-0.18, 0.12, 2)
    shear = wobble * rng.normal(0, 0.1)
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    linear = turn @ np.array([[scale[0], shear], [0.0, scale[1]]])
    shift = wobble * rng.uniform(-0.16, 0.16, 2)
    radius = radius * (1 + wobble * rng.uniform(-0.2, 0.25))
    out = np.concatenate([xy @ linear.T + shift, radius[:, None]], axis=1)
    return out.reshape(-1, 6)


def paint(pictures: Sequence[Array], n: int = CANVAS, dtype: torch.dtype = torch.float32) -> Tensor:
    """Sample pictures on an n x n grid of the periodic box: 1 is full dye, 0 is clear water.

    Rows run downwards and columns to the right, as in any image.
    """
    most = max(len(p) for p in pictures)
    padded = np.full((len(pictures), most, 6), 1e3)
    padded[:, :, [2, 5]] = 0.0
    for row, picture in zip(padded, pictures, strict=True):
        row[: len(picture)] = picture
    seg = torch.as_tensor(padded, dtype=dtype)[..., None]
    axis = (torch.arange(n, dtype=dtype) * 2 / n - 1) / REACH
    y, x = (t.reshape(-1) for t in torch.meshgrid(-axis, axis, indexing="ij"))
    x0, y0, r0, x1, y1, r1 = (seg[:, :, i] for i in range(6))
    dx, dy = x1 - x0, y1 - y0
    along = ((x - x0) * dx + (y - y0) * dy) / (dx**2 + dy**2).clamp(min=1e-12)
    along = along.clamp(0, 1)
    gap = torch.hypot(x - x0 - along * dx, y - y0 - along * dy) - (r0 + along * (r1 - r0))
    return torch.sigmoid(-gap.amin(dim=1) / EDGE).reshape(len(pictures), n, n)


def batch(count: int, seed: int, n: int = CANVAS) -> tuple[Tensor, Tensor]:
    """``count`` pictures of random known kinds, with their labels (indices into NAMES)."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(len(NAMES), size=count)
    return paint([draw(NAMES[i], rng) for i in labels], n), torch.as_tensor(labels)
