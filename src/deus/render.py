"""Turning dye into pixels."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from deus.fluid import carry_steps, resample
from deus.machines import Hindsight
from deus.world import MACHINE_GRID

DYE = LinearSegmentedColormap.from_list(
    "dye", ["#0c0a09", "#3a1a0a", "#8f430d", "#dd8a1c", "#ffd27d", "#fffaeb"]
)
"""Gold in black water."""

DOUBT = LinearSegmentedColormap.from_list("doubt", ["#0c0a09", "#14304a", "#2b78b5", "#c9e6ff"])

INK, QUIET, PAPER = (244, 240, 232), (160, 152, 140), (12, 10, 9)
Pixels = NDArray[np.uint8]


def tile(field: Tensor, size: int, top: float = 1.0, cmap: LinearSegmentedColormap = DYE) -> Pixels:
    """Colour a field at ``size`` pixels a side. Dye fields are smooth, so interpolate exactly."""
    smooth = resample(field.float(), size).nan_to_num(nan=0.0, posinf=top, neginf=0.0)
    return (cmap((smooth / top).clamp(0, 1).numpy())[..., :3] * 255).round().astype(np.uint8)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    weight = "bold" if bold else "normal"
    name = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight))
    return ImageFont.truetype(name, size)


def sheet(
    rows: Sequence[Sequence[tuple[str, str, Pixels]]], gap: int = 14, caption: str = ""
) -> Image.Image:
    """Lay out captioned tiles (title, subtitle, pixels) in rows on a dark page."""
    size = rows[0][0][2].shape[0]
    head = 46 if any(sub for row in rows for _, sub, _ in row) else 28
    width = max(len(row) for row in rows) * (size + gap) + gap
    height = len(rows) * (size + head + gap) + gap + (30 if caption else 0)
    page = Image.new("RGB", (width, height), PAPER)
    pen = ImageDraw.Draw(page)
    for r, row in enumerate(rows):
        for c, (title, subtitle, pixels) in enumerate(row):
            x, y = gap + c * (size + gap), gap + r * (size + head + gap)
            pen.text((x, y), title, INK, _font(15, bold=True))
            pen.text((x, y + 21), subtitle, QUIET, _font(12))
            page.paste(Image.fromarray(pixels), (x, y + head))
    if caption:
        pen.text((gap, height - 30), caption, QUIET, _font(13))
    return page


def worlds_sheet(sight: Hindsight, size: int = 192, across: int = 5) -> Image.Image:
    """Forest's single past next to the worlds in the order they were drawn."""
    spread = sight.disagreement
    first = [
        ("the last frame", "all that is left", tile(sight.world.frame, size, top=0.6)),
        ("Forest", "one past, the best linear guess", tile(sight.forest, size)),
        ("average world", f"mean of {len(sight.worlds)}", tile(sight.average, size)),
        ("disagreement", "this may not be our past", tile(spread, size, 0.3, DOUBT)),
        ("what happened", "the machines never see this", tile(sight.world.truth, size)),
    ]
    drawn = [(f"world {i}", "", tile(x, size)) for i, x in enumerate(sight.worlds, 1)]
    rows = [first] + [drawn[i : i + across] for i in range(0, len(drawn), across)]
    return sheet(rows)


def lineup(sight: Hindsight, size: int = 176) -> Image.Image:
    """Everything on one line: the frame, each machine's answer and what really happened."""
    worlds = [(f"Lyndon, world {i + 1}", "", tile(sight.worlds[i], size)) for i in range(3)]
    row = [
        ("the last frame", "all that is left", tile(sight.world.frame, size, top=0.6)),
        ("naive reversal", "time runs backwards", tile(sight.naive, size)),
        ("Forest", "one past, the linear mean", tile(sight.forest, size)),
        *worlds,
        ("disagreement", "this may not be our past", tile(sight.disagreement, size, 0.3, DOUBT)),
        ("what happened", "no machine sees this", tile(sight.world.truth, size)),
    ]
    return sheet([row], gap=10)


def rewind(
    sight: Hindsight, size: int = 192, frames: int = 48, hold: int = 14
) -> list[Image.Image]:
    """The mixed fluid running backwards into each machine's picture.

    Forest's and Lyndon's films are forward runs from their answers, played in reverse, so they obey
    the physics at every moment. The naive film really is integrated backwards.
    """
    film = sight.stirring.film
    diffusivity = sight.stirring.physics.diffusivity
    starts = torch.stack((sight.forest, sight.worlds[0], sight.world.truth))
    begin = resample(starts, MACHINE_GRID)
    forward = [begin, *carry_steps(begin, film, diffusivity)][::-1]
    mixed = resample(sight.world.frame, MACHINE_GRID)
    undone = [mixed, *carry_steps(mixed, film.reversed(), -diffusivity)]
    picks = np.linspace(0, film.steps, frames).round().astype(int)
    pages = []
    for step in [*picks, *[film.steps] * hold]:
        left = film.duration * (1 - step / film.steps)
        forest, lyndon, truth = forward[step]
        row = [
            ("naive reversal", "time runs backwards", tile(undone[step], size)),
            ("Forest", "one past", tile(forest, size)),
            ("Lyndon", "one world of many", tile(lyndon, size)),
            ("what happened", f"t = {left:.1f}", tile(truth, size)),
        ]
        pages.append(sheet([row]))
    return pages


def save_gif(pages: Sequence[Image.Image], path: Path, milliseconds: int = 70) -> None:
    """Write a looping GIF with one shared palette, so colours do not flicker."""
    sample = Image.new("RGB", (pages[0].width, pages[0].height * 3))
    for i, page in enumerate((pages[0], pages[len(pages) // 2], pages[-1])):
        sample.paste(page, (0, i * page.height))
    palette = sample.quantize(64, method=Image.Quantize.MEDIANCUT)
    small = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pages]
    small[0].save(
        path, save_all=True, append_images=small[1:], duration=milliseconds, loop=0, optimize=True
    )
