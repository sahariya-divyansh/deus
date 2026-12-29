"""The solver against solutions known in closed form, and the symmetry that makes it an adjoint."""

from __future__ import annotations

import itertools
import math

import pytest
import torch
from torch import Tensor

from deus.exact import axes, taylor_green, whirl
from deus.fluid import Film, Grid, carry, resample, stir

D = torch.float64


def random_flow(seed: int, n: int = 48, steps: int = 20, duration: float = 2.0) -> Film:
    generator = torch.Generator().manual_seed(seed)
    grid = Grid(n, D)
    noise = grid.forward(torch.randn(n, n, generator=generator, dtype=D))
    vorticity = grid.inverse(noise * grid.k2.sqrt() * torch.exp(-grid.k2 / 9))
    return stir(vorticity * 1.5 / vorticity.std(), 2e-3, duration, steps)


def final_vorticity(film: Film) -> Tensor:
    grid = Grid(film.n, film.frames.dtype)
    return grid.inverse(grid.curl(film.frames[-1]))


def test_still_vortex_decays_exactly() -> None:
    film = stir(taylor_green(32, 0, 0.02, (0, 0)), 0.02, 2.0, steps=4)
    assert (final_vorticity(film) - taylor_green(32, 2.0, 0.02, (0, 0))).abs().max() < 1e-12


def test_moving_vortex_converges_at_fourth_order() -> None:
    wind = (0.7, 0.3)
    errors = []
    for steps in (4, 8, 16):
        film = stir(taylor_green(32, 0, 0.02, wind), 0.02, 2.0, steps, wind)
        errors.append(
            float((final_vorticity(film) - taylor_green(32, 2.0, 0.02, wind)).abs().max())
        )
    orders = [math.log2(a / b) for a, b in itertools.pairwise(errors)]
    assert all(3.8 < order < 4.2 for order in orders), orders


def test_single_mode_diffuses_exactly() -> None:
    x, y = axes(32)
    mode = torch.cos(3 * x + 2 * y)
    still = Film(torch.zeros(2 * 5 + 1, 2, 32, 32, dtype=D), 1.5)
    expected = math.exp(-0.05 * 13 * 1.5) * mode
    assert (carry(mode, still, 0.05) - expected).abs().max() < 1e-13


def test_dye_converges_at_fourth_order_in_time() -> None:
    errors = []
    for steps in (40, 80):
        film, before, after = whirl(96, steps, 2.0)
        errors.append(float((carry(before, film, 0.0) - after).abs().max()))
    assert math.log2(errors[0] / errors[1]) > 3.8


def test_dye_converges_spectrally_in_space() -> None:
    errors = []
    for n in (24, 36, 48, 64):
        film, before, after = whirl(n, 160, 2.0)
        errors.append(float((carry(before, film, 0.0) - after).abs().max()))
    assert all(a > 9 * b for a, b in itertools.pairwise(errors)), errors


def test_vorticity_is_a_dye() -> None:
    """In two dimensions vorticity is carried like any scalar, so both solvers must agree."""
    errors = []
    for steps in (40, 80):
        film = random_flow(3, steps=steps)
        grid = Grid(film.n, D)
        before = grid.inverse(grid.curl(film.frames[0]))
        gap = carry(before, film, 2e-3) - final_vorticity(film)
        errors.append(float(gap.abs().max() / before.abs().max()))
    assert errors[1] < 5e-5
    assert math.log2(errors[0] / errors[1]) > 3.3


@pytest.mark.parametrize("seed", range(4))
def test_reversed_film_is_the_adjoint(seed: int) -> None:
    film = random_flow(seed)
    x, y = torch.randn(2, 48, 48, generator=torch.Generator().manual_seed(seed), dtype=D)
    there = (carry(x, film, 4e-3) * y).sum()
    back = (x * carry(y, film.reversed(), 4e-3)).sum()
    assert abs(there - back) < 1e-12 * x.norm() * y.norm()


def test_stirring_keeps_the_dye_and_never_amplifies_it() -> None:
    film = random_flow(5)
    dye = torch.rand(48, 48, generator=torch.Generator().manual_seed(1), dtype=D)
    after = carry(dye, film, 1e-3)
    assert float(after.mean()) == pytest.approx(float(dye.mean()), abs=1e-14)
    assert after.norm() < dye.norm()


def test_naive_reversal_works_until_there_is_noise() -> None:
    film = random_flow(7, steps=40)
    x, y = axes(48)
    dye = torch.exp(-((x - 3) ** 2 + (y - 3) ** 2))
    mixed = carry(dye, film, 1e-2)
    clean = carry(mixed, film.reversed(), -1e-2)
    assert (clean - dye).abs().max() < 1e-3
    speck = 1e-3 * torch.randn(48, 48, generator=torch.Generator().manual_seed(0), dtype=D)
    ruined = carry(mixed + speck, film.reversed(), -1e-2)
    assert (ruined - clean).std() > 100 * speck.std()


def test_resampling_is_exact_and_self_adjoint() -> None:
    generator = torch.Generator().manual_seed(0)
    small = resample(torch.randn(48, 48, generator=generator, dtype=D), 48)
    small = resample(resample(small, 32), 48)
    large = torch.randn(72, 72, generator=generator, dtype=D)
    assert (resample(resample(small, 72), 48) - small).abs().max() < 1e-12
    up = (resample(small, 72) * large).mean()
    down = (small * resample(large, 48)).mean()
    assert float(up) == pytest.approx(float(down), abs=1e-14)


def test_films_and_grids_reject_nonsense() -> None:
    with pytest.raises(ValueError, match="film needs shape"):
        Film(torch.zeros(4, 2, 16, 16), 1.0)
    with pytest.raises(ValueError, match="even size"):
        Grid(15)
