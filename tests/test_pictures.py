from __future__ import annotations

import numpy as np
import pytest
import torch

from deus.pictures import CANVAS, KNOWN, NAMES, STRANGERS, batch, draw, paint
from deus.world import Physics, make_stirring, make_worlds, propagator


def test_a_picture_is_the_same_function_at_every_resolution() -> None:
    rng = np.random.default_rng(3)
    drawn = [draw(name, rng) for name in (*KNOWN, *STRANGERS)]
    assert torch.allclose(paint(drawn, 3 * CANVAS)[:, ::3, ::3], paint(drawn), atol=1e-5)


def test_pictures_follow_the_seed_and_never_repeat() -> None:
    first, labels = batch(40, 11)
    again, same = batch(40, 11)
    assert torch.equal(first, again)
    assert torch.equal(labels, same)
    gaps = torch.cdist(first.flatten(1), batch(40, 12)[0].flatten(1))
    assert gaps.min() > 1


def test_strangers_are_kept_from_the_training_stream() -> None:
    assert not set(STRANGERS) & set(NAMES)


def test_unknown_names_are_explained() -> None:
    with pytest.raises(KeyError, match="choose from"):
        draw("dinosaur", np.random.default_rng(0))


def test_the_machines_do_not_share_a_solver_grid_with_the_data() -> None:
    """The matrix is close to the world that made the data, but it is not the same thing."""
    physics = Physics(duration=0.5)
    stirring = make_stirring(0, physics)
    world = make_worlds(["cross"], 5, stirring)[0]
    predicted = propagator(stirring.film, physics.diffusivity) @ world.truth.reshape(-1)
    gap = (predicted - world.final.reshape(-1)).pow(2).mean().sqrt()
    assert 1e-6 < gap < physics.noise / 10
    noise = (world.frame - world.final).std()
    assert noise == pytest.approx(physics.noise, rel=0.05)


@pytest.mark.parametrize("field", ["duration", "diffusivity", "noise"])
def test_physics_must_be_physical(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        Physics(**{field: 0.0})
