from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from deus import machines
from deus.cli import main


def test_horizon_prints_a_shrinking_view(capsys: pytest.CaptureFixture[str]) -> None:
    main(["horizon", "--back", "2"])
    rows = [line.split() for line in capsys.readouterr().out.splitlines()[3:]]
    assert len(rows) == 10
    predicted = [float(row[1]) for row in rows]
    assert predicted == sorted(predicted, reverse=True)
    assert float(rows[0][3].rstrip("%")) > float(rows[-1][3].rstrip("%"))


def test_watch_and_worlds_write_what_they_say(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(machines, "POPULATION", 2)
    page = tmp_path / "many.png"
    main(
        [
            "worlds",
            "--world",
            "mouse",
            "--back",
            "0.5",
            "--diffusivity",
            "0.1",
            "--samples",
            "2",
            "--out",
            str(page),
        ]
    )
    printed = capsys.readouterr().out
    assert "Forest, one past" in printed
    assert Image.open(page).width > 900


def test_bad_arguments_are_refused(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (
        ["watch", "--world", "dinosaur"],
        ["worlds", "--samples", "1"],
        ["horizon", "--back", "-3"],
    ):
        with pytest.raises(SystemExit):
            main(argv)
    assert "between 2 and 200" in capsys.readouterr().err
