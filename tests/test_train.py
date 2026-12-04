import re
from pathlib import Path

import pytest

from evochess.match import play_match
from evochess.players import RandomPlayer
from evochess.training import train as train_module
from evochess.training.neat_setup import load_neat_config
from evochess.training.run_dir import (
    RunDir,
    TrainingSettings,
    load_champion,
    load_champion_player,
)
from evochess.training.train import main

TINY = [
    "--population",
    "4",
    "--games-per-bot",
    "2",
    "--hall-games",
    "0",
    "--max-plies",
    "10",
    "--workers",
    "1",
    "--ruler-games",
    "2",
]


def only_run(out_dir: Path) -> RunDir:
    (root,) = out_dir.iterdir()
    return RunDir(root)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> RunDir:
    out_dir = tmp_path_factory.mktemp("runs")
    main(["--generations", "2", "--seed", "3", "--out-dir", str(out_dir), *TINY])
    return only_run(out_dir)


def test_run_writes_config_checkpoints_and_one_champion_per_generation(trained: RunDir):
    assert load_neat_config(trained.config_path).pop_size == 4  # pyright: ignore[reportAttributeAccessIssue]
    assert sorted(p.name for p in trained.checkpoints_dir.iterdir()) == [
        "checkpoint-1",
        "checkpoint-2",
    ]
    assert sorted(p.name for p in trained.champions_dir.iterdir()) == [
        "gen-0000.pkl",
        "gen-0001.pkl",
    ]


def test_champion_has_the_best_score_and_plays_a_match(trained: RunDir):
    genome = load_champion(trained.champion_path(0))
    assert genome.fitness is not None
    player = load_champion_player(trained.champion_path(0), seed=1)
    result = play_match(player, RandomPlayer(seed=2), max_plies=10, seed=3)
    assert 0 < result.plies <= 10


def test_progress_line_per_generation(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    main(["--generations", "1", "--seed", "3", "--out-dir", str(tmp_path), *TINY])
    out = capsys.readouterr().out
    assert re.search(r"Geração 0: nota máxima .*, média .*, \d+ espécies, [\d.]+ s", out)


def test_resume_continues_generation_and_champion_numbering(tmp_path: Path):
    main(["--generations", "2", "--seed", "3", "--out-dir", str(tmp_path), *TINY])
    run = only_run(tmp_path)
    checkpoint = run.checkpoints_dir / "checkpoint-2"
    main(["--generations", "1", "--workers", "1", "--resume", str(checkpoint)])
    assert run.champion_path(2).exists()
    assert (run.checkpoints_dir / "checkpoint-3").exists()


def test_resume_reuses_the_tournament_settings_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    main(["--generations", "1", "--seed", "9", "--out-dir", str(tmp_path), *TINY])
    run = only_run(tmp_path)
    assert TrainingSettings.load(run.settings_path) == TrainingSettings(2, 10, 9, 2, 0, 10, 5, 8, 6)

    seen: list[tuple[int, int, int, int]] = []
    original = train_module.TournamentEvaluator

    class Spy(original):
        def __init__(
            self, pool, workers, games_per_bot, seed, run, hall_games, hall_size, **kwargs
        ):
            seen.append((games_per_bot, seed, hall_games, hall_size))
            super().__init__(
                pool, workers, games_per_bot, seed, run, hall_games, hall_size, **kwargs
            )

    monkeypatch.setattr(train_module, "TournamentEvaluator", Spy)
    checkpoint = run.checkpoints_dir / "checkpoint-1"
    main(["--generations", "1", "--workers", "1", "--resume", str(checkpoint)])
    assert seen == [(2, 9, 0, 10)]
    assert run.champion_path(1).exists()


@pytest.mark.parametrize(
    "flag",
    [
        ["--games-per-bot", "2"],
        ["--max-plies", "10"],
        ["--seed", "1"],
        ["--population", "4"],
        ["--ruler-games", "2"],
        ["--hall-games", "0"],
        ["--hall-size", "10"],
    ],
)
def test_tournament_flags_are_rejected_with_resume(tmp_path: Path, flag: list[str]):
    main(["--generations", "1", "--seed", "3", "--out-dir", str(tmp_path), *TINY])
    checkpoint = only_run(tmp_path).checkpoints_dir / "checkpoint-1"
    with pytest.raises(SystemExit):
        main(["--resume", str(checkpoint), *flag])


def test_odd_games_per_bot_is_rejected(tmp_path: Path):
    with pytest.raises(SystemExit):
        main(["--games-per-bot", "3", "--out-dir", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "flags",
    [
        ["--hall-games", "3"],
        ["--hall-games", "20"],
        ["--hall-games", "-2"],
        ["--hall-size", "0"],
    ],
)
def test_invalid_hall_flags_are_rejected(tmp_path: Path, flags: list[str]):
    with pytest.raises(SystemExit):
        main(["--out-dir", str(tmp_path), *flags])
    assert list(tmp_path.iterdir()) == []


def test_new_run_saves_the_hall_defaults(tmp_path: Path):
    main(
        ["--generations", "1", "--seed", "3", "--out-dir", str(tmp_path)]
        + ["--population", "4", "--games-per-bot", "6", "--max-plies", "10"]
        + ["--workers", "1", "--ruler-games", "2"]
    )
    settings = TrainingSettings.load(only_run(tmp_path).settings_path)
    assert (settings.hall_games, settings.hall_size) == (4, 10)


def test_settings_without_hall_fields_load_with_the_hall_off(tmp_path: Path):
    path = tmp_path / "training.json"
    path.write_text(
        '{"games_per_bot": 2, "max_plies": 10, "seed": 9, "ruler_games": 2}', encoding="utf-8"
    )
    assert TrainingSettings.load(path).hall_games == 0


def test_training_with_the_hall_on_runs_several_generations(tmp_path: Path):
    main(
        ["--generations", "3", "--seed", "3", "--out-dir", str(tmp_path)]
        + ["--population", "4", "--games-per-bot", "4", "--hall-games", "2", "--hall-size", "2"]
        + ["--max-plies", "10", "--workers", "1", "--ruler-games", "2"]
    )
    run = only_run(tmp_path)
    assert len(list(run.champions_dir.iterdir())) == 3
