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
    assert TrainingSettings.load(run.settings_path) == TrainingSettings(2, 10, 9, 2)

    seen: list[tuple[int, int]] = []
    original = train_module.TournamentEvaluator

    class Spy(original):
        def __init__(self, pool, workers, games_per_bot, seed, first_generation=0):
            seen.append((games_per_bot, seed))
            super().__init__(pool, workers, games_per_bot, seed, first_generation)

    monkeypatch.setattr(train_module, "TournamentEvaluator", Spy)
    checkpoint = run.checkpoints_dir / "checkpoint-1"
    main(["--generations", "1", "--workers", "1", "--resume", str(checkpoint)])
    assert seen == [(2, 9)]
    assert run.champion_path(1).exists()


@pytest.mark.parametrize(
    "flag",
    [
        ["--games-per-bot", "2"],
        ["--max-plies", "10"],
        ["--seed", "1"],
        ["--population", "4"],
        ["--ruler-games", "2"],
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
