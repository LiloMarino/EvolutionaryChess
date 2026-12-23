import re
from pathlib import Path

import pytest

from evochess.match import play_match
from evochess.players import RandomPlayer
from evochess.training import train as train_module
from evochess.training.neat_setup import TrainingPhase, load_neat_config, open_phase
from evochess.training.run_dir import (
    RunDir,
    TrainingSettings,
    load_champion,
    load_champion_player,
    load_phases,
)
from evochess.training.train import GENERATION_COLUMNS, main, read_generations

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


def test_generations_csv_has_one_row_per_generation(trained: RunDir):
    header = trained.generations_csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == GENERATION_COLUMNS
    rows = read_generations(trained.generations_csv_path)
    assert [row.generation for row in rows] == [0, 1]
    for row in rows:
        champion = load_champion(trained.champion_path(row.generation))
        assert row.best_fitness == champion.fitness
        assert 0 <= row.mean_fitness <= row.best_fitness
        assert row.species >= 1
        # Os nós do genoma não incluem as 64 entradas; a saída conta.
        assert row.champion_nodes == len(champion.nodes) >= 1
        assert row.champion_connections == sum(c.enabled for c in champion.connections.values())
        assert row.seconds > 0


def test_resume_rewrites_generations_csv_without_duplicates(tmp_path: Path):
    main(["--generations", "3", "--seed", "3", "--out-dir", str(tmp_path), *TINY])
    run = only_run(tmp_path)
    before = read_generations(run.generations_csv_path)
    # O checkpoint-1 retoma na geração 1: as linhas 1 e 2 saem e a 1 é gravada de novo.
    main(
        [
            "--generations",
            "1",
            "--workers",
            "1",
            "--resume",
            str(run.checkpoints_dir / "checkpoint-1"),
        ]
    )
    rows = read_generations(run.generations_csv_path)
    assert [row.generation for row in rows] == [0, 1]
    assert rows[0] == before[0]
    lines = run.generations_csv_path.read_text(encoding="utf-8").splitlines()
    assert sum(line.startswith("generation,") for line in lines) == 1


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


def test_preset_and_set_reach_the_config_of_the_population(tmp_path: Path):
    settings = TrainingSettings(2, 10, 3, 2)
    run = train_module.create_run(tmp_path, 4, settings, "explore", {"conn_add_prob": "0.6"})
    population = train_module.train(run, generations=1, workers=1)
    genome_config = population.config.genome_config
    assert (genome_config.node_add_prob, genome_config.conn_add_prob) == (0.4, 0.6)
    # A base da pasta continua sem preset.
    assert load_neat_config(run.config_path).genome_config.node_add_prob == 0.2
    (phase,) = load_phases(run.phases_path)
    assert (phase.start_generation, phase.preset) == (0, "explore")
    assert dict(phase.overrides) == {"conn_add_prob": "0.6"}


@pytest.mark.parametrize(
    "flags",
    [
        ["--set", "pop_size=8"],
        ["--set", "num_inputs=10"],
        ["--set", "num_outputs=2"],
        ["--set", "nao_existe=1"],
        ["--set", "sem-igual"],
        ["--set", "=1"],
        ["--set", "node_add_prob=muito"],
        ["--new-phase"],
    ],
)
def test_invalid_phase_flags_are_rejected_before_creating_the_run(tmp_path: Path, flags: list[str]):
    with pytest.raises(SystemExit):
        main(["--out-dir", str(tmp_path), *flags])
    assert list(tmp_path.iterdir()) == []


def test_resume_with_another_preset_needs_a_new_phase(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    main(
        ["--generations", "1", "--seed", "3", "--out-dir", str(tmp_path), *TINY]
        + ["--preset", "explore"]
    )
    run = only_run(tmp_path)
    checkpoint = str(run.checkpoints_dir / "checkpoint-1")
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["--generations", "1", "--workers", "1", "--resume", checkpoint, "--preset", "refine"])
    assert "gravado 'explore', pedido 'refine'" in capsys.readouterr().err
    assert not run.champion_path(1).exists()
    main(["--generations", "1", "--workers", "1", "--resume", checkpoint, "--preset", "explore"])
    assert run.champion_path(1).exists()
    assert len(load_phases(run.phases_path)) == 1


def test_new_phase_opens_at_the_checkpoint_generation_and_training_goes_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    main(
        ["--generations", "2", "--seed", "3", "--out-dir", str(tmp_path), *TINY]
        + ["--preset", "explore", "--set", "node_delete_prob=0.15"]
    )
    run = only_run(tmp_path)
    checkpoint = str(run.checkpoints_dir / "checkpoint-2")
    capsys.readouterr()
    main(
        ["--generations", "1", "--workers", "1", "--resume", checkpoint]
        + ["--new-phase", "--preset", "refine"]
    )
    assert "fase desde a geração 2, preset refine)" in capsys.readouterr().out
    first, second = load_phases(run.phases_path)
    assert (first.start_generation, first.preset) == (0, "explore")
    assert (second.start_generation, second.preset, second.overrides) == (2, "refine", ())
    assert dict(second.preset_values)["max_stagnation"] == "50"
    assert run.champion_path(2).exists()
    # A fase nova vira a atual: retomar sem pedir nada a herda.
    main(
        [
            "--generations",
            "1",
            "--workers",
            "1",
            "--resume",
            str(run.checkpoints_dir / "checkpoint-3"),
        ]
    )
    assert run.champion_path(3).exists()
    assert len(load_phases(run.phases_path)) == 2
    # Um checkpoint de antes da fase atual só retoma abrindo outra fase, que substitui as
    # fases das gerações que serão jogadas de novo.
    older = str(run.checkpoints_dir / "checkpoint-1")
    with pytest.raises(SystemExit):
        main(["--generations", "1", "--workers", "1", "--resume", older])
    main(["--generations", "1", "--workers", "1", "--resume", older, "--new-phase"])
    assert [phase.start_generation for phase in load_phases(run.phases_path)] == [0, 1]


def test_new_phase_config_goes_to_the_restored_population(tmp_path: Path):
    settings = TrainingSettings(2, 10, 3, 2)
    run = train_module.create_run(tmp_path, 4, settings)
    train_module.train(run, generations=1, workers=1)
    phase = open_phase(0, "refine", {}, run.config_path)
    population = train_module.train(
        run, 1, 1, resume_from=run.checkpoints_dir / "checkpoint-1", new_phase=phase
    )
    assert population.config.genome_config.node_add_prob == 0.02
    assert population.config.stagnation_config.max_stagnation == 50  # pyright: ignore[reportAttributeAccessIssue]


def test_run_without_phases_file_resumes_as_a_single_phase(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    main(["--generations", "1", "--seed", "3", "--out-dir", str(tmp_path), *TINY])
    run = only_run(tmp_path)
    run.phases_path.unlink()
    capsys.readouterr()
    main(
        [
            "--generations",
            "1",
            "--workers",
            "1",
            "--resume",
            str(run.checkpoints_dir / "checkpoint-1"),
        ]
    )
    assert "fase desde a geração 0, sem preset)" in capsys.readouterr().out
    assert run.champion_path(1).exists()
    assert not run.phases_path.exists()
    assert load_phases(run.phases_path) == [TrainingPhase()]
