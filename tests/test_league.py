import csv
from pathlib import Path

import pytest

from evochess.training import league as league_module
from evochess.training.league import (
    CSV_COLUMNS,
    RANDOM_NAME,
    LeagueRow,
    fit_elo,
    format_line,
    make_league_schedule,
    member_name,
    read_elo,
    read_rows,
    validate_league,
    write_round,
)
from evochess.training.run_dir import RunDir, TrainingSettings
from evochess.training.train import main

TINY = [
    "--population", "4", "--games-per-bot", "2", "--hall-games", "0",
    "--max-plies", "10", "--workers", "1", "--ruler-games", "2",
]  # fmt: skip


def row(generation: int, a: str, b: str, games: int, score_a: float) -> LeagueRow:
    return LeagueRow(generation, a, b, games, score_a)


def test_fit_elo_gives_about_200_for_76_percent_against_the_anchor():
    # A partida fictícia empatada puxa pouco o ajuste quando há muitas partidas.
    ratings = fit_elo([row(0, "gen-0000", RANDOM_NAME, 1000, 760.0)])
    assert ratings[RANDOM_NAME] == 0.0
    assert ratings["gen-0000"] == pytest.approx(200, abs=2)


def test_fit_elo_is_zero_at_50_percent():
    ratings = fit_elo([row(0, "gen-0000", RANDOM_NAME, 20, 10.0)])
    assert ratings["gen-0000"] == pytest.approx(0, abs=1e-6)


def test_fit_elo_is_finite_at_100_percent_and_keeps_the_anchor_at_zero():
    ratings = fit_elo([row(0, "gen-0000", RANDOM_NAME, 6, 6.0)])
    assert 0 < ratings["gen-0000"] < 1000
    assert ratings[RANDOM_NAME] == 0.0


def test_fit_elo_is_negative_below_50_percent():
    assert fit_elo([row(0, "gen-0000", RANDOM_NAME, 100, 30.0)])["gen-0000"] < 0


def test_fit_elo_orders_a_chain_of_three_players():
    rows = [
        row(0, "gen-0000", RANDOM_NAME, 100, 70.0),
        row(5, "gen-0005", "gen-0000", 100, 70.0),
        row(5, "gen-0005", RANDOM_NAME, 100, 90.0),
    ]
    ratings = fit_elo(rows)
    assert ratings[RANDOM_NAME] < ratings["gen-0000"] < ratings["gen-0005"]


def test_fit_elo_joins_the_two_directions_of_the_same_pair():
    # A vence 3 de 4 como `player_a`; B joga como `player_a` e perde 1 de 4: o mesmo placar.
    one_way = fit_elo([row(0, "a", RANDOM_NAME, 4, 3.0), row(0, "a", RANDOM_NAME, 4, 3.0)])
    both_ways = fit_elo([row(0, "a", RANDOM_NAME, 4, 3.0), row(0, RANDOM_NAME, "a", 4, 1.0)])
    assert both_ways["a"] == pytest.approx(one_way["a"])


def test_fit_elo_uses_fractional_scores():
    low = fit_elo([row(0, "a", RANDOM_NAME, 10, 5.4)])["a"]
    high = fit_elo([row(0, "a", RANDOM_NAME, 10, 5.6)])["a"]
    assert 0 < low < high


def test_schedule_is_reproducible_by_seed_and_generation():
    args = (5, 3, 6)
    schedule = make_league_schedule(*args, seed=7, generation=20)
    assert schedule == make_league_schedule(*args, seed=7, generation=20)
    assert schedule != make_league_schedule(*args, seed=7, generation=25)
    assert schedule != make_league_schedule(*args, seed=8, generation=20)


def test_schedule_draws_up_to_league_opponents_from_the_previous_members():
    schedule = make_league_schedule(5, 3, 6, seed=1, generation=40)
    opponents = {task.opponent_generation for task in schedule} - {None}
    assert len(opponents) == 3
    assert opponents <= set(range(0, 40, 5))
    # Cada membro joga 3 pares (6 partidas); o RandomPlayer, 6 partidas de 1 cada.
    pairs = [task for task in schedule if task.opponent_generation is not None]
    randoms = [task for task in schedule if task.opponent_generation is None]
    assert len(pairs) == 3 * 3
    assert sum(task.games for task in pairs) == 3 * 6
    assert len(randoms) == 6
    assert sum(task.champion_is_white for task in randoms) == 3


def test_schedule_takes_every_previous_member_when_there_are_few():
    schedule = make_league_schedule(5, 8, 2, seed=1, generation=10)
    assert {task.opponent_generation for task in schedule} == {0, 5, None}


def test_schedule_of_the_first_round_is_only_against_the_random_player():
    schedule = make_league_schedule(5, 8, 6, seed=1, generation=0)
    assert [task.opponent_generation for task in schedule] == [None] * 6


@pytest.mark.parametrize("args", [(-1, 8, 6), (5, 0, 6), (5, 8, 3), (5, 8, 0)])
def test_validate_league_rejects_invalid_values(args: tuple[int, int, int]):
    with pytest.raises(ValueError):
        validate_league(*args)


def test_validate_league_accepts_league_off():
    validate_league(0, 8, 6)


def test_write_round_does_not_duplicate_and_drops_later_rounds(tmp_path: Path):
    path = tmp_path / "league.csv"
    write_round(path, 0, [row(0, "gen-0000", RANDOM_NAME, 1, 1.0)])
    write_round(path, 5, [row(5, "gen-0005", RANDOM_NAME, 1, 0.5)])
    write_round(path, 10, [row(10, "gen-0010", RANDOM_NAME, 1, 0.0)])

    # Refazer a rodada 5: a 5 antiga e a 10 saem, a 0 fica.
    rows = write_round(path, 5, [row(5, "gen-0005", RANDOM_NAME, 1, 0.9)])
    assert [(r.generation, r.score_a) for r in rows] == [(0, 1.0), (5, 0.9)]
    assert read_rows(path) == rows
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == CSV_COLUMNS
    assert len(lines) == 3


def test_format_line_uses_commas_and_counts_members():
    assert format_line(10, 153.4, 12, 3) == (
        "Liga: campeão da geração 10 com Elo 153 (12 partidas nesta rodada, 3 membros)"
    )
    assert format_line(0, -0.2, 6, 1) == (
        "Liga: campeão da geração 0 com Elo 0 (6 partidas nesta rodada, 1 membro)"
    )


def only_run(out_dir: Path) -> RunDir:
    (root,) = out_dir.iterdir()
    return RunDir(root)


def test_run_with_the_league_on_writes_league_csv_elo_csv_and_plot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    main(
        ["--generations", "3", "--seed", "3", "--out-dir", str(tmp_path), *TINY]
        + ["--league-every", "1", "--league-opponents", "2", "--league-games", "2"]
    )
    run = only_run(tmp_path)
    rows = read_rows(run.league_csv_path)
    # Por rodada: um par (1 linha) com cada membro anterior e 2 partidas (2 linhas) contra o Random.
    assert [r.generation for r in rows] == [0, 0, 1, 1, 1, 2, 2, 2, 2]
    assert {r.player_b for r in rows if r.generation == 1} == {"gen-0000", RANDOM_NAME}
    assert {r.player_a for r in rows if r.generation == 2} == {member_name(2)}
    assert [generation for generation, _ in read_elo(run.elo_csv_path)] == [0, 1, 2]
    assert run.elo_plot_path.stat().st_size > 0
    out = capsys.readouterr().out
    assert out.count("Liga: ") == 3
    assert "Liga: campeão da geração 2 com Elo " in out
    assert "3 membros)" in out


def test_league_runs_only_on_generations_multiple_of_league_every(tmp_path: Path):
    main(
        ["--generations", "4", "--seed", "3", "--out-dir", str(tmp_path), *TINY]
        + ["--league-every", "2", "--league-games", "2"]
    )
    rows = read_rows(only_run(tmp_path).league_csv_path)
    assert sorted({r.generation for r in rows}) == [0, 2]


def test_league_off_creates_no_league_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    main(
        ["--generations", "1", "--seed", "3", "--out-dir", str(tmp_path), *TINY]
        + ["--league-every", "0"]
    )
    run = only_run(tmp_path)
    assert not run.league_csv_path.exists()
    assert not run.elo_csv_path.exists()
    assert not run.elo_plot_path.exists()
    assert "Liga: " not in capsys.readouterr().out


def test_resume_redoes_the_rounds_from_the_checkpoint_without_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    main(
        ["--generations", "2", "--seed", "3", "--out-dir", str(tmp_path), *TINY]
        + ["--league-every", "1", "--league-games", "2"]
    )
    run = only_run(tmp_path)
    before = read_rows(run.league_csv_path)

    seen: list[tuple[int, int, int]] = []
    original = league_module.make_league_schedule

    def spy(
        league_every: int, league_opponents: int, league_games: int, seed: int, generation: int
    ):
        seen.append((league_every, league_opponents, league_games))
        return original(league_every, league_opponents, league_games, seed, generation)

    monkeypatch.setattr(league_module, "make_league_schedule", spy)
    # O checkpoint-1 já tinha a rodada 0; retomar refaz as rodadas 1 e 2.
    main(
        [
            "--generations",
            "2",
            "--workers",
            "1",
            "--resume",
            str(run.checkpoints_dir / "checkpoint-1"),
        ]
    )

    rows = read_rows(run.league_csv_path)
    assert seen == [(1, 8, 2)] * 2
    assert [r.generation for r in rows] == [0, 0, 1, 1, 1, 2, 2, 2, 2]
    assert [r for r in rows if r.generation == 0] == [r for r in before if r.generation == 0]
    lines = run.league_csv_path.read_text(encoding="utf-8").splitlines()
    assert sum(line.startswith("generation,") for line in lines) == 1


def test_elo_csv_lists_members_by_generation(tmp_path: Path):
    main(
        ["--generations", "2", "--seed", "3", "--out-dir", str(tmp_path), *TINY]
        + ["--league-every", "1", "--league-games", "2"]
    )
    with only_run(tmp_path).elo_csv_path.open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    assert [record["generation"] for record in records] == ["0", "1"]


def test_settings_without_league_fields_load_with_the_league_off(tmp_path: Path):
    path = tmp_path / "training.json"
    path.write_text(
        '{"games_per_bot": 2, "max_plies": 10, "seed": 9, "ruler_games": 2}', encoding="utf-8"
    )
    settings = TrainingSettings.load(path)
    assert settings.league_every == 0
    validate_league(settings.league_every, settings.league_opponents, settings.league_games)


def test_new_run_saves_the_league_defaults(tmp_path: Path):
    main(
        [
            "--generations",
            "1",
            "--seed",
            "3",
            "--out-dir",
            str(tmp_path),
            *TINY,
            "--league-games",
            "2",
        ]
    )
    settings = TrainingSettings.load(only_run(tmp_path).settings_path)
    assert (settings.league_every, settings.league_opponents) == (5, 8)


@pytest.mark.parametrize(
    "flags",
    [
        ["--league-every", "-1"],
        ["--league-opponents", "0"],
        ["--league-games", "3"],
        ["--league-games", "0"],
    ],
)
def test_invalid_league_flags_are_rejected(tmp_path: Path, flags: list[str]):
    with pytest.raises(SystemExit):
        main(["--out-dir", str(tmp_path), *flags])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "flag",
    [["--league-every", "5"], ["--league-opponents", "8"], ["--league-games", "6"]],
)
def test_league_flags_are_rejected_with_resume(tmp_path: Path, flag: list[str]):
    main(["--generations", "1", "--seed", "3", "--out-dir", str(tmp_path), *TINY])
    checkpoint = only_run(tmp_path).checkpoints_dir / "checkpoint-1"
    with pytest.raises(SystemExit):
        main(["--resume", str(checkpoint), *flag])
