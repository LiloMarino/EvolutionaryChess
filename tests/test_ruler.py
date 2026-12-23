import csv
from pathlib import Path

import chess.pgn
import pytest

from evochess.match import MatchResult, Termination
from evochess.training import ruler as ruler_module
from evochess.training.ruler import (
    CSV_COLUMNS,
    RulerGame,
    RulerRow,
    aggregate,
    append_row,
    format_line,
    make_ruler_schedule,
    read_rows,
)
from evochess.training.run_dir import RunDir, TrainingSettings
from evochess.training.train import main

TINY = [
    "--population", "4", "--games-per-bot", "2", "--hall-games", "0",
    "--max-plies", "10", "--workers", "1",
]  # fmt: skip


def match(termination: Termination, white_score: float, material_diff: int = 0) -> MatchResult:
    return MatchResult(
        termination=termination,
        plies=10,
        material_diff=material_diff,
        white_score=white_score,
        black_score=1.0 - white_score,
        game=chess.pgn.Game(),
    )


def game(result: MatchResult, champion_is_white: bool) -> RulerGame:
    return RulerGame.from_match(result, champion_is_white)


def test_aggregate_counts_mates_draws_and_cutoffs_from_the_champion_point_of_view():
    games = [
        # Mate dado: pelo campeão de brancas e pelo campeão de pretas.
        game(match(Termination.CHECKMATE, 1.0), champion_is_white=True),
        game(match(Termination.CHECKMATE, 0.0), champion_is_white=False),
        # Mate levado.
        game(match(Termination.CHECKMATE, 0.0), champion_is_white=True),
        # Empate pelas regras.
        game(match(Termination.STALEMATE, 0.5), champion_is_white=False),
        # Cortada: campeão de brancas à frente (+3), de pretas à frente (brancas -3),
        # igual, e atrás de cada cor.
        game(match(Termination.PLY_LIMIT, 0.54, 3), champion_is_white=True),
        game(match(Termination.PLY_LIMIT, 0.46, -3), champion_is_white=False),
        game(match(Termination.PLY_LIMIT, 0.5, 0), champion_is_white=True),
        game(match(Termination.PLY_LIMIT, 0.54, 3), champion_is_white=False),
        game(match(Termination.PLY_LIMIT, 0.46, -3), champion_is_white=True),
    ]
    row = aggregate(7, games)
    assert (row.generation, row.games) == (7, 9)
    assert (row.wins, row.draws, row.losses) == (2, 6, 1)
    assert (row.cutoff_ahead, row.cutoff_even, row.cutoff_behind) == (2, 1, 2)
    assert row.points == 5.0
    assert row.points_pct == pytest.approx(100 * 5 / 9)
    # Notas do lado do campeão: 1, 1, 0, 0.5, 0.54, 0.54, 0.5, 0.46, 0.46.
    assert row.avg_score_d5 == pytest.approx(5.0 / 9)


def test_format_line_shows_points_out_of_sample_size():
    games = [game(match(Termination.CHECKMATE, 1.0), True)] * 3 + [
        game(match(Termination.STALEMATE, 0.5), True)
    ]
    assert format_line(aggregate(0, games)) == (
        "Régua: 3,5 de 4 pontos (88%) — 3 V, 1 E, 0 D; nota média 0,88"
    )


def test_format_line_adds_the_ruler_against_material():
    random_games = [game(match(Termination.CHECKMATE, 1.0), True)] * 2
    material_games = [game(match(Termination.STALEMATE, 0.5), True)] * 2
    assert format_line(aggregate(0, random_games), aggregate(0, material_games)) == (
        "Régua: 2 de 2 pontos (100%) — 2 V, 0 E, 0 D; nota média 1,00 | "
        "contra material: 1 de 2 pontos (50%) — 0 V, 2 E, 0 D; nota média 0,50"
    )


def test_schedule_has_n_games_half_of_each_color_and_is_reproducible():
    schedule = make_ruler_schedule(20, seed=5, generation=3)
    assert len(schedule) == 20
    assert sum(spec.champion_is_white for spec in schedule) == 10
    assert schedule == make_ruler_schedule(20, seed=5, generation=3)
    assert schedule != make_ruler_schedule(20, seed=5, generation=4)
    assert schedule != make_ruler_schedule(20, seed=6, generation=3)


@pytest.mark.parametrize("ruler_games", [0, 3, 21])
def test_schedule_rejects_odd_or_too_small_counts(ruler_games: int):
    with pytest.raises(ValueError):
        make_ruler_schedule(ruler_games, seed=0, generation=0)


def test_odd_ruler_games_is_rejected_by_the_cli(tmp_path: Path):
    with pytest.raises(SystemExit):
        main(["--ruler-games", "3", "--out-dir", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []


def only_run(out_dir: Path) -> RunDir:
    (root,) = out_dir.iterdir()
    return RunDir(root)


def csv_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def test_run_writes_one_csv_row_and_one_plot_for_all_generations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    main(
        [
            "--generations",
            "2",
            "--seed",
            "3",
            "--out-dir",
            str(tmp_path),
            *TINY,
            "--ruler-games",
            "4",
        ]
    )
    run = only_run(tmp_path)
    lines = csv_lines(run.ruler_csv_path)
    assert lines[0].split(",") == CSV_COLUMNS
    assert len(lines) == 3
    with run.ruler_csv_path.open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    assert [record["generation"] for record in records] == ["0", "1"]
    assert all(record["games"] == "4" for record in records)
    assert run.ruler_plot_path.stat().st_size > 0
    out = capsys.readouterr().out
    assert out.count("Régua: ") == 2
    assert out.count(" | contra material: ") == 2

    material_lines = csv_lines(run.ruler_material_csv_path)
    assert material_lines[0].split(",") == CSV_COLUMNS
    assert [row.generation for row in read_rows(run.ruler_material_csv_path)] == [0, 1]
    assert all(row.games == 4 for row in read_rows(run.ruler_material_csv_path))
    assert run.ruler_material_plot_path.stat().st_size > 0


# `ruler.csv` dessa execução gravado antes de a régua ganhar o MaterialPlayer: o RandomPlayer
# continua com a mesma seed, então a régua contra ele não muda.
RULER_CSV_BEFORE_MATERIAL = [
    "0,4,0,4,0,0,1,3,2.0,50.0,0.49230769230769234",
    "1,4,0,4,0,2,2,0,2.0,50.0,0.5076923076923077",
]


def test_ruler_against_the_random_player_is_unchanged(tmp_path: Path):
    main(
        ["--generations", "2", "--seed", "3", "--out-dir", str(tmp_path), *TINY]
        + ["--ruler-games", "4"]
    )
    assert csv_lines(only_run(tmp_path).ruler_csv_path)[1:] == RULER_CSV_BEFORE_MATERIAL


def test_resume_appends_to_the_csv_and_keeps_the_saved_ruler_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    main(
        [
            "--generations",
            "2",
            "--seed",
            "3",
            "--out-dir",
            str(tmp_path),
            *TINY,
            "--ruler-games",
            "2",
        ]
    )
    run = only_run(tmp_path)
    assert TrainingSettings.load(run.settings_path).ruler_games == 2

    seen: list[int] = []
    original = ruler_module.make_ruler_schedule

    def spy(ruler_games: int, seed: int, generation: int):
        seen.append(ruler_games)
        return original(ruler_games, seed, generation)

    monkeypatch.setattr(ruler_module, "make_ruler_schedule", spy)
    checkpoint = run.checkpoints_dir / "checkpoint-2"
    main(["--generations", "1", "--workers", "1", "--resume", str(checkpoint)])

    for csv_path in [run.ruler_csv_path, run.ruler_material_csv_path]:
        lines = csv_lines(csv_path)
        assert len(lines) == 4
        assert sum(line.startswith("generation,") for line in lines) == 1
        assert [line.split(",")[0] for line in lines[1:]] == ["0", "1", "2"]
    assert seen == [2]
    assert run.ruler_plot_path.stat().st_size > 0
    assert run.ruler_material_plot_path.stat().st_size > 0


def _row(generation: int, points_pct: float) -> RulerRow:
    return RulerRow(generation, 2, 1, 1, 0, 0, 1, 0, 1.5, points_pct, 0.6)


def test_rewriting_a_generation_replaces_it_and_drops_the_later_ones(tmp_path: Path):
    path = tmp_path / "ruler.csv"
    for generation in range(3):
        append_row(_row(generation, 50.0), path)
    # Retomar do checkpoint da geração 1 joga de novo as gerações 1 e 2.
    append_row(_row(1, 75.0), path)
    rows = read_rows(path)
    assert [row.generation for row in rows] == [0, 1]
    assert rows[1].points_pct == 75.0
    assert path.read_text(encoding="utf-8").count("generation") == 1
