import csv
from pathlib import Path

import chess
import neat
import pytest

from evochess.training import league as league_module
from evochess.training.league import (
    CSV_COLUMNS,
    MATERIAL_NAME,
    RANDOM_NAME,
    STOCKFISH_NAME,
    Anchor,
    FixedPlayer,
    LeagueRow,
    fit_elo,
    format_line,
    latest_fixed_elo,
    league_anchor,
    make_league_schedule,
    member_name,
    read_elo,
    read_fixed_elo,
    read_rows,
    validate_league,
    validate_stockfish,
    write_fixed_elo,
    write_round,
)
from evochess.training.run_dir import (
    ChampionElo,
    RunDir,
    TrainingSettings,
    champion_elo,
    load_champion,
    load_champion_player,
    run_champion_elos,
    save_champion,
    save_champion_elo,
)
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
    # Cada membro joga 3 pares (6 partidas); cada jogador fixo, 6 partidas de 1 cada.
    pairs = [task for task in schedule if task.opponent_generation is not None]
    assert len(pairs) == 3 * 3
    assert sum(task.games for task in pairs) == 3 * 6
    for player in (FixedPlayer.RANDOM, FixedPlayer.MATERIAL):
        games = [task for task in schedule if task.opponent is player]
        assert len(games) == 6
        assert sum(task.games for task in games) == 6
        assert sum(task.champion_is_white for task in games) == 3
    assert not [task for task in schedule if task.opponent is FixedPlayer.STOCKFISH]


def test_schedule_with_stockfish_adds_its_games_with_the_same_openings():
    without = make_league_schedule(5, 3, 6, seed=1, generation=40)
    schedule = make_league_schedule(5, 3, 6, seed=1, generation=40, stockfish=True)
    stockfish = [task for task in schedule if task.opponent is FixedPlayer.STOCKFISH]
    randoms = [task for task in schedule if task.opponent is FixedPlayer.RANDOM]
    assert len(stockfish) == 6
    assert sum(task.champion_is_white for task in stockfish) == 3
    assert [(t.seed, t.champion_is_white) for t in stockfish] == [
        (t.seed, t.champion_is_white) for t in randoms
    ]
    # O resto da rodada não muda com o Stockfish ligado.
    assert [task for task in schedule if task.opponent is not FixedPlayer.STOCKFISH] == without


def test_schedule_takes_every_previous_member_when_there_are_few():
    schedule = make_league_schedule(5, 8, 2, seed=1, generation=10)
    assert {task.opponent_generation for task in schedule} == {0, 5, None}


def test_schedule_of_the_first_round_is_only_against_the_fixed_players():
    schedule = make_league_schedule(5, 8, 6, seed=1, generation=0)
    assert [task.opponent for task in schedule] == [FixedPlayer.RANDOM] * 6 + [
        FixedPlayer.MATERIAL
    ] * 6
    assert {task.opponent_name for task in schedule} == {RANDOM_NAME, MATERIAL_NAME}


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


def test_fit_elo_keeps_the_anchor_at_its_elo_and_moves_the_others():
    rows = [
        row(0, "gen-0000", STOCKFISH_NAME, 10, 2.0),
        row(0, "gen-0000", RANDOM_NAME, 10, 9.0),
        row(0, "gen-0000", MATERIAL_NAME, 10, 6.0),
    ]
    ratings = fit_elo(rows, STOCKFISH_NAME, 1320.0)
    assert ratings[STOCKFISH_NAME] == 1320.0
    assert ratings[RANDOM_NAME] < ratings[MATERIAL_NAME] < ratings["gen-0000"] < 1320
    # Mudar a âncora de lugar só desloca a escala: as diferenças ficam.
    at_zero = fit_elo(rows, STOCKFISH_NAME, 0.0)
    for name, elo in ratings.items():
        assert elo - 1320 == pytest.approx(at_zero[name], abs=1e-3)


def test_league_anchor_is_the_stockfish_when_on_and_the_random_player_otherwise():
    assert league_anchor(None) == Anchor(FixedPlayer.RANDOM, 0.0)
    assert league_anchor(1500) == Anchor(FixedPlayer.STOCKFISH, 1500.0)


@pytest.mark.parametrize(
    ("league_every", "elo", "time"), [(0, 1320, 0.1), (5, 1320, None), (5, None, 0.1), (5, 1320, 0)]
)
def test_validate_stockfish_rejects_invalid_values(
    league_every: int, elo: int | None, time: float | None
):
    with pytest.raises(ValueError):
        validate_stockfish(league_every, elo, time)


def test_validate_stockfish_accepts_no_stockfish_with_the_league_off():
    validate_stockfish(0, None, None)
    validate_stockfish(5, 1320, 0.1)


def test_write_fixed_elo_does_not_duplicate_and_drops_later_rounds(tmp_path: Path):
    path = tmp_path / "elo_fixed.csv"
    write_fixed_elo(path, 0, {RANDOM_NAME: 0.0, MATERIAL_NAME: 50.0, "gen-0000": 10.0})
    write_fixed_elo(path, 5, {RANDOM_NAME: 0.0, MATERIAL_NAME: 60.0})
    rows = write_fixed_elo(path, 5, {RANDOM_NAME: 0.0, MATERIAL_NAME: 70.0})
    assert [(r.generation, r.player, r.elo) for r in rows] == [
        (0, RANDOM_NAME, 0.0),
        (0, MATERIAL_NAME, 50.0),
        (5, RANDOM_NAME, 0.0),
        (5, MATERIAL_NAME, 70.0),
    ]
    assert read_fixed_elo(path) == rows
    assert path.read_text(encoding="utf-8").splitlines()[0] == "generation,player,elo"
    assert latest_fixed_elo(rows) == {FixedPlayer.RANDOM: 0.0, FixedPlayer.MATERIAL: 70.0}


def test_format_line_names_the_anchor_first_and_the_elo_of_the_fixed_players():
    fixed = {FixedPlayer.RANDOM: 412.4, FixedPlayer.MATERIAL: 820.0, FixedPlayer.STOCKFISH: 1320.0}
    assert format_line(10, 900.2, 18, 3, fixed, league_anchor(1320)) == (
        "Liga: campeão da geração 10 com Elo 900 (18 partidas nesta rodada, 3 membros) | "
        "fixos: Stockfish 1320 (âncora), RandomPlayer 412, MaterialPlayer 820"
    )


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
    # Por rodada: um par (1 linha) com cada membro anterior e 2 partidas (2 linhas) contra cada
    # jogador fixo (o aleatório e o material).
    assert [r.generation for r in rows] == [0] * 4 + [1] * 5 + [2] * 6
    assert {r.player_b for r in rows if r.generation == 1} == {
        "gen-0000",
        RANDOM_NAME,
        MATERIAL_NAME,
    }
    assert {r.player_a for r in rows if r.generation == 2} == {member_name(2)}
    assert [generation for generation, _ in read_elo(run.elo_csv_path)] == [0, 1, 2]
    assert run.elo_plot_path.stat().st_size > 0
    # Sem Stockfish, a âncora é o aleatório em 0 e o material tem Elo livre.
    fixed = read_fixed_elo(run.elo_fixed_csv_path)
    assert [(r.generation, r.player) for r in fixed] == [
        (generation, player) for generation in range(3) for player in (RANDOM_NAME, MATERIAL_NAME)
    ]
    assert all(r.elo == 0.0 for r in fixed if r.player == RANDOM_NAME)
    out = capsys.readouterr().out
    assert out.count("Liga: ") == 3
    assert "Liga: campeão da geração 2 com Elo " in out
    assert "3 membros) | fixos: RandomPlayer 0 (âncora), MaterialPlayer " in out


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
    assert not run.elo_fixed_csv_path.exists()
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
        league_every: int,
        league_opponents: int,
        league_games: int,
        seed: int,
        generation: int,
        stockfish: bool = False,
    ):
        seen.append((league_every, league_opponents, league_games))
        return original(league_every, league_opponents, league_games, seed, generation, stockfish)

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
    assert [r.generation for r in rows] == [0] * 4 + [1] * 5 + [2] * 6
    assert [r for r in rows if r.generation == 0] == [r for r in before if r.generation == 0]
    lines = run.league_csv_path.read_text(encoding="utf-8").splitlines()
    assert sum(line.startswith("generation,") for line in lines) == 1
    assert [r.generation for r in read_fixed_elo(run.elo_fixed_csv_path)] == [0, 0, 1, 1, 2, 2]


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


def test_champions_of_the_league_rounds_keep_the_elo_of_their_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    saved: list[Path] = []
    original = league_module.save_champion_elo

    def spy(path: Path, elo: ChampionElo) -> None:
        saved.append(path)
        original(path, elo)

    monkeypatch.setattr(league_module, "save_champion_elo", spy)
    # Com o hall ligado: as gerações 1 a 3 jogam contra campeões antigos já com o Elo gravado, e
    # a rodada 2 da liga joga contra o campeão da geração 0, também com o Elo gravado.
    main(
        ["--generations", "4", "--seed", "3", "--out-dir", str(tmp_path), *TINY]
        + ["--games-per-bot", "4", "--hall-games", "2", "--hall-size", "4"]
        + ["--league-every", "2", "--league-games", "2"]
    )
    run = only_run(tmp_path)
    # Só o campeão que entrou em cada rodada é regravado, uma vez.
    assert saved == [run.champion_path(0), run.champion_path(2)]
    elos = {
        generation: champion_elo(load_champion(run.champion_path(generation)))
        for generation in range(4)
    }
    assert elos[1] is None and elos[3] is None
    anchor = league_anchor(None).label
    assert anchor == "RandomPlayer 0"
    # A última rodada é a do `elo.csv` final.
    assert elos[2] == ChampionElo(dict(read_elo(run.elo_csv_path))[2], anchor)
    # A rodada 0 é refeita com as partidas até ela: o arquivo guarda esse número, não o do
    # `elo.csv` final, que a rodada 2 refez.
    rows = read_rows(run.league_csv_path)
    round_0 = fit_elo([r for r in rows if r.generation == 0], RANDOM_NAME, 0.0)
    assert elos[0] == ChampionElo(round_0[member_name(0)], anchor)
    assert dict(read_elo(run.elo_csv_path))[0] != round_0[member_name(0)]
    assert run_champion_elos(run, range(4)) == {0: elos[0], 2: elos[2]}
    # O campeão com Elo gravado continua jogando.
    player = load_champion_player(run.champion_path(2), seed=1)
    board = chess.Board()
    assert player.choose_move(board) in board.legal_moves


def test_champion_elo_is_none_without_the_recorded_elo(tmp_path: Path):
    genome = neat.DefaultGenome(0)
    assert champion_elo(genome) is None
    path = tmp_path / "gen-0000.pkl"
    save_champion(genome, path)
    save_champion_elo(path, ChampionElo(812.4, "Stockfish 1320"))
    assert champion_elo(load_champion(path)) == ChampionElo(812.4, "Stockfish 1320")


def test_anchor_label_names_the_player_and_its_elo():
    assert league_anchor(1320).label == "Stockfish 1320"
    assert league_anchor(None).label == "RandomPlayer 0"


def champion_with_elo(run: RunDir, generation: int, elo: float) -> None:
    path = run.champion_path(generation)
    save_champion(neat.DefaultGenome(generation), path)
    save_champion_elo(path, ChampionElo(elo, "RandomPlayer 0"))


def save_settings(run: RunDir, league_every: int) -> None:
    TrainingSettings(
        games_per_bot=2, max_plies=10, seed=1, ruler_games=2, league_every=league_every
    ).save(run.settings_path)


def test_run_champion_elos_opens_only_the_league_rounds(tmp_path: Path):
    run = RunDir(tmp_path / "run")
    run.champions_dir.mkdir(parents=True)
    champion_with_elo(run, 0, 100.0)
    champion_with_elo(run, 1, 5.0)
    run.champion_path(2).write_bytes(b"")
    # Sem `training.json`, com ele ilegível ou com a liga desligada, nenhum campeão é aberto.
    assert run_champion_elos(run, [0, 1, 2]) == {}
    run.settings_path.write_text("{}", encoding="utf-8")
    assert run_champion_elos(run, [0, 1, 2]) == {}
    save_settings(run, league_every=0)
    assert run_champion_elos(run, [0, 1, 2]) == {}
    # Com a liga, só as gerações de rodada; arquivo que não carrega fica sem Elo.
    save_settings(run, league_every=2)
    assert run_champion_elos(run, [0, 1, 2]) == {0: ChampionElo(100.0, "RandomPlayer 0")}
