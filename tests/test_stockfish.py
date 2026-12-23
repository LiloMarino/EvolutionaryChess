import json
import os
import sys
from pathlib import Path

import chess
import pytest

from evochess.match import play_match
from evochess.players import RandomPlayer, StockfishPlayer
from evochess.training.league import STOCKFISH_NAME, read_elo, read_fixed_elo
from evochess.training.run_dir import RunDir, TrainingSettings
from evochess.training.train import STOCKFISH_ENV, main

STOCKFISH = Path("/usr/games/stockfish")
TINY = [
    "--population", "4", "--games-per-bot", "2", "--hall-games", "0",
    "--max-plies", "10", "--workers", "1", "--ruler-games", "2",
]  # fmt: skip
LEAGUE = ["--league-every", "1", "--league-games", "2"]


@pytest.fixture
def stockfish_path() -> Path:
    """O executável do Stockfish; sem ele instalado, o teste é pulado."""
    if not STOCKFISH.is_file():
        pytest.skip(f"Stockfish não instalado em {STOCKFISH}")
    return STOCKFISH


@pytest.fixture(autouse=True)
def no_stockfish_env(monkeypatch: pytest.MonkeyPatch):
    """A variável de ambiente da máquina não entra nos testes."""
    monkeypatch.delenv(STOCKFISH_ENV, raising=False)


def only_run(out_dir: Path) -> RunDir:
    (root,) = out_dir.iterdir()
    return RunDir(root)


def test_stockfish_player_plays_legal_moves_and_closes_the_engine(stockfish_path: Path):
    with StockfishPlayer(stockfish_path, move_time=0.01) as player:
        assert player.name == "Stockfish 1320"
        board = chess.Board()
        for _ in range(6):
            move = player.choose_move(board)
            assert move in board.legal_moves
            board.push(move)
        player.new_game()
        result = play_match(player, RandomPlayer(seed=1), max_plies=10, seed=2)
        assert result.plies > 0
        pid = player._engine.protocol.transport.get_pid()  # pyright: ignore[reportOptionalMemberAccess]
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    # Fechar de novo não faz nada.
    player.close()


def test_stockfish_player_rejects_an_elo_out_of_the_engine_range(stockfish_path: Path):
    with pytest.raises(ValueError, match="fora do intervalo"):
        StockfishPlayer(stockfish_path, elo=1000)
    with pytest.raises(ValueError, match="fora do intervalo"):
        StockfishPlayer(stockfish_path, elo=5000)


def test_run_with_stockfish_anchors_the_league_at_its_elo(
    stockfish_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    main(
        ["--generations", "2", "--seed", "3", "--out-dir", str(tmp_path), *TINY, *LEAGUE]
        + ["--stockfish", str(stockfish_path), "--stockfish-time", "0.01"]
    )
    run = only_run(tmp_path)
    settings = TrainingSettings.load(run.settings_path)
    assert (settings.stockfish_elo, settings.stockfish_time) == (1320, 0.01)
    assert str(stockfish_path) not in run.settings_path.read_text(encoding="utf-8")
    fixed = read_fixed_elo(run.elo_fixed_csv_path)
    assert [(r.generation, r.player) for r in fixed] == [
        (generation, player)
        for generation in range(2)
        for player in ("random", "material", STOCKFISH_NAME)
    ]
    assert all(r.elo == 1320.0 for r in fixed if r.player == STOCKFISH_NAME)
    assert [generation for generation, _ in read_elo(run.elo_csv_path)] == [0, 1]
    assert run.elo_plot_path.stat().st_size > 0
    out = capsys.readouterr().out
    assert out.count("| fixos: Stockfish 1320 (âncora), RandomPlayer ") == 2


def test_stockfish_with_the_league_off_is_rejected(
    stockfish_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    with pytest.raises(SystemExit):
        main(
            ["--out-dir", str(tmp_path), "--stockfish", str(stockfish_path), "--league-every", "0"]
        )
    # Pela variável de ambiente também é pedir o Stockfish.
    monkeypatch.setenv(STOCKFISH_ENV, str(stockfish_path))
    with pytest.raises(SystemExit):
        main(["--out-dir", str(tmp_path), "--league-every", "0"])
    assert list(tmp_path.iterdir()) == []


def test_stockfish_elo_out_of_range_is_rejected_before_creating_the_run(
    stockfish_path: Path, tmp_path: Path
):
    with pytest.raises(SystemExit):
        main(
            ["--out-dir", str(tmp_path), "--stockfish", str(stockfish_path)]
            + ["--stockfish-elo", "1000"]
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("flags", [["--stockfish-elo", "1500"], ["--stockfish-time", "0.5"]])
def test_stockfish_options_without_stockfish_are_rejected(tmp_path: Path, flags: list[str]):
    with pytest.raises(SystemExit):
        main(["--out-dir", str(tmp_path), *flags])
    assert list(tmp_path.iterdir()) == []


def test_missing_stockfish_executable_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    with pytest.raises(SystemExit):
        main(["--out-dir", str(tmp_path), "--stockfish", str(tmp_path / "nao-existe")])
    # `auto` procura só no PATH.
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SystemExit):
        main(["--out-dir", str(tmp_path), "--stockfish", "auto"])
    assert "não está no PATH" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def league_run(tmp_path: Path) -> RunDir:
    """Execução curta com a liga e sem Stockfish."""
    main(["--generations", "1", "--seed", "3", "--out-dir", str(tmp_path / "runs"), *TINY, *LEAGUE])
    return only_run(tmp_path / "runs")


@pytest.mark.parametrize("flags", [["--stockfish-elo", "1320"], ["--stockfish-time", "0.1"]])
def test_stockfish_options_are_rejected_with_resume(league_run: RunDir, flags: list[str]):
    with pytest.raises(SystemExit):
        main(["--resume", str(league_run.checkpoints_dir / "checkpoint-1"), *flags])


def test_resume_of_a_run_without_stockfish_rejects_the_stockfish_flag(league_run: RunDir):
    with pytest.raises(SystemExit):
        main(
            ["--resume", str(league_run.checkpoints_dir / "checkpoint-1")]
            # Qualquer executável existente: a recusa vem antes de abrir o motor.
            + ["--stockfish", sys.executable]
        )


def test_resume_of_a_run_with_stockfish_needs_the_executable(
    league_run: RunDir, capsys: pytest.CaptureFixture[str]
):
    # A execução passa a ter o Stockfish gravado, como se tivesse sido criada com ele.
    data = json.loads(league_run.settings_path.read_text(encoding="utf-8"))
    data.update(stockfish_elo=1320, stockfish_time=0.01)
    league_run.settings_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--workers", "1", "--resume", str(league_run.checkpoints_dir / "checkpoint-1")])
    err = capsys.readouterr().err
    assert "--stockfish CAMINHO" in err
    assert STOCKFISH_ENV in err


def test_resume_of_a_run_with_stockfish_finds_it_in_the_environment(
    stockfish_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    main(
        ["--generations", "1", "--seed", "3", "--out-dir", str(tmp_path), *TINY, *LEAGUE]
        + ["--stockfish", str(stockfish_path), "--stockfish-elo", "1400"]
        + ["--stockfish-time", "0.01"]
    )
    run = only_run(tmp_path)
    capsys.readouterr()
    monkeypatch.setenv(STOCKFISH_ENV, str(stockfish_path))
    main(
        ["--generations", "1", "--workers", "1"]
        + ["--resume", str(run.checkpoints_dir / "checkpoint-1")]
    )
    assert "| fixos: Stockfish 1400 (âncora)" in capsys.readouterr().out
    stockfish = [r for r in read_fixed_elo(run.elo_fixed_csv_path) if r.player == STOCKFISH_NAME]
    assert [(r.generation, r.elo) for r in stockfish] == [(0, 1400.0), (1, 1400.0)]


def test_settings_without_stockfish_fields_load_without_stockfish(tmp_path: Path):
    path = tmp_path / "training.json"
    path.write_text(
        '{"games_per_bot": 2, "max_plies": 10, "seed": 9, "ruler_games": 2, "league_every": 5}',
        encoding="utf-8",
    )
    settings = TrainingSettings.load(path)
    assert (settings.stockfish_elo, settings.stockfish_time) == (None, None)
