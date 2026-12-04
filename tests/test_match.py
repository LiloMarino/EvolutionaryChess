from pathlib import Path

import chess
import chess.pgn
import pytest

from evochess.cli import main
from evochess.match import (
    MatchResult,
    Termination,
    cutoff_score,
    material_diff,
    play_match,
    save_pgn,
)
from evochess.players import Player, RandomPlayer

# Mate do pastor: as brancas dão mate no 7º ply.
SCHOLARS_MATE = ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"]
# Mate do louco: as pretas dão mate no 4º ply.
FOOLS_MATE = ["f2f3", "e7e5", "g2g4", "d8h4"]
# Afogamento em 19 plies, as pretas ficam sem lance legal.
STALEMATE_IN_19 = [
    "e2e3", "a7a5", "d1h5", "a8a6", "h5a5", "h7h5", "h2h4", "a6h6", "a5c7", "f7f6",
    "c7d7", "e8f7", "d7b7", "d8d3", "b7b8", "d3h7", "b8c8", "f7g6", "c8e6",
]  # fmt: skip
KNIGHT_SHUFFLE = ["g1f3", "g8f6", "f3g1", "f6g8"]


class ScriptedPlayer(Player):
    def __init__(self, uci_moves: list[str], name: str = "Scripted") -> None:
        self.name = name
        self._moves = iter(uci_moves)

    def choose_move(self, board: chess.Board) -> chess.Move:
        return chess.Move.from_uci(next(self._moves))


def play_script(moves: list[str], max_plies: int | None = 200) -> MatchResult:
    white = ScriptedPlayer(moves[0::2], name="White")
    black = ScriptedPlayer(moves[1::2], name="Black")
    return play_match(white, black, max_plies=max_plies, opening_plies=0)


def test_cutoff_score() -> None:
    assert cutoff_score(0) == 0.5
    assert cutoff_score(3) == pytest.approx(0.5308, abs=1e-4)
    assert cutoff_score(50) == 0.9
    assert cutoff_score(-50) == 0.1


def test_material_diff_initial_position() -> None:
    assert material_diff(chess.Board()) == 0


def test_material_diff_extra_queen() -> None:
    board = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert material_diff(board) == 9
    assert material_diff(chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")) == 9


def test_checkmate_by_white() -> None:
    result = play_script(SCHOLARS_MATE)
    assert result.termination is Termination.CHECKMATE
    assert result.plies == 7
    assert (result.white_score, result.black_score) == (1.0, 0.0)
    assert result.game.headers["Result"] == "1-0"


def test_checkmate_by_black() -> None:
    result = play_script(FOOLS_MATE)
    assert result.termination is Termination.CHECKMATE
    assert (result.white_score, result.black_score) == (0.0, 1.0)
    assert result.game.headers["Result"] == "0-1"


def test_checkmate_on_last_allowed_ply_counts_as_checkmate() -> None:
    result = play_script(FOOLS_MATE, max_plies=4)
    assert result.termination is Termination.CHECKMATE


def test_no_ply_limit_ends_only_by_the_rules() -> None:
    result = play_script(SCHOLARS_MATE, max_plies=None)
    assert result.termination is Termination.CHECKMATE
    assert result.plies == 7
    assert result.game.headers["Result"] == "1-0"
    assert "Termination" not in result.game.headers


def test_random_match_without_limit_ends_by_a_rule() -> None:
    result = play_match(RandomPlayer(seed=1), RandomPlayer(seed=2), max_plies=None, seed=3)
    assert result.termination is not Termination.PLY_LIMIT
    assert result.game.headers["Result"] != "*"


def test_stalemate_is_a_draw() -> None:
    result = play_script(STALEMATE_IN_19)
    assert result.termination is Termination.STALEMATE
    assert (result.white_score, result.black_score) == (0.5, 0.5)
    assert result.game.headers["Result"] == "1/2-1/2"


def test_insufficient_material_after_capture() -> None:
    board = chess.Board("4k3/8/8/8/8/8/4n3/4K3 b - - 0 1")
    black = ScriptedPlayer(["e2c1"])
    white = ScriptedPlayer([])
    result = play_match(white, black, opening_plies=0, board=board)
    assert result.termination is Termination.INSUFFICIENT_MATERIAL
    assert (result.white_score, result.black_score) == (0.5, 0.5)


def test_threefold_repetition_is_a_draw() -> None:
    result = play_script(KNIGHT_SHUFFLE * 2)
    assert result.termination is Termination.THREEFOLD_REPETITION
    assert result.plies == 8
    assert result.game.headers["Result"] == "1/2-1/2"


def test_fifty_moves_rule_is_a_draw() -> None:
    board = chess.Board("4k3/8/8/8/8/8/R7/4K3 w - - 98 80")
    white = ScriptedPlayer(["a2a3"])
    black = ScriptedPlayer(["e8d8"])
    result = play_match(white, black, opening_plies=0, board=board)
    assert result.termination is Termination.FIFTY_MOVES
    assert result.plies == 2
    assert (result.white_score, result.black_score) == (0.5, 0.5)


def test_ply_limit_cuts_the_match() -> None:
    result = play_match(RandomPlayer(seed=1), RandomPlayer(seed=2), max_plies=6, seed=3)
    assert result.termination is Termination.PLY_LIMIT
    assert result.plies == 6
    assert result.white_score + result.black_score == pytest.approx(1.0)
    assert result.white_score == pytest.approx(cutoff_score(result.material_diff))
    assert result.game.headers["Result"] == "*"
    assert result.game.headers["Termination"] == "unterminated"
    assert "Cortada no limite de 6 plies" in result.game.end().comment


def test_opening_can_end_the_match() -> None:
    # Uma jogada antes do mate do louco: o sorteio da abertura acerta Dh4 em alguma semente.
    start = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq g3 0 2")
    results = [
        play_match(RandomPlayer(), RandomPlayer(), opening_plies=1, seed=seed, board=start)
        for seed in range(200)
    ]
    assert any(r.termination is Termination.CHECKMATE and r.plies == 1 for r in results)


def test_opening_end_is_marked_in_the_pgn() -> None:
    result = play_match(RandomPlayer(seed=1), RandomPlayer(seed=2), max_plies=10, seed=5)
    node = result.game
    for _ in range(4):
        node = node.variations[0]
    assert node.comment == "fim da abertura sorteada"


def test_same_seeds_reproduce_the_match() -> None:
    def run() -> MatchResult:
        return play_match(RandomPlayer(seed=1), RandomPlayer(seed=2), max_plies=60, seed=9)

    first, second = run(), run()
    assert str(first.game) == str(second.game)
    assert first.termination is second.termination


def test_random_match_pgn_round_trip(tmp_path: Path) -> None:
    result = play_match(
        RandomPlayer(seed=4, name="Alpha"), RandomPlayer(seed=5, name="Beta"), seed=6
    )
    path = tmp_path / "nested" / "match.pgn"
    save_pgn(result, path)

    with path.open(encoding="utf-8") as file:
        game = chess.pgn.read_game(file)
    assert game is not None
    assert game.headers["White"] == "Alpha"
    assert game.headers["Black"] == "Beta"
    assert game.headers["Event"] == "evochess match"
    assert game.headers["Result"] == result.game.headers["Result"]
    assert len(list(game.mainline_moves())) == result.plies


def test_cli_writes_a_pgn(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--seed", "7", "--max-plies", "30", "--out-dir", str(tmp_path)])
    assert len(list(tmp_path.glob("*.pgn"))) == 1
    assert "PGN salvo em" in capsys.readouterr().out
