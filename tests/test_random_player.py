import chess
import pytest

from evochess.players import Player, RandomPlayer

PLIES = 40


def play_moves(player: Player, plies: int = PLIES) -> list[chess.Move]:
    board = chess.Board()
    moves: list[chess.Move] = []
    for _ in range(plies):
        if board.is_game_over():
            break
        move = player.choose_move(board)
        moves.append(move)
        board.push(move)
    return moves


def test_player_is_abstract() -> None:
    with pytest.raises(TypeError):
        Player()  # type: ignore[abstract]


def test_move_is_always_legal() -> None:
    player = RandomPlayer(seed=1)
    board = chess.Board()
    for _ in range(PLIES):
        if board.is_game_over():
            break
        move = player.choose_move(board)
        assert move in board.legal_moves
        board.push(move)


def test_same_seed_gives_same_moves() -> None:
    assert play_moves(RandomPlayer(seed=7)) == play_moves(RandomPlayer(seed=7))


def test_different_seeds_diverge() -> None:
    assert play_moves(RandomPlayer(seed=1)) != play_moves(RandomPlayer(seed=2))


def test_default_name() -> None:
    assert RandomPlayer().name == "RandomPlayer"


def test_custom_name() -> None:
    assert RandomPlayer(name="Sorteador").name == "Sorteador"


def test_choose_move_does_not_change_board() -> None:
    board = chess.Board()
    board.push_san("e4")
    fen_before = board.fen()
    RandomPlayer(seed=3).choose_move(board)
    assert board.fen() == fen_before
