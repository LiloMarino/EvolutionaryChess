from collections.abc import Sequence

import chess

from evochess.match import play_match
from evochess.players import NetworkPlayer, Player, RandomPlayer
from evochess.players.network_player import encode_board

# Uma peça de cada tipo das brancas (a2, b1, c1, d1, e1, f1) e o rei preto em h8.
ONE_OF_EACH = "7k/8/8/8/8/8/P7/1NBRQK2 w - - 0 1"


class TargetNetwork:
    """Nota 1 para a entrada igual ao alvo e 0 para as demais."""

    def __init__(self, target: list[float]) -> None:
        self._target = target

    def activate(self, inputs: Sequence[float]) -> Sequence[float]:
        return [1.0 if list(inputs) == self._target else 0.0]


class ConstantNetwork:
    def activate(self, inputs: Sequence[float]) -> Sequence[float]:
        return [0.5]


class HashNetwork:
    """Nota determinística e variada, derivada da posição codificada."""

    def activate(self, inputs: Sequence[float]) -> Sequence[float]:
        total = sum((index + 1) * value for index, value in enumerate(inputs))
        return [(total % 17) / 17]


def test_initial_position_is_the_same_for_both_perspectives() -> None:
    board = chess.Board()
    assert encode_board(board, chess.WHITE) == encode_board(board, chess.BLACK)


def test_initial_position_values() -> None:
    encoded = encode_board(chess.Board(), chess.WHITE)
    assert len(encoded) == 64
    assert encoded[0:8] == [4, 2, 3, 5, 6, 3, 2, 4]
    assert encoded[8:16] == [1] * 8
    assert encoded[16:48] == [0] * 32
    assert encoded[48:56] == [-1] * 8
    assert encoded[56:64] == [-4, -2, -3, -5, -6, -3, -2, -4]


def test_values_and_signs_seen_from_white() -> None:
    encoded = encode_board(chess.Board(ONE_OF_EACH), chess.WHITE)
    assert encoded[chess.A2] == 1
    assert encoded[chess.B1] == 2
    assert encoded[chess.C1] == 3
    assert encoded[chess.D1] == 4
    assert encoded[chess.E1] == 5
    assert encoded[chess.F1] == 6
    assert encoded[chess.H8] == -6
    assert sum(1 for value in encoded if value != 0) == 7


def test_values_and_signs_seen_from_black_are_mirrored() -> None:
    encoded = encode_board(chess.Board(ONE_OF_EACH), chess.BLACK)
    # Fileira 8 vira a 1 e as peças das pretas passam a ser positivas.
    assert encoded[chess.H1] == 6
    assert encoded[chess.A7] == -1
    assert encoded[chess.B8] == -2
    assert encoded[chess.C8] == -3
    assert encoded[chess.D8] == -4
    assert encoded[chess.E8] == -5
    assert encoded[chess.F8] == -6
    assert sum(1 for value in encoded if value != 0) == 7


def test_encoding_does_not_change_the_board() -> None:
    board = chess.Board(ONE_OF_EACH)
    encode_board(board, chess.BLACK)
    assert board.fen() == chess.Board(ONE_OF_EACH).fen()


def test_white_picks_the_move_that_reaches_the_best_position() -> None:
    board = chess.Board()
    reached = board.copy()
    reached.push_uci("d2d4")
    player = NetworkPlayer(TargetNetwork(encode_board(reached, chess.WHITE)))
    assert player.choose_move(board) == chess.Move.from_uci("d2d4")


def test_black_picks_the_move_that_reaches_the_best_position() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    reached = board.copy()
    reached.push_uci("c7c5")
    player = NetworkPlayer(TargetNetwork(encode_board(reached, chess.BLACK)))
    assert player.choose_move(board) == chess.Move.from_uci("c7c5")


def test_tie_with_same_seed_picks_the_same_move_and_keeps_the_board() -> None:
    board = chess.Board()
    fen_before = board.fen()
    moves_before = list(board.move_stack)

    first = NetworkPlayer(ConstantNetwork(), seed=7).choose_move(board)
    second = NetworkPlayer(ConstantNetwork(), seed=7).choose_move(board)

    assert first == second
    assert first in board.legal_moves
    assert board.fen() == fen_before
    assert board.move_stack == moves_before


def test_tie_is_broken_by_the_seed() -> None:
    board = chess.Board()
    picks = {NetworkPlayer(ConstantNetwork(), seed=seed).choose_move(board) for seed in range(50)}
    assert len(picks) > 1


def test_network_player_is_a_player_with_a_name() -> None:
    player = NetworkPlayer(ConstantNetwork(), name="Net")
    assert isinstance(player, Player)
    assert player.name == "Net"


def play_and_check_legality(white: Player, black: Player) -> None:
    result = play_match(white, black, max_plies=60, seed=3)
    replay = chess.Board()
    moves = list(result.game.mainline_moves())
    assert len(moves) == result.plies
    for move in moves:
        assert move in replay.legal_moves
        replay.push(move)


def test_match_against_random_player_has_only_legal_moves() -> None:
    play_and_check_legality(NetworkPlayer(HashNetwork(), seed=1), RandomPlayer(seed=2))
    play_and_check_legality(RandomPlayer(seed=2), NetworkPlayer(HashNetwork(), seed=1))
