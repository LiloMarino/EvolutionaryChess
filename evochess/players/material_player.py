import math
import random

import chess

from evochess.material import material_diff
from evochess.players.base import Player


class MaterialPlayer(Player):
    """Escolhe a jogada que deixa a maior vantagem de material para quem joga; xeque-mate
    vence qualquer captura. Entre jogadas empatadas, sorteia; a mesma semente reproduz a mesma
    sequência."""

    def __init__(self, seed: int | None = None, name: str = "MaterialPlayer") -> None:
        self.name = name
        self._rng = random.Random(seed)

    def choose_move(self, board: chess.Board) -> chess.Move:
        # A conta é das brancas menos as pretas: de pretas, o sinal inverte.
        sign = 1 if board.turn == chess.WHITE else -1
        best_score = -math.inf
        best_moves: list[chess.Move] = []
        for move in board.legal_moves:
            board.push(move)
            score = math.inf if board.is_checkmate() else sign * material_diff(board)
            board.pop()
            if score > best_score:
                best_score = score
                best_moves = [move]
            elif score == best_score:
                best_moves.append(move)
        return self._rng.choice(best_moves)
