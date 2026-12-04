import random

import chess

from evochess.players.base import Player


class RandomPlayer(Player):
    """Sorteia uma jogada legal; a mesma semente reproduz a mesma sequência."""

    def __init__(self, seed: int | None = None, name: str = "RandomPlayer") -> None:
        self.name = name
        self._rng = random.Random(seed)

    def choose_move(self, board: chess.Board) -> chess.Move:
        return self._rng.choice(list(board.legal_moves))
