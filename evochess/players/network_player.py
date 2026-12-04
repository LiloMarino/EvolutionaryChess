import random
from collections.abc import Sequence
from typing import Protocol

import chess

from evochess.players.base import Player


class Network(Protocol):
    """Rede que dá nota a um tabuleiro; `neat.nn.FeedForwardNetwork` cumpre este contrato."""

    def activate(self, inputs: Sequence[float]) -> Sequence[float]: ...


def encode_board(board: chess.Board, perspective: chess.Color) -> list[float]:
    """64 números, um por casa na ordem de `chess.SQUARES`: peão 1, cavalo 2, bispo 3, torre 4,
    dama 5, rei 6 e casa vazia 0. Peças de `perspective` são positivas e as do adversário,
    negativas; vista das pretas, a fileira 8 ocupa o lugar da 1."""
    encoded: list[float] = []
    for square in chess.SQUARES:
        source = square if perspective == chess.WHITE else chess.square_mirror(square)
        piece = board.piece_at(source)
        if piece is None:
            encoded.append(0.0)
        else:
            sign = 1.0 if piece.color == perspective else -1.0
            encoded.append(sign * piece.piece_type)
    return encoded


class NetworkPlayer(Player):
    """Joga a jogada cujo tabuleiro resultante recebe a maior nota da rede."""

    def __init__(self, network: Network, name: str = "NetworkPlayer", seed: int | None = None):
        self.name = name
        self._network = network
        self._rng = random.Random(seed)

    def choose_move(self, board: chess.Board) -> chess.Move:
        # A nota é do ponto de vista de quem escolhe: a cor da vez antes do push.
        perspective = board.turn
        best_moves: list[chess.Move] = []
        best_score = float("-inf")
        for move in list(board.legal_moves):
            board.push(move)
            score = self._network.activate(encode_board(board, perspective))[0]
            board.pop()
            if score > best_score:
                best_score = score
                best_moves = [move]
            elif score == best_score:
                best_moves.append(move)
        # Empate de nota é desfeito por sorteio, reproduzível pela seed.
        return self._rng.choice(best_moves)
