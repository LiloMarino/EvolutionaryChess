from abc import ABC, abstractmethod

import chess


class Player(ABC):
    """Jogador de xadrez: recebe o tabuleiro e devolve a jogada."""

    # Nome que vai para o cabeçalho do PGN.
    name: str

    @abstractmethod
    def choose_move(self, board: chess.Board) -> chess.Move:
        """Devolve uma jogada legal; quem aplica no tabuleiro é a partida."""
