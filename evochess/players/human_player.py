import queue
from collections.abc import Callable

import chess

from evochess.players.base import Player

Message = dict[str, object]


class GameAbandoned(Exception):
    """A partida foi abandonada enquanto o jogador humano esperava o lance."""


class HumanPlayer(Player):
    """Jogador humano: publica a posição e espera o lance chegar por `submit`.

    `publish` pode ser chamado de qualquer thread; `submit` e `abandon` vêm de outra thread
    que não a da partida.
    """

    def __init__(self, publish: Callable[[Message], None], name: str = "Você") -> None:
        self.name = name
        self._publish = publish
        # Cada item é um lance em UCI; `None` é o abandono.
        self._inbox: queue.Queue[str | None] = queue.Queue()
        self._waiting = False

    def submit(self, uci: str) -> None:
        """Entrega o lance escolhido; só vale enquanto a partida espera por este jogador."""
        if not self._waiting:
            self._publish({"type": "error", "message": "Não é a sua vez."})
            return
        # Um lance por vez: o segundo é recusado até `choose_move` reabrir a espera.
        self._waiting = False
        self._inbox.put(uci)

    def abandon(self) -> None:
        """Encerra a espera: `choose_move` levanta `GameAbandoned`."""
        self._inbox.put(None)

    def choose_move(self, board: chess.Board) -> chess.Move:
        # `_waiting` sobe antes da publicação: o lance de resposta já encontra a fila aberta.
        self._waiting = True
        self._publish(self._state(board))
        while True:
            uci = self._inbox.get()
            if uci is None:
                raise GameAbandoned
            move = self._parse_legal(board, uci)
            if move is None:
                self._waiting = True
                self._publish({"type": "error", "message": f"Lance ilegal: {uci}"})
                self._publish(self._state(board))
                continue
            # O navegador vê o lance aplicado na hora, sem esperar a resposta do adversário.
            after = board.copy()
            after.push(move)
            self._publish(self._state(after, legal_moves=[]))
            return move

    @staticmethod
    def _parse_legal(board: chess.Board, uci: str) -> chess.Move | None:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            return None
        return move if move in board.legal_moves else None

    @staticmethod
    def _state(board: chess.Board, legal_moves: list[str] | None = None) -> Message:
        if legal_moves is None:
            legal_moves = [move.uci() for move in board.legal_moves]
        return {
            "type": "state",
            "fen": board.fen(),
            "last_move": board.peek().uci() if board.move_stack else None,
            "legal_moves": legal_moves,
            "turn": "white" if board.turn == chess.WHITE else "black",
        }
