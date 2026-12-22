from pathlib import Path
from types import TracebackType
from typing import Self

import chess
import chess.engine

from evochess.players.base import Player

DEFAULT_ELO = 1320
DEFAULT_MOVE_TIME = 0.1


class StockfishPlayer(Player):
    """Stockfish com a força limitada pelo próprio motor (`UCI_LimitStrength` e `UCI_Elo`),
    pensando `move_time` segundos por lance. O Stockfish é instalado à parte: `path` é o
    executável. O motor é um processo próprio, então feche com `close()` ou use o jogador como
    gerenciador de contexto.

    Com tempo por lance, o motor não é determinístico: a mesma posição pode dar lances
    diferentes."""

    def __init__(
        self,
        path: str | Path,
        elo: int = DEFAULT_ELO,
        move_time: float = DEFAULT_MOVE_TIME,
        name: str | None = None,
    ) -> None:
        if move_time <= 0:
            raise ValueError(f"o tempo por lance deve ser positivo, recebido {move_time}")
        self.name = name or f"Stockfish {elo}"
        self._limit = chess.engine.Limit(time=move_time)
        self._engine = chess.engine.SimpleEngine.popen_uci(str(path))
        try:
            option = self._engine.options.get("UCI_Elo")
            if option is None:
                raise ValueError(f"o motor em {path} não anuncia a opção UCI_Elo")
            low, high = option.min, option.max
            if (low is not None and elo < low) or (high is not None and elo > high):
                raise ValueError(f"Elo {elo} fora do intervalo que o motor aceita ({low} a {high})")
            self._engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
        except BaseException:
            self._engine.quit()
            raise
        self._game = object()
        self._closed = False

    def new_game(self) -> None:
        """Avisa o motor que a próxima jogada é de outra partida (`ucinewgame`): o que ele
        guardou da partida anterior não vale para a nova."""
        self._game = object()

    def choose_move(self, board: chess.Board) -> chess.Move:
        result = self._engine.play(board, self._limit, game=self._game)
        if result.move is None:
            raise RuntimeError(f"o motor não devolveu jogada na posição {board.fen()}")
        return result.move

    def close(self) -> None:
        """Encerra o processo do motor; chamar de novo não faz nada."""
        if not self._closed:
            self._closed = True
            self._engine.quit()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
