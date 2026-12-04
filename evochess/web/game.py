import asyncio
import logging

import chess

from evochess.match import MatchResult, Termination, play_match
from evochess.players import GameAbandoned, HumanPlayer, Player
from evochess.players.human_player import Message

logger = logging.getLogger(__name__)

DRAW_MESSAGES: dict[Termination, str] = {
    Termination.STALEMATE: "Empate por afogamento",
    Termination.INSUFFICIENT_MATERIAL: "Empate por material insuficiente",
    Termination.THREEFOLD_REPETITION: "Empate por repetição tripla",
    Termination.FIFTY_MOVES: "Empate pela regra dos 50 lances",
}


def end_message(result: MatchResult, human_color: chess.Color) -> Message:
    """Mensagem `end` com o resultado, o texto em pt-BR, a posição final e o PGN."""
    pgn_result = result.game.headers["Result"]
    if result.termination is Termination.CHECKMATE:
        human_won = pgn_result == ("1-0" if human_color == chess.WHITE else "0-1")
        text = "Xeque-mate: você venceu" if human_won else "Xeque-mate: você perdeu"
    else:
        # A partida sem limite de lances só termina por xeque-mate ou por empate de regra.
        text = DRAW_MESSAGES[result.termination]
    last = result.game.end()
    return {
        "type": "end",
        "result": pgn_result,
        "message": text,
        "fen": last.board().fen(),
        "last_move": last.move.uci() if last.move else None,
        "pgn": str(result.game),
    }


class GameSession:
    """Uma partida entre o humano e `opponent`, jogada numa thread própria.

    As mensagens da partida entram em `outbox`, etiquetadas com a sessão que as publicou.
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        outbox: "asyncio.Queue[tuple[GameSession | None, Message]]",
        human_color: chess.Color,
        opponent: Player,
    ) -> None:
        self._loop = loop
        self._outbox = outbox
        self._human_color = human_color
        self._opponent = opponent
        self._human = HumanPlayer(self._publish)

    def start(self) -> asyncio.Task[None]:
        """Inicia a partida; a tarefa termina quando a thread da partida termina."""
        return asyncio.create_task(asyncio.to_thread(self._run))

    def submit(self, uci: str) -> None:
        self._human.submit(uci)

    def abandon(self) -> None:
        self._human.abandon()

    def _publish(self, message: Message) -> None:
        self._loop.call_soon_threadsafe(self._outbox.put_nowait, (self, message))

    def _run(self) -> None:
        white, black = (
            (self._human, self._opponent)
            if self._human_color == chess.WHITE
            else (self._opponent, self._human)
        )
        try:
            result = play_match(white, black, max_plies=None, opening_plies=0)
        except GameAbandoned:
            return
        except Exception:
            logger.exception("Erro durante a partida")
            self._publish({"type": "error", "message": "Erro durante a partida."})
            return
        self._publish(end_message(result, self._human_color))
