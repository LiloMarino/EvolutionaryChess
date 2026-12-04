import queue
import threading

import chess
import pytest

from evochess.players import GameAbandoned, HumanPlayer
from evochess.players.human_player import Message

TIMEOUT = 5


class Session:
    """Roda `choose_move` numa thread e guarda o que o jogador publica."""

    def __init__(self, board: chess.Board) -> None:
        self.published: queue.Queue[Message] = queue.Queue()
        self.player = HumanPlayer(self.published.put)
        self.move: chess.Move | None = None
        self.abandoned = False
        self.thread = threading.Thread(target=self._run, args=(board,), daemon=True)
        self.thread.start()

    def _run(self, board: chess.Board) -> None:
        try:
            self.move = self.player.choose_move(board)
        except GameAbandoned:
            self.abandoned = True

    def next_message(self) -> Message:
        return self.published.get(timeout=TIMEOUT)

    def join(self) -> None:
        self.thread.join(TIMEOUT)
        assert not self.thread.is_alive()


def test_publishes_the_position_and_returns_the_submitted_move() -> None:
    session = Session(chess.Board())
    state = session.next_message()
    assert state["type"] == "state"
    assert state["fen"] == chess.Board().fen()
    assert state["last_move"] is None
    assert state["turn"] == "white"
    assert isinstance(state["legal_moves"], list)
    assert len(state["legal_moves"]) == 20
    assert "e2e4" in state["legal_moves"]

    session.player.submit("e2e4")
    session.join()
    assert session.move == chess.Move.from_uci("e2e4")

    # O lance aceito chega ao navegador já aplicado, com a vez do adversário.
    after = session.next_message()
    assert after["type"] == "state"
    assert after["last_move"] == "e2e4"
    assert after["turn"] == "black"
    assert after["legal_moves"] == []


def test_state_carries_the_last_move_of_the_board() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    session = Session(board)
    state = session.next_message()
    assert state["last_move"] == "e2e4"
    assert state["turn"] == "black"
    session.player.abandon()
    session.join()


def test_illegal_move_is_refused_and_the_player_waits_again() -> None:
    session = Session(chess.Board())
    session.next_message()

    for bad in ["e2e5", "not-a-move", "0000"]:
        session.player.submit(bad)
        error = session.next_message()
        assert error["type"] == "error"
        assert bad in str(error["message"])
        # A posição é publicada de novo para o navegador desfazer o lance recusado.
        assert session.next_message()["type"] == "state"
        assert session.thread.is_alive()

    session.player.submit("d2d4")
    session.join()
    assert session.move == chess.Move.from_uci("d2d4")


def test_abandon_raises_game_abandoned() -> None:
    session = Session(chess.Board())
    session.next_message()
    session.player.abandon()
    session.join()
    assert session.abandoned
    assert session.move is None


def test_abandon_before_the_turn_ends_the_next_wait() -> None:
    published: list[Message] = []
    player = HumanPlayer(published.append)
    player.abandon()
    with pytest.raises(GameAbandoned):
        player.choose_move(chess.Board())


def test_move_outside_the_turn_is_refused() -> None:
    published: list[Message] = []
    player = HumanPlayer(published.append)
    player.submit("e2e4")
    assert published == [{"type": "error", "message": "Não é a sua vez."}]


def test_only_one_move_per_turn() -> None:
    session = Session(chess.Board())
    session.next_message()
    session.player.submit("e2e4")
    session.player.submit("d2d4")
    session.join()
    assert session.move == chess.Move.from_uci("e2e4")
    # A recusa e o estado aplicado saem de threads distintas: a ordem entre eles é livre.
    types = {str(session.next_message()["type"]) for _ in range(2)}
    assert types == {"state", "error"}


def test_default_name() -> None:
    assert HumanPlayer(lambda message: None).name == "Você"
    assert HumanPlayer(lambda message: None, name="Ana").name == "Ana"
