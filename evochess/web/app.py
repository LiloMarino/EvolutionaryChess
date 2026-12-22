import asyncio
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

import chess
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictInt, TypeAdapter, ValidationError

from evochess.players import Player, RandomPlayer
from evochess.players.human_player import Message
from evochess.training.run_dir import (
    RunDir,
    list_champion_runs,
    load_champion_player,
    run_champion_elos,
)
from evochess.web.game import GameSession
from evochess.web.review import (
    MAX_PGN_BYTES,
    TOO_BIG,
    PgnError,
    ReviewedMatch,
    list_matches,
    match_paths,
    read_match,
    read_match_file,
)

STATIC_DIR = Path(__file__).parent / "static"


class RandomOpponent(BaseModel):
    kind: Literal["random"]


class ChampionOpponent(BaseModel):
    kind: Literal["champion"]
    run: str
    generation: StrictInt


class NewGame(BaseModel):
    type: Literal["new"]
    color: Literal["white", "black"]
    opponent: Annotated[RandomOpponent | ChampionOpponent, Field(discriminator="kind")]


class MoveMessage(BaseModel):
    type: Literal["move"]
    uci: str


ClientMessage = TypeAdapter(Annotated[NewGame | MoveMessage, Field(discriminator="type")])


class OpponentError(Exception):
    """Adversário pedido fora da listagem de `runs_dir` ou que não carrega."""


def create_app(
    runs_dir: Path,
    create_random_player: Callable[[], Player] = RandomPlayer,
    load_champion: Callable[[Path], Player] = load_champion_player,
) -> FastAPI:
    """App da tela de jogo; os adversários vêm de `runs_dir` (campeões) ou do RandomPlayer."""
    app = FastAPI()

    def build_opponent(choice: RandomOpponent | ChampionOpponent) -> Player:
        if isinstance(choice, RandomOpponent):
            return create_random_player()
        # O caminho do campeão nasce do nome e da geração que a listagem confirma: o
        # arquivo é carregado com pickle, que executa código.
        run = next((run for run in list_champion_runs(runs_dir) if run.name == choice.run), None)
        if run is None or choice.generation not in run.generations:
            raise OpponentError("Adversário desconhecido.")
        path = RunDir(runs_dir / run.name).champion_path(choice.generation)
        try:
            return load_champion(path)
        except Exception as error:
            raise OpponentError("Não foi possível carregar o campeão.") from error

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/rever")
    def review() -> FileResponse:
        return FileResponse(STATIC_DIR / "review.html")

    # Partidas salvas: a pasta onde o `evochess-match` grava os PGN.
    matches_dir = runs_dir / "matches"

    @app.get("/api/matches")
    def matches() -> dict[str, object]:
        return {"matches": [asdict(summary) for summary in list_matches(matches_dir)]}

    @app.get("/api/matches/{name}")
    def saved_match(name: str) -> ReviewedMatch:
        # O caminho nasce da listagem, nunca do nome que veio do cliente.
        path = next((path for path in match_paths(matches_dir) if path.stem == name), None)
        if path is None:
            raise HTTPException(404, "Partida não encontrada em runs/matches.")
        try:
            return read_match_file(path)
        except PgnError as error:
            raise HTTPException(400, str(error)) from error

    @app.post("/api/pgn")
    async def uploaded_pgn(request: Request) -> ReviewedMatch:
        """Partida de um PGN enviado no corpo da requisição, como texto."""
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_PGN_BYTES:
                raise HTTPException(413, TOO_BIG)
        try:
            return read_match(body.decode("utf-8", errors="replace"))
        except PgnError as error:
            raise HTTPException(400, str(error)) from error

    @app.get("/api/opponents")
    def opponents() -> dict[str, object]:
        return {
            "random": {"name": "RandomPlayer"},
            # `elos`: o Elo que a liga gravou no campeão de cada geração que a jogou, pela
            # geração em texto (chave de JSON).
            "runs": [
                {
                    "name": run.name,
                    "generations": list(run.generations),
                    "elos": {
                        str(generation): {"elo": elo.elo, "anchor": elo.anchor}
                        for generation, elo in run_champion_elos(
                            RunDir(runs_dir / run.name), run.generations
                        ).items()
                    },
                }
                for run in list_champion_runs(runs_dir)
            ],
        }

    @app.websocket("/ws/game")
    async def game(websocket: WebSocket) -> None:
        await websocket.accept()
        loop = asyncio.get_running_loop()
        outbox: asyncio.Queue[tuple[GameSession | None, Message]] = asyncio.Queue()
        current: GameSession | None = None
        tasks: set[asyncio.Task[None]] = set()

        # Um único escritor mantém a ordem das mensagens; as de uma partida já
        # substituída são descartadas.
        async def forward() -> None:
            while True:
                session, message = await outbox.get()
                if session is None or session is current:
                    await websocket.send_json(message)

        def reply(message: Message) -> None:
            outbox.put_nowait((None, message))

        forwarder = asyncio.create_task(forward())
        try:
            while True:
                try:
                    received = ClientMessage.validate_json(await websocket.receive_text())
                except ValidationError:
                    reply({"type": "error", "message": "Mensagem inválida."})
                    continue
                if isinstance(received, MoveMessage):
                    if current is None:
                        reply({"type": "error", "message": "Nenhuma partida em andamento."})
                    else:
                        current.submit(received.uci)
                    continue
                try:
                    opponent = build_opponent(received.opponent)
                except OpponentError as error:
                    reply({"type": "error", "message": str(error)})
                    continue
                if current is not None:
                    current.abandon()
                human_color = chess.WHITE if received.color == "white" else chess.BLACK
                current = GameSession(loop, outbox, human_color, opponent)
                task = current.start()
                tasks.add(task)
                task.add_done_callback(tasks.discard)
        except WebSocketDisconnect:
            pass
        finally:
            forwarder.cancel()
            if current is not None:
                current.abandon()
            # Ao sair, nenhuma thread de partida fica presa esperando o lance.
            await asyncio.gather(*tasks)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
