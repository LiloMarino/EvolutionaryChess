import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import neat
import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession
from test_match import FOOLS_MATE, SCHOLARS_MATE, STALEMATE_IN_19, ScriptedPlayer

import evochess.web.cli as cli_module
import evochess.web.game as game_module
from evochess.match import play_match, save_pgn
from evochess.players import Player
from evochess.training.run_dir import (
    ChampionElo,
    RunChampions,
    RunDir,
    TrainingSettings,
    list_champion_runs,
    save_champion,
    save_champion_elo,
)
from evochess.web.app import create_app
from evochess.web.review import MAX_PGN_BYTES

RANDOM = {"kind": "random"}


def make_run(
    runs_dir: Path, name: str, generations: list[int], training_json: bool = False
) -> RunDir:
    run = RunDir(runs_dir / name)
    run.champions_dir.mkdir(parents=True)
    run.config_path.write_text("", encoding="utf-8")
    if training_json:
        run.settings_path.write_text("{}", encoding="utf-8")
    for generation in generations:
        run.champion_path(generation).write_bytes(b"")
    return run


def scripted_app(runs_dir: Path, bot_moves: list[str]) -> Any:
    return create_app(runs_dir, create_random_player=lambda: ScriptedPlayer(bot_moves, name="Bot"))


def receive_until(ws: WebSocketTestSession, kind: str) -> dict[str, Any]:
    while True:
        message = ws.receive_json()
        if message["type"] == kind:
            return message


def new_game(ws: WebSocketTestSession, color: str, opponent: dict[str, Any] = RANDOM) -> None:
    ws.send_json({"type": "new", "color": color, "opponent": opponent})


def play_script(tmp_path: Path, script: list[str], human_color: str) -> dict[str, Any]:
    """Joga `script` inteiro: o humano faz os lances da sua cor e o bot os da outra."""
    human_first = human_color == "white"
    human_moves = script[0::2] if human_first else script[1::2]
    bot_moves = script[1::2] if human_first else script[0::2]
    with (
        TestClient(scripted_app(tmp_path, bot_moves)) as client,
        client.websocket_connect("/ws/game") as ws,
    ):
        new_game(ws, human_color)
        for uci in human_moves:
            state = receive_until(ws, "state")
            while not state["legal_moves"]:
                state = receive_until(ws, "state")
            assert uci in state["legal_moves"]
            ws.send_json({"type": "move", "uci": uci})
        return receive_until(ws, "end")


# Listagem de adversários


def test_lists_runs_newest_first_with_their_generations(tmp_path: Path) -> None:
    make_run(tmp_path, "20260101-100000", [0, 1, 2], training_json=True)
    make_run(tmp_path, "20260301-100000", [0])
    assert list_champion_runs(tmp_path) == [
        RunChampions("20260301-100000", (0,)),
        RunChampions("20260101-100000", (0, 1, 2)),
    ]


def test_run_without_training_json_is_listed(tmp_path: Path) -> None:
    make_run(tmp_path, "20260101-100000", [0])
    assert [run.name for run in list_champion_runs(tmp_path)] == ["20260101-100000"]


def test_missing_generations_are_not_listed(tmp_path: Path) -> None:
    make_run(tmp_path, "20260101-100000", [0, 2, 5])
    (run,) = list_champion_runs(tmp_path)
    assert run.generations == (0, 2, 5)


def test_folders_without_champions_are_left_out(tmp_path: Path) -> None:
    make_run(tmp_path, "empty", [])
    (tmp_path / "matches").mkdir()
    (tmp_path / "matches" / "game.pgn").write_text("", encoding="utf-8")
    (tmp_path / "stray.txt").write_text("", encoding="utf-8")
    no_config = RunDir(tmp_path / "no-config")
    no_config.champions_dir.mkdir(parents=True)
    no_config.champion_path(0).write_bytes(b"")
    stray_files = make_run(tmp_path, "stray-files", [])
    (stray_files.champions_dir / "notes.txt").write_text("", encoding="utf-8")
    (stray_files.champions_dir / "gen-1.pkl").write_bytes(b"")
    assert list_champion_runs(tmp_path) == []


def test_missing_runs_dir_lists_nothing(tmp_path: Path) -> None:
    assert list_champion_runs(tmp_path / "absent") == []


def test_opponents_endpoint(tmp_path: Path) -> None:
    make_run(tmp_path, "20260101-100000", [0, 2])
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/opponents").json() == {
        "random": {"name": "RandomPlayer"},
        "runs": [{"name": "20260101-100000", "generations": [0, 2], "elos": {}}],
    }


def test_opponents_endpoint_sends_the_elo_recorded_by_the_league(tmp_path: Path) -> None:
    run = make_run(tmp_path, "20260101-100000", [])
    TrainingSettings(games_per_bot=2, max_plies=10, seed=1, ruler_games=2, league_every=2).save(
        run.settings_path
    )
    for generation in (0, 1, 2):
        save_champion(neat.DefaultGenome(generation), run.champion_path(generation))
    save_champion_elo(run.champion_path(2), ChampionElo(812.4, "Stockfish 1320"))
    client = TestClient(create_app(tmp_path))
    (listed,) = client.get("/api/opponents").json()["runs"]
    assert listed["generations"] == [0, 1, 2]
    # A geração 0 jogou a liga sem Elo gravado (execução antiga); a 1 não jogou.
    assert listed["elos"] == {"2": {"elo": 812.4, "anchor": "Stockfish 1320"}}


# Arquivos estáticos


def test_serves_the_page_and_its_assets(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    index = client.get("/")
    assert index.status_code == 200
    assert "Nova partida" in index.text
    for asset in ["app.js", "review.js", "style.css"]:
        assert client.get(f"/static/{asset}").status_code == 200


def test_both_pages_have_the_tabs(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    review = client.get("/rever")
    assert review.status_code == 200
    assert "<h1>Rever partida</h1>" in review.text
    assert "/static/review.js" in review.text
    for page in [client.get("/").text, review.text]:
        assert 'href="/"' in page
        assert 'href="/rever"' in page


def test_review_page_has_the_match_picker(tmp_path: Path) -> None:
    review = TestClient(create_app(tmp_path)).get("/rever").text
    # Seletor de partida próprio (gatilho e lista acessíveis), não um <select> nativo.
    assert 'id="saved"' in review
    assert 'role="combobox"' in review
    assert 'aria-controls="saved-list"' in review
    assert 'role="listbox"' in review
    assert "<select" not in review
    assert 'id="open-file"' in review


# Rever partidas


def save_match(matches_dir: Path, name: str, ucis: list[str], mtime: float, **headers: str) -> Path:
    board = chess.Board(headers.get("FEN", chess.STARTING_FEN))
    for uci in ucis:
        board.push_uci(uci)
    game = chess.pgn.Game.from_board(board)
    for key, value in headers.items():
        game.headers[key] = value
    path = matches_dir / f"{name}.pgn"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(game), encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


def expected_plies(ucis: list[str], fen: str = chess.STARTING_FEN) -> list[dict[str, str]]:
    board = chess.Board(fen)
    plies: list[dict[str, str]] = []
    for uci in ucis:
        move = chess.Move.from_uci(uci)
        san = board.san(move)
        board.push(move)
        plies.append({"san": san, "fen": board.fen(), "from": uci[:2], "to": uci[2:4]})
    return plies


def test_missing_matches_dir_lists_nothing(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/matches").json() == {"matches": []}


def test_matches_are_listed_newest_first_with_players_result_and_moves(tmp_path: Path) -> None:
    matches = tmp_path / "matches"
    save_match(matches, "old", FOOLS_MATE, 1000, White="A", Black="B")
    save_match(matches, "new", SCHOLARS_MATE, 2000, White="Campeão", Black="Stockfish 1320")
    (matches / "broken.pgn").write_text("não é PGN", encoding="utf-8")
    os.utime(matches / "broken.pgn", (500, 500))
    (matches / "notes.txt").write_text("", encoding="utf-8")
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/matches").json() == {
        "matches": [
            {
                "name": "new",
                "readable": True,
                "white": "Campeão",
                "black": "Stockfish 1320",
                "result": "1-0",
                "moves": 4,
            },
            {
                "name": "old",
                "readable": True,
                "white": "A",
                "black": "B",
                "result": "0-1",
                "moves": 2,
            },
            {
                "name": "broken",
                "readable": False,
                "white": None,
                "black": None,
                "result": None,
                "moves": None,
            },
        ]
    }


def test_listed_match_comes_with_its_plies_and_positions(tmp_path: Path) -> None:
    save_match(tmp_path / "matches", "20261222-191503", SCHOLARS_MATE, 1000, White="A", Black="B")
    client = TestClient(create_app(tmp_path))
    response = client.get("/api/matches/20261222-191503")
    assert response.status_code == 200
    assert response.json() == {
        "headers": {"White": "A", "Black": "B", "Result": "1-0"},
        "ending": "xeque-mate",
        "start": chess.STARTING_FEN,
        "moves": 4,
        "plies": expected_plies(SCHOLARS_MATE),
    }


def test_match_saved_by_evochess_match_is_read(tmp_path: Path) -> None:
    result = play_match(
        ScriptedPlayer(STALEMATE_IN_19[0::2]),
        ScriptedPlayer(STALEMATE_IN_19[1::2]),
        opening_plies=0,
    )
    save_pgn(result, tmp_path / "matches" / "draw.pgn")
    client = TestClient(create_app(tmp_path))
    match = client.get("/api/matches/draw").json()
    assert match["headers"]["Result"] == "1/2-1/2"
    assert match["ending"] == "afogamento"
    assert match["plies"] == expected_plies(STALEMATE_IN_19)


def test_cut_match_keeps_the_termination_header(tmp_path: Path) -> None:
    result = play_match(
        ScriptedPlayer(SCHOLARS_MATE[0::2]),
        ScriptedPlayer(SCHOLARS_MATE[1::2]),
        max_plies=4,
        opening_plies=0,
    )
    save_pgn(result, tmp_path / "matches" / "cut.pgn")
    match = TestClient(create_app(tmp_path)).get("/api/matches/cut").json()
    assert match["headers"]["Termination"] == "unterminated"
    assert match["ending"] == "cortada no limite de lances"


@pytest.mark.parametrize(
    "name", ["missing", "..%2Fsecret", "%2Fetc%2Fpasswd", "../secret", "game.pgn"]
)
def test_unlisted_match_name_is_not_found(tmp_path: Path, name: str) -> None:
    save_match(tmp_path / "matches", "game", FOOLS_MATE, 1000)
    save_match(tmp_path, "secret", FOOLS_MATE, 1000)
    client = TestClient(create_app(tmp_path))
    assert client.get(f"/api/matches/{name}").status_code == 404


def test_absolute_path_is_not_found(tmp_path: Path) -> None:
    secret = save_match(tmp_path, "secret", FOOLS_MATE, 1000)
    client = TestClient(create_app(tmp_path))
    assert client.get(f"/api/matches/{secret.with_suffix('')}").status_code == 404


def test_unreadable_listed_match_is_a_bad_request(tmp_path: Path) -> None:
    (tmp_path / "matches").mkdir()
    (tmp_path / "matches" / "broken.pgn").write_text("não é PGN", encoding="utf-8")
    response = TestClient(create_app(tmp_path)).get("/api/matches/broken")
    assert response.status_code == 400
    assert "não tem lances" in response.json()["detail"]


def test_uploaded_pgn_is_read(tmp_path: Path) -> None:
    pgn = '[White "Eu"]\n[Black "Bot"]\n[Result "0-1"]\n\n1. f3 e5 2. g4 Qh4# 0-1\n'
    response = TestClient(create_app(tmp_path)).post("/api/pgn", content=pgn)
    assert response.status_code == 200
    assert response.json() == {
        "headers": {"White": "Eu", "Black": "Bot", "Result": "0-1"},
        "ending": "xeque-mate",
        "start": chess.STARTING_FEN,
        "moves": 2,
        "plies": expected_plies(FOOLS_MATE),
    }


@pytest.mark.parametrize(
    ("pgn", "message"),
    [
        ("", "não tem lances"),
        ("isto não é um PGN", "não tem lances"),
        ('[White "A"]\n\n*', "não tem lances"),
        ("1. e4 e5 2. Kxe8 *", "depois de 2 meio-lances"),
        ('[FEN "não é FEN"]\n\n1. e4 *', "FEN"),
    ],
)
def test_invalid_uploaded_pgn_is_a_bad_request(tmp_path: Path, pgn: str, message: str) -> None:
    response = TestClient(create_app(tmp_path)).post("/api/pgn", content=pgn)
    assert response.status_code == 400
    assert message in response.json()["detail"]


def test_uploaded_pgn_over_the_limit_is_refused(tmp_path: Path) -> None:
    pgn = "1. e4 e5 " + " " * MAX_PGN_BYTES
    response = TestClient(create_app(tmp_path)).post("/api/pgn", content=pgn)
    assert response.status_code == 413
    assert "1 MB" in response.json()["detail"]


def test_match_with_a_start_position_in_the_header(tmp_path: Path) -> None:
    fen = "4k3/8/8/8/8/8/4P3/4K3 b - - 0 7"
    save_match(tmp_path / "matches", "endgame", ["e8d7", "e2e4", "d7e6"], 1000, FEN=fen, SetUp="1")
    match = TestClient(create_app(tmp_path)).get("/api/matches/endgame").json()
    assert match["start"] == fen
    assert match["plies"] == expected_plies(["e8d7", "e2e4", "d7e6"], fen)
    # O primeiro meio-lance é das pretas: a tabela tem 7... Kd7, 8. e4 Ke6.
    assert match["moves"] == 2


# Adversário


def test_champion_opponent_is_loaded_from_the_listed_path(tmp_path: Path) -> None:
    run = make_run(tmp_path, "20260101-100000", [0, 2])
    loaded: list[Path] = []

    def load(path: Path) -> Player:
        loaded.append(path)
        return ScriptedPlayer(["e7e5"], name="Campeão")

    client = TestClient(create_app(tmp_path, load_champion=load))
    with client.websocket_connect("/ws/game") as ws:
        new_game(ws, "white", {"kind": "champion", "run": "20260101-100000", "generation": 2})
        assert receive_until(ws, "state")["legal_moves"]
    assert loaded == [run.champion_path(2)]


@pytest.mark.parametrize(
    "opponent",
    [
        {"kind": "champion", "run": "../outside", "generation": 0},
        {"kind": "champion", "run": "..", "generation": 0},
        {"kind": "champion", "run": "unlisted", "generation": 0},
        {"kind": "champion", "run": "no-champions", "generation": 0},
        {"kind": "champion", "run": "20260101-100000", "generation": 1},
        {"kind": "champion", "run": "20260101-100000", "generation": -1},
        {"kind": "champion", "run": "20260101-100000", "generation": "0"},
        {"kind": "champion", "run": "20260101-100000", "generation": True},
        {"kind": "champion", "run": "20260101-100000/champions", "generation": 0},
        {"kind": "champion", "run": 7, "generation": 0},
        {"kind": "champion", "run": "20260101-100000"},
        {"kind": "stockfish"},
        {},
        None,
    ],
)
def test_unlisted_opponent_is_refused_with_an_error(
    tmp_path: Path, opponent: dict[str, Any] | None
) -> None:
    make_run(tmp_path, "20260101-100000", [0, 2])
    make_run(tmp_path, "no-champions", [])
    loaded: list[Path] = []

    def load(path: Path) -> Player:
        loaded.append(path)
        raise AssertionError("o campeão não devia ser carregado")

    client = TestClient(create_app(tmp_path, load_champion=load))
    with client.websocket_connect("/ws/game") as ws:
        ws.send_json({"type": "new", "color": "white", "opponent": opponent})
        assert ws.receive_json()["type"] == "error"
    assert loaded == []


def test_champion_that_fails_to_load_is_an_error(tmp_path: Path) -> None:
    make_run(tmp_path, "20260101-100000", [0])

    def load(path: Path) -> Player:
        raise OSError("arquivo corrompido")

    client = TestClient(create_app(tmp_path, load_champion=load))
    with client.websocket_connect("/ws/game") as ws:
        new_game(ws, "white", {"kind": "champion", "run": "20260101-100000", "generation": 0})
        assert ws.receive_json()["type"] == "error"


def test_invalid_messages_are_errors(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    with client.websocket_connect("/ws/game") as ws:
        for text in ["not json", '{"type": "dance"}', '{"type": "new", "color": "green"}']:
            ws.send_text(text)
            assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "move", "uci": "e2e4"})
        assert ws.receive_json() == {"type": "error", "message": "Nenhuma partida em andamento."}


# Partida pelo WebSocket


def test_human_as_white_wins_by_checkmate(tmp_path: Path) -> None:
    end = play_script(tmp_path, SCHOLARS_MATE, "white")
    assert end["result"] == "1-0"
    assert end["message"] == "Xeque-mate: você venceu"
    assert end["last_move"] == "h5f7"
    final = chess.Board()
    for uci in SCHOLARS_MATE:
        final.push_uci(uci)
    assert end["fen"] == final.fen()
    assert '[White "Você"]' in end["pgn"]
    assert '[Black "Bot"]' in end["pgn"]
    assert '[Result "1-0"]' in end["pgn"]


def test_human_as_black_wins_by_checkmate(tmp_path: Path) -> None:
    end = play_script(tmp_path, FOOLS_MATE, "black")
    assert end["result"] == "0-1"
    assert end["message"] == "Xeque-mate: você venceu"
    assert '[Black "Você"]' in end["pgn"]


def test_human_loses_by_checkmate(tmp_path: Path) -> None:
    end = play_script(tmp_path, FOOLS_MATE, "white")
    assert end["result"] == "0-1"
    assert end["message"] == "Xeque-mate: você perdeu"


def test_stalemate_message(tmp_path: Path) -> None:
    end = play_script(tmp_path, STALEMATE_IN_19, "white")
    assert end["result"] == "1/2-1/2"
    assert end["message"] == "Empate por afogamento"


def test_state_messages_follow_the_game(tmp_path: Path) -> None:
    with (
        TestClient(scripted_app(tmp_path, ["e7e5"])) as client,
        client.websocket_connect("/ws/game") as ws,
    ):
        new_game(ws, "white")
        first = ws.receive_json()
        assert first["type"] == "state"
        assert first["turn"] == "white"
        assert first["last_move"] is None
        assert "e2e4" in first["legal_moves"]

        ws.send_json({"type": "move", "uci": "e2e4"})
        applied = ws.receive_json()
        assert (applied["last_move"], applied["turn"], applied["legal_moves"]) == (
            "e2e4",
            "black",
            [],
        )
        reply = ws.receive_json()
        assert reply["last_move"] == "e7e5"
        assert reply["turn"] == "white"
        assert len(reply["legal_moves"]) > 0


def test_illegal_move_gets_an_error_and_the_game_goes_on(tmp_path: Path) -> None:
    with (
        TestClient(scripted_app(tmp_path, ["e7e5"])) as client,
        client.websocket_connect("/ws/game") as ws,
    ):
        new_game(ws, "white")
        ws.receive_json()
        ws.send_json({"type": "move", "uci": "e2e5"})
        assert ws.receive_json()["type"] == "error"
        assert ws.receive_json()["type"] == "state"
        ws.send_json({"type": "move", "uci": "e2e4"})
        assert ws.receive_json()["last_move"] == "e2e4"


def spy_on_matches(monkeypatch: pytest.MonkeyPatch) -> list[threading.Event]:
    """Cada partida iniciada ganha um Event que dispara quando `play_match` retorna."""
    finished: list[threading.Event] = []
    real_play_match: Callable[..., Any] = game_module.play_match

    def spy(*args: Any, **kwargs: Any) -> Any:
        done = threading.Event()
        finished.append(done)
        try:
            return real_play_match(*args, **kwargs)
        finally:
            done.set()

    monkeypatch.setattr(game_module, "play_match", spy)
    return finished


def test_closing_the_socket_releases_the_game_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    finished = spy_on_matches(monkeypatch)
    with (
        TestClient(scripted_app(tmp_path, ["e2e4"])) as client,
        client.websocket_connect("/ws/game") as ws,
    ):
        new_game(ws, "black")
        # O bot jogou e a partida espera o lance do humano.
        assert receive_until(ws, "state")["last_move"] == "e2e4"
        assert not finished[0].is_set()
    assert finished[0].wait(5)


def test_new_game_abandons_the_previous_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    finished = spy_on_matches(monkeypatch)
    with (
        TestClient(scripted_app(tmp_path, [])) as client,
        client.websocket_connect("/ws/game") as ws,
    ):
        new_game(ws, "white")
        first = receive_until(ws, "state")
        assert first["last_move"] is None

        new_game(ws, "white")
        assert finished[0].wait(5)
        assert receive_until(ws, "state")["last_move"] is None
        assert len(finished) == 2
        assert not finished[1].is_set()
    assert finished[1].wait(5)


# CLI


def test_cli_serves_the_app_with_the_given_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(cli_module.uvicorn, "run", lambda app, **kwargs: calls.append(kwargs))
    cli_module.main(["--runs-dir", str(tmp_path), "--host", "0.0.0.0", "--port", "9000"])
    assert calls[0]["host"] == "0.0.0.0"
    assert calls[0]["port"] == 9000
    assert "http://0.0.0.0:9000" in capsys.readouterr().out
