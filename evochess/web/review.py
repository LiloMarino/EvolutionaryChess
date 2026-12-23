import io
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn

# Tamanho máximo de um PGN aberto na tela de rever, enviado ou lido de `runs/matches`.
MAX_PGN_BYTES = 1024 * 1024
NO_MOVES = "O arquivo não tem lances em PGN. Abra um .pgn, como o que o botão “Baixar PGN” grava."
TOO_BIG = "O arquivo passa de 1 MB, o limite para abrir aqui."


class PgnError(Exception):
    """PGN que não vira partida: sem lances, com lance ilegal ou grande demais."""


@dataclass(frozen=True)
class MatchSummary:
    """Uma partida salva, como aparece na lista; jogadores e resultado vêm do cabeçalho.

    `readable` falso: o arquivo não vira partida e os demais campos ficam vazios."""

    name: str
    readable: bool
    white: str | None = None
    black: str | None = None
    result: str | None = None
    moves: int | None = None


@dataclass(frozen=True)
class ReviewedMatch:
    """Partida pronta para a tela de rever: cada meio-lance traz a posição depois dele."""

    # White, Black, Result e, se houver, Termination.
    headers: dict[str, str]
    # Como terminou, em português; None quando nem a posição final nem o cabeçalho dizem.
    ending: str | None
    # FEN da posição inicial (a do cabeçalho, se houver).
    start: str
    # Número de lances, as linhas da tabela nº | brancas | pretas.
    moves: int
    # Meio-lances com `san`, `fen` (posição depois do lance), `from` e `to`.
    plies: list[dict[str, str]]


class _QuietGameBuilder(chess.pgn.GameBuilder):
    """Guarda os erros na partida sem registrá-los no log, como o GameBuilder faz."""

    def handle_error(self, error: Exception) -> None:
        self.game.errors.append(error)


def _move_count(start: chess.Board, plies: int) -> int:
    """Número de lances (linhas da tabela nº | brancas | pretas) de `plies` meio-lances."""
    offset = 1 if start.turn == chess.BLACK else 0
    return (plies + offset + 1) // 2


def _ending(game: chess.pgn.Game, final: chess.Board) -> str | None:
    """Como a partida terminou, em português, pela posição final ou pelo cabeçalho."""
    if final.is_checkmate():
        return "xeque-mate"
    if final.is_stalemate():
        return "afogamento"
    if final.is_insufficient_material():
        return "material insuficiente"
    if final.is_repetition(3):
        return "repetição tripla"
    if final.halfmove_clock >= 100:
        return "regra dos 50 lances"
    if game.headers.get("Termination") == "unterminated":
        return "cortada no limite de lances"
    return None


def read_match(text: str) -> ReviewedMatch:
    """Lê o primeiro jogo de `text` e devolve o cabeçalho, a posição inicial e os meio-lances,
    cada um com a posição depois dele. Levanta PgnError se não houver partida com lances."""
    if len(text.encode("utf-8")) > MAX_PGN_BYTES:
        raise PgnError(TOO_BIG)
    try:
        game = chess.pgn.read_game(io.StringIO(text), Visitor=_QuietGameBuilder)
        start = game.board() if game is not None else None
    except ValueError as error:
        # FEN inicial inválido no cabeçalho.
        raise PgnError("O cabeçalho do PGN tem uma posição inicial (FEN) inválida.") from error
    if game is None or start is None:
        raise PgnError(NO_MOVES)

    board = start.copy()
    plies: list[dict[str, str]] = []
    for move in game.mainline_moves():
        san = board.san(move)
        board.push(move)
        plies.append(
            {
                "san": san,
                "fen": board.fen(),
                "from": chess.square_name(move.from_square),
                "to": chess.square_name(move.to_square),
            }
        )
    if game.errors:
        raise PgnError(f"O PGN tem um lance inválido ou ilegal depois de {len(plies)} meio-lances.")
    if not plies:
        raise PgnError(NO_MOVES)

    headers = {key: game.headers[key] for key in ("White", "Black", "Result")}
    if "Termination" in game.headers:
        headers["Termination"] = game.headers["Termination"]
    return ReviewedMatch(
        headers=headers,
        ending=_ending(game, board),
        start=start.fen(),
        moves=_move_count(start, len(plies)),
        plies=plies,
    )


def read_match_file(path: Path) -> ReviewedMatch:
    """Lê a partida de um arquivo; o tamanho é conferido antes de ler."""
    if path.stat().st_size > MAX_PGN_BYTES:
        raise PgnError(TOO_BIG)
    return read_match(path.read_text(encoding="utf-8", errors="replace"))


def match_paths(matches_dir: Path) -> list[Path]:
    """Os `.pgn` de `matches_dir`, do mais novo para o mais velho (pela data de modificação)."""
    if not matches_dir.is_dir():
        return []
    paths = [path for path in matches_dir.iterdir() if path.suffix == ".pgn" and path.is_file()]
    return sorted(paths, key=lambda path: (path.stat().st_mtime, path.name), reverse=True)


def list_matches(matches_dir: Path) -> list[MatchSummary]:
    """Resumo de cada `.pgn` de `matches_dir`, na ordem de `match_paths`."""
    summaries: list[MatchSummary] = []
    for path in match_paths(matches_dir):
        try:
            match = read_match_file(path)
        except PgnError:
            summaries.append(MatchSummary(path.stem, readable=False))
            continue
        summaries.append(
            MatchSummary(
                path.stem,
                readable=True,
                white=match.headers["White"],
                black=match.headers["Black"],
                result=match.headers["Result"],
                moves=match.moves,
            )
        )
    return summaries
