import random
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import chess
import chess.pgn

from evochess.players import Player

# Valor de cada peça na nota da partida cortada; o rei não entra.
PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

# Material inicial de cada lado sem o rei: a vantagem máxima possível na escala da nota.
INITIAL_MATERIAL = 39
CUTOFF_SCORE_RANGE = 0.4
CUTOFF_SCORE_MIN = 0.1
CUTOFF_SCORE_MAX = 0.9

# Fim automático pela regra dos 50 lances: 100 meios-lances sem captura nem lance de peão.
FIFTY_MOVES_HALFMOVES = 100


class Termination(Enum):
    CHECKMATE = "checkmate"
    STALEMATE = "stalemate"
    INSUFFICIENT_MATERIAL = "insufficient_material"
    THREEFOLD_REPETITION = "threefold_repetition"
    FIFTY_MOVES = "fifty_moves"
    PLY_LIMIT = "ply_limit"


@dataclass(frozen=True)
class MatchResult:
    termination: Termination
    plies: int
    # Material das brancas menos o das pretas no fim da partida.
    material_diff: int
    white_score: float
    black_score: float
    game: chess.pgn.Game


def material_diff(board: chess.Board) -> int:
    """Material das brancas menos o das pretas."""
    return sum(
        value
        * (len(board.pieces(piece_type, chess.WHITE)) - len(board.pieces(piece_type, chess.BLACK)))
        for piece_type, value in PIECE_VALUES.items()
    )


def cutoff_score(material_diff: int) -> float:
    """Nota das brancas numa partida cortada; material_diff é brancas menos pretas."""
    score = 0.5 + CUTOFF_SCORE_RANGE * material_diff / INITIAL_MATERIAL
    return min(CUTOFF_SCORE_MAX, max(CUTOFF_SCORE_MIN, score))


def _rule_termination(board: chess.Board) -> Termination | None:
    # Checagens baratas, na ordem em que uma regra mais forte vence a mais fraca.
    if board.is_checkmate():
        return Termination.CHECKMATE
    if board.is_stalemate():
        return Termination.STALEMATE
    if board.is_insufficient_material():
        return Termination.INSUFFICIENT_MATERIAL
    if board.is_repetition(3):
        return Termination.THREEFOLD_REPETITION
    if board.halfmove_clock >= FIFTY_MOVES_HALFMOVES:
        return Termination.FIFTY_MOVES
    return None


def _white_score(termination: Termination, board: chess.Board, diff: int) -> float:
    if termination is Termination.CHECKMATE:
        # Quem está na vez levou o mate.
        return 1.0 if board.turn == chess.BLACK else 0.0
    if termination is Termination.PLY_LIMIT:
        return cutoff_score(diff)
    return 0.5


def _pgn_result(termination: Termination, board: chess.Board) -> str:
    if termination is Termination.CHECKMATE:
        return "1-0" if board.turn == chess.BLACK else "0-1"
    if termination is Termination.PLY_LIMIT:
        return "*"
    return "1/2-1/2"


def _cutoff_comment(plies: int, diff: int, white_score: float, black_score: float) -> str:
    if diff > 0:
        material = f"material +{diff} para as brancas"
    elif diff < 0:
        material = f"material +{-diff} para as pretas"
    else:
        material = "material igual"
    return (
        f"Cortada no limite de {plies} plies; {material}; "
        f"nota {white_score:.2f} × {black_score:.2f}"
    )


def play_match(
    white: Player,
    black: Player,
    max_plies: int | None = 200,
    opening_plies: int = 4,
    seed: int | None = None,
    board: chess.Board | None = None,
) -> MatchResult:
    """Joga uma partida; `board` é a posição inicial (padrão: a inicial do xadrez).

    `max_plies=None` não limita os lances: a partida só termina pelas regras."""
    # A partida começa na posição recebida: o PGN guarda só os lances jogados aqui.
    board = chess.Board() if board is None else board.copy(stack=False)
    opening_rng = random.Random(seed)
    players = {chess.WHITE: white, chess.BLACK: black}

    termination = Termination.PLY_LIMIT
    plies = 0
    while max_plies is None or plies < max_plies:
        if plies < opening_plies:
            move = opening_rng.choice(list(board.legal_moves))
        else:
            move = players[board.turn].choose_move(board)
        board.push(move)
        plies += 1
        rule_termination = _rule_termination(board)
        if rule_termination is not None:
            termination = rule_termination
            break

    diff = material_diff(board)
    white_score = _white_score(termination, board, diff)
    black_score = 1.0 - white_score

    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = "evochess match"
    game.headers["White"] = white.name
    game.headers["Black"] = black.name
    game.headers["Result"] = _pgn_result(termination, board)

    if opening_plies > 0 and plies >= opening_plies:
        opening_end = game
        for _ in range(opening_plies):
            opening_end = opening_end.variations[0]
        opening_end.comment = "fim da abertura sorteada"

    if termination is Termination.PLY_LIMIT:
        game.headers["Termination"] = "unterminated"
        game.end().comment = _cutoff_comment(plies, diff, white_score, black_score)

    return MatchResult(
        termination=termination,
        plies=plies,
        material_diff=diff,
        white_score=white_score,
        black_score=black_score,
        game=game,
    )


def save_pgn(result: MatchResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        result.game.accept(chess.pgn.FileExporter(file))
