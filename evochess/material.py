"""Material das peças: a mesma conta para a nota da partida cortada e para o MaterialPlayer."""

import chess

# Valor de cada peça; o rei não entra.
PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def material_diff(board: chess.Board) -> int:
    """Material das brancas menos o das pretas."""
    return sum(
        value
        * (len(board.pieces(piece_type, chess.WHITE)) - len(board.pieces(piece_type, chess.BLACK)))
        for piece_type, value in PIECE_VALUES.items()
    )
