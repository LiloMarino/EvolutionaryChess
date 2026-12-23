import chess

from evochess.players import MaterialPlayer, Player, RandomPlayer

PLIES = 40
# Limite de segurança da partida inteira: sem ele, um empate por repetição demoraria a sair.
MAX_GAME_PLIES = 400


def play_moves(player: Player, plies: int = PLIES) -> list[chess.Move]:
    board = chess.Board()
    moves: list[chess.Move] = []
    for _ in range(plies):
        if board.is_game_over():
            break
        move = player.choose_move(board)
        moves.append(move)
        board.push(move)
    return moves


def test_white_captures_the_most_valuable_piece():
    # O peão de e4 pode tomar a dama em d5 ou a torre em f5.
    board = chess.Board("4k3/8/8/3q1r2/4P3/8/8/4K3 w - - 0 1")
    assert MaterialPlayer(seed=0).choose_move(board) == chess.Move.from_uci("e4d5")


def test_black_captures_the_most_valuable_piece():
    # De pretas a conta inverte: o peão de e5 toma a dama em d4, não a torre em f4.
    board = chess.Board("4k3/8/8/4p3/3Q1R2/8/8/4K3 b - - 0 1")
    assert MaterialPlayer(seed=0).choose_move(board) == chess.Move.from_uci("e5d4")


def test_checkmate_beats_capturing_the_queen():
    # O cavalo pode tomar a dama em d2, mas a torre dá mate na oitava fileira.
    board = chess.Board("6k1/5ppp/8/8/8/8/3q4/1N2R1K1 w - - 0 1")
    for seed in range(5):
        assert MaterialPlayer(seed=seed).choose_move(board) == chess.Move.from_uci("e1e8")


def test_same_seed_breaks_ties_the_same_way():
    # Na abertura nenhuma jogada ganha material: tudo é desempate.
    assert play_moves(MaterialPlayer(seed=7)) == play_moves(MaterialPlayer(seed=7))


def test_different_seeds_break_ties_differently():
    assert play_moves(MaterialPlayer(seed=1)) != play_moves(MaterialPlayer(seed=2))


def test_plays_only_legal_moves_in_a_whole_game_against_the_random_player():
    material = MaterialPlayer(seed=4)
    players = {chess.WHITE: material, chess.BLACK: RandomPlayer(seed=5)}
    board = chess.Board()
    while not board.is_game_over() and board.ply() < MAX_GAME_PLIES:
        move = players[board.turn].choose_move(board)
        assert move in board.legal_moves
        board.push(move)
    assert board.ply() > 0


def test_default_name():
    assert MaterialPlayer().name == "MaterialPlayer"


def test_custom_name():
    assert MaterialPlayer(name="Guloso").name == "Guloso"


def test_choose_move_does_not_change_board():
    board = chess.Board("4k3/8/8/3q1r2/4P3/8/8/4K3 w - - 0 1")
    fen_before = board.fen()
    MaterialPlayer(seed=3).choose_move(board)
    assert board.fen() == fen_before
