import argparse
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from evochess.match import MatchResult, Termination, play_match, save_pgn
from evochess.players import RandomPlayer

TERMINATION_LABELS: dict[Termination, str] = {
    Termination.CHECKMATE: "xeque-mate",
    Termination.STALEMATE: "empate por afogamento",
    Termination.INSUFFICIENT_MATERIAL: "empate por material insuficiente",
    Termination.THREEFOLD_REPETITION: "empate por repetição tripla",
    Termination.FIFTY_MOVES: "empate pela regra dos 50 lances",
    Termination.PLY_LIMIT: "partida cortada no limite de lances",
}


def _describe(result: MatchResult) -> list[str]:
    return [
        f"Terminou por: {TERMINATION_LABELS[result.termination]}",
        f"Lances (plies): {result.plies}",
        f"Diferença de material (brancas - pretas): {result.material_diff:+d}",
        f"Nota das brancas: {result.white_score:.2f}",
        f"Nota das pretas: {result.black_score:.2f}",
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Joga uma partida RandomPlayer x RandomPlayer.")
    parser.add_argument("--seed", type=int, default=None, help="semente para reproduzir a partida")
    parser.add_argument("--max-plies", type=int, default=200, help="limite de lances (plies)")
    parser.add_argument("--opening-plies", type=int, default=4, help="plies de abertura sorteada")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/matches"), help="pasta do PGN")
    args = parser.parse_args(argv)

    seed: int | None = args.seed
    # Abertura e jogadores sorteiam com sementes distintas, todas derivadas de --seed.
    white = RandomPlayer(seed=None if seed is None else seed + 1, name="RandomPlayer A")
    black = RandomPlayer(seed=None if seed is None else seed + 2, name="RandomPlayer B")
    result = play_match(
        white,
        black,
        max_plies=args.max_plies,
        opening_plies=args.opening_plies,
        seed=seed,
    )

    path = args.out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.pgn"
    save_pgn(result, path)

    for line in _describe(result):
        print(line)
    print(f"PGN salvo em: {path}")
