import argparse
import multiprocessing
import os
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing.synchronize import Barrier

from evochess.match import play_match
from evochess.players import NetworkPlayer, Player, RandomPlayer
from evochess.training.neat_setup import create_genome, create_network, load_neat_config

RANDOM = "RandomPlayer"
NETWORK = "NetworkPlayer"
PLAYER_KINDS = (RANDOM, NETWORK)
DEFAULT_MAX_PLIES = (100, 200)
DEFAULT_GAMES = 200
# Tempo máximo para todos os workers terminarem de montar seus jogadores.
STARTUP_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class BenchmarkRow:
    kind: str
    processes: int
    max_plies: int
    games: int
    seconds: float
    total_plies: int

    @property
    def games_per_second(self) -> float:
        return self.games / self.seconds

    @property
    def plies_per_second(self) -> float:
        return self.total_plies / self.seconds

    @property
    def mean_plies(self) -> float:
        return self.total_plies / self.games


def build_players(kind: str, seed: int) -> tuple[Player, Player]:
    """Dois jogadores do mesmo tipo; no NetworkPlayer, cada um com a rede de um genoma novo."""
    if kind == RANDOM:
        return (
            RandomPlayer(seed=seed + 1, name=f"{RANDOM} A"),
            RandomPlayer(seed=seed + 2, name=f"{RANDOM} B"),
        )
    config = load_neat_config()
    # O NEAT sorteia pelo módulo random global: a semente fixa os dois genomas.
    random.seed(seed)
    networks = [create_network(create_genome(config, key), config) for key in (1, 2)]
    return (
        NetworkPlayer(networks[0], name=f"{NETWORK} A", seed=seed + 1),
        NetworkPlayer(networks[1], name=f"{NETWORK} B", seed=seed + 2),
    )


# Estado de cada processo worker, montado uma vez por `_init_worker`.
_worker_players: tuple[Player, Player] | None = None
_worker_max_plies = 0


def _init_worker(kind: str, max_plies: int, seed: int, ready: Barrier) -> None:
    global _worker_players, _worker_max_plies
    _worker_players = build_players(kind, seed)
    _worker_max_plies = max_plies
    ready.wait()


def _play_one(game_seed: int) -> int:
    assert _worker_players is not None
    white, black = _worker_players
    return play_match(white, black, max_plies=_worker_max_plies, seed=game_seed).plies


def measure(kind: str, processes: int, max_plies: int, games: int, seed: int) -> BenchmarkRow:
    context = multiprocessing.get_context("spawn")
    # O relógio só corre depois que todos os workers e o processo principal passam pela barreira.
    ready = context.Barrier(processes + 1)
    game_seeds = [seed + 1000 + index for index in range(games)]
    chunksize = max(1, games // (processes * 8))
    with context.Pool(
        processes, initializer=_init_worker, initargs=(kind, max_plies, seed, ready)
    ) as pool:
        ready.wait(STARTUP_TIMEOUT_SECONDS)
        start = time.perf_counter()
        plies = pool.map(_play_one, game_seeds, chunksize=chunksize)
        seconds = time.perf_counter() - start
    return BenchmarkRow(
        kind=kind,
        processes=processes,
        max_plies=max_plies,
        games=games,
        seconds=seconds,
        total_plies=sum(plies),
    )


def _format_row(row: BenchmarkRow) -> str:
    return (
        f"{row.kind:<14} {row.processes:>9} {row.max_plies:>7} {row.games:>9} "
        f"{row.seconds:>9.2f} {row.games_per_second:>10.2f} {row.plies_per_second:>10.0f} "
        f"{row.mean_plies:>10.1f}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    cores = os.cpu_count() or 1
    parser = argparse.ArgumentParser(
        description="Mede partidas por segundo de RandomPlayer e NetworkPlayer."
    )
    parser.add_argument(
        "--games",
        type=int,
        default=DEFAULT_GAMES,
        help="partidas por combinação (padrão: %(default)s)",
    )
    parser.add_argument(
        "--workers", type=int, default=cores, help="processos da medição paralela (padrão: núcleos)"
    )
    parser.add_argument("--seed", type=int, default=0, help="semente das partidas e dos genomas")
    parser.add_argument(
        "--max-plies",
        type=int,
        nargs="+",
        default=list(DEFAULT_MAX_PLIES),
        help="limites de lances (plies) a medir (padrão: 100 200)",
    )
    args = parser.parse_args(argv)

    games: int = args.games
    seed: int = args.seed
    process_counts = sorted({1, args.workers})

    print(
        f"{'Jogadores':<14} {'Processos':>9} {'Limite':>7} {'Partidas':>9} "
        f"{'Segundos':>9} {'Partidas/s':>10} {'Plies/s':>10} {'Plies/part.':>10}"
    )
    for kind in PLAYER_KINDS:
        for max_plies in args.max_plies:
            for processes in process_counts:
                row = measure(kind, processes, max_plies, games, seed)
                print(_format_row(row), flush=True)
