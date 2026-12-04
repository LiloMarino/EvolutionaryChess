"""Torneio de uma geração: pareamento ida e volta, partidas em paralelo e nota de cada bot."""

import multiprocessing
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.pool import Pool

import neat

from evochess.match import MatchResult, play_match
from evochess.players import NetworkPlayer
from evochess.training.neat_setup import create_network

SEED_BITS = 32


@dataclass(frozen=True)
class Pair:
    """Duas partidas com a mesma abertura (`seed`): `first` de brancas numa, de pretas na outra."""

    first: int
    second: int
    seed: int
    # A nota de `first` sempre conta; a de `second` não conta no par extra da população ímpar.
    counts_for_second: bool = True


@dataclass(frozen=True)
class PairOutcome:
    """Soma das notas de cada lado nas duas partidas do par."""

    first_total: float
    second_total: float


def validate_even_games(name: str, count: int) -> None:
    """Contagem de partidas que se divide meio a meio entre as cores: par e pelo menos 2."""
    if count < 2 or count % 2 != 0:
        raise ValueError(f"{name} deve ser par e pelo menos 2, recebido {count}")


def validate_games_per_bot(games_per_bot: int) -> None:
    validate_even_games("games_per_bot", games_per_bot)


def make_pairs(ids: Sequence[int], games_per_bot: int, rng: random.Random) -> list[Pair]:
    """Pares do torneio: todo id joga `games_per_bot` partidas contadas, metade de cada cor.

    São `games_per_bot / 2` rodadas; em cada uma a população é embaralhada e pareada, e cada
    par joga as duas partidas. Quem sobra numa rodada ímpar joga um par extra contra um
    adversário sorteado, contado só para ele.
    """
    validate_games_per_bot(games_per_bot)
    if len(ids) < 2:
        raise ValueError(f"o torneio precisa de pelo menos 2 bots, recebido {len(ids)}")
    pairs: list[Pair] = []
    for _ in range(games_per_bot // 2):
        shuffled = list(ids)
        rng.shuffle(shuffled)
        pairs.extend(
            Pair(shuffled[index], shuffled[index + 1], rng.getrandbits(SEED_BITS))
            for index in range(0, len(shuffled) - 1, 2)
        )
        if len(shuffled) % 2 == 1:
            leftover = shuffled[-1]
            opponent = rng.choice(shuffled[:-1])
            pairs.append(Pair(leftover, opponent, rng.getrandbits(SEED_BITS), False))
    return pairs


def pair_outcome(first_as_white: MatchResult, second_as_white: MatchResult) -> PairOutcome:
    """Soma, para cada bot, a nota do lado que ele jogou em cada uma das duas partidas."""
    return PairOutcome(
        first_total=first_as_white.white_score + second_as_white.black_score,
        second_total=first_as_white.black_score + second_as_white.white_score,
    )


def score_bots(pairs: Sequence[Pair], outcomes: Sequence[PairOutcome]) -> dict[int, float]:
    """Nota de cada bot: média das notas das partidas que contam para ele."""
    totals: defaultdict[int, float] = defaultdict(float)
    games: defaultdict[int, int] = defaultdict(int)
    for pair, outcome in zip(pairs, outcomes, strict=True):
        totals[pair.first] += outcome.first_total
        games[pair.first] += 2
        if pair.counts_for_second:
            totals[pair.second] += outcome.second_total
            games[pair.second] += 2
    return {bot: totals[bot] / games[bot] for bot in games}


def play_pair(
    first: neat.DefaultGenome,
    second: neat.DefaultGenome,
    seed: int,
    config: neat.Config,
    max_plies: int,
) -> PairOutcome:
    """Joga as duas partidas do par; jogadores e abertura derivam de `seed`."""
    networks = (create_network(first, config), create_network(second, config))

    def play(white: int, black: int) -> MatchResult:
        # Jogadores novos por partida: cada uma se reproduz sozinha a partir de `seed`.
        players = [
            NetworkPlayer(networks[index], name=f"Bot {index + 1}", seed=seed + 1 + index)
            for index in range(2)
        ]
        return play_match(players[white], players[black], max_plies=max_plies, seed=seed)

    return pair_outcome(play(white=0, black=1), play(white=1, black=0))


@dataclass(frozen=True)
class WorkerContext:
    """O que cada processo worker recebe uma vez: o config das redes e o limite de lances."""

    config: neat.Config
    max_plies: int


# Estado deste processo worker, montado uma vez por `_init_worker`.
_worker_context: WorkerContext | None = None


def _init_worker(config: neat.Config, max_plies: int) -> None:
    global _worker_context
    _worker_context = WorkerContext(config, max_plies)


def worker_context() -> WorkerContext:
    """Contexto do worker atual; tarefas enviadas ao pool do treino o leem daqui."""
    assert _worker_context is not None
    return _worker_context


def _play_pair_task(task: tuple[neat.DefaultGenome, neat.DefaultGenome, int]) -> PairOutcome:
    first, second, seed = task
    context = worker_context()
    return play_pair(first, second, seed, context.config, context.max_plies)


@contextmanager
def create_pool(config: neat.Config, workers: int, max_plies: int) -> Iterator[Pool]:
    """Pool de workers para o treino todo; cada worker recebe a config uma vez."""
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, initializer=_init_worker, initargs=(config, max_plies)) as pool:
        yield pool


class TournamentEvaluator:
    """Função de avaliação do NEAT: cada geração é um torneio entre os genomas da população."""

    def __init__(
        self,
        pool: Pool,
        workers: int,
        games_per_bot: int,
        seed: int,
        first_generation: int = 0,
    ):
        validate_games_per_bot(games_per_bot)
        self._pool = pool
        self._workers = workers
        self._games_per_bot = games_per_bot
        self._seed = seed
        self.generation = first_generation

    def __call__(self, genomes: list[tuple[int, neat.DefaultGenome]], config: neat.Config) -> None:
        # O pareamento deriva da seed e da geração: refazer a geração refaz o torneio.
        rng = random.Random(f"{self._seed}:{self.generation}")
        self.generation += 1
        by_id = dict(genomes)
        pairs = make_pairs(list(by_id), self._games_per_bot, rng)
        tasks = [(by_id[pair.first], by_id[pair.second], pair.seed) for pair in pairs]
        chunksize = max(1, len(tasks) // (self._workers * 8))
        outcomes = self._pool.map(_play_pair_task, tasks, chunksize=chunksize)
        for bot, score in score_bots(pairs, outcomes).items():
            by_id[bot].fitness = score  # pyright: ignore[reportAttributeAccessIssue]
