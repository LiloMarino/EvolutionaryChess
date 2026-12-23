"""Torneio de uma geração: pareamento ida e volta, partidas em paralelo e nota de cada bot."""

import multiprocessing
import random
import signal
import threading
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.pool import Pool

import neat

from evochess.match import MatchResult, play_match
from evochess.players import NetworkPlayer, StockfishPlayer
from evochess.training.neat_setup import create_network
from evochess.training.run_dir import RunDir, load_champion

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
class HallPair:
    """Duas partidas com a mesma abertura (`seed`) entre um bot da população e um campeão do
    hall: o bot joga de brancas numa e de pretas na outra. `hall_index` é a posição do campeão
    na lista do hall da geração; só `bot` recebe nota."""

    bot: int
    hall_index: int
    seed: int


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


def validate_hall(hall_games: int, hall_size: int, games_per_bot: int) -> None:
    """Partidas contra o hall: contagem par, menor que `games_per_bot` (sobram partidas entre
    irmãos), e pelo menos um campeão sorteado por geração."""
    if hall_games < 0 or hall_games % 2 != 0:
        raise ValueError(f"hall_games deve ser par e pelo menos 0, recebido {hall_games}")
    if hall_games >= games_per_bot:
        raise ValueError(
            f"hall_games ({hall_games}) deve ser menor que games_per_bot ({games_per_bot})"
        )
    if hall_size < 1:
        raise ValueError(f"hall_size deve ser pelo menos 1, recebido {hall_size}")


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


def hall_rng(seed: int, generation: int) -> random.Random:
    """Rng próprio do hall (sorteio dos campeões e dos pares), derivado da seed e da geração;
    o rng do pareamento dos irmãos é outro."""
    return random.Random(f"{seed}:hall:{generation}")


def draw_hall(rng: random.Random, generation: int, hall_size: int) -> list[int]:
    """Gerações dos campeões do hall: até `hall_size` sorteadas entre `0..generation-1`."""
    return rng.sample(range(generation), min(hall_size, generation))


def make_hall_pairs(
    ids: Sequence[int], hall_games: int, hall_count: int, rng: random.Random
) -> list[HallPair]:
    """Cada id joga `hall_games` partidas, metade de cada cor, contra campeões do hall.

    São `hall_games / 2` pares por id, cada um contra um campeão sorteado das `hall_count`
    posições do hall.
    """
    if hall_games == 0:
        return []
    if hall_count < 1:
        raise ValueError("o hall precisa de pelo menos 1 campeão")
    return [
        HallPair(bot, rng.randrange(hall_count), rng.getrandbits(SEED_BITS))
        for bot in ids
        for _ in range(hall_games // 2)
    ]


def pair_outcome(first_as_white: MatchResult, second_as_white: MatchResult) -> PairOutcome:
    """Soma, para cada bot, a nota do lado que ele jogou em cada uma das duas partidas."""
    return PairOutcome(
        first_total=first_as_white.white_score + second_as_white.black_score,
        second_total=first_as_white.black_score + second_as_white.white_score,
    )


def score_bots(
    pairs: Sequence[Pair],
    outcomes: Sequence[PairOutcome],
    hall_pairs: Sequence[HallPair] = (),
    hall_outcomes: Sequence[PairOutcome] = (),
) -> dict[int, float]:
    """Nota de cada bot: média das notas das partidas que contam para ele, contra irmãos e
    contra o hall. O campeão do hall não recebe nota."""
    totals: defaultdict[int, float] = defaultdict(float)
    games: defaultdict[int, int] = defaultdict(int)
    for pair, outcome in zip(pairs, outcomes, strict=True):
        totals[pair.first] += outcome.first_total
        games[pair.first] += 2
        if pair.counts_for_second:
            totals[pair.second] += outcome.second_total
            games[pair.second] += 2
    for hall_pair, outcome in zip(hall_pairs, hall_outcomes, strict=True):
        totals[hall_pair.bot] += outcome.first_total
        games[hall_pair.bot] += 2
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
class StockfishSettings:
    """Como abrir o Stockfish da liga em cada worker: o executável, o Elo e o tempo por lance."""

    path: str
    elo: int
    move_time: float

    def create_player(self) -> StockfishPlayer:
        return StockfishPlayer(self.path, self.elo, self.move_time)


@dataclass(frozen=True)
class WorkerContext:
    """O que cada processo worker recebe uma vez: o config das redes, o limite de lances e,
    com o Stockfish na liga, como abri-lo."""

    config: neat.Config
    max_plies: int
    stockfish: StockfishSettings | None = None


# Estado deste processo worker, montado uma vez por `_init_worker`.
_worker_context: WorkerContext | None = None
# O Stockfish deste worker, aberto na primeira partida da liga contra ele.
_worker_stockfish: StockfishPlayer | None = None


def _init_worker(
    config: neat.Config, max_plies: int, stockfish: StockfishSettings | None = None
) -> None:
    global _worker_context
    _worker_context = WorkerContext(config, max_plies, stockfish)


def _init_pool_worker(
    config: neat.Config, max_plies: int, stockfish: StockfishSettings | None = None
) -> None:
    # O Ctrl+C do terminal chega a todos os processos do console: quem interrompe o treino é o
    # processo principal, que derruba o pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _init_worker(config, max_plies, stockfish)


def worker_context() -> WorkerContext:
    """Contexto do worker atual; tarefas enviadas ao pool do treino o leem daqui."""
    assert _worker_context is not None
    return _worker_context


def worker_stockfish() -> StockfishPlayer:
    """O Stockfish deste worker: aberto uma vez por processo, na primeira chamada, e fechado
    quando o worker sai. Um motor por partida custaria a abertura do processo a cada vez."""
    global _worker_stockfish
    if _worker_stockfish is None:
        settings = worker_context().stockfish
        if settings is None:
            raise RuntimeError("o pool foi criado sem o Stockfish")
        _worker_stockfish = settings.create_player()
        # O motor roda numa thread própria, que não é daemon: ao sair, o interpretador espera as
        # threads acabarem antes do `atexit` (e dos finalizadores do multiprocessing), então o
        # worker nunca sairia. `threading._register_atexit` roda antes dessa espera; é o gancho
        # que o `concurrent.futures` usa para fechar as threads dele.
        threading._register_atexit(_worker_stockfish.close)  # pyright: ignore[reportAttributeAccessIssue]
    return _worker_stockfish


def _play_pair_task(task: tuple[neat.DefaultGenome, neat.DefaultGenome, int]) -> PairOutcome:
    first, second, seed = task
    context = worker_context()
    return play_pair(first, second, seed, context.config, context.max_plies)


@contextmanager
def create_pool(
    config: neat.Config,
    workers: int,
    max_plies: int,
    stockfish: StockfishSettings | None = None,
) -> Iterator[Pool]:
    """Pool de workers para o treino todo; cada worker recebe a config uma vez.

    No fim sem erro, os workers saem sozinhos (`close` e `join`), e cada um fecha o Stockfish que
    abriu; com erro, o pool é derrubado (`terminate`), e o Stockfish de cada worker sai ao ver a
    entrada dele fechar."""
    context = multiprocessing.get_context("spawn")
    pool = context.Pool(
        workers, initializer=_init_pool_worker, initargs=(config, max_plies, stockfish)
    )
    try:
        yield pool
    except BaseException:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()


class TournamentEvaluator:
    """Função de avaliação do NEAT: cada geração é um torneio entre os genomas da população,
    com parte das partidas contra campeões de gerações passadas (o hall)."""

    def __init__(
        self,
        pool: Pool,
        workers: int,
        games_per_bot: int,
        seed: int,
        run: RunDir,
        hall_games: int,
        hall_size: int,
        first_generation: int = 0,
    ):
        validate_games_per_bot(games_per_bot)
        validate_hall(hall_games, hall_size, games_per_bot)
        self._pool = pool
        self._workers = workers
        self._games_per_bot = games_per_bot
        self._seed = seed
        self._run = run
        self._hall_games = hall_games
        self._hall_size = hall_size
        self.generation = first_generation

    def __call__(self, genomes: list[tuple[int, neat.DefaultGenome]], config: neat.Config) -> None:
        generation = self.generation
        self.generation += 1
        by_id = dict(genomes)
        ids = list(by_id)
        # Os campeões 0..g-1 estão em disco ao avaliar a geração g: o ChampionReporter grava o
        # de cada geração ao terminá-la, e uma execução retomada já os tem de antes.
        rng_hall = hall_rng(self._seed, generation)
        hall = (
            [
                load_champion(self._run.champion_path(champion_generation))
                for champion_generation in draw_hall(rng_hall, generation, self._hall_size)
            ]
            if self._hall_games > 0
            else []
        )
        hall_games = self._hall_games if hall else 0
        # O pareamento dos irmãos deriva da seed e da geração: refazer a geração refaz o torneio.
        rng = random.Random(f"{self._seed}:{generation}")
        pairs = make_pairs(ids, self._games_per_bot - hall_games, rng)
        hall_pairs = make_hall_pairs(ids, hall_games, len(hall), rng_hall)
        tasks = [(by_id[pair.first], by_id[pair.second], pair.seed) for pair in pairs]
        tasks += [(by_id[pair.bot], hall[pair.hall_index], pair.seed) for pair in hall_pairs]
        chunksize = max(1, len(tasks) // (self._workers * 8))
        outcomes = self._pool.map(_play_pair_task, tasks, chunksize=chunksize)
        scores = score_bots(pairs, outcomes[: len(pairs)], hall_pairs, outcomes[len(pairs) :])
        for bot, score in scores.items():
            by_id[bot].fitness = score  # pyright: ignore[reportAttributeAccessIssue]
