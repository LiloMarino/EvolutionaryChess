"""Liga de campeões: o campeão de cada rodada joga contra campeões antigos e contra o
RandomPlayer, e o Elo de todos é refeito com as partidas acumuladas."""

import csv
import math
import random
from collections import defaultdict
from dataclasses import astuple, dataclass, fields
from multiprocessing.pool import Pool
from pathlib import Path

import neat
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from neat.reporting import BaseReporter

from evochess.training.ruler import RulerGameSpec, draw_ruler_specs, format_number, play_ruler_game
from evochess.training.run_dir import RunDir, load_champion
from evochess.training.tournament import (
    SEED_BITS,
    play_pair,
    validate_even_games,
    worker_context,
)

RANDOM_NAME = "random"
MEMBER_PREFIX = "gen-"
# Elo: a nota esperada de A contra B é 1 / (1 + 10 ** ((R_B - R_A) / ELO_SCALE)).
ELO_SCALE = 400
# Cada par que se enfrentou ganha uma partida fictícia empatada: 100% dos pontos não vira Elo
# infinito.
FICTITIOUS_GAMES = 1
FICTITIOUS_SCORE = 0.5
FIT_TOLERANCE = 1e-6
FIT_MAX_ITERATIONS = 10_000
# Teto do passo de cada atualização, em pontos de Elo.
MAX_STEP = 400.0
ELO_ANCHOR_LABEL = "RandomPlayer (âncora, Elo 0)"
ELO_SCALE_NOTE = (
    "Elo é uma régua relativa: 200 pontos de diferença ≈ 76% dos pontos; 400 ≈ 91%; 0 = 50%."
)


def validate_league(league_every: int, league_opponents: int, league_games: int) -> None:
    """`league_every` 0 desliga a liga; ligada, cada rodada joga `league_games` partidas (par,
    metade de cada cor) contra cada um de até `league_opponents` campeões antigos."""
    if league_every < 0:
        raise ValueError(f"league_every deve ser pelo menos 0, recebido {league_every}")
    if league_opponents < 1:
        raise ValueError(f"league_opponents deve ser pelo menos 1, recebido {league_opponents}")
    validate_even_games("league_games", league_games)


def member_name(generation: int) -> str:
    """Nome estável do campeão da geração na liga e nos CSVs: `gen-0005`."""
    return f"{MEMBER_PREFIX}{generation:04d}"


def member_generation(name: str) -> int:
    return int(name.removeprefix(MEMBER_PREFIX))


@dataclass(frozen=True)
class LeagueRow:
    """Uma linha do `league.csv`: `games` partidas de `player_a` contra `player_b` na rodada
    `generation`. `score_a` é a soma das notas de 0 a 1 de `player_a` nessas partidas."""

    generation: int
    player_a: str
    player_b: str
    games: int
    score_a: float


CSV_COLUMNS = [field.name for field in fields(LeagueRow)]


def expected_score(rating_a: float, rating_b: float) -> float:
    return 1 / (1 + 10 ** ((rating_b - rating_a) / ELO_SCALE))


def fit_elo(
    rows: list[LeagueRow],
    anchor: str = RANDOM_NAME,
    tolerance: float = FIT_TOLERANCE,
    max_iterations: int = FIT_MAX_ITERATIONS,
) -> dict[str, float]:
    """Elo de cada jogador por máxima verossimilhança, com todas as partidas de `rows`.

    O placar fracionário entra direto: com `s` pontos em `n` partidas de A contra B, a
    verossimilhança do par é `s * ln(E) + (n - s) * ln(1 - E)`, com E a nota esperada de A.
    Cada par ganha uma partida fictícia empatada. A âncora fica fixa em 0 e os demais sobem
    pela atualização de Newton, um jogador por vez, até o maior passo caber em `tolerance`.
    """
    pair_totals: defaultdict[tuple[str, str], list[float]] = defaultdict(
        lambda: [FICTITIOUS_SCORE, FICTITIOUS_GAMES]
    )
    for row in rows:
        # Chave com a ordem alfabética: A contra B e B contra A somam no mesmo par.
        if row.player_a < row.player_b:
            key, score = (row.player_a, row.player_b), row.score_a
        else:
            key, score = (row.player_b, row.player_a), row.games - row.score_a
        pair_totals[key][0] += score
        pair_totals[key][1] += row.games

    # Para cada jogador: (adversário, pontos dele, partidas) de cada par em que jogou.
    results: defaultdict[str, list[tuple[str, float, float]]] = defaultdict(list)
    for (first, second), (score, games) in pair_totals.items():
        results[first].append((second, score, games))
        results[second].append((first, games - score, games))

    ratings = {name: 0.0 for name in results}
    # Derivada da log-verossimilhança em R vale `k * gradient`; a segunda, `-k² * hessian`.
    k = math.log(10) / ELO_SCALE
    for _ in range(max_iterations):
        largest_step = 0.0
        for name, matchups in results.items():
            if name == anchor:
                continue
            gradient = hessian = 0.0
            for other, score, games in matchups:
                expected = expected_score(ratings[name], ratings[other])
                gradient += score - games * expected
                hessian += games * expected * (1 - expected)
            step = max(-MAX_STEP, min(MAX_STEP, gradient / (k * hessian)))
            ratings[name] += step
            largest_step = max(largest_step, abs(step))
        if largest_step < tolerance:
            break
    return ratings


@dataclass(frozen=True)
class LeagueTask:
    """Uma jogada do campeão da rodada: um par (2 partidas) contra o campeão de
    `opponent_generation`, ou uma partida contra o RandomPlayer quando é `None`. A cor do
    campeão só importa contra o RandomPlayer; no par ele joga as duas."""

    opponent_generation: int | None
    seed: int
    champion_is_white: bool = True

    @property
    def games(self) -> int:
        return 2 if self.opponent_generation is not None else 1


def make_league_schedule(
    league_every: int, league_opponents: int, league_games: int, seed: int, generation: int
) -> list[LeagueTask]:
    """As jogadas da rodada da geração: `league_games / 2` pares com cada um de até
    `league_opponents` membros anteriores sorteados, e `league_games` partidas contra o
    RandomPlayer. Sorteio e seeds derivam da seed da execução e da geração."""
    validate_league(league_every, league_opponents, league_games)
    rng = random.Random(f"{seed}:league:{generation}")
    members = range(0, generation, league_every)
    opponents = sorted(rng.sample(members, min(league_opponents, len(members))))
    tasks = [
        LeagueTask(opponent, rng.getrandbits(SEED_BITS))
        for opponent in opponents
        for _ in range(league_games // 2)
    ]
    tasks += [
        LeagueTask(None, spec.seed, spec.champion_is_white)
        for spec in draw_ruler_specs(rng, league_games)
    ]
    return tasks


def _play_league_task(
    task: tuple[neat.DefaultGenome, neat.DefaultGenome | None, LeagueTask],
) -> float:
    """Nota do campeão nas partidas da jogada."""
    champion, opponent, league_task = task
    context = worker_context()
    if opponent is not None:
        return play_pair(
            champion, opponent, league_task.seed, context.config, context.max_plies
        ).first_total
    spec = RulerGameSpec(league_task.champion_is_white, league_task.seed)
    return play_ruler_game(champion, spec, context.config, context.max_plies).champion_score


def read_rows(path: Path) -> list[LeagueRow]:
    with path.open(newline="", encoding="utf-8") as file:
        return [
            LeagueRow(
                generation=int(record["generation"]),
                player_a=record["player_a"],
                player_b=record["player_b"],
                games=int(record["games"]),
                score_a=float(record["score_a"]),
            )
            for record in csv.DictReader(file)
        ]


def write_round(path: Path, generation: int, new_rows: list[LeagueRow]) -> list[LeagueRow]:
    """Grava a rodada `generation` no CSV e devolve todas as linhas dele. As rodadas de
    `generation` em diante que já estavam lá saem, então refazer uma rodada não duplica."""
    kept = [row for row in read_rows(path) if row.generation < generation] if path.exists() else []
    rows = kept + new_rows
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(astuple(row) for row in rows)
    return rows


def write_elo(path: Path, ratings: dict[str, float]) -> None:
    """Elo de cada campeão-membro, em ordem de geração. O RandomPlayer fica de fora: é a
    âncora, sempre em 0."""
    members = sorted(
        (member_generation(name), elo) for name, elo in ratings.items() if name != RANDOM_NAME
    )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["generation", "elo"])
        writer.writerows(members)


def read_elo(path: Path) -> list[tuple[int, float]]:
    with path.open(newline="", encoding="utf-8") as file:
        return [
            (int(record["generation"]), float(record["elo"])) for record in csv.DictReader(file)
        ]


def plot_elo(csv_path: Path, plot_path: Path) -> None:
    """Gráfico do Elo de cada campeão-membro, lendo o `elo.csv` inteiro."""
    members = read_elo(csv_path)

    figure = Figure(figsize=(9, 5), layout="constrained")
    axes = figure.subplots()
    axes.plot(
        [generation for generation, _ in members],
        [elo for _, elo in members],
        marker="o",
        color="#1f77b4",
        label="Campeão da liga",
    )
    axes.axhline(0, color="gray", linestyle="--", linewidth=1, label=ELO_ANCHOR_LABEL)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.set_xlabel("Geração do campeão")
    axes.set_ylabel("Elo")
    axes.set_title(f"Elo dos campeões da liga ({len(members)} membros, ajuste mais recente)")
    axes.grid(alpha=0.3)
    axes.legend(loc="best")
    figure.supxlabel(ELO_SCALE_NOTE, fontsize="small")
    figure.savefig(plot_path, dpi=120)


def format_line(generation: int, elo: float, games: int, members: int) -> str:
    return (
        f"Liga: campeão da geração {generation} com Elo {format_number(round(elo), 0)} "
        f"({games} partidas nesta rodada, {members} {'membro' if members == 1 else 'membros'})"
    )


class LeagueReporter(BaseReporter):
    """Nas gerações múltiplas de `league_every`, joga a rodada da liga do campeão da geração no
    pool do torneio, refaz o Elo com todas as partidas e grava CSVs e gráfico. Registrado
    depois da régua, a linha da liga vem depois da dela."""

    def __init__(
        self,
        run: RunDir,
        pool: Pool,
        league_every: int,
        league_opponents: int,
        league_games: int,
        seed: int,
    ) -> None:
        validate_league(league_every, league_opponents, league_games)
        if league_every == 0:
            raise ValueError("league_every 0 desliga a liga: o reporter não é criado")
        self._run = run
        self._pool = pool
        self._league_every = league_every
        self._league_opponents = league_opponents
        self._league_games = league_games
        self._seed = seed
        self._generation = 0

    def __getstate__(self) -> dict[str, object]:
        # O checkpoint serializa o conjunto de reporters; o pool vive só nesta execução.
        return {**self.__dict__, "_pool": None}

    def start_generation(self, generation: int) -> None:
        self._generation = generation

    def post_evaluate(
        self,
        config: neat.Config,
        population: dict[int, neat.DefaultGenome],
        species: neat.DefaultSpeciesSet,
        best_genome: neat.DefaultGenome,
    ) -> None:
        if self._generation % self._league_every != 0:
            return
        tasks = make_league_schedule(
            self._league_every,
            self._league_opponents,
            self._league_games,
            self._seed,
            self._generation,
        )
        # Os campeões das rodadas anteriores estão em disco: o ChampionReporter grava um por
        # geração. A chave `None` é o RandomPlayer, que não tem genoma.
        opponents: dict[int | None, neat.DefaultGenome | None] = {None: None}
        for task in tasks:
            if task.opponent_generation is not None:
                opponents[task.opponent_generation] = load_champion(
                    self._run.champion_path(task.opponent_generation)
                )
        scores = self._pool.map(
            _play_league_task,
            [(best_genome, opponents[task.opponent_generation], task) for task in tasks],
        )
        champion = member_name(self._generation)
        new_rows = [
            LeagueRow(
                self._generation,
                champion,
                RANDOM_NAME
                if task.opponent_generation is None
                else member_name(task.opponent_generation),
                task.games,
                score,
            )
            for task, score in zip(tasks, scores, strict=True)
        ]
        rows = write_round(self._run.league_csv_path, self._generation, new_rows)
        ratings = fit_elo(rows)
        write_elo(self._run.elo_csv_path, ratings)
        plot_elo(self._run.elo_csv_path, self._run.elo_plot_path)
        print(
            format_line(
                self._generation,
                ratings[champion],
                sum(row.games for row in new_rows),
                len(ratings) - 1,
            ),
            flush=True,
        )
