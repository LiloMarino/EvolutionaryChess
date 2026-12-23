"""Régua: o campeão de cada geração joga contra dois adversários fixos, o RandomPlayer e o
MaterialPlayer, fora da nota do torneio."""

import csv
import random
from dataclasses import astuple, dataclass, fields
from enum import Enum
from multiprocessing.pool import Pool
from pathlib import Path

import neat
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from neat.reporting import BaseReporter

from evochess.match import MatchResult, Termination, play_match
from evochess.players import MaterialPlayer, NetworkPlayer, Player, RandomPlayer
from evochess.training.neat_setup import create_network
from evochess.training.run_dir import RunDir
from evochess.training.tournament import (
    SEED_BITS,
    validate_even_games,
    worker_context,
)

POINTS_CURVE_LABEL = "% de pontos (só mate vence)"
SCORE_CURVE_LABEL = "Nota média da partida (cortada: decide o material)"
CHANCE_LABEL = "50% = igual ao acaso"
PERCENT = 100


def validate_ruler_games(ruler_games: int) -> None:
    validate_even_games("ruler_games", ruler_games)


class RulerOpponent(Enum):
    """Os degraus da régua, do mais fácil ao mais difícil; o valor é o nome do jogador."""

    RANDOM = "RandomPlayer"
    MATERIAL = "MaterialPlayer"

    def create_player(self, seed: int) -> Player:
        if self is RulerOpponent.MATERIAL:
            return MaterialPlayer(seed=seed)
        return RandomPlayer(seed=seed)


@dataclass(frozen=True)
class RulerGameSpec:
    """Uma partida da régua: a cor do campeão e a seed da abertura e dos jogadores."""

    champion_is_white: bool
    seed: int


@dataclass(frozen=True)
class RulerGame:
    """O que a régua guarda de uma partida, já do ponto de vista do campeão."""

    champion_is_white: bool
    termination: Termination
    # Material do campeão menos o do adversário no fim da partida.
    champion_material_diff: int
    champion_score: float

    @staticmethod
    def from_match(result: MatchResult, champion_is_white: bool) -> "RulerGame":
        sign = 1 if champion_is_white else -1
        return RulerGame(
            champion_is_white=champion_is_white,
            termination=result.termination,
            champion_material_diff=sign * result.material_diff,
            champion_score=result.white_score if champion_is_white else result.black_score,
        )


@dataclass(frozen=True)
class RulerRow:
    """Uma linha do `ruler.csv` (contra o RandomPlayer) ou do `ruler_material.csv` (contra o
    MaterialPlayer): a régua de uma geração contra um adversário. `points_pct` vai de 0 a 100 e
    `avg_score_d5` é a nota média de 0 a 1."""

    generation: int
    games: int
    wins: int
    draws: int
    losses: int
    cutoff_ahead: int
    cutoff_even: int
    cutoff_behind: int
    points: float
    points_pct: float
    avg_score_d5: float


CSV_COLUMNS = [field.name for field in fields(RulerRow)]


def make_ruler_schedule(ruler_games: int, seed: int, generation: int) -> list[RulerGameSpec]:
    """As partidas da geração contra cada adversário: cada abertura sorteada é jogada com o
    campeão de brancas e de pretas. As seeds derivam da seed da execução e da geração."""
    validate_ruler_games(ruler_games)
    return draw_ruler_specs(random.Random(f"{seed}:ruler:{generation}"), ruler_games)


def draw_ruler_specs(rng: random.Random, games: int) -> list[RulerGameSpec]:
    """`games` partidas contra um adversário fixo: cada abertura sorteada de `rng` é jogada com
    o campeão de brancas e de pretas."""
    specs: list[RulerGameSpec] = []
    for _ in range(games // 2):
        opening_seed = rng.getrandbits(SEED_BITS)
        specs.append(RulerGameSpec(True, opening_seed))
        specs.append(RulerGameSpec(False, opening_seed))
    return specs


def aggregate(generation: int, games: list[RulerGame]) -> RulerRow:
    """Conta a régua de uma geração.

    Vitória e derrota são só xeque-mate (dado e levado pelo campeão); empate é toda partida
    sem mate, inclusive as cortadas no limite, que também entram em uma das três colunas de
    material. A nota D5 é a média da nota do lado do campeão.
    """
    wins = losses = cutoff_ahead = cutoff_even = cutoff_behind = 0
    for game in games:
        if game.termination is Termination.CHECKMATE:
            if game.champion_score == 1.0:
                wins += 1
            else:
                losses += 1
        elif game.termination is Termination.PLY_LIMIT:
            if game.champion_material_diff > 0:
                cutoff_ahead += 1
            elif game.champion_material_diff == 0:
                cutoff_even += 1
            else:
                cutoff_behind += 1
    total = len(games)
    draws = total - wins - losses
    points = wins + 0.5 * draws
    return RulerRow(
        generation=generation,
        games=total,
        wins=wins,
        draws=draws,
        losses=losses,
        cutoff_ahead=cutoff_ahead,
        cutoff_even=cutoff_even,
        cutoff_behind=cutoff_behind,
        points=points,
        points_pct=PERCENT * points / total,
        avg_score_d5=sum(game.champion_score for game in games) / total,
    )


def play_ruler_game(
    genome: neat.DefaultGenome,
    spec: RulerGameSpec,
    config: neat.Config,
    max_plies: int,
    opponent: RulerOpponent = RulerOpponent.RANDOM,
) -> RulerGame:
    """Joga uma partida da régua contra `opponent`; jogadores e abertura derivam de
    `spec.seed`."""
    return play_champion_game(
        genome, spec, config, max_plies, opponent.create_player(spec.seed + 2)
    )


def play_champion_game(
    genome: neat.DefaultGenome,
    spec: RulerGameSpec,
    config: neat.Config,
    max_plies: int,
    opponent_player: Player,
) -> RulerGame:
    """Joga uma partida do campeão contra um jogador já criado, na cor de `spec`; o campeão e a
    abertura derivam de `spec.seed`."""
    champion = NetworkPlayer(create_network(genome, config), name="Campeão", seed=spec.seed + 1)
    white, black = (
        (champion, opponent_player) if spec.champion_is_white else (opponent_player, champion)
    )
    result = play_match(white, black, max_plies=max_plies, seed=spec.seed)
    return RulerGame.from_match(result, spec.champion_is_white)


def _play_ruler_task(
    task: tuple[neat.DefaultGenome, RulerGameSpec, RulerOpponent],
) -> RulerGame:
    genome, spec, opponent = task
    context = worker_context()
    return play_ruler_game(genome, spec, context.config, context.max_plies, opponent)


def ruler_paths(run: RunDir, opponent: RulerOpponent) -> tuple[Path, Path]:
    """CSV e gráfico da régua contra `opponent` na pasta da execução."""
    if opponent is RulerOpponent.MATERIAL:
        return run.ruler_material_csv_path, run.ruler_material_plot_path
    return run.ruler_csv_path, run.ruler_plot_path


def append_row(row: RulerRow, path: Path) -> None:
    """Grava a linha da geração no CSV. As linhas dessa geração em diante que já estavam lá
    saem: ao retomar de um checkpoint, essas gerações são jogadas de novo e não duplicam."""
    kept = (
        [old for old in read_rows(path) if old.generation < row.generation] if path.exists() else []
    )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(astuple(old) for old in [*kept, row])


def read_rows(path: Path) -> list[RulerRow]:
    with path.open(newline="", encoding="utf-8") as file:
        return [
            RulerRow(
                generation=int(record["generation"]),
                games=int(record["games"]),
                wins=int(record["wins"]),
                draws=int(record["draws"]),
                losses=int(record["losses"]),
                cutoff_ahead=int(record["cutoff_ahead"]),
                cutoff_even=int(record["cutoff_even"]),
                cutoff_behind=int(record["cutoff_behind"]),
                points=float(record["points"]),
                points_pct=float(record["points_pct"]),
                avg_score_d5=float(record["avg_score_d5"]),
            )
            for record in csv.DictReader(file)
        ]


def plot_ruler(
    csv_path: Path, plot_path: Path, opponent: RulerOpponent = RulerOpponent.RANDOM
) -> None:
    """Gráfico com uma geração por ponto, lendo o CSV inteiro da régua contra `opponent`."""
    rows = read_rows(csv_path)
    games = rows[-1].games
    generations = [row.generation for row in rows]

    figure = Figure(figsize=(9, 5), layout="constrained")
    axes = figure.subplots()
    axes.plot(
        generations,
        [row.points_pct for row in rows],
        marker="o",
        color="#1f77b4",
        label=POINTS_CURVE_LABEL,
    )
    axes.plot(
        generations,
        [PERCENT * row.avg_score_d5 for row in rows],
        marker="s",
        color="#d95f02",
        label=SCORE_CURVE_LABEL,
    )
    axes.axhline(50, color="gray", linestyle="--", linewidth=1, label=CHANCE_LABEL)
    axes.set_ylim(0, PERCENT)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.set_xlabel("Geração")
    axes.set_ylabel(f"% (de {games} partidas por geração)")
    axes.set_title(
        f"Campeão de cada geração contra o {opponent.value} (de {games} partidas por geração)"
    )
    axes.grid(alpha=0.3)
    axes.legend(loc="lower right")
    figure.savefig(plot_path, dpi=120)


def format_number(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}".replace(".", ",")


def format_result(row: RulerRow) -> str:
    points = format_number(row.points, 0 if row.points.is_integer() else 1)
    return (
        f"{points} de {row.games} pontos ({row.points_pct:.0f}%) — "
        f"{row.wins} V, {row.draws} E, {row.losses} D; "
        f"nota média {format_number(row.avg_score_d5, 2)}"
    )


def format_line(row: RulerRow, material: RulerRow | None = None) -> str:
    """Linha da régua da geração: contra o aleatório e, se houver, contra o material."""
    line = f"Régua: {format_result(row)}"
    if material is not None:
        line += f" | contra material: {format_result(material)}"
    return line


class RulerReporter(BaseReporter):
    """Depois de cada geração, joga a régua do campeão dela no pool do torneio, contra cada
    adversário, e grava um CSV e um gráfico por adversário. Registrado depois do reporter de
    progresso, a linha da régua vem depois da do torneio."""

    def __init__(self, run: RunDir, pool: Pool, ruler_games: int, seed: int) -> None:
        validate_ruler_games(ruler_games)
        self._run = run
        self._pool = pool
        self._ruler_games = ruler_games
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
        # As mesmas aberturas para os dois adversários, numa leva só no pool.
        specs = make_ruler_schedule(self._ruler_games, self._seed, self._generation)
        opponents = list(RulerOpponent)
        tasks = [(best_genome, spec, opponent) for opponent in opponents for spec in specs]
        games = self._pool.map(_play_ruler_task, tasks)
        rows: dict[RulerOpponent, RulerRow] = {}
        for index, opponent in enumerate(opponents):
            opponent_games = games[index * len(specs) : (index + 1) * len(specs)]
            rows[opponent] = aggregate(self._generation, opponent_games)
            csv_path, plot_path = ruler_paths(self._run, opponent)
            append_row(rows[opponent], csv_path)
            plot_ruler(csv_path, plot_path, opponent)
        print(format_line(rows[RulerOpponent.RANDOM], rows[RulerOpponent.MATERIAL]), flush=True)
