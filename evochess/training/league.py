"""Liga de campeões: o campeão de cada rodada joga contra campeões antigos e contra jogadores
fixos (o RandomPlayer, o MaterialPlayer e, se ligado, o Stockfish), e o Elo de todos é refeito com
as partidas acumuladas."""

import csv
import math
import random
from collections import defaultdict
from dataclasses import astuple, dataclass, fields
from enum import Enum
from multiprocessing.pool import Pool
from pathlib import Path

import neat
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from neat.reporting import BaseReporter

from evochess.training.ruler import (
    RulerGameSpec,
    RulerOpponent,
    draw_ruler_specs,
    format_number,
    play_champion_game,
    play_ruler_game,
)
from evochess.training.run_dir import ChampionElo, RunDir, load_champion, save_champion_elo
from evochess.training.tournament import (
    SEED_BITS,
    play_pair,
    validate_even_games,
    worker_context,
    worker_stockfish,
)


class FixedPlayer(Enum):
    """Os jogadores fixos da liga, que não evoluem; o valor é o nome deles nos CSVs."""

    RANDOM = "random"
    MATERIAL = "material"
    STOCKFISH = "stockfish"

    @property
    def label(self) -> str:
        """Nome para a linha impressa e para o gráfico."""
        return FIXED_LABELS[self]


FIXED_LABELS = {
    FixedPlayer.RANDOM: "RandomPlayer",
    FixedPlayer.MATERIAL: "MaterialPlayer",
    FixedPlayer.STOCKFISH: "Stockfish",
}
RANDOM_NAME = FixedPlayer.RANDOM.value
MATERIAL_NAME = FixedPlayer.MATERIAL.value
STOCKFISH_NAME = FixedPlayer.STOCKFISH.value
FIXED_NAMES = {player.value for player in FixedPlayer}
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
ELO_SCALE_NOTE = "200 pontos de diferença ≈ 76% dos pontos; 400 ≈ 91%; 0 = 50%."
# Cor da linha de cada jogador fixo no gráfico do Elo.
FIXED_COLORS = {
    FixedPlayer.RANDOM: "gray",
    FixedPlayer.MATERIAL: "#d95f02",
    FixedPlayer.STOCKFISH: "#2ca02c",
}


@dataclass(frozen=True)
class Anchor:
    """O jogador de Elo fixo da liga, que dá a escala: os outros Elos saem do ajuste."""

    player: FixedPlayer
    elo: float

    @property
    def name(self) -> str:
        return self.player.value

    @property
    def label(self) -> str:
        """Nome e Elo da âncora, como vão no arquivo do campeão: `Stockfish 1320`."""
        return f"{self.player.label} {format_number(self.elo, 0)}"


def league_anchor(stockfish_elo: int | None) -> Anchor:
    """Com o Stockfish na liga, ele é a âncora, no Elo pedido; sem ele, o RandomPlayer em 0."""
    if stockfish_elo is None:
        return Anchor(FixedPlayer.RANDOM, 0.0)
    return Anchor(FixedPlayer.STOCKFISH, float(stockfish_elo))


def scale_note(anchor: Anchor) -> str:
    """Explicação da escala do Elo, que muda com a âncora."""
    if anchor.player is FixedPlayer.STOCKFISH:
        reference = (
            f"Elo ancorado no Stockfish em {format_number(anchor.elo, 0)}, "
            "na escala aproximada de pessoas"
        )
    else:
        reference = "Elo relativo, ancorado no RandomPlayer em 0 (a distância do acaso)"
    return f"{reference}: {ELO_SCALE_NOTE}"


def validate_league(league_every: int, league_opponents: int, league_games: int) -> None:
    """`league_every` 0 desliga a liga; ligada, cada rodada joga `league_games` partidas (par,
    metade de cada cor) contra cada um de até `league_opponents` campeões antigos."""
    if league_every < 0:
        raise ValueError(f"league_every deve ser pelo menos 0, recebido {league_every}")
    if league_opponents < 1:
        raise ValueError(f"league_opponents deve ser pelo menos 1, recebido {league_opponents}")
    validate_even_games("league_games", league_games)


def validate_stockfish(
    league_every: int, stockfish_elo: int | None, stockfish_time: float | None
) -> None:
    """O Stockfish entra só com a liga ligada, e com o Elo e o tempo por lance juntos; sem ele,
    os dois ficam vazios."""
    if (stockfish_elo is None) != (stockfish_time is None):
        raise ValueError("o Elo e o tempo por lance do Stockfish vão juntos")
    if stockfish_elo is None:
        return
    if league_every == 0:
        raise ValueError(
            "o Stockfish joga só na liga, que está desligada (--league-every 0): ligue a liga "
            "ou deixe o Stockfish de fora"
        )
    if stockfish_time is not None and stockfish_time <= 0:
        raise ValueError(
            f"o tempo por lance do Stockfish deve ser positivo, recebido {stockfish_time}"
        )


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
    anchor_elo: float = 0.0,
    tolerance: float = FIT_TOLERANCE,
    max_iterations: int = FIT_MAX_ITERATIONS,
) -> dict[str, float]:
    """Elo de cada jogador por máxima verossimilhança, com todas as partidas de `rows`.

    O placar fracionário entra direto: com `s` pontos em `n` partidas de A contra B, a
    verossimilhança do par é `s * ln(E) + (n - s) * ln(1 - E)`, com E a nota esperada de A.
    Cada par ganha uma partida fictícia empatada. A âncora fica fixa em `anchor_elo` e os demais
    andam pela atualização de Newton, um jogador por vez, até o maior passo caber em
    `tolerance`.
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

    # Todos partem do Elo da âncora: o ajuste só mexe nas diferenças.
    ratings = {name: anchor_elo for name in results}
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
    """Uma jogada do campeão da rodada: um par (2 partidas) contra o campeão da geração
    `opponent`, ou uma partida contra um jogador fixo. A cor do campeão só importa contra o
    jogador fixo; no par ele joga as duas."""

    opponent: int | FixedPlayer
    seed: int
    champion_is_white: bool = True

    @property
    def opponent_generation(self) -> int | None:
        """Geração do campeão adversário; `None` contra um jogador fixo."""
        return None if isinstance(self.opponent, FixedPlayer) else self.opponent

    @property
    def opponent_name(self) -> str:
        """Nome do adversário nos CSVs."""
        if isinstance(self.opponent, FixedPlayer):
            return self.opponent.value
        return member_name(self.opponent)

    @property
    def games(self) -> int:
        return 1 if isinstance(self.opponent, FixedPlayer) else 2


def fixed_players(stockfish: bool) -> list[FixedPlayer]:
    """Os jogadores fixos da liga: o RandomPlayer e o MaterialPlayer sempre, o Stockfish se
    ligado."""
    players = [FixedPlayer.RANDOM, FixedPlayer.MATERIAL]
    return [*players, FixedPlayer.STOCKFISH] if stockfish else players


def make_league_schedule(
    league_every: int,
    league_opponents: int,
    league_games: int,
    seed: int,
    generation: int,
    stockfish: bool = False,
) -> list[LeagueTask]:
    """As jogadas da rodada da geração: `league_games / 2` pares com cada um de até
    `league_opponents` membros anteriores sorteados, e `league_games` partidas contra cada
    jogador fixo, com as mesmas aberturas para todos. Sorteio e seeds derivam da seed da
    execução e da geração."""
    validate_league(league_every, league_opponents, league_games)
    rng = random.Random(f"{seed}:league:{generation}")
    members = range(0, generation, league_every)
    opponents = sorted(rng.sample(members, min(league_opponents, len(members))))
    tasks = [
        LeagueTask(opponent, rng.getrandbits(SEED_BITS))
        for opponent in opponents
        for _ in range(league_games // 2)
    ]
    specs = draw_ruler_specs(rng, league_games)
    tasks += [
        LeagueTask(player, spec.seed, spec.champion_is_white)
        for player in fixed_players(stockfish)
        for spec in specs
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
    if league_task.opponent is FixedPlayer.STOCKFISH:
        stockfish = worker_stockfish()
        stockfish.new_game()
        return play_champion_game(
            champion, spec, context.config, context.max_plies, stockfish
        ).champion_score
    ruler_opponent = (
        RulerOpponent.MATERIAL
        if league_task.opponent is FixedPlayer.MATERIAL
        else RulerOpponent.RANDOM
    )
    return play_ruler_game(
        champion, spec, context.config, context.max_plies, ruler_opponent
    ).champion_score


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
    """Elo de cada campeão-membro, em ordem de geração. Os jogadores fixos ficam de fora: vão
    para o `elo_fixed.csv`."""
    members = sorted(
        (member_generation(name), elo) for name, elo in ratings.items() if name not in FIXED_NAMES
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


@dataclass(frozen=True)
class FixedEloRow:
    """Uma linha do `elo_fixed.csv`: o Elo do jogador fixo `player` no ajuste da rodada
    `generation`."""

    generation: int
    player: str
    elo: float


FIXED_ELO_COLUMNS = [field.name for field in fields(FixedEloRow)]


def read_fixed_elo(path: Path) -> list[FixedEloRow]:
    with path.open(newline="", encoding="utf-8") as file:
        return [
            FixedEloRow(int(record["generation"]), record["player"], float(record["elo"]))
            for record in csv.DictReader(file)
        ]


def write_fixed_elo(path: Path, generation: int, ratings: dict[str, float]) -> list[FixedEloRow]:
    """Grava o Elo dos jogadores fixos no ajuste da rodada `generation` e devolve todas as linhas
    do CSV. Como no `write_round`, as rodadas de `generation` em diante que já estavam lá saem."""
    kept = (
        [row for row in read_fixed_elo(path) if row.generation < generation]
        if path.exists()
        else []
    )
    rows = kept + [
        FixedEloRow(generation, player.value, ratings[player.value])
        for player in FixedPlayer
        if player.value in ratings
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(FIXED_ELO_COLUMNS)
        writer.writerows(astuple(row) for row in rows)
    return rows


def latest_fixed_elo(rows: list[FixedEloRow]) -> dict[FixedPlayer, float]:
    """Elo de cada jogador fixo na rodada mais recente em que ele aparece."""
    latest: dict[FixedPlayer, float] = {}
    for row in sorted(rows, key=lambda row: row.generation):
        latest[FixedPlayer(row.player)] = row.elo
    return latest


def fixed_label(player: FixedPlayer, elo: float, anchor: Anchor) -> str:
    """Rótulo de um jogador fixo no gráfico: o nome, o Elo e se é a âncora."""
    text = f"Elo {format_number(round(elo), 0)}"
    return f"{player.label} ({'âncora, ' if player is anchor.player else ''}{text})"


def draw_fixed_lines(axes: Axes, fixed: dict[FixedPlayer, float], anchor: Anchor) -> None:
    """Uma linha horizontal tracejada por jogador fixo, no Elo mais recente dele. Sem dado dos
    fixos (execução antiga), só a âncora."""
    lines = fixed or {anchor.player: anchor.elo}
    for player in FixedPlayer:
        if player in lines:
            axes.axhline(
                lines[player],
                color=FIXED_COLORS[player],
                linestyle="--",
                linewidth=1,
                label=fixed_label(player, lines[player], anchor),
            )


def plot_elo(csv_path: Path, fixed_csv_path: Path, plot_path: Path, anchor: Anchor) -> None:
    """Gráfico do Elo de cada campeão-membro, lendo o `elo.csv` inteiro, com o Elo mais recente
    de cada jogador fixo do `elo_fixed.csv`."""
    members = read_elo(csv_path)
    fixed = latest_fixed_elo(read_fixed_elo(fixed_csv_path)) if fixed_csv_path.exists() else {}

    figure = Figure(figsize=(9, 5), layout="constrained")
    axes = figure.subplots()
    axes.plot(
        [generation for generation, _ in members],
        [elo for _, elo in members],
        marker="o",
        color="#1f77b4",
        label="Campeão da liga",
    )
    draw_fixed_lines(axes, fixed, anchor)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.set_xlabel("Geração do campeão")
    axes.set_ylabel("Elo")
    axes.set_title(f"Elo dos campeões da liga ({len(members)} membros, ajuste mais recente)")
    axes.grid(alpha=0.3)
    axes.legend(loc="best")
    figure.supxlabel(scale_note(anchor), fontsize="small")
    figure.savefig(plot_path, dpi=120)


def format_line(
    generation: int,
    elo: float,
    games: int,
    members: int,
    fixed: dict[FixedPlayer, float] | None = None,
    anchor: Anchor | None = None,
) -> str:
    """Linha da rodada: o Elo do campeão e, se houver, o dos jogadores fixos, a âncora
    primeiro."""
    line = (
        f"Liga: campeão da geração {generation} com Elo {format_number(round(elo), 0)} "
        f"({games} partidas nesta rodada, {members} {'membro' if members == 1 else 'membros'})"
    )
    if fixed and anchor is not None:
        order = [anchor.player] + [player for player in FixedPlayer if player is not anchor.player]
        parts = [
            f"{player.label} {format_number(round(fixed[player]), 0)}"
            + (" (âncora)" if player is anchor.player else "")
            for player in order
            if player in fixed
        ]
        line += " | fixos: " + ", ".join(parts)
    return line


class LeagueReporter(BaseReporter):
    """Nas gerações múltiplas de `league_every`, joga a rodada da liga do campeão da geração no
    pool do torneio, refaz o Elo com todas as partidas e grava CSVs e gráfico. O Elo que o ajuste
    da rodada deu ao campeão também vai no arquivo dele, regravado; os campeões das rodadas
    anteriores ficam com o da rodada deles. Registrado depois da régua, a linha da liga vem depois
    da dela.

    Com `stockfish_elo`, o Stockfish entra como jogador fixo e âncora nesse Elo; o pool precisa
    ter sido criado com o Stockfish, que cada worker abre."""

    def __init__(
        self,
        run: RunDir,
        pool: Pool,
        league_every: int,
        league_opponents: int,
        league_games: int,
        seed: int,
        stockfish_elo: int | None = None,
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
        self._stockfish = stockfish_elo is not None
        self._anchor = league_anchor(stockfish_elo)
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
            self._stockfish,
        )
        # Os campeões das rodadas anteriores estão em disco: o ChampionReporter grava um por
        # geração. A chave `None` são os jogadores fixos, que não têm genoma.
        opponents: dict[int | None, neat.DefaultGenome | None] = {None: None}
        for task in tasks:
            if task.opponent_generation is not None:
                opponents[task.opponent_generation] = load_champion(
                    self._run.champion_path(task.opponent_generation)
                )
        # Uma jogada por vez para cada worker: as partidas contra o Stockfish demoram bem mais
        # que as outras, e blocos de jogadas deixariam workers parados no fim.
        scores = self._pool.map(
            _play_league_task,
            [(best_genome, opponents[task.opponent_generation], task) for task in tasks],
            chunksize=1,
        )
        champion = member_name(self._generation)
        new_rows = [
            LeagueRow(self._generation, champion, task.opponent_name, task.games, score)
            for task, score in zip(tasks, scores, strict=True)
        ]
        rows = write_round(self._run.league_csv_path, self._generation, new_rows)
        ratings = fit_elo(rows, self._anchor.name, self._anchor.elo)
        write_elo(self._run.elo_csv_path, ratings)
        write_fixed_elo(self._run.elo_fixed_csv_path, self._generation, ratings)
        # O ChampionReporter, registrado antes, já gravou o campeão desta geração; o Elo vai no
        # arquivo, não no `best_genome`, que segue vivo na população (a elite passa adiante e o
        # checkpoint o serializa) e levaria o Elo a campeões de outras gerações.
        save_champion_elo(
            self._run.champion_path(self._generation),
            ChampionElo(ratings[champion], self._anchor.label),
        )
        plot_elo(
            self._run.elo_csv_path,
            self._run.elo_fixed_csv_path,
            self._run.elo_plot_path,
            self._anchor,
        )
        fixed = {player: ratings[player.value] for player in FixedPlayer if player.value in ratings}
        print(
            format_line(
                self._generation,
                ratings[champion],
                sum(row.games for row in new_rows),
                len(ratings) - len(fixed),
                fixed,
                self._anchor,
            ),
            flush=True,
        )
