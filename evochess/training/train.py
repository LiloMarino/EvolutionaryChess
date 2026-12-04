"""Treino evolutivo: laço NEAT com torneio, saída em disco e CLI `evochess-train`."""

import argparse
import os
import random
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import neat
from neat.math_util import mean
from neat.reporting import BaseReporter

from evochess.training.league import LeagueReporter, validate_league
from evochess.training.neat_setup import load_neat_config
from evochess.training.ruler import RulerReporter, validate_ruler_games
from evochess.training.run_dir import RunDir, TrainingSettings, save_champion
from evochess.training.tournament import (
    TournamentEvaluator,
    create_pool,
    validate_games_per_bot,
    validate_hall,
)

DEFAULT_GENERATIONS = 100
DEFAULT_POPULATION = 200
DEFAULT_GAMES_PER_BOT = 20
DEFAULT_MAX_PLIES = 200
DEFAULT_RULER_GAMES = 20
DEFAULT_HALL_GAMES = 4
DEFAULT_HALL_SIZE = 10
DEFAULT_LEAGUE_EVERY = 5
DEFAULT_LEAGUE_OPPONENTS = 8
DEFAULT_LEAGUE_GAMES = 6
CHECKPOINT_PREFIX = "checkpoint-"


class ProgressReporter(BaseReporter):
    """Uma linha por geração: nota máxima e média, espécies e tempo."""

    def __init__(self) -> None:
        self._generation = 0
        self._start = 0.0

    def start_generation(self, generation: int) -> None:
        self._generation = generation
        self._start = time.perf_counter()

    def post_evaluate(
        self,
        config: neat.Config,
        population: dict[int, neat.DefaultGenome],
        species: neat.DefaultSpeciesSet,
        best_genome: neat.DefaultGenome,
    ) -> None:
        scores: list[float] = [
            genome.fitness  # pyright: ignore[reportAssignmentType]
            for genome in population.values()
        ]
        print(
            f"Geração {self._generation}: nota máxima {best_genome.fitness:.3f}, "
            f"média {mean(scores):.3f}, {len(species.species)} espécies, "
            f"{time.perf_counter() - self._start:.1f} s",
            flush=True,
        )


class ChampionReporter(BaseReporter):
    """Grava o genoma de maior nota de cada geração em `champions/gen-NNNN.pkl`.

    `post_evaluate` recebe o campeão da geração que acabou de ser avaliada; outro reporter
    registrado em `Population.add_reporter` recebe o mesmo campeão nessa chamada.
    """

    def __init__(self, run: RunDir) -> None:
        self._run = run
        self._generation = 0

    def start_generation(self, generation: int) -> None:
        self._generation = generation

    def post_evaluate(
        self,
        config: neat.Config,
        population: dict[int, neat.DefaultGenome],
        species: neat.DefaultSpeciesSet,
        best_genome: neat.DefaultGenome,
    ) -> None:
        save_champion(best_genome, self._run.champion_path(self._generation))


def create_run(out_dir: Path, population: int, settings: TrainingSettings) -> RunDir:
    """Pasta nova da execução, com o config do NEAT no tamanho de população pedido e os
    parâmetros do torneio gravados."""
    run = RunDir(out_dir / f"{datetime.now():%Y%m%d-%H%M%S}")
    run.checkpoints_dir.mkdir(parents=True)
    run.champions_dir.mkdir()
    config = load_neat_config()
    config.pop_size = population  # pyright: ignore[reportAttributeAccessIssue]
    config.save(str(run.config_path))
    settings.save(run.settings_path)
    return run


def train(
    run: RunDir,
    generations: int,
    workers: int,
    resume_from: Path | None = None,
) -> neat.Population:
    """Roda `generations` gerações; com `resume_from`, continua do checkpoint dele."""
    # Config e parâmetros do torneio vêm da pasta: a execução é a mesma antes e depois de retomar.
    config = load_neat_config(run.config_path)
    settings = TrainingSettings.load(run.settings_path)
    validate_games_per_bot(settings.games_per_bot)
    validate_hall(settings.hall_games, settings.hall_size, settings.games_per_bot)
    validate_ruler_games(settings.ruler_games)
    validate_league(settings.league_every, settings.league_opponents, settings.league_games)
    if resume_from is None:
        population = neat.Population(config, seed=settings.seed)
    else:
        population = neat.Checkpointer.restore_checkpoint(str(resume_from), config)

    population.add_reporter(ProgressReporter())
    population.add_reporter(
        neat.Checkpointer(1, filename_prefix=str(run.checkpoints_dir / CHECKPOINT_PREFIX))
    )
    population.add_reporter(ChampionReporter(run))

    with create_pool(config, workers, settings.max_plies) as pool:
        # A régua joga no pool do torneio, por isso o reporter nasce com o pool aberto.
        population.add_reporter(RulerReporter(run, pool, settings.ruler_games, settings.seed))
        if settings.league_every > 0:
            population.add_reporter(
                LeagueReporter(
                    run,
                    pool,
                    settings.league_every,
                    settings.league_opponents,
                    settings.league_games,
                    settings.seed,
                )
            )
        evaluator = TournamentEvaluator(
            pool,
            workers,
            settings.games_per_bot,
            settings.seed,
            run,
            settings.hall_games,
            settings.hall_size,
            first_generation=population.generation,
        )
        population.run(evaluator, generations)
    return population


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Treina bots de xadrez por torneio com NEAT.")
    parser.add_argument(
        "--generations",
        type=int,
        default=DEFAULT_GENERATIONS,
        help="gerações a rodar nesta chamada (padrão: %(default)s)",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=None,
        help=f"tamanho da população (padrão: {DEFAULT_POPULATION})",
    )
    parser.add_argument(
        "--games-per-bot",
        type=int,
        default=None,
        help=f"partidas de cada bot por geração, número par (padrão: {DEFAULT_GAMES_PER_BOT})",
    )
    parser.add_argument(
        "--hall-games",
        type=int,
        default=None,
        help=(
            "partidas de cada bot por geração contra campeões de gerações passadas, número par "
            f"menor que --games-per-bot (padrão: {DEFAULT_HALL_GAMES})"
        ),
    )
    parser.add_argument(
        "--hall-size",
        type=int,
        default=None,
        help=f"campeões antigos sorteados por geração (padrão: {DEFAULT_HALL_SIZE})",
    )
    parser.add_argument(
        "--max-plies",
        type=int,
        default=None,
        help=f"limite de lances (plies) por partida (padrão: {DEFAULT_MAX_PLIES})",
    )
    parser.add_argument(
        "--ruler-games",
        type=int,
        default=None,
        help=(
            "partidas do campeão contra o RandomPlayer a cada geração, número par "
            f"(padrão: {DEFAULT_RULER_GAMES})"
        ),
    )
    parser.add_argument(
        "--league-every",
        type=int,
        default=None,
        help=(
            "a cada quantas gerações o campeão joga a liga de campeões com Elo, 0 desliga "
            f"(padrão: {DEFAULT_LEAGUE_EVERY})"
        ),
    )
    parser.add_argument(
        "--league-opponents",
        type=int,
        default=None,
        help=(
            "campeões antigos sorteados como adversários em cada rodada da liga "
            f"(padrão: {DEFAULT_LEAGUE_OPPONENTS})"
        ),
    )
    parser.add_argument(
        "--league-games",
        type=int,
        default=None,
        help=(
            "partidas do campeão contra cada adversário da liga e contra o RandomPlayer, "
            f"número par (padrão: {DEFAULT_LEAGUE_GAMES})"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="processos que jogam as partidas (padrão: núcleos)",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="semente do treino (padrão: sorteada)"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("runs"), help="pasta das execuções (padrão: runs)"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="arquivo de checkpoint de onde retomar, na pasta da execução dele",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)

    resume: Path | None = args.resume
    if resume is None:
        games_per_bot = DEFAULT_GAMES_PER_BOT if args.games_per_bot is None else args.games_per_bot
        ruler_games = DEFAULT_RULER_GAMES if args.ruler_games is None else args.ruler_games
        hall_games = DEFAULT_HALL_GAMES if args.hall_games is None else args.hall_games
        hall_size = DEFAULT_HALL_SIZE if args.hall_size is None else args.hall_size
        league_every = DEFAULT_LEAGUE_EVERY if args.league_every is None else args.league_every
        league_opponents = (
            DEFAULT_LEAGUE_OPPONENTS if args.league_opponents is None else args.league_opponents
        )
        league_games = DEFAULT_LEAGUE_GAMES if args.league_games is None else args.league_games
        try:
            validate_games_per_bot(games_per_bot)
            validate_hall(hall_games, hall_size, games_per_bot)
            validate_ruler_games(ruler_games)
            validate_league(league_every, league_opponents, league_games)
        except ValueError as error:
            parser.error(str(error))
        settings = TrainingSettings(
            games_per_bot=games_per_bot,
            max_plies=DEFAULT_MAX_PLIES if args.max_plies is None else args.max_plies,
            seed=random.SystemRandom().randrange(2**32) if args.seed is None else args.seed,
            ruler_games=ruler_games,
            hall_games=hall_games,
            hall_size=hall_size,
            league_every=league_every,
            league_opponents=league_opponents,
            league_games=league_games,
        )
        run = create_run(args.out_dir, args.population or DEFAULT_POPULATION, settings)
    else:
        # Uma execução retomada mantém população e parâmetros do torneio gravados na pasta.
        fixed = {
            "--population": args.population,
            "--games-per-bot": args.games_per_bot,
            "--max-plies": args.max_plies,
            "--seed": args.seed,
            "--ruler-games": args.ruler_games,
            "--hall-games": args.hall_games,
            "--hall-size": args.hall_size,
            "--league-every": args.league_every,
            "--league-opponents": args.league_opponents,
            "--league-games": args.league_games,
        }
        for flag, value in fixed.items():
            if value is not None:
                parser.error(f"{flag} não vale com --resume: o valor é o da execução")
        # O checkpoint mora em <execução>/checkpoints/.
        run = RunDir(resume.parent.parent)
        if not run.settings_path.exists():
            parser.error(f"{run.settings_path} não existe: o checkpoint não está numa execução")
        settings = TrainingSettings.load(run.settings_path)

    print(f"Execução em: {run.root} (seed {settings.seed})", flush=True)
    train(run, generations=args.generations, workers=args.workers, resume_from=resume)
