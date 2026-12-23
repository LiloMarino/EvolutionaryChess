"""Treino evolutivo: laço NEAT com torneio, saída em disco e CLI `evochess-train`.

Sem nenhum argumento, num terminal, o `evochess-train` abre o passo a passo guiado
(`interactive.py`), que monta a linha de comando e a roda. Com qualquer argumento, ou fora de um
terminal, vale a linha de comando.
"""

import argparse
import csv
import os
import random
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass, fields, replace
from datetime import datetime
from pathlib import Path

import chess.engine
import neat
from neat.math_util import mean
from neat.reporting import BaseReporter

from evochess.players import StockfishPlayer
from evochess.training.league import LeagueReporter, validate_league, validate_stockfish
from evochess.training.neat_setup import (
    InvalidConfig,
    TrainingPhase,
    build_phase_config,
    check_matches_phase,
    load_neat_config,
    open_phase,
    preset_description,
    preset_names,
)
from evochess.training.ruler import RulerReporter, validate_ruler_games
from evochess.training.run_dir import (
    CONFIG_NAME,
    RunDir,
    TrainingSettings,
    load_phases,
    save_champion,
    save_phases,
)
from evochess.training.tournament import (
    StockfishSettings,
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
DEFAULT_STOCKFISH_ELO = 1320
DEFAULT_STOCKFISH_TIME = 0.1
STOCKFISH_ENV = "EVOCHESS_STOCKFISH"
# `--stockfish auto` procura o executável no PATH.
STOCKFISH_AUTO = "auto"
STOCKFISH_PROGRAM = "stockfish"
CHECKPOINT_PREFIX = "checkpoint-"


@dataclass(frozen=True)
class GenerationRow:
    """Uma linha do `generations.csv`: o torneio de uma geração. `champion_nodes` conta os nós
    do campeão sem as entradas (a saída entra), `champion_connections` só as conexões
    habilitadas e `seconds` é o tempo do torneio da geração."""

    generation: int
    best_fitness: float
    mean_fitness: float
    species: int
    champion_nodes: int
    champion_connections: int
    seconds: float


GENERATION_COLUMNS = [field.name for field in fields(GenerationRow)]


def read_generations(path: Path) -> list[GenerationRow]:
    with path.open(newline="", encoding="utf-8") as file:
        return [
            GenerationRow(
                generation=int(record["generation"]),
                best_fitness=float(record["best_fitness"]),
                mean_fitness=float(record["mean_fitness"]),
                species=int(record["species"]),
                champion_nodes=int(record["champion_nodes"]),
                champion_connections=int(record["champion_connections"]),
                seconds=float(record["seconds"]),
            )
            for record in csv.DictReader(file)
        ]


def write_generation(path: Path, row: GenerationRow) -> None:
    """Grava a linha da geração no CSV. As linhas dessa geração em diante que já estavam lá
    saem: ao retomar de um checkpoint, essas gerações são jogadas de novo e não duplicam."""
    kept = (
        [old for old in read_generations(path) if old.generation < row.generation]
        if path.exists()
        else []
    )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(GENERATION_COLUMNS)
        writer.writerows(astuple(old) for old in [*kept, row])


class GenerationTimer(BaseReporter):
    """Base dos reporters que resumem cada geração avaliada: mede o tempo do torneio e conta
    os números da `GenerationRow`."""

    def __init__(self) -> None:
        self._generation = 0
        self._start = 0.0

    def start_generation(self, generation: int) -> None:
        self._generation = generation
        self._start = time.perf_counter()

    def summarize(
        self,
        population: dict[int, neat.DefaultGenome],
        species: neat.DefaultSpeciesSet,
        best_genome: neat.DefaultGenome,
    ) -> GenerationRow:
        scores: list[float] = [
            genome.fitness  # pyright: ignore[reportAssignmentType]
            for genome in population.values()
        ]
        nodes, connections = best_genome.size()
        return GenerationRow(
            generation=self._generation,
            best_fitness=best_genome.fitness,  # pyright: ignore[reportArgumentType]
            mean_fitness=mean(scores),
            species=len(species.species),
            champion_nodes=nodes,
            champion_connections=connections,
            seconds=time.perf_counter() - self._start,
        )


class ProgressReporter(GenerationTimer):
    """Uma linha por geração: nota máxima e média, espécies e tempo."""

    def post_evaluate(
        self,
        config: neat.Config,
        population: dict[int, neat.DefaultGenome],
        species: neat.DefaultSpeciesSet,
        best_genome: neat.DefaultGenome,
    ) -> None:
        row = self.summarize(population, species, best_genome)
        print(
            f"Geração {row.generation}: nota máxima {row.best_fitness:.3f}, "
            f"média {row.mean_fitness:.3f}, {row.species} espécies, {row.seconds:.1f} s",
            flush=True,
        )


class GenerationsReporter(GenerationTimer):
    """Grava a linha de cada geração em `generations.csv`: os números da linha de progresso e
    o tamanho da rede do campeão."""

    def __init__(self, run: RunDir) -> None:
        super().__init__()
        self._run = run

    def post_evaluate(
        self,
        config: neat.Config,
        population: dict[int, neat.DefaultGenome],
        species: neat.DefaultSpeciesSet,
        best_genome: neat.DefaultGenome,
    ) -> None:
        write_generation(
            self._run.generations_csv_path, self.summarize(population, species, best_genome)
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


def create_run(
    out_dir: Path,
    population: int,
    settings: TrainingSettings,
    preset: str | None = None,
    overrides: Mapping[str, str] | None = None,
) -> RunDir:
    """Pasta nova da execução, com o config base do NEAT no tamanho de população pedido, os
    parâmetros do torneio e a primeira fase (geração 0) gravados.

    Preset ou `--set` inválidos levantam `InvalidConfig` antes de a pasta ser criada.
    """
    config = load_neat_config()
    config.pop_size = population  # pyright: ignore[reportAttributeAccessIssue]
    with tempfile.TemporaryDirectory() as folder:
        # A fase é conferida contra a base no formato gravado na pasta, antes de criar a pasta.
        base_path = Path(folder) / CONFIG_NAME
        config.save(str(base_path))
        phase = open_phase(0, preset, overrides or {}, base_path)
        run = RunDir(out_dir / f"{datetime.now():%Y%m%d-%H%M%S}")
        run.checkpoints_dir.mkdir(parents=True)
        run.champions_dir.mkdir()
        shutil.copyfile(base_path, run.config_path)
    settings.save(run.settings_path)
    save_phases([phase], run.phases_path)
    return run


def train(
    run: RunDir,
    generations: int,
    workers: int,
    resume_from: Path | None = None,
    new_phase: TrainingPhase | None = None,
    stockfish_path: str | None = None,
) -> neat.Population:
    """Roda `generations` gerações; com `resume_from`, continua do checkpoint dele.

    `stockfish_path` é o executável do Stockfish, obrigatório quando a execução tem o Stockfish
    na liga e ignorado quando não tem: quem decide é o `training.json`.

    Sem `new_phase`, roda na fase atual da execução (a última de `phases.json`). Com `new_phase`
    (só ao retomar), abre essa fase na geração do checkpoint e a grava; as fases que começavam
    nessa geração ou depois saem, porque as gerações delas serão jogadas de novo.
    """
    if new_phase is not None and resume_from is None:
        raise InvalidConfig("uma fase nova só abre ao retomar uma execução")
    # Config base, fases e parâmetros do torneio vêm da pasta: a execução é a mesma antes e
    # depois de retomar, e só uma fase nova muda o config.
    phases = load_phases(run.phases_path)
    phase = new_phase or phases[-1]
    config = build_phase_config(phase, run.config_path)
    settings = TrainingSettings.load(run.settings_path)
    validate_games_per_bot(settings.games_per_bot)
    validate_hall(settings.hall_games, settings.hall_size, settings.games_per_bot)
    validate_ruler_games(settings.ruler_games)
    validate_league(settings.league_every, settings.league_opponents, settings.league_games)
    try:
        validate_stockfish(settings.league_every, settings.stockfish_elo, settings.stockfish_time)
    except ValueError as error:
        raise InvalidConfig(str(error)) from error
    stockfish: StockfishSettings | None = None
    if settings.stockfish_elo is not None and settings.stockfish_time is not None:
        if stockfish_path is None:
            raise InvalidConfig(missing_stockfish_message())
        stockfish = StockfishSettings(
            stockfish_path, settings.stockfish_elo, settings.stockfish_time
        )
    if resume_from is None:
        population = neat.Population(config, seed=settings.seed)
    else:
        population = neat.Checkpointer.restore_checkpoint(str(resume_from), config)
        if new_phase is not None:
            phase = replace(new_phase, start_generation=population.generation)
            phases = [old for old in phases if old.start_generation < phase.start_generation]
            save_phases([*phases, phase], run.phases_path)
        elif population.generation < phase.start_generation:
            raise InvalidConfig(
                f"o checkpoint é da geração {population.generation}, antes da fase atual "
                f"(aberta na geração {phase.start_generation}); --new-phase abre uma fase "
                "nova a partir dele"
            )
    print(f"Execução em: {run.root} (seed {settings.seed}, {phase.describe()})", flush=True)

    population.add_reporter(ProgressReporter())
    population.add_reporter(GenerationsReporter(run))
    population.add_reporter(
        neat.Checkpointer(1, filename_prefix=str(run.checkpoints_dir / CHECKPOINT_PREFIX))
    )
    # Antes da liga, que regrava o campeão da geração com o Elo da rodada.
    population.add_reporter(ChampionReporter(run))

    with create_pool(config, workers, settings.max_plies, stockfish) as pool:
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
                    settings.stockfish_elo,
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
            "partidas do campeão contra cada adversário da régua (RandomPlayer e "
            "MaterialPlayer) a cada geração, número par "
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
        "--stockfish",
        default=None,
        metavar="CAMINHO",
        help=(
            "executável do Stockfish, que entra na liga como jogador fixo e âncora do Elo; "
            f"'{STOCKFISH_AUTO}' procura '{STOCKFISH_PROGRAM}' no PATH (padrão: a variável "
            f"{STOCKFISH_ENV}; sem ela, sem Stockfish)"
        ),
    )
    parser.add_argument(
        "--stockfish-elo",
        type=int,
        default=None,
        help=f"Elo do Stockfish na liga, fixo (padrão: {DEFAULT_STOCKFISH_ELO})",
    )
    parser.add_argument(
        "--stockfish-time",
        type=float,
        default=None,
        help=f"segundos por lance do Stockfish (padrão: {DEFAULT_STOCKFISH_TIME})",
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
    names = preset_names()
    parser.add_argument(
        "--preset",
        choices=names,
        default=None,
        help="preset de mutação aplicado por cima de neat_config.ini: "
        + "; ".join(f"{name}: {preset_description(name).rstrip('.')}" for name in names),
    )
    parser.add_argument(
        "--set",
        type=_parse_set,
        action="append",
        default=None,
        metavar="CHAVE=VALOR",
        help="troca uma chave do config do NEAT (nome sem seção), por cima do preset; repetível",
    )
    parser.add_argument(
        "--new-phase",
        action="store_true",
        help="com --resume, abre uma fase nova na geração do checkpoint, só com o --preset e os "
        "--set deste comando",
    )
    return parser


def _parse_set(text: str) -> tuple[str, str]:
    key, separator, value = text.partition("=")
    key, value = key.strip().lower(), value.strip()
    if not separator or not key or not value:
        raise argparse.ArgumentTypeError(f"'{text}' não está no formato chave=valor")
    return key, value


def missing_stockfish_message() -> str:
    return (
        "esta execução tem o Stockfish na liga e o executável não foi achado: passe o caminho "
        f"com --stockfish CAMINHO (ou --stockfish {STOCKFISH_AUTO} para procurar no PATH) ou "
        f"defina a variável {STOCKFISH_ENV}"
    )


def resolve_stockfish(flag: str | None) -> tuple[str | None, str]:
    """Caminho do Stockfish pedido: a flag, senão a variável de ambiente; sem as duas, nenhum (o
    PATH só é consultado com `auto`). Devolve também de onde veio, para as mensagens de erro.
    Levanta `ValueError` quando o executável não existe."""
    source = "--stockfish"
    value = flag
    if not value:
        source, value = STOCKFISH_ENV, os.environ.get(STOCKFISH_ENV) or None
    if value is None:
        return None, source
    if value == STOCKFISH_AUTO:
        found = shutil.which(STOCKFISH_PROGRAM)
        if found is None:
            raise ValueError(f"{source} {STOCKFISH_AUTO}: '{STOCKFISH_PROGRAM}' não está no PATH")
        return found, source
    if shutil.which(value) is None:
        raise ValueError(f"{source}: o executável do Stockfish '{value}' não existe")
    return value, source


def check_stockfish(path: str, elo: int, move_time: float) -> None:
    """Abre o Stockfish uma vez antes do treino: um executável que não é UCI ou um Elo fora do
    intervalo dele dão erro aqui, e não no meio da primeira rodada da liga."""
    try:
        with StockfishPlayer(path, elo, move_time):
            pass
    except (OSError, chess.engine.EngineError) as error:
        raise ValueError(f"o Stockfish em '{path}' não abriu como motor UCI: {error}") from error


def run_train(argv: Sequence[str]) -> None:
    """Treina o que `argv` pede; um erro de opção sai pelo `parser.error` (SystemExit 2)."""
    parser = _parser()
    args = parser.parse_args(argv)

    resume: Path | None = args.resume
    preset: str | None = args.preset
    overrides: dict[str, str] = dict(args.set or [])
    if args.new_phase and resume is None:
        parser.error("--new-phase só vale com --resume")
    new_phase: TrainingPhase | None = None
    stockfish_path: str | None = None
    if resume is None:
        try:
            stockfish_path, stockfish_source = resolve_stockfish(args.stockfish)
        except ValueError as error:
            parser.error(str(error))
        games_per_bot = DEFAULT_GAMES_PER_BOT if args.games_per_bot is None else args.games_per_bot
        ruler_games = DEFAULT_RULER_GAMES if args.ruler_games is None else args.ruler_games
        hall_games = DEFAULT_HALL_GAMES if args.hall_games is None else args.hall_games
        hall_size = DEFAULT_HALL_SIZE if args.hall_size is None else args.hall_size
        league_every = DEFAULT_LEAGUE_EVERY if args.league_every is None else args.league_every
        league_opponents = (
            DEFAULT_LEAGUE_OPPONENTS if args.league_opponents is None else args.league_opponents
        )
        league_games = DEFAULT_LEAGUE_GAMES if args.league_games is None else args.league_games
        stockfish_elo: int | None = None
        stockfish_time: float | None = None
        if stockfish_path is not None:
            stockfish_elo = (
                DEFAULT_STOCKFISH_ELO if args.stockfish_elo is None else args.stockfish_elo
            )
            stockfish_time = (
                DEFAULT_STOCKFISH_TIME if args.stockfish_time is None else args.stockfish_time
            )
        else:
            for flag, value in (
                ("--stockfish-elo", args.stockfish_elo),
                ("--stockfish-time", args.stockfish_time),
            ):
                if value is not None:
                    parser.error(
                        f"{flag} só vale com o Stockfish ligado (--stockfish ou {STOCKFISH_ENV})"
                    )
        try:
            validate_games_per_bot(games_per_bot)
            validate_hall(hall_games, hall_size, games_per_bot)
            validate_ruler_games(ruler_games)
            validate_league(league_every, league_opponents, league_games)
            validate_stockfish(league_every, stockfish_elo, stockfish_time)
            if (
                stockfish_path is not None
                and stockfish_elo is not None
                and stockfish_time is not None
            ):
                check_stockfish(stockfish_path, stockfish_elo, stockfish_time)
        except ValueError as error:
            message = str(error)
            if stockfish_path is not None and league_every == 0:
                message += f" (o Stockfish veio de {stockfish_source})"
            parser.error(message)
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
            stockfish_elo=stockfish_elo,
            stockfish_time=stockfish_time,
        )
        try:
            run = create_run(
                args.out_dir, args.population or DEFAULT_POPULATION, settings, preset, overrides
            )
        except InvalidConfig as error:
            parser.error(str(error))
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
            "--stockfish-elo": args.stockfish_elo,
            "--stockfish-time": args.stockfish_time,
        }
        for flag, value in fixed.items():
            if value is not None:
                parser.error(f"{flag} não vale com --resume: o valor é o da execução")
        # O checkpoint mora em <execução>/checkpoints/.
        run = RunDir(resume.parent.parent)
        if not run.settings_path.exists():
            parser.error(f"{run.settings_path} não existe: o checkpoint não está numa execução")
        settings = TrainingSettings.load(run.settings_path)
        # Ligar ou não o Stockfish é da execução: ao retomar, o caminho só diz onde ele está.
        if settings.stockfish_elo is None or settings.stockfish_time is None:
            # A variável de ambiente fica de lado: ela só diz onde o Stockfish está.
            if args.stockfish is not None:
                parser.error(
                    "--stockfish não vale com --resume numa execução sem Stockfish: "
                    "a liga é a da execução"
                )
        else:
            try:
                stockfish_path, _ = resolve_stockfish(args.stockfish)
                if stockfish_path is None:
                    parser.error(missing_stockfish_message())
                check_stockfish(stockfish_path, settings.stockfish_elo, settings.stockfish_time)
            except ValueError as error:
                parser.error(str(error))
        # Preset e --set seguem a fase: iguais aos gravados continuam, diferentes pedem fase nova.
        try:
            if args.new_phase:
                # A geração de início é a do checkpoint, que o treino conhece ao restaurá-lo.
                new_phase = open_phase(0, preset, overrides, run.config_path)
            else:
                check_matches_phase(
                    load_phases(run.phases_path)[-1], preset, overrides, run.config_path
                )
        except InvalidConfig as error:
            parser.error(str(error))

    try:
        train(
            run,
            generations=args.generations,
            workers=args.workers,
            resume_from=resume,
            new_phase=new_phase,
            stockfish_path=stockfish_path,
        )
    except InvalidConfig as error:
        parser.error(str(error))


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    # Sem argumentos e com terminal de verdade, o passo a passo monta os argumentos; nos demais
    # casos vale a linha de comando.
    if not argv and sys.stdin.isatty() and sys.stdout.isatty():
        from evochess.training.interactive import guided_training

        guided_training()
        return
    run_train(argv)
