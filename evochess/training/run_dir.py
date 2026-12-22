"""Pasta de uma execução do treino e o carregamento dos campeões salvos nela."""

import json
import pickle
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import neat

from evochess.players import NetworkPlayer
from evochess.training.neat_setup import TrainingPhase, create_network, load_neat_config

CONFIG_NAME = "neat_config.ini"
SETTINGS_NAME = "training.json"
PHASES_NAME = "phases.json"
GENERATIONS_CSV_NAME = "generations.csv"
RULER_CSV_NAME = "ruler.csv"
RULER_PLOT_NAME = "ruler.png"
RULER_MATERIAL_CSV_NAME = "ruler_material.csv"
RULER_MATERIAL_PLOT_NAME = "ruler_material.png"
LEAGUE_CSV_NAME = "league.csv"
ELO_CSV_NAME = "elo.csv"
ELO_PLOT_NAME = "elo.png"
ELO_FIXED_CSV_NAME = "elo_fixed.csv"
CHECKPOINTS_DIR = "checkpoints"
CHAMPIONS_DIR = "champions"


@dataclass(frozen=True)
class RunDir:
    """`<out-dir>/<timestamp>/`: config base, fases, checkpoints, um campeão por geração, a
    linha de cada geração, régua (contra o aleatório e contra o material) e liga."""

    root: Path

    @property
    def config_path(self) -> Path:
        return self.root / CONFIG_NAME

    @property
    def settings_path(self) -> Path:
        return self.root / SETTINGS_NAME

    @property
    def phases_path(self) -> Path:
        return self.root / PHASES_NAME

    @property
    def generations_csv_path(self) -> Path:
        return self.root / GENERATIONS_CSV_NAME

    @property
    def ruler_csv_path(self) -> Path:
        return self.root / RULER_CSV_NAME

    @property
    def ruler_plot_path(self) -> Path:
        return self.root / RULER_PLOT_NAME

    @property
    def ruler_material_csv_path(self) -> Path:
        return self.root / RULER_MATERIAL_CSV_NAME

    @property
    def ruler_material_plot_path(self) -> Path:
        return self.root / RULER_MATERIAL_PLOT_NAME

    @property
    def league_csv_path(self) -> Path:
        return self.root / LEAGUE_CSV_NAME

    @property
    def elo_csv_path(self) -> Path:
        return self.root / ELO_CSV_NAME

    @property
    def elo_fixed_csv_path(self) -> Path:
        return self.root / ELO_FIXED_CSV_NAME

    @property
    def elo_plot_path(self) -> Path:
        return self.root / ELO_PLOT_NAME

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / CHECKPOINTS_DIR

    @property
    def champions_dir(self) -> Path:
        return self.root / CHAMPIONS_DIR

    def champion_path(self, generation: int) -> Path:
        return self.champions_dir / f"gen-{generation:04d}.pkl"


@dataclass(frozen=True)
class RunChampions:
    """Execução com campeões salvos: o nome da pasta e as gerações que têm campeão."""

    name: str
    generations: tuple[int, ...]


CHAMPION_FILE = re.compile(r"gen-(\d+)\.pkl")


def list_champion_runs(runs_dir: Path) -> list[RunChampions]:
    """Execuções de `runs_dir` com `neat_config.ini` e ao menos um campeão, da mais nova para a
    mais velha (o nome da pasta é o timestamp da criação)."""
    if not runs_dir.is_dir():
        return []
    runs: list[RunChampions] = []
    for root in runs_dir.iterdir():
        run = RunDir(root)
        if not run.config_path.is_file() or not run.champions_dir.is_dir():
            continue
        generations = sorted(
            int(match.group(1))
            for path in run.champions_dir.iterdir()
            if (match := CHAMPION_FILE.fullmatch(path.name))
            and run.champion_path(int(match.group(1))).name == path.name
            and path.is_file()
        )
        if generations:
            runs.append(RunChampions(root.name, tuple(generations)))
    return sorted(runs, key=lambda run: run.name, reverse=True)


@dataclass(frozen=True)
class TrainingSettings:
    """Parâmetros do torneio fixados na criação da execução; retomar a execução os reaproveita."""

    games_per_bot: int
    max_plies: int
    seed: int
    ruler_games: int
    # Padrão dos campos do hall: uma execução gravada sem eles roda sem hall.
    hall_games: int = 0
    hall_size: int = 1
    # Padrão dos campos da liga: uma execução gravada sem eles roda sem liga (`league_every` 0).
    league_every: int = 0
    league_opponents: int = 1
    league_games: int = 2
    # Padrão dos campos do Stockfish: uma execução gravada sem eles não tem Stockfish na liga, e
    # a âncora do Elo é o RandomPlayer em 0. O caminho do executável não fica aqui: muda entre
    # máquinas.
    stockfish_elo: int | None = None
    stockfish_time: float | None = None

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "TrainingSettings":
        return TrainingSettings(**json.loads(path.read_text(encoding="utf-8")))


def save_phases(phases: Sequence[TrainingPhase], path: Path) -> None:
    data = [
        {
            "start_generation": phase.start_generation,
            "preset": phase.preset,
            "preset_values": dict(phase.preset_values),
            "overrides": dict(phase.overrides),
        }
        for phase in phases
    ]
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_phases(path: Path) -> list[TrainingPhase]:
    """Fases gravadas em `path`; uma execução gravada sem o arquivo é uma fase única na geração
    0, sem preset e sem `--set`."""
    if not path.exists():
        return [TrainingPhase()]
    return [
        TrainingPhase(
            start_generation=item["start_generation"],
            preset=item["preset"],
            preset_values=tuple(sorted(item["preset_values"].items())),
            overrides=tuple(sorted(item["overrides"].items())),
        )
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]


def save_champion(genome: neat.DefaultGenome, path: Path) -> None:
    with path.open("wb") as file:
        pickle.dump(genome, file, protocol=pickle.HIGHEST_PROTOCOL)


def load_champion(path: Path) -> neat.DefaultGenome:
    with path.open("rb") as file:
        return pickle.load(file)


# Atributos do genoma pickled em que a liga grava o Elo do campeão da rodada e a âncora dela.
LEAGUE_ELO_ATTR = "league_elo"
LEAGUE_ANCHOR_ATTR = "league_anchor"


@dataclass(frozen=True)
class ChampionElo:
    """Elo que a liga deu ao campeão na rodada em que ele entrou, e a âncora dessa rodada
    (`Stockfish 1320`, `RandomPlayer 0`). As rodadas seguintes podem mudar o número no
    `elo.csv`; este fica como era naquela rodada."""

    elo: float
    anchor: str


def champion_elo(genome: neat.DefaultGenome) -> ChampionElo | None:
    """Elo gravado no campeão; `None` para campeão fora da liga ou de execução antiga."""
    elo = getattr(genome, LEAGUE_ELO_ATTR, None)
    anchor = getattr(genome, LEAGUE_ANCHOR_ATTR, None)
    if elo is None or anchor is None:
        return None
    return ChampionElo(float(elo), str(anchor))


def save_champion_elo(path: Path, elo: ChampionElo) -> None:
    """Regrava o campeão em `path` com o Elo da rodada junto do genoma."""
    genome = load_champion(path)
    setattr(genome, LEAGUE_ELO_ATTR, elo.elo)
    setattr(genome, LEAGUE_ANCHOR_ATTR, elo.anchor)
    save_champion(genome, path)


def run_champion_elos(run: RunDir, generations: Sequence[int]) -> dict[int, ChampionElo]:
    """Elo gravado de cada campeão de `generations` que jogou a liga. Só as gerações de rodada
    (múltiplas de `league_every`) são abertas; execução sem `training.json` legível ou com a liga
    desligada não tem nenhum, e arquivo que não carrega fica sem Elo."""
    try:
        league_every = TrainingSettings.load(run.settings_path).league_every
    except (OSError, ValueError, TypeError):
        return {}
    if league_every <= 0:
        return {}
    elos: dict[int, ChampionElo] = {}
    for generation in generations:
        if generation % league_every != 0:
            continue
        try:
            elo = champion_elo(load_champion(run.champion_path(generation)))
        except Exception:
            continue
        if elo is not None:
            elos[generation] = elo
    return elos


def load_champion_player(
    path: Path, name: str | None = None, seed: int | None = None
) -> NetworkPlayer:
    """Jogador do campeão em `path`, com a rede montada pelo config da pasta da execução."""
    config = load_neat_config(RunDir(path.parent.parent).config_path)
    network = create_network(load_champion(path), config)
    return NetworkPlayer(network, name=name or f"Campeão {path.stem}", seed=seed)
