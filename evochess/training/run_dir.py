"""Pasta de uma execução do treino e o carregamento dos campeões salvos nela."""

import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

import neat

from evochess.players import NetworkPlayer
from evochess.training.neat_setup import create_network, load_neat_config

CONFIG_NAME = "neat_config.ini"
SETTINGS_NAME = "training.json"
RULER_CSV_NAME = "ruler.csv"
RULER_PLOT_NAME = "ruler.png"
CHECKPOINTS_DIR = "checkpoints"
CHAMPIONS_DIR = "champions"


@dataclass(frozen=True)
class RunDir:
    """`<out-dir>/<timestamp>/`: config usado, checkpoints, um campeão por geração e a régua."""

    root: Path

    @property
    def config_path(self) -> Path:
        return self.root / CONFIG_NAME

    @property
    def settings_path(self) -> Path:
        return self.root / SETTINGS_NAME

    @property
    def ruler_csv_path(self) -> Path:
        return self.root / RULER_CSV_NAME

    @property
    def ruler_plot_path(self) -> Path:
        return self.root / RULER_PLOT_NAME

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / CHECKPOINTS_DIR

    @property
    def champions_dir(self) -> Path:
        return self.root / CHAMPIONS_DIR

    def champion_path(self, generation: int) -> Path:
        return self.champions_dir / f"gen-{generation:04d}.pkl"


@dataclass(frozen=True)
class TrainingSettings:
    """Parâmetros do torneio fixados na criação da execução; retomar a execução os reaproveita."""

    games_per_bot: int
    max_plies: int
    seed: int
    ruler_games: int

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "TrainingSettings":
        return TrainingSettings(**json.loads(path.read_text(encoding="utf-8")))


def save_champion(genome: neat.DefaultGenome, path: Path) -> None:
    with path.open("wb") as file:
        pickle.dump(genome, file, protocol=pickle.HIGHEST_PROTOCOL)


def load_champion(path: Path) -> neat.DefaultGenome:
    with path.open("rb") as file:
        return pickle.load(file)


def load_champion_player(
    path: Path, name: str | None = None, seed: int | None = None
) -> NetworkPlayer:
    """Jogador do campeão em `path`, com a rede montada pelo config da pasta da execução."""
    config = load_neat_config(RunDir(path.parent.parent).config_path)
    network = create_network(load_champion(path), config)
    return NetworkPlayer(network, name=name or f"Campeão {path.stem}", seed=seed)
