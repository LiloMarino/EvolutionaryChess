"""Configuração do NEAT, presets de mutação e criação de genomas e redes a partir dela."""

import configparser
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import neat
from neat.innovation import InnovationTracker

NEAT_CONFIG_PATH = Path(__file__).parent / "neat_config.ini"
PRESETS_DIR = Path(__file__).parent / "presets"
PRESET_SUFFIX = ".ini"

# Chaves que nem preset nem `--set` mudam, com o lugar de onde cada uma vem.
FIXED_KEYS = {
    "num_inputs": "é fixada pelo tabuleiro (64 casas)",
    "num_outputs": "é fixada pelo tabuleiro (1 nota por posição)",
    "pop_size": "vem do --population e fica travada na execução",
    # O neat-python ressemeia o sorteio com ela ao retomar, o que desfaria o estado do checkpoint.
    "seed": "vem do --seed e fica gravada no training.json da execução",
}


class InvalidConfig(ValueError):
    """Preset ou sobreposição que não montam um config válido; a mensagem diz o porquê."""


@dataclass(frozen=True)
class TrainingPhase:
    """Trecho do treino com os mesmos valores, da geração `start_generation` até a próxima fase.

    `preset_values` é a cópia das chaves do preset lidas quando a fase abriu: a fase aplica essa
    cópia, e o arquivo do preset pode mudar depois sem afetá-la. `overrides` são os `--set`.
    Os dois são pares (chave, valor) ordenados por chave.
    """

    start_generation: int = 0
    preset: str | None = None
    preset_values: tuple[tuple[str, str], ...] = ()
    overrides: tuple[tuple[str, str], ...] = ()

    def describe(self) -> str:
        """Resumo de uma linha: geração de início, preset e `--set`."""
        text = f"fase desde a geração {self.start_generation}, "
        text += f"preset {self.preset}" if self.preset else "sem preset"
        if self.overrides:
            text += ", --set " + " ".join(f"{key}={value}" for key, value in self.overrides)
        return text


def load_neat_config(
    path: Path = NEAT_CONFIG_PATH, overrides: Mapping[str, str] | None = None
) -> neat.Config:
    """Lê o config; `overrides` troca o valor de chaves (nome sem seção) antes do neat-python ler.

    Chave que não existe no arquivo, chave fixa e valor que o neat-python recusa levantam
    `InvalidConfig`.
    """
    if not overrides:
        return _read_config(path)
    parser = _parse_ini(path)
    for key, value in overrides.items():
        _check_key(key, parser, "--set")
        for section in parser.sections():
            if parser.has_option(section, key):
                parser.set(section, key, value)
    with tempfile.TemporaryDirectory() as folder:
        patched = Path(folder) / path.name
        with patched.open("w", encoding="utf-8") as file:
            parser.write(file)
        try:
            return _read_config(patched)
        except (ValueError, RuntimeError) as error:
            raise InvalidConfig(f"o config com preset e --set não carrega: {error}") from error


def build_phase_config(phase: TrainingPhase, base_path: Path) -> neat.Config:
    """Config da fase: a base, o preset e os `--set`, nessa ordem."""
    return load_neat_config(base_path, {**dict(phase.preset_values), **dict(phase.overrides)})


def open_phase(
    start_generation: int,
    preset: str | None,
    overrides: Mapping[str, str],
    base_path: Path,
    presets_dir: Path = PRESETS_DIR,
) -> TrainingPhase:
    """Fase nova só com o que foi pedido, já conferida: o config dela carrega por cima da base."""
    phase = TrainingPhase(
        start_generation,
        preset,
        read_preset(preset, base_path, presets_dir) if preset else (),
        tuple(sorted(overrides.items())),
    )
    build_phase_config(phase, base_path)
    return phase


def check_matches_phase(
    stored: TrainingPhase,
    preset: str | None,
    overrides: Mapping[str, str],
    base_path: Path,
    presets_dir: Path = PRESETS_DIR,
) -> None:
    """Recusa retomar a fase `stored` pedindo outro preset ou outros `--set`.

    O que não foi pedido (`preset` None, `overrides` vazio) herda o gravado. Com o mesmo preset,
    as chaves do arquivo de hoje precisam bater com a cópia gravada quando a fase abriu.
    """
    rows: list[tuple[str, object, object]] = []
    if preset is not None:
        rows.append(("--preset", stored.preset, preset))
        if preset == stored.preset:
            asked_values = read_preset(preset, base_path, presets_dir)
            rows.append(
                (f"valores do preset '{preset}'", dict(stored.preset_values), dict(asked_values))
            )
    if overrides:
        rows.append(("--set", dict(stored.overrides), dict(overrides)))
    differences = [
        f"  {label}: gravado {recorded!r}, pedido {requested!r}"
        for label, recorded, requested in rows
        if recorded != requested
    ]
    if differences:
        raise InvalidConfig(
            "a fase atual desta execução foi gravada com outros valores; retomar com valores "
            "diferentes misturaria dois treinos:\n"
            + "\n".join(differences)
            + "\n--new-phase abre uma fase nova a partir da geração do checkpoint, só com o que "
            "o comando pede."
        )


def preset_names(presets_dir: Path = PRESETS_DIR) -> list[str]:
    return sorted(path.stem for path in presets_dir.glob(f"*{PRESET_SUFFIX}"))


def preset_description(name: str, presets_dir: Path = PRESETS_DIR) -> str:
    """A primeira linha do arquivo do preset, que é o comentário que o descreve."""
    with (presets_dir / f"{name}{PRESET_SUFFIX}").open(encoding="utf-8") as file:
        return file.readline().lstrip("#").strip()


def read_preset(
    name: str, base_path: Path, presets_dir: Path = PRESETS_DIR
) -> tuple[tuple[str, str], ...]:
    """As chaves do preset como pares (chave, valor), ordenados por chave.

    O preset só traz chaves que existem na base em `base_path` e que não são fixas.
    """
    path = presets_dir / f"{name}{PRESET_SUFFIX}"
    if not path.is_file():
        names = ", ".join(preset_names(presets_dir))
        raise InvalidConfig(f"o preset '{name}' não existe. Presets: {names}")
    try:
        preset = _parse_ini(path)
    except configparser.Error as error:
        raise InvalidConfig(f"o preset '{name}' não é um ini válido: {error}") from error
    base = _parse_ini(base_path)
    values: dict[str, str] = {}
    for section in preset.sections():
        for key, value in preset.items(section):
            _check_key(key, base, f"o preset '{name}'")
            values[key] = value
    return tuple(sorted(values.items()))


def _check_key(key: str, base: configparser.ConfigParser, origin: str) -> None:
    if key in FIXED_KEYS:
        raise InvalidConfig(f"{origin} não muda '{key}': ela {FIXED_KEYS[key]}")
    if not any(base.has_option(section, key) for section in base.sections()):
        known = sorted(
            {option for section in base.sections() for option in base.options(section)}
            - FIXED_KEYS.keys()
        )
        raise InvalidConfig(
            f"{origin}: a chave '{key}' não existe no config. Chaves válidas: {', '.join(known)}"
        )


def _parse_ini(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    with path.open(encoding="utf-8") as file:
        parser.read_file(file)
    return parser


def _read_config(path: Path) -> neat.Config:
    return neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(path),
    )


def create_genome(config: neat.Config, key: int = 0) -> neat.DefaultGenome:
    """Genoma da geração 0: as entradas ligadas direto à saída, sem nós ocultos."""
    # As conexões iniciais recebem números de inovação do rastreador da configuração.
    config.genome_config.innovation_tracker = InnovationTracker()
    genome = neat.DefaultGenome(key)
    genome.configure_new(config.genome_config)
    return genome


def create_network(genome: neat.DefaultGenome, config: neat.Config) -> neat.nn.FeedForwardNetwork:
    return neat.nn.FeedForwardNetwork.create(genome, config)
