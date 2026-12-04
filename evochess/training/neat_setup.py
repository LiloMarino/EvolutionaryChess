"""Configuração do NEAT e criação de genomas e redes a partir dela."""

from pathlib import Path

import neat
from neat.innovation import InnovationTracker

NEAT_CONFIG_PATH = Path(__file__).parent / "neat_config.ini"


def load_neat_config(path: Path = NEAT_CONFIG_PATH) -> neat.Config:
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
