import chess
import pytest

from evochess.benchmark import NETWORK, RANDOM, build_players, main, measure
from evochess.match import play_match
from evochess.players import NetworkPlayer, RandomPlayer
from evochess.training.neat_setup import create_genome, create_network, load_neat_config


def test_neat_config_loads_with_64_inputs_and_1_output():
    config = load_neat_config()
    assert config.genome_config.num_inputs == 64
    assert config.genome_config.num_outputs == 1
    assert config.no_fitness_termination is True  # pyright: ignore[reportAttributeAccessIssue]


def test_new_genome_becomes_network_with_score_in_range():
    config = load_neat_config()
    network = create_network(create_genome(config), config)
    output = network.activate([1.0] * 64)
    assert len(output) == 1
    assert -1.0 <= output[0] <= 1.0


def test_neat_network_player_finishes_match_against_random_player():
    config = load_neat_config()
    network = create_network(create_genome(config), config)
    result = play_match(NetworkPlayer(network, seed=1), RandomPlayer(seed=2), max_plies=30, seed=3)
    assert 0 < result.plies <= 30


def test_build_players_builds_two_players_of_the_requested_kind():
    assert all(isinstance(p, RandomPlayer) for p in build_players(RANDOM, seed=0))
    assert all(isinstance(p, NetworkPlayer) for p in build_players(NETWORK, seed=0))


def test_build_players_network_is_reproducible_by_seed():
    board = chess.Board()
    first = build_players(NETWORK, seed=7)[0].choose_move(board)
    second = build_players(NETWORK, seed=7)[0].choose_move(board)
    assert first == second


@pytest.mark.parametrize("processes", [1, 2])
def test_measure_plays_all_games(processes: int):
    row = measure(NETWORK, processes, max_plies=6, games=4, seed=0)
    assert row.games == 4
    assert row.total_plies == 24
    assert row.seconds > 0


def test_main_prints_one_row_per_combination(capsys: pytest.CaptureFixture[str]):
    main(["--games", "2", "--workers", "2", "--max-plies", "6"])
    lines = capsys.readouterr().out.strip().splitlines()
    # Cabeçalho e 2 tipos de jogador × 1 limite × (1 e 2 processos).
    assert len(lines) == 1 + 4
