import dataclasses
import random
import signal
from collections import Counter

import pytest

from evochess.match import MatchResult, play_match
from evochess.players import RandomPlayer
from evochess.training.neat_setup import create_genome, load_neat_config
from evochess.training.tournament import (
    HallPair,
    Pair,
    PairOutcome,
    TournamentEvaluator,
    create_pool,
    draw_hall,
    hall_rng,
    make_hall_pairs,
    make_pairs,
    pair_outcome,
    play_pair,
    score_bots,
    validate_hall,
)


def games_per_bot(pairs: list[Pair], *, counted_only: bool) -> Counter[int]:
    games: Counter[int] = Counter()
    for pair in pairs:
        games[pair.first] += 2
        if pair.counts_for_second or not counted_only:
            games[pair.second] += 2
    return games


def test_even_population_every_bot_plays_k_games_half_as_white():
    ids = list(range(10))
    pairs = make_pairs(ids, 6, random.Random(0))
    assert games_per_bot(pairs, counted_only=True) == Counter({bot: 6 for bot in ids})
    assert all(pair.counts_for_second and pair.first != pair.second for pair in pairs)
    # Cada par joga uma partida com cada cor para cada lado: K/2 de brancas, K/2 de pretas.
    white_games = Counter(pair.first for pair in pairs) + Counter(pair.second for pair in pairs)
    assert white_games == Counter({bot: 3 for bot in ids})


def test_each_pair_has_one_seed_for_both_games():
    pairs = make_pairs(list(range(8)), 4, random.Random(1))
    assert len(pairs) == 2 * 4
    assert all(isinstance(pair.seed, int) for pair in pairs)
    assert len({pair.seed for pair in pairs}) > 1


def test_odd_population_extra_pair_counts_only_for_the_leftover():
    ids = list(range(7))
    pairs = make_pairs(ids, 4, random.Random(2))
    counted: Counter[int] = Counter()
    for pair in pairs:
        counted[pair.first] += 2
        if pair.counts_for_second:
            counted[pair.second] += 2
    assert counted == Counter({bot: 4 for bot in ids})
    extras = [pair for pair in pairs if not pair.counts_for_second]
    assert len(extras) == 4 // 2
    assert all(pair.first != pair.second for pair in extras)
    # O adversário do par extra joga mais partidas reais do que as que contam para ele.
    played = games_per_bot(pairs, counted_only=False)
    assert sum(played.values()) == sum(counted.values()) + 2 * len(extras)


def test_pairing_is_reproducible_by_rng_seed():
    assert make_pairs(list(range(9)), 4, random.Random(5)) == make_pairs(
        list(range(9)), 4, random.Random(5)
    )


@pytest.mark.parametrize("games", [0, 1, 3, 19, -2])
def test_invalid_games_per_bot_is_rejected(games: int):
    with pytest.raises(ValueError, match="games_per_bot"):
        make_pairs([1, 2, 3, 4], games, random.Random(0))


def test_population_of_one_is_rejected():
    with pytest.raises(ValueError, match="pelo menos 2"):
        make_pairs([1], 2, random.Random(0))


def test_score_is_mean_of_the_notes_of_each_bots_side():
    pairs = [Pair(1, 2, 0), Pair(1, 3, 0), Pair(4, 1, 0, counts_for_second=False)]
    outcomes = [PairOutcome(1.5, 0.5), PairOutcome(1.0, 1.0), PairOutcome(0.25, 1.75)]
    scores = score_bots(pairs, outcomes)
    # O bot 1 conta os dois primeiros pares (4 partidas); no par extra ele é o adversário.
    assert scores[1] == pytest.approx((1.5 + 1.0) / 4)
    assert scores[2] == pytest.approx(0.5 / 2)
    assert scores[3] == pytest.approx(1.0 / 2)
    assert scores[4] == pytest.approx(0.25 / 2)


def fake_result(white_score: float) -> MatchResult:
    result = play_match(RandomPlayer(seed=1), RandomPlayer(seed=2), max_plies=2, seed=0)
    return dataclasses.replace(result, white_score=white_score, black_score=1.0 - white_score)


def test_pair_outcome_sums_the_note_of_the_side_each_bot_played():
    # `first` é de brancas na primeira (nota 0,9) e de pretas na segunda (brancas fazem 0,3).
    outcome = pair_outcome(fake_result(0.9), fake_result(0.3))
    assert outcome.first_total == pytest.approx(0.9 + 0.7)
    assert outcome.second_total == pytest.approx(0.1 + 0.3)


def test_play_pair_is_reproducible_by_seed():
    config = load_neat_config()
    first, second = create_genome(config, 1), create_genome(config, 2)
    outcomes = [play_pair(first, second, 7, config, 12) for _ in range(2)]
    assert outcomes[0] == outcomes[1]
    assert outcomes[0].first_total + outcomes[0].second_total == pytest.approx(2.0)


def test_hall_pairs_give_each_bot_hall_games_half_of_each_color():
    ids = list(range(6))
    pairs = make_hall_pairs(ids, 4, 3, random.Random(0))
    assert Counter(pair.bot for pair in pairs) == Counter({bot: 2 for bot in ids})
    assert all(0 <= pair.hall_index < 3 for pair in pairs)
    assert len({pair.seed for pair in pairs}) > 1


def test_hall_pairs_are_empty_without_hall_games():
    assert make_hall_pairs(list(range(6)), 0, 0, random.Random(0)) == []


def test_hall_pairs_need_a_champion_to_play_against():
    with pytest.raises(ValueError, match="hall"):
        make_hall_pairs([1, 2], 2, 0, random.Random(0))


def test_only_the_bot_is_scored_in_hall_pairs():
    pairs = [Pair(1, 2, 0)]
    outcomes = [PairOutcome(1.0, 1.0)]
    hall_pairs = [HallPair(1, 0, 0), HallPair(2, 5, 0)]
    hall_outcomes = [PairOutcome(2.0, 0.0), PairOutcome(0.5, 1.5)]
    scores = score_bots(pairs, outcomes, hall_pairs, hall_outcomes)
    assert set(scores) == {1, 2}
    assert scores[1] == pytest.approx((1.0 + 2.0) / 4)
    assert scores[2] == pytest.approx((1.0 + 0.5) / 4)


def test_draw_hall_is_reproducible_by_seed_and_generation():
    drawn = draw_hall(hall_rng(7, 12), 12, 5)
    assert drawn == draw_hall(hall_rng(7, 12), 12, 5)
    assert len(set(drawn)) == 5
    assert all(0 <= generation < 12 for generation in drawn)
    assert drawn != draw_hall(hall_rng(7, 13), 13, 5)


def test_draw_hall_is_smaller_while_there_are_few_champions():
    assert sorted(draw_hall(hall_rng(1, 3), 3, 10)) == [0, 1, 2]
    assert draw_hall(hall_rng(1, 0), 0, 10) == []


@pytest.mark.parametrize(
    ("hall_games", "hall_size", "games_per_bot"),
    [(3, 10, 20), (-2, 10, 20), (20, 10, 20), (22, 10, 20), (4, 0, 20)],
)
def test_invalid_hall_settings_are_rejected(hall_games: int, hall_size: int, games_per_bot: int):
    with pytest.raises(ValueError, match="hall"):
        validate_hall(hall_games, hall_size, games_per_bot)


def test_valid_hall_settings_are_accepted():
    validate_hall(0, 1, 2)
    validate_hall(4, 10, 20)


class RecordingPool:
    """Pool que joga as tarefas no próprio processo e guarda o que recebeu."""

    def __init__(self) -> None:
        self.tasks: list[tuple] = []

    def map(self, function, tasks, chunksize=1):
        self.tasks = list(tasks)
        return [function(task) for task in tasks]


@pytest.fixture
def hall_setup(tmp_path):
    """Config, população de 4 genomas e uma pasta de execução com 2 campeões gravados."""
    from evochess.training import tournament as tournament_module
    from evochess.training.run_dir import RunDir, save_champion

    config = load_neat_config()
    run = RunDir(tmp_path)
    run.champions_dir.mkdir()
    champions = [create_genome(config, 100 + generation) for generation in range(2)]
    for generation, genome in enumerate(champions):
        save_champion(genome, run.champion_path(generation))
    tournament_module._init_worker(config, 6)
    genomes = [(key, create_genome(config, key)) for key in range(4)]
    return config, run, genomes


def make_evaluator(pool, run, hall_games: int, first_generation: int):
    return TournamentEvaluator(
        pool,  # pyright: ignore[reportArgumentType]
        1,
        4,
        seed=5,
        run=run,
        hall_games=hall_games,
        hall_size=2,
        first_generation=first_generation,
    )


def test_generation_zero_has_no_hall(hall_setup):
    config, run, genomes = hall_setup
    pool = RecordingPool()
    make_evaluator(pool, run, 2, 0)(genomes, config)
    # 4 bots, 4 partidas cada: 2 pares entre irmãos por rodada, 2 rodadas.
    assert len(pool.tasks) == 4
    population = {id(genome) for _, genome in genomes}
    assert all(
        id(first) in population and id(second) in population for first, second, _ in pool.tasks
    )
    assert all(genome.fitness is not None for _, genome in genomes)


def test_later_generations_play_hall_pairs_and_only_bots_get_a_fitness(hall_setup):
    config, run, genomes = hall_setup
    pool = RecordingPool()
    make_evaluator(pool, run, 2, 2)(genomes, config)
    population = {id(genome) for _, genome in genomes}
    sibling_tasks = [task for task in pool.tasks if id(task[1]) in population]
    hall_tasks = [task for task in pool.tasks if id(task[1]) not in population]
    # 2 partidas contra o hall (1 par) por bot e 2 contra irmãos (1 rodada de 2 pares).
    assert len(hall_tasks) == 4
    assert len(sibling_tasks) == 2
    assert Counter(id(first) for first, _, _ in hall_tasks) == Counter(
        {id(genome): 1 for _, genome in genomes}
    )
    assert all(genome.fitness is not None and 0 <= genome.fitness <= 1 for _, genome in genomes)


def test_hall_off_keeps_the_sibling_pairing_of_the_generation(hall_setup):
    config, run, genomes = hall_setup
    pool = RecordingPool()
    make_evaluator(pool, run, 0, 2)(genomes, config)
    expected = make_pairs([key for key, _ in genomes], 4, random.Random("5:2"))
    by_id = dict(genomes)
    assert pool.tasks == [(by_id[p.first], by_id[p.second], p.seed) for p in expected]


def test_hall_does_not_change_the_sibling_pairing_rng(hall_setup):
    config, run, genomes = hall_setup
    pool = RecordingPool()
    make_evaluator(pool, run, 2, 2)(genomes, config)
    expected = make_pairs([key for key, _ in genomes], 2, random.Random("5:2"))
    by_id = dict(genomes)
    sibling_tasks = [(by_id[p.first], by_id[p.second], p.seed) for p in expected]
    assert pool.tasks[: len(sibling_tasks)] == sibling_tasks


def test_pool_workers_leave_ctrl_c_to_the_main_process():
    with create_pool(load_neat_config(), workers=1, max_plies=6) as pool:
        assert pool.apply(signal.getsignal, (signal.SIGINT,)) == signal.SIG_IGN
