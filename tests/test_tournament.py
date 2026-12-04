import dataclasses
import random
from collections import Counter

import pytest

from evochess.match import MatchResult, play_match
from evochess.players import RandomPlayer
from evochess.training.neat_setup import create_genome, load_neat_config
from evochess.training.tournament import (
    Pair,
    PairOutcome,
    make_pairs,
    pair_outcome,
    play_pair,
    score_bots,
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
