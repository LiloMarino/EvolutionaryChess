from pathlib import Path

import pytest

from evochess.training.neat_setup import (
    NEAT_CONFIG_PATH,
    InvalidConfig,
    TrainingPhase,
    build_phase_config,
    check_matches_phase,
    load_neat_config,
    open_phase,
    preset_description,
    preset_names,
    read_preset,
)


def test_presets_exist_and_describe_themselves():
    assert preset_names() == ["explore", "refine"]
    assert preset_description("refine").startswith("Refinar")


def test_preset_goes_over_the_base():
    base = load_neat_config()
    assert base.genome_config.node_add_prob == 0.2
    phase = open_phase(0, "explore", {}, NEAT_CONFIG_PATH)
    config = build_phase_config(phase, NEAT_CONFIG_PATH)
    assert config.genome_config.node_add_prob == 0.4
    assert config.genome_config.weight_mutate_power == 1.0
    # O que o preset não traz fica como na base.
    assert config.genome_config.weight_mutate_rate == base.genome_config.weight_mutate_rate


def test_refine_changes_the_stagnation_section():
    phase = open_phase(0, "refine", {}, NEAT_CONFIG_PATH)
    config = build_phase_config(phase, NEAT_CONFIG_PATH)
    assert config.stagnation_config.max_stagnation == 50  # pyright: ignore[reportAttributeAccessIssue]
    assert config.genome_config.node_add_prob == 0.02


def test_set_goes_over_the_preset():
    phase = open_phase(0, "explore", {"node_add_prob": "0.3"}, NEAT_CONFIG_PATH)
    config = build_phase_config(phase, NEAT_CONFIG_PATH)
    assert config.genome_config.node_add_prob == 0.3
    assert config.genome_config.conn_add_prob == 0.7


def test_unknown_key_is_rejected_listing_the_valid_ones():
    with pytest.raises(InvalidConfig, match="'foo' não existe.*node_add_prob"):
        load_neat_config(NEAT_CONFIG_PATH, {"foo": "1"})


@pytest.mark.parametrize(
    ("key", "origin"),
    [("num_inputs", "tabuleiro"), ("num_outputs", "tabuleiro"), ("pop_size", "--population")],
)
def test_fixed_keys_are_rejected_saying_where_they_come_from(key: str, origin: str):
    with pytest.raises(InvalidConfig, match=origin):
        load_neat_config(NEAT_CONFIG_PATH, {key: "3"})


def test_preset_with_a_fixed_key_is_rejected(tmp_path: Path):
    (tmp_path / "big.ini").write_text("# Grande.\n[NEAT]\npop_size = 1000\n", encoding="utf-8")
    with pytest.raises(InvalidConfig, match="--population"):
        read_preset("big", NEAT_CONFIG_PATH, presets_dir=tmp_path)


def test_value_neat_does_not_accept_is_a_clear_error():
    with pytest.raises(InvalidConfig, match="node_add_prob"):
        load_neat_config(NEAT_CONFIG_PATH, {"node_add_prob": "muito"})


def test_phase_keeps_the_preset_values_read_when_it_opened(tmp_path: Path):
    preset = tmp_path / "mine.ini"
    preset.write_text("# Meu.\n[DefaultGenome]\nnode_add_prob = 0.4\n", encoding="utf-8")
    phase = open_phase(0, "mine", {}, NEAT_CONFIG_PATH, presets_dir=tmp_path)
    preset.write_text("# Meu.\n[DefaultGenome]\nnode_add_prob = 0.9\n", encoding="utf-8")
    assert build_phase_config(phase, NEAT_CONFIG_PATH).genome_config.node_add_prob == 0.4
    with pytest.raises(InvalidConfig, match="valores do preset 'mine'"):
        check_matches_phase(phase, "mine", {}, NEAT_CONFIG_PATH, presets_dir=tmp_path)


def test_check_matches_phase_inherits_what_was_not_asked():
    stored = open_phase(0, "explore", {"node_add_prob": "0.3"}, NEAT_CONFIG_PATH)
    check_matches_phase(stored, None, {}, NEAT_CONFIG_PATH)
    check_matches_phase(stored, "explore", {"node_add_prob": "0.3"}, NEAT_CONFIG_PATH)
    with pytest.raises(InvalidConfig, match=r"--set: gravado .*0\.3.*, pedido .*0\.5"):
        check_matches_phase(stored, None, {"node_add_prob": "0.5"}, NEAT_CONFIG_PATH)


def test_describe_says_start_preset_and_overrides():
    assert TrainingPhase().describe() == "fase desde a geração 0, sem preset"
    phase = TrainingPhase(50, "refine", (), (("node_add_prob", "0.1"),))
    assert phase.describe() == "fase desde a geração 50, preset refine, --set node_add_prob=0.1"
