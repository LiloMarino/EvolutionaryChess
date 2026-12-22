import json
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat
import neat
import pytest
from nbclient import NotebookClient

from evochess import analysis
from evochess.training import league, ruler
from evochess.training.ruler import read_rows
from evochess.training.run_dir import RunDir, champion_elo, load_champion, save_champion
from evochess.training.train import main

TINY = [
    "--population", "4", "--games-per-bot", "2", "--hall-games", "0",
    "--max-plies", "10", "--workers", "1", "--ruler-games", "2",
]  # fmt: skip
NOTEBOOK = Path(__file__).parent.parent / "notebooks" / "analysis.ipynb"
# Nomes de pasta no formato do treino: a mais nova vem primeiro.
NEW_RUN = "20260102-000000"
OLD_RUN = "20260101-000000"


def train_into(runs_dir: Path, name: str, args: list[str]) -> Path:
    """Treina numa pasta temporária e move a execução para `runs_dir/name`: duas execuções
    criadas no mesmo segundo teriam o mesmo nome."""
    out_dir = runs_dir.parent / f"out-{name}"
    main(["--out-dir", str(out_dir), *args])
    (root,) = out_dir.iterdir()
    return Path(shutil.move(root, runs_dir / name))


@pytest.fixture(scope="module")
def runs_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Duas execuções: a nova com liga e duas fases (explore e, da geração 2, refine); a
    antiga sem liga e sem `generations.csv`, como as gravadas antes dele."""
    runs_dir = tmp_path_factory.mktemp("analysis") / "runs"
    runs_dir.mkdir()
    league = ["--league-every", "1", "--league-games", "2"]
    out_dir = runs_dir.parent / "out-new"
    main(
        ["--generations", "3", "--seed", "3", "--out-dir", str(out_dir), *TINY, *league]
        + ["--preset", "explore"]
    )
    (root,) = out_dir.iterdir()
    checkpoint = RunDir(root).checkpoints_dir / "checkpoint-2"
    main(
        ["--generations", "2", "--workers", "1", "--resume", str(checkpoint)]
        + ["--new-phase", "--preset", "refine"]
    )
    shutil.move(root, runs_dir / NEW_RUN)
    old = train_into(
        runs_dir, OLD_RUN, ["--generations", "2", "--seed", "4", *TINY, "--league-every", "0"]
    )
    RunDir(old).generations_csv_path.unlink()
    return runs_dir


@pytest.fixture(autouse=True)
def agg_backend():
    plt.switch_backend("Agg")
    yield
    plt.close("all")


def test_list_runs_is_newest_first_and_skips_other_folders(runs_dir: Path, tmp_path: Path):
    assert [root.name for root in analysis.list_runs(runs_dir)] == [NEW_RUN, OLD_RUN]
    assert analysis.list_runs(tmp_path / "nao-existe") == []
    (tmp_path / "sem-training-json").mkdir()
    assert analysis.list_runs(tmp_path) == []


def test_load_run_reads_every_file(runs_dir: Path):
    run = analysis.load_run(runs_dir / NEW_RUN)
    assert run.name == NEW_RUN
    assert run.settings.league_every == 1
    assert [(phase.start_generation, phase.preset) for phase in run.phases] == [
        (0, "explore"),
        (2, "refine"),
    ]
    assert [row.generation for row in run.generations] == [0, 1, 2, 3]
    assert [generation for generation, _ in run.elo] == [0, 1, 2, 3]
    assert run.label == f"{NEW_RUN} (explore)"


def test_load_run_keeps_the_last_ruler_row_of_each_generation(runs_dir: Path):
    run = analysis.load_run(runs_dir / NEW_RUN)
    # Retomar do checkpoint-2 regrava a geração 2 do ruler.csv em vez de repeti-la.
    written = [row.generation for row in read_rows(run.run.ruler_csv_path)]
    assert written == [0, 1, 2, 3]
    assert [row.generation for row in run.ruler] == [0, 1, 2, 3]


def test_load_run_reads_the_ruler_against_material(runs_dir: Path):
    run = analysis.load_run(runs_dir / NEW_RUN)
    # O mesmo retomar regrava a geração 2 do ruler_material.csv sem repeti-la.
    written = [row.generation for row in read_rows(run.run.ruler_material_csv_path)]
    assert written == [0, 1, 2, 3]
    assert [row.generation for row in run.ruler_material] == [0, 1, 2, 3]
    assert all(row.games == 2 for row in run.ruler_material)


def test_load_run_without_the_ruler_against_material(runs_dir: Path, tmp_path: Path):
    # Execuções gravadas antes da régua contra o MaterialPlayer não têm o ruler_material.csv.
    copy = Path(shutil.copytree(runs_dir / OLD_RUN, tmp_path / OLD_RUN))
    RunDir(copy).ruler_material_csv_path.unlink()
    run = analysis.load_run(copy)
    assert run.ruler_material == []
    assert [row.generation for row in run.ruler] == [0, 1]
    labels = analysis.plot_ruler(run).get_legend_handles_labels()[1]
    assert labels == ["Contra o RandomPlayer", ruler.CHANCE_LABEL]
    compared = analysis.plot_compare_ruler_material([run])
    assert len(compared.texts) == 1


def test_ruler_plot_shows_both_opponents(runs_dir: Path):
    ax = analysis.plot_ruler(analysis.load_run(runs_dir / NEW_RUN))
    assert ax.get_legend_handles_labels()[1] == [
        "Contra o RandomPlayer",
        "Contra o MaterialPlayer",
        ruler.CHANCE_LABEL,
    ]


def test_load_run_dedups_the_ruler_of_runs_saved_with_repeated_generations(
    runs_dir: Path, tmp_path: Path
):
    # Execuções gravadas antes de a régua regravar as gerações retomadas têm linhas repetidas.
    copy = Path(shutil.copytree(runs_dir / NEW_RUN, tmp_path / NEW_RUN))
    csv_path = RunDir(copy).ruler_csv_path
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    csv_path.write_text("\n".join([*lines[:3], lines[3], *lines[3:]]) + "\n")
    assert [row.generation for row in read_rows(csv_path)] == [0, 1, 2, 2, 3]
    assert [row.generation for row in analysis.load_run(copy).ruler] == [0, 1, 2, 3]


def test_load_run_of_an_old_run_without_generations_and_elo(runs_dir: Path):
    run = analysis.load_run(runs_dir / OLD_RUN)
    assert run.generations == []
    assert run.elo == []
    assert [row.generation for row in run.ruler] == [0, 1]
    assert run.label == f"{OLD_RUN} (sem preset)"
    text = analysis.summary(run)
    assert "Liga" in text and "desligada" in text
    assert "Elo gravado" not in text
    assert "0 a 1 (2)" in text


def test_load_run_reads_the_elo_of_the_fixed_players(runs_dir: Path):
    run = analysis.load_run(runs_dir / NEW_RUN)
    assert run.anchor == league.Anchor(league.FixedPlayer.RANDOM, 0.0)
    assert [(row.generation, row.player) for row in run.elo_fixed] == [
        (generation, player)
        for generation in range(4)
        for player in (league.RANDOM_NAME, league.MATERIAL_NAME)
    ]
    labels = analysis.plot_elo(run).get_legend_handles_labels()[1]
    assert labels[:2] == ["Campeão da liga", "RandomPlayer (âncora, Elo 0)"]
    assert labels[2].startswith("MaterialPlayer (Elo ")
    assert "âncora: RandomPlayer em 0" in analysis.summary(run)


def test_run_with_stockfish_is_anchored_at_its_elo(runs_dir: Path, tmp_path: Path):
    # Uma execução com o Stockfish, montada à mão: o treino com ele precisa do executável.
    copy = Path(shutil.copytree(runs_dir / NEW_RUN, tmp_path / NEW_RUN))
    saved = RunDir(copy)
    data = json.loads(saved.settings_path.read_text(encoding="utf-8"))
    data.update(stockfish_elo=1320, stockfish_time=0.1)
    saved.settings_path.write_text(json.dumps(data), encoding="utf-8")
    league.write_fixed_elo(
        saved.elo_fixed_csv_path,
        3,
        {league.RANDOM_NAME: 500.0, league.MATERIAL_NAME: 800.0, league.STOCKFISH_NAME: 1320.0},
    )
    run = analysis.load_run(copy)
    assert run.anchor == league.Anchor(league.FixedPlayer.STOCKFISH, 1320.0)
    labels = analysis.plot_elo(run).get_legend_handles_labels()[1]
    assert labels[1:] == [
        "RandomPlayer (Elo 500)",
        "MaterialPlayer (Elo 800)",
        "Stockfish (âncora, Elo 1320)",
    ]
    assert "âncora: Stockfish em 1320 (0,10 s por lance)" in analysis.summary(run)


def test_load_run_without_the_elo_of_the_fixed_players(runs_dir: Path, tmp_path: Path):
    # Execuções gravadas antes do elo_fixed.csv: o gráfico mostra só a âncora.
    copy = Path(shutil.copytree(runs_dir / NEW_RUN, tmp_path / NEW_RUN))
    RunDir(copy).elo_fixed_csv_path.unlink()
    run = analysis.load_run(copy)
    assert run.elo_fixed == []
    labels = analysis.plot_elo(run).get_legend_handles_labels()[1]
    assert labels == ["Campeão da liga", "RandomPlayer (âncora, Elo 0)"]


def test_summary_lists_parameters_and_phases(runs_dir: Path):
    text = analysis.summary(analysis.load_run(runs_dir / NEW_RUN))
    assert "População" in text and "  4" in text
    assert "fase desde a geração 0, preset explore" in text
    assert "fase desde a geração 2, preset refine" in text


def test_load_compared_takes_names_or_the_newest(runs_dir: Path):
    assert [run.name for run in analysis.load_compared(runs_dir)] == [NEW_RUN, OLD_RUN]
    assert [run.name for run in analysis.load_compared(runs_dir, limit=1)] == [NEW_RUN]
    assert [run.name for run in analysis.load_compared(runs_dir, [OLD_RUN])] == [OLD_RUN]


@pytest.mark.parametrize(
    "plot",
    [
        analysis.plot_tournament,
        analysis.plot_species,
        analysis.plot_network_size,
        analysis.plot_ruler,
        analysis.plot_elo,
    ],
)
@pytest.mark.parametrize("name", [NEW_RUN, OLD_RUN])
def test_each_plot_of_a_run_draws(runs_dir: Path, plot, name: str):
    run = analysis.load_run(runs_dir / name)
    ax = plot(run)
    assert ax.get_title() or ax.texts
    _, ax = plt.subplots()
    assert plot(run, ax=ax) is ax


def test_plots_mark_the_phase_changes(runs_dir: Path):
    ax = analysis.plot_ruler(analysis.load_run(runs_dir / NEW_RUN))
    assert [text.get_text() for text in ax.texts] == ["explore", "refine"]
    single = analysis.plot_ruler(analysis.load_run(runs_dir / OLD_RUN))
    assert len(single.texts) == 0


@pytest.mark.parametrize(
    ("plot", "has_data"),
    [
        (analysis.plot_compare_ruler, lambda run: bool(run.ruler)),
        (analysis.plot_compare_ruler_material, lambda run: bool(run.ruler_material)),
        (analysis.plot_compare_elo, lambda run: bool(run.elo)),
    ],
)
def test_compare_plots_draw_one_line_per_run_with_data(runs_dir: Path, plot, has_data):
    runs = analysis.load_compared(runs_dir)
    ax = plot(runs)
    assert ax.get_legend_handles_labels()[1] == [run.label for run in runs if has_data(run)]
    assert len(plot([]).texts) == 1


def test_notebook_has_no_outputs():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert set(notebook["metadata"]) == {"kernelspec"}
    for cell in notebook["cells"]:
        assert set(cell.get("metadata", {})) == set()
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_notebook_runs_on_a_small_run(runs_dir: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EVOCHESS_RUNS", str(runs_dir))
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    start = time.perf_counter()
    NotebookClient(
        notebook,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},
    ).execute()
    print(f"notebook executado em {time.perf_counter() - start:.1f} s")
    outputs = [output for cell in notebook.cells for output in cell.get("outputs", [])]
    assert not [output for output in outputs if output["output_type"] == "error"]
    text = "".join(output.get("text", "") for output in outputs)
    assert f"analisando {NEW_RUN}" in text
    assert "fase desde a geração 2, preset refine" in text
    images = [output for output in outputs if "image/png" in output.get("data", {})]
    # Torneio, espécies e tamanho, régua, Elo, comparação das réguas e comparação do Elo.
    assert len(images) == 6


def test_summary_shows_the_elo_recorded_in_the_last_league_champion(runs_dir: Path):
    run = analysis.load_run(runs_dir / NEW_RUN)
    elo = champion_elo(load_champion(run.run.champion_path(3)))
    assert elo is not None
    text = analysis.summary(run)
    assert (
        f"Elo gravado no último campeão da liga  geração 3: {round(elo.elo)} "
        "(âncora: RandomPlayer 0)"
    ) in text


def test_summary_of_a_league_champion_without_the_recorded_elo(runs_dir: Path, tmp_path: Path):
    # Execuções gravadas antes do Elo no arquivo do campeão.
    copy = Path(shutil.copytree(runs_dir / NEW_RUN, tmp_path / NEW_RUN))
    path = RunDir(copy).champion_path(3)
    save_champion(neat.DefaultGenome(3), path)
    assert "geração 3, sem Elo no arquivo" in analysis.summary(analysis.load_run(copy))
