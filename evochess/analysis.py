"""Análise de execuções salvas: carrega a pasta de uma execução, resume os parâmetros e as fases
e desenha os gráficos do notebook de análise."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from evochess.training import league, ruler
from evochess.training.neat_setup import TrainingPhase, load_neat_config
from evochess.training.ruler import RulerOpponent, RulerRow
from evochess.training.run_dir import (
    RunDir,
    TrainingSettings,
    load_phases,
    run_champion_elos,
)
from evochess.training.train import GenerationRow, read_generations

PERCENT = 100
FIGSIZE = (10, 4)
# Sem nomes pedidos, a comparação pega as execuções mais novas, até este tanto.
COMPARE_LIMIT = 5


@dataclass(frozen=True)
class SavedRun:
    """Uma execução lida do disco. Arquivo que não existe (execução antiga ou liga desligada)
    vira lista vazia."""

    name: str
    run: RunDir
    settings: TrainingSettings
    phases: list[TrainingPhase]
    generations: list[GenerationRow]
    # Régua contra o RandomPlayer e contra o MaterialPlayer, uma linha por geração.
    ruler: list[RulerRow]
    ruler_material: list[RulerRow]
    # (geração do campeão, Elo) de cada membro da liga, do ajuste mais recente.
    elo: list[tuple[int, float]]
    # Elo dos jogadores fixos da liga (aleatório, material e, se ligado, Stockfish) por rodada.
    elo_fixed: list[league.FixedEloRow]

    @property
    def label(self) -> str:
        """Nome da pasta e preset da primeira fase, para a legenda da comparação."""
        return f"{self.name} ({self.phases[0].preset or 'sem preset'})"

    @property
    def anchor(self) -> league.Anchor:
        """Âncora do Elo da liga: o Stockfish, se a execução o tem, senão o RandomPlayer em 0."""
        return league.league_anchor(self.settings.stockfish_elo)


def _read_ruler(path: Path) -> list[RulerRow]:
    """Régua gravada em `path`, uma linha por geração, a última gravada: nas execuções gravadas
    antes de a régua regravar as gerações retomadas, retomar de um checkpoint acrescentava outra
    linha das gerações jogadas de novo."""
    rows = ruler.read_rows(path) if path.exists() else []
    latest = {row.generation: row for row in rows}
    return [latest[generation] for generation in sorted(latest)]


def load_run(path: Path) -> SavedRun:
    """Lê a execução da pasta `path`. As execuções gravadas antes da régua contra o
    MaterialPlayer ficam com essa régua vazia."""
    run = RunDir(path)
    return SavedRun(
        name=path.name,
        run=run,
        settings=TrainingSettings.load(run.settings_path),
        phases=load_phases(run.phases_path),
        generations=(
            read_generations(run.generations_csv_path) if run.generations_csv_path.exists() else []
        ),
        ruler=_read_ruler(run.ruler_csv_path),
        ruler_material=_read_ruler(run.ruler_material_csv_path),
        elo=league.read_elo(run.elo_csv_path) if run.elo_csv_path.exists() else [],
        elo_fixed=(
            league.read_fixed_elo(run.elo_fixed_csv_path) if run.elo_fixed_csv_path.exists() else []
        ),
    )


def list_runs(runs_dir: Path) -> list[Path]:
    """Pastas de execução em `runs_dir` (as que têm `training.json`), da mais nova para a mais
    velha: o nome da pasta é o timestamp da criação."""
    if not runs_dir.is_dir():
        return []
    roots = [root for root in runs_dir.iterdir() if RunDir(root).settings_path.is_file()]
    return sorted(roots, key=lambda root: root.name, reverse=True)


def load_compared(
    runs_dir: Path, names: Sequence[str] = (), limit: int = COMPARE_LIMIT
) -> list[SavedRun]:
    """Execuções a comparar: as pastas `names` de `runs_dir`, ou, sem nomes, as `limit` mais
    novas."""
    roots = [runs_dir / name for name in names] if names else list_runs(runs_dir)[:limit]
    return [load_run(root) for root in roots]


def last_generation(run: SavedRun) -> int | None:
    """Última geração com dado gravado (linha de geração, régua ou liga)."""
    generations = [row.generation for row in run.generations]
    generations += [row.generation for row in run.ruler]
    generations += [row.generation for row in run.ruler_material]
    generations += [generation for generation, _ in run.elo]
    return max(generations) if generations else None


def last_champion_elo_text(run: SavedRun) -> str:
    """Elo gravado no arquivo do campeão da rodada mais recente da liga: o da rodada em que ele
    entrou, que pode diferir do `elo.csv`, refeito a cada rodada."""
    if not run.elo:
        return "nenhuma rodada"
    generation = max(generation for generation, _ in run.elo)
    elo = run_champion_elos(run.run, [generation]).get(generation)
    if elo is None:
        return f"geração {generation}, sem Elo no arquivo"
    return f"geração {generation}: {ruler.format_number(round(elo.elo), 0)} (âncora: {elo.anchor})"


def summary(run: SavedRun) -> str:
    """Tabela de texto com os parâmetros da execução e as fases."""
    settings = run.settings
    population = load_neat_config(run.run.config_path).pop_size  # pyright: ignore[reportAttributeAccessIssue]
    last = last_generation(run)
    every = (
        "a cada geração"
        if settings.league_every == 1
        else f"a cada {settings.league_every} gerações"
    )
    league_text = (
        f"{every}, {settings.league_opponents} adversários, "
        f"{settings.league_games} partidas contra cada"
        if settings.league_every > 0
        else "desligada"
    )
    if settings.league_every > 0 and settings.stockfish_time is not None:
        league_text += (
            f"; âncora: Stockfish em {settings.stockfish_elo} "
            f"({ruler.format_number(settings.stockfish_time, 2)} s por lance)"
        )
    elif settings.league_every > 0:
        league_text += "; âncora: RandomPlayer em 0"
    rows = [
        ("Execução", run.name),
        ("Gerações gravadas", "nenhuma" if last is None else f"0 a {last} ({last + 1})"),
        ("População", str(population)),
        ("Partidas por bot", str(settings.games_per_bot)),
        (
            "Partidas contra campeões antigos",
            f"{settings.hall_games} (sorteio entre {settings.hall_size})"
            if settings.hall_games > 0
            else "nenhuma (hall desligado)",
        ),
        ("Limite de lances", str(settings.max_plies)),
        ("Partidas da régua", str(settings.ruler_games)),
        ("Liga", league_text),
        *(
            [("Elo gravado no último campeão da liga", last_champion_elo_text(run))]
            if settings.league_every > 0
            else []
        ),
        ("Semente", str(settings.seed)),
    ]
    width = max(len(key) for key, _ in rows)
    lines = [f"{key:<{width}}  {value}" for key, value in rows]
    lines += ["", "Fases:"]
    lines += [f"  {phase.describe()}" for phase in run.phases]
    return "\n".join(lines)


def mark_phases(ax: Axes, phases: Sequence[TrainingPhase]) -> None:
    """Rotula o início de cada fase com o nome do preset; as fases seguintes ganham uma linha
    vertical pontilhada. Uma execução de fase única fica sem marcação."""
    if len(phases) < 2:
        return
    for phase in phases:
        if phase.start_generation > 0:
            ax.axvline(phase.start_generation, color="black", linestyle=":", linewidth=1)
        ax.annotate(
            phase.preset or "sem preset",
            xy=(phase.start_generation, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, -3),
            textcoords="offset points",
            va="top",
            fontsize=8,
        )


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    return ax


def _finish(ax: Axes, title: str, ylabel: str, phases: Sequence[TrainingPhase] = ()) -> Axes:
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Geração")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=8)
    mark_phases(ax, phases)
    return ax


def _no_data(ax: Axes, text: str) -> Axes:
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)
    return ax


def plot_tournament(run: SavedRun, ax: Axes | None = None) -> Axes:
    """Nota máxima e nota média do torneio em cada geração."""
    ax = _axes(ax)
    if not run.generations:
        return _no_data(ax, "Sem generations.csv")
    generations = [row.generation for row in run.generations]
    ax.plot(generations, [row.best_fitness for row in run.generations], label="Nota máxima")
    ax.plot(generations, [row.mean_fitness for row in run.generations], label="Nota média")
    return _finish(ax, "Nota do torneio por geração", "Nota", run.phases)


def plot_species(run: SavedRun, ax: Axes | None = None) -> Axes:
    """Quantas espécies a população tem em cada geração."""
    ax = _axes(ax)
    if not run.generations:
        return _no_data(ax, "Sem generations.csv")
    ax.plot(
        [row.generation for row in run.generations],
        [row.species for row in run.generations],
        color="#2ca02c",
        label="Espécies",
    )
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    return _finish(ax, "Espécies por geração", "Espécies", run.phases)


def plot_network_size(run: SavedRun, ax: Axes | None = None) -> Axes:
    """Nós (sem as entradas) e conexões habilitadas da rede do campeão de cada geração."""
    ax = _axes(ax)
    if not run.generations:
        return _no_data(ax, "Sem generations.csv")
    generations = [row.generation for row in run.generations]
    ax.plot(generations, [row.champion_nodes for row in run.generations], label="Nós")
    ax.plot(generations, [row.champion_connections for row in run.generations], label="Conexões")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    return _finish(ax, "Tamanho da rede do campeão", "Quantidade", run.phases)


# Cor e marcador da curva de cada degrau da régua.
RULER_STYLES: dict[RulerOpponent, tuple[str, str]] = {
    RulerOpponent.RANDOM: ("#1f77b4", "o"),
    RulerOpponent.MATERIAL: ("#d95f02", "s"),
}


def ruler_rows(run: SavedRun, opponent: RulerOpponent) -> list[RulerRow]:
    """Régua da execução contra `opponent`."""
    return run.ruler_material if opponent is RulerOpponent.MATERIAL else run.ruler


def plot_ruler(run: SavedRun, ax: Axes | None = None) -> Axes:
    """Pontos (%) do campeão de cada geração contra o RandomPlayer e contra o MaterialPlayer,
    uma curva por adversário; a execução sem a régua contra o material fica só com a outra."""
    ax = _axes(ax)
    shown = [opponent for opponent in RulerOpponent if ruler_rows(run, opponent)]
    if not shown:
        return _no_data(ax, "Sem ruler.csv")
    for opponent in shown:
        rows = ruler_rows(run, opponent)
        color, marker = RULER_STYLES[opponent]
        ax.plot(
            [row.generation for row in rows],
            [row.points_pct for row in rows],
            marker=marker,
            markersize=3,
            color=color,
            label=f"Contra o {opponent.value}",
        )
    ax.axhline(50, color="gray", linestyle="--", linewidth=1, label=ruler.CHANCE_LABEL)
    ax.set_ylim(0, PERCENT)
    games = ruler_rows(run, shown[0])[-1].games
    return _finish(
        ax,
        f"Régua: campeão contra adversários fixos ({games} partidas por geração contra cada)",
        "% de pontos (só mate vence)",
        run.phases,
    )


def plot_elo(run: SavedRun, ax: Axes | None = None) -> Axes:
    """Elo de cada campeão da liga, do ajuste mais recente, com uma linha tracejada no Elo mais
    recente de cada jogador fixo; a âncora é o Stockfish, se a execução o tem, senão o
    RandomPlayer em 0."""
    ax = _axes(ax)
    if not run.elo:
        return _no_data(ax, "Sem elo.csv")
    ax.plot(
        [generation for generation, _ in run.elo],
        [elo for _, elo in run.elo],
        marker="o",
        markersize=3,
        color="#1f77b4",
        label="Campeão da liga",
    )
    league.draw_fixed_lines(ax, league.latest_fixed_elo(run.elo_fixed), run.anchor)
    return _finish(ax, f"Elo dos campeões da liga ({len(run.elo)} membros)", "Elo", run.phases)


def _plot_compare_ruler(
    runs: Sequence[SavedRun], opponent: RulerOpponent, csv_name: str, ax: Axes | None
) -> Axes:
    ax = _axes(ax)
    shown = [run for run in runs if ruler_rows(run, opponent)]
    if not shown:
        return _no_data(ax, f"Nenhuma execução com {csv_name}")
    for run in shown:
        rows = ruler_rows(run, opponent)
        ax.plot([row.generation for row in rows], [row.points_pct for row in rows], label=run.label)
    ax.axhline(50, color="gray", linestyle="--", linewidth=1)
    ax.set_ylim(0, PERCENT)
    return _finish(ax, f"Régua contra o {opponent.value}", "% de pontos")


def plot_compare_ruler(runs: Sequence[SavedRun], ax: Axes | None = None) -> Axes:
    """Régua contra o RandomPlayer de várias execuções, uma linha por execução; as sem régua
    ficam de fora."""
    return _plot_compare_ruler(runs, RulerOpponent.RANDOM, "ruler.csv", ax)


def plot_compare_ruler_material(runs: Sequence[SavedRun], ax: Axes | None = None) -> Axes:
    """Régua contra o MaterialPlayer de várias execuções, uma linha por execução; as gravadas
    antes dessa régua ficam de fora."""
    return _plot_compare_ruler(runs, RulerOpponent.MATERIAL, "ruler_material.csv", ax)


def plot_compare_elo(runs: Sequence[SavedRun], ax: Axes | None = None) -> Axes:
    """Elo de várias execuções, uma linha por execução; as sem liga ficam de fora. Cada Elo é
    medido só dentro da própria liga, na âncora dela (o RandomPlayer em 0 ou o Stockfish no Elo
    pedido): execuções com âncoras diferentes não se comparam."""
    ax = _axes(ax)
    shown = [run for run in runs if run.elo]
    if not shown:
        return _no_data(ax, "Nenhuma execução com elo.csv")
    for run in shown:
        ax.plot(
            [generation for generation, _ in run.elo],
            [elo for _, elo in run.elo],
            label=run.label,
        )
    # Uma linha tracejada no Elo de cada âncora das execuções mostradas.
    for anchor_elo in sorted({run.anchor.elo for run in shown}):
        ax.axhline(anchor_elo, color="gray", linestyle="--", linewidth=1)
    return _finish(ax, "Elo do campeão da liga", "Elo")
