"""Treino guiado: um passo a passo no terminal que monta a linha de comando do `evochess-train`.

Cada passo é uma função que pergunta, grava a resposta no rascunho e diz se avança ou volta.
O passo a passo só devolve a lista de argumentos; quem roda é o `run_train`, então as validações
das opções ficam num lugar só. Cada passagem monta e roda um treino.

O que o passo a passo não pergunta (`--set`, `--seed`, `--workers`, `--out-dir`, os parâmetros
do torneio, do hall e da liga, o Elo e o tempo do Stockfish) continua só na linha de comando.
"""

import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from evochess.training.neat_setup import TrainingPhase, preset_description, preset_names
from evochess.training.prompts import Choice, Prompter, QuestionaryPrompter
from evochess.training.run_dir import RunDir, TrainingSettings, load_phases
from evochess.training.train import (
    CHECKPOINT_PREFIX,
    DEFAULT_GENERATIONS,
    DEFAULT_POPULATION,
    STOCKFISH_AUTO,
    STOCKFISH_ENV,
    STOCKFISH_PROGRAM,
    run_train,
)

BACK = "__back__"
QUIT = "__quit__"
NEW_RUN = "__new__"
RUN_NOW = "__run__"
DEFAULT = ""  # opção que fica com o padrão do comando
OTHER = "__other__"
NO_PRESET = "__none__"
KEEP_PHASE = "keep"
OPEN_PHASE = "open"
NO_STOCKFISH = "__no_stockfish__"
STOCKFISH_FROM_ENV = "__env__"
STOCKFISH_PATH = "__path__"

RUNS_DIR = Path("runs")
CHECKPOINT_FILE = re.compile(rf"{re.escape(CHECKPOINT_PREFIX)}(\d+)")


@dataclass(frozen=True)
class SavedRun:
    """Execução de `runs/` que dá para continuar: o último checkpoint e o que ela gravou."""

    root: Path
    checkpoint: Path
    generation: int  # gerações já jogadas, o número do último checkpoint
    phase: TrainingPhase
    settings: TrainingSettings

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def has_stockfish(self) -> bool:
        return self.settings.stockfish_elo is not None and self.settings.stockfish_time is not None

    def describe(self) -> str:
        text = f"{self.generation} gerações, {self.phase.describe()}"
        return text + (", com Stockfish na liga" if self.has_stockfish else "")


@dataclass
class Draft:
    """O que os passos já decidiram."""

    target: SavedRun | None = None  # a execução que continua; None é treino novo
    chosen: bool = False  # o passo do treino já respondeu (treino novo também é resposta)
    phase_args: list[str] = field(default_factory=list)
    new_args: list[str] = field(default_factory=list)
    stockfish_args: list[str] = field(default_factory=list)
    generation_args: list[str] = field(default_factory=list)

    @property
    def continues(self) -> bool:
        return self.target is not None

    def argv(self) -> list[str]:
        start = ["--resume", str(self.target.checkpoint)] if self.target else self.new_args
        return [*start, *self.phase_args, *self.stockfish_args, *self.generation_args]


@dataclass(frozen=True)
class Context:
    prompter: Prompter
    console: Console
    runs_dir: Path


@dataclass(frozen=True)
class Step:
    title: str
    run: Callable[[Context, Draft], bool]  # True avança, False volta
    applies: Callable[[Draft], bool] = lambda draft: True


def labelled(name: str, summary: str) -> str:
    return f"{name:<12}{summary}"


def select(
    ctx: Context,
    question: str,
    choices: Sequence[Choice],
    *,
    back: bool = True,
    default: str | None = None,
) -> str:
    """Pergunta com "Voltar" (quando `back`) e "Sair" ao fim; "Sair" levanta KeyboardInterrupt,
    como o Ctrl+C."""
    options = [*choices, *([Choice("Voltar", BACK)] if back else []), Choice("Sair", QUIT)]
    answer = ctx.prompter.select(question, options, default=default)
    if answer == QUIT:
        raise KeyboardInterrupt
    return answer


def ask_number(ctx: Context, question: str, *, minimum: int = 1) -> str:
    """Pergunta um número inteiro a partir de `minimum` até vir um válido; devolve o texto."""
    while True:
        text = ctx.prompter.text(question).strip()
        try:
            value = int(text)
        except ValueError:
            value = minimum - 1
        if value >= minimum:
            return str(value)
        ctx.console.print(f"[red]Digite um número inteiro a partir de {minimum}.[/]")


def ask_preset(ctx: Context, question: str) -> list[str] | None:
    """Os argumentos do preset escolhido (vazio sem preset); None quando a pessoa volta."""
    none = Choice(labelled("nenhum", "só o neat_config.ini"), NO_PRESET)
    presets = [Choice(labelled(name, preset_description(name)), name) for name in preset_names()]
    answer = select(ctx, question, [none, *presets])
    if answer == BACK:
        return None
    return [] if answer == NO_PRESET else ["--preset", answer]


# ── Execuções salvas ────────────────────────────────────────────────────────


def last_checkpoint(run: RunDir) -> tuple[int, Path] | None:
    found = [
        (int(match.group(1)), path)
        for path in run.checkpoints_dir.glob(f"{CHECKPOINT_PREFIX}*")
        if (match := CHECKPOINT_FILE.fullmatch(path.name)) and path.is_file()
    ]
    return max(found) if found else None


def load_saved_run(root: Path) -> SavedRun | None:
    """A execução em `root`, ou None quando ela não tem checkpoint ou o que gravou não carrega."""
    run = RunDir(root)
    try:
        settings = TrainingSettings.load(run.settings_path)
        phase = load_phases(run.phases_path)[-1]
    except Exception:  # noqa: BLE001 - qualquer falha de leitura só tira a execução da lista
        return None
    latest = last_checkpoint(run)
    if latest is None:
        return None
    generation, checkpoint = latest
    return SavedRun(root, checkpoint, generation, phase, settings)


def list_runs(runs_dir: Path) -> list[SavedRun]:
    """As execuções de `runs_dir` que dá para continuar, da mais nova para a mais velha (o nome
    da pasta é o timestamp da criação)."""
    if not runs_dir.is_dir():
        return []
    runs = [load_saved_run(root) for root in runs_dir.iterdir() if root.is_dir()]
    return sorted((run for run in runs if run is not None), key=lambda run: run.name, reverse=True)


# ── Passos ──────────────────────────────────────────────────────────────────


def step_run(ctx: Context, draft: Draft) -> bool:
    existing = list_runs(ctx.runs_dir)
    choices = [Choice("Treino novo", NEW_RUN)]
    choices += [Choice(f"Continuar '{run.name}'  ({run.describe()})", run.name) for run in existing]
    default = draft.target.name if draft.target else None
    answer = select(
        ctx, "Treino novo ou continuar um que existe?", choices, back=False, default=default
    )
    target = next((run for run in existing if run.name == answer), None)
    if not draft.chosen or target != draft.target:
        # As respostas dos passos seguintes eram de outro treino.
        draft.phase_args, draft.new_args, draft.stockfish_args = [], [], []
    draft.target, draft.chosen = target, True
    return True


def step_phase(ctx: Context, draft: Draft) -> bool:
    assert draft.target is not None
    ctx.console.print(f"  {escape(draft.target.name)}: {escape(draft.target.phase.describe())}")
    answer = select(
        ctx,
        "O que fazer com a fase do treino?",
        [
            Choice("Continuar a fase atual", KEEP_PHASE),
            Choice("Abrir uma fase nova a partir do último checkpoint", OPEN_PHASE),
        ],
    )
    if answer == BACK:
        return False
    if answer == KEEP_PHASE:
        draft.phase_args = []
        return True
    preset = ask_preset(ctx, "Qual preset na fase nova?")
    if preset is None:
        return False
    draft.phase_args = ["--new-phase", *preset]
    return True


def step_new_options(ctx: Context, draft: Draft) -> bool:
    preset = ask_preset(ctx, "Qual preset?")
    if preset is None:
        return False
    population = select(
        ctx,
        "Quantos bots na população?",
        [Choice(f"O padrão ({DEFAULT_POPULATION})", DEFAULT), Choice("Outro número", OTHER)],
        default=DEFAULT,
    )
    if population == BACK:
        return False
    args = list(preset)
    if population == OTHER:
        # O torneio pareia os bots: com menos de 2 não há partida.
        args += ["--population", ask_number(ctx, "Quantos bots?", minimum=2)]
    draft.new_args = args
    return True


def ask_stockfish_path(ctx: Context) -> str:
    """Pergunta o caminho do executável até vir um que existe."""
    while True:
        path = ctx.prompter.text("Caminho do executável do Stockfish").strip().strip('"')
        if path and shutil.which(path) is not None:
            return path
        ctx.console.print(f"[red]Não achei um executável em '{escape(path)}'.[/]")


def step_stockfish(ctx: Context, draft: Draft) -> bool:
    """Em treino novo, liga ou não o Stockfish na liga; ao continuar uma execução que tem o
    Stockfish, diz onde ele está nesta máquina."""
    from_env = os.environ.get(STOCKFISH_ENV) or None
    in_path = shutil.which(STOCKFISH_PROGRAM)
    choices: list[Choice] = []
    if from_env:
        choices.append(Choice(f"O da variável {STOCKFISH_ENV} ({from_env})", STOCKFISH_FROM_ENV))
    if in_path:
        choices.append(Choice(f"O do PATH ({in_path})", STOCKFISH_AUTO))
    choices.append(Choice("Informar o caminho do executável", STOCKFISH_PATH))
    if draft.continues:
        question = "Onde está o Stockfish desta execução?"
    elif from_env:
        # Com a variável definida, todo treino novo leva o Stockfish: o comando não tem como
        # desligar.
        ctx.console.print(
            f"[dim]A variável {STOCKFISH_ENV} liga o Stockfish em todo treino novo; "
            "para treinar sem ele, tire a variável do ambiente.[/]"
        )
        question = "Qual Stockfish entra na liga?"
    else:
        choices.append(Choice("Sem Stockfish (Elo ancorado no RandomPlayer)", NO_STOCKFISH))
        question = "Stockfish na liga, como jogador fixo e âncora do Elo?"
    # Selecionado ao abrir: o Stockfish que já está nesta máquina; sem nenhum, ficar sem ele.
    found = bool(from_env or in_path) or draft.continues
    answer = select(ctx, question, choices, default=choices[0].value if found else NO_STOCKFISH)
    if answer == BACK:
        return False
    if answer == STOCKFISH_PATH:
        draft.stockfish_args = ["--stockfish", ask_stockfish_path(ctx)]
    elif answer == STOCKFISH_AUTO:
        draft.stockfish_args = ["--stockfish", STOCKFISH_AUTO]
    else:
        # A variável vale sozinha, e sem Stockfish não há o que passar.
        draft.stockfish_args = []
    return True


def stockfish_applies(draft: Draft) -> bool:
    # Uma execução sem Stockfish segue sem ele: ligar é da criação.
    return draft.target is None or draft.target.has_stockfish


def step_generations(ctx: Context, draft: Draft) -> bool:
    answer = select(
        ctx,
        "Quantas gerações nesta sessão?",
        [Choice(f"O padrão ({DEFAULT_GENERATIONS})", DEFAULT), Choice("Outro número", OTHER)],
        default=DEFAULT,
    )
    if answer == BACK:
        return False
    # O número vai sempre no comando: sem nenhuma opção, o comando abriria o passo a passo.
    count = ask_number(ctx, "Quantas gerações?") if answer == OTHER else str(DEFAULT_GENERATIONS)
    draft.generation_args = ["--generations", count]
    return True


def command_line(argv: Sequence[str]) -> str:
    """O comando para colar no shell do sistema."""
    words = ["uv", "run", "evochess-train", *argv]
    if os.name == "nt":
        # Barra normal e aspas duplas: a linha vale no cmd, no PowerShell e no Git Bash.
        return subprocess.list2cmdline([word.replace("\\", "/") for word in words])
    return shlex.join(words)


def summary_lines(draft: Draft) -> list[str]:
    if draft.target is None:
        status = "Treino novo"
    else:
        status = f"Continua '{draft.target.name}' ({draft.target.describe()})"
    return [status, "", command_line(draft.argv())]


def step_summary(ctx: Context, draft: Draft) -> bool:
    ctx.console.print(
        Panel(escape("\n".join(summary_lines(draft))), title="Resumo", title_align="left")
    )
    answer = select(ctx, "Rodar?", [Choice("Sim, rodar", RUN_NOW)])
    return answer == RUN_NOW


STEPS = [
    Step("Treino", step_run),
    Step("Fase", step_phase, lambda draft: draft.continues),
    Step("Opções do treino novo", step_new_options, lambda draft: not draft.continues),
    Step("Stockfish", step_stockfish, stockfish_applies),
    Step("Duração", step_generations),
    Step("Resumo", step_summary),
]


def guided_argv(prompter: Prompter, console: Console, runs_dir: Path = RUNS_DIR) -> list[str]:
    """Percorre os passos e devolve os argumentos do treino; vazio quando a pessoa sai."""
    ctx, draft = Context(prompter, console, runs_dir), Draft()
    index = 0
    try:
        while index < len(STEPS):
            step = STEPS[index]
            if step.applies(draft):
                console.print(f"\n[bold cyan]── {step.title} ──[/]")
                if not step.run(ctx, draft):
                    # Volta até o passo anterior que vale para este rascunho.
                    index -= 1
                    while index > 0 and not STEPS[index].applies(draft):
                        index -= 1
                    continue
            index += 1
    except KeyboardInterrupt:
        console.print("\nSaiu sem rodar nada.")
        return []
    return draft.argv()


# ── Execução e próximos passos ──────────────────────────────────────────────


def flag_value(argv: Sequence[str], flag: str) -> str | None:
    pairs = zip(argv, argv[1:], strict=False)
    return next((value for name, value in pairs if name == flag), None)


def trained_run(argv: Sequence[str], runs_dir: Path, before: set[Path]) -> Path | None:
    """A pasta da execução que o treino de `argv` usou: a do checkpoint ao continuar, e a pasta
    nova de `runs_dir` num treino novo."""
    resume = flag_value(argv, "--resume")
    if resume is not None:
        return Path(resume).parent.parent
    created = sorted(set(runs_dir.iterdir()) - before) if runs_dir.is_dir() else []
    return created[-1] if created else None


def print_next_steps(console: Console, argv: Sequence[str], run: Path | None, ran: bool) -> None:
    """O notebook, a tela de jogo e o comando que continua o treino que rodou (ou o que repete,
    depois de um erro)."""
    steps: list[tuple[str, str]] = []
    if ran:
        steps.append(
            ("Ver a execução no notebook", "uv run jupyter notebook notebooks/analysis.ipynb")
        )
        steps.append(("Jogar contra o campeão", "uv run evochess-play"))
        latest = last_checkpoint(RunDir(run)) if run is not None else None
        if latest is not None:
            words = ["--resume", str(latest[1])]
            stockfish = flag_value(argv, "--stockfish")
            if stockfish is not None:
                words += ["--stockfish", stockfish]
            steps.append(("Continuar o treino", command_line(words)))
    else:
        steps.append(("Rodar de novo depois de corrigir", command_line(argv)))

    console.print()
    console.print("[bold]Próximos passos[/]")
    for number, (action, command) in enumerate(steps, 1):
        # soft_wrap: o comando longo sai numa linha só, inteiro para copiar.
        console.print(f"  {number}. {escape(action)}  [dim]{escape(command)}[/]", soft_wrap=True)


def execute(
    argv: list[str],
    console: Console,
    runs_dir: Path = RUNS_DIR,
    run: Callable[[list[str]], None] = run_train,
) -> None:
    """Roda o treino e mostra os próximos passos; um erro do argparse já foi escrito por ele."""
    before = set(runs_dir.iterdir()) if runs_dir.is_dir() else set()
    try:
        run(argv)
    except SystemExit as stop:
        if stop.code not in (0, None):
            console.print(f"\n[red]O treino parou com erro (código {stop.code}).[/]")
            print_next_steps(console, argv, None, ran=False)
            return
    except KeyboardInterrupt:
        # Cada geração grava um checkpoint: o treino continua do último que terminou.
        console.print("\n[yellow]Treino interrompido; o último checkpoint ficou salvo.[/]")
    print_next_steps(console, argv, trained_run(argv, runs_dir, before), ran=True)


def guided_training(prompter: Prompter | None = None, console: Console | None = None) -> None:
    """O passo a passo inteiro: pergunta, roda o treino e mostra os próximos passos."""
    console = console or Console(highlight=False, emoji=False)
    argv = guided_argv(prompter or QuestionaryPrompter(), console)
    if argv:
        execute(argv, console)
