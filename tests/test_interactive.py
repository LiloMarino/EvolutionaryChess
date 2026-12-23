"""O passo a passo do `evochess-train` monta os argumentos certos; só o teste do fim treina."""

import io
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from evochess.training import interactive
from evochess.training import train as train_module
from evochess.training.interactive import (
    BACK,
    DEFAULT,
    KEEP_PHASE,
    NEW_RUN,
    NO_PRESET,
    NO_STOCKFISH,
    OPEN_PHASE,
    OTHER,
    QUIT,
    RUN_NOW,
    STOCKFISH_FROM_ENV,
    STOCKFISH_PATH,
    command_line,
    execute,
    guided_argv,
    list_runs,
)
from evochess.training.neat_setup import TrainingPhase
from evochess.training.prompts import Choice
from evochess.training.run_dir import RunDir, TrainingSettings, save_phases
from evochess.training.train import STOCKFISH_AUTO, STOCKFISH_ENV, main, run_train

ACCEPT_DEFAULT = object()


class FakePrompter:
    """Responde com um roteiro: cada pergunta consome a próxima resposta.

    O roteiro tem de acabar junto com o passo a passo.
    """

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.asked: list[tuple[str, list[str], str | None]] = []  # pergunta, valores, padrão

    def select(
        self, question: str, choices: Sequence[Choice], *, default: str | None = None
    ) -> str:
        values = [choice.value for choice in choices]
        self.asked.append((question, values, default))
        answer = self._next()
        assert answer in values, f"{answer!r} não está entre as opções de '{question}': {values}"
        return answer

    def text(self, question: str, *, default: str = "") -> str:
        self.asked.append((question, [], default))
        answer = self._next()
        return default if answer is ACCEPT_DEFAULT else answer

    def _next(self) -> Any:
        answer = self.script.pop(0)
        if answer is KeyboardInterrupt:
            raise KeyboardInterrupt
        return answer

    def offered(self, question: str) -> list[str]:
        return next(values for asked, values, _ in reversed(self.asked) if asked == question)

    def selected(self, question: str) -> str | None:
        return next(default for asked, _, default in reversed(self.asked) if asked == question)

    def questions(self) -> list[str]:
        return [asked for asked, _, _ in self.asked]


def console() -> Console:
    return Console(file=io.StringIO(), width=300, highlight=False, emoji=False)


def printed(output: Console) -> str:
    return output.file.getvalue()  # pyright: ignore[reportAttributeAccessIssue]


def wizard(
    runs_dir: Path, *script: Any, output: Console | None = None
) -> tuple[list[str], FakePrompter]:
    prompter = FakePrompter(*script)
    argv = guided_argv(prompter, output or console(), runs_dir)
    assert not prompter.script, f"sobrou do roteiro: {prompter.script}"
    return argv, prompter


def settings(stockfish: bool = False) -> TrainingSettings:
    return TrainingSettings(
        games_per_bot=20,
        max_plies=200,
        seed=1,
        ruler_games=20,
        stockfish_elo=1320 if stockfish else None,
        stockfish_time=0.1 if stockfish else None,
    )


def save_run(
    runs_dir: Path,
    name: str,
    checkpoints: Sequence[int] = (1, 2),
    phase: TrainingPhase | None = None,
    stockfish: bool = False,
) -> RunDir:
    """Uma execução falsa: o passo a passo só lê `training.json`, `phases.json` e os nomes dos
    checkpoints."""
    run = RunDir(runs_dir / name)
    run.checkpoints_dir.mkdir(parents=True)
    settings(stockfish).save(run.settings_path)
    save_phases([phase or TrainingPhase()], run.phases_path)
    for generation in checkpoints:
        (run.checkpoints_dir / f"checkpoint-{generation}").write_bytes(b"")
    return run


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    return tmp_path / "runs"


@pytest.fixture
def stockfish_in(monkeypatch: pytest.MonkeyPatch):
    """Sem Stockfish na máquina; `stockfish_in(caminhos)` diz quais executáveis existem."""
    monkeypatch.delenv(STOCKFISH_ENV, raising=False)

    def install(*paths: str) -> None:
        monkeypatch.setattr(
            interactive.shutil, "which", lambda name: name if name in paths else None
        )

    install()
    return install


# ── Treino novo ─────────────────────────────────────────────────────────────


def test_new_run_with_the_defaults(runs: Path, stockfish_in) -> None:
    argv, _ = wizard(runs, NEW_RUN, NO_PRESET, DEFAULT, NO_STOCKFISH, DEFAULT, RUN_NOW)
    assert argv == ["--generations", "100"]


def test_new_run_with_preset_population_stockfish_and_generations(runs: Path, stockfish_in) -> None:
    stockfish_in("stockfish")
    argv, prompter = wizard(
        runs, NEW_RUN, "explore", OTHER, "50", STOCKFISH_AUTO, OTHER, "30", RUN_NOW
    )
    assert argv == (
        ["--preset", "explore", "--population", "50", "--stockfish", "auto", "--generations", "30"]
    )
    assert prompter.selected("Stockfish na liga, como jogador fixo e âncora do Elo?") == "auto"


def test_without_stockfish_on_the_machine_no_stockfish_comes_selected(
    runs: Path, stockfish_in
) -> None:
    _, prompter = wizard(runs, NEW_RUN, NO_PRESET, DEFAULT, NO_STOCKFISH, DEFAULT, RUN_NOW)
    question = "Stockfish na liga, como jogador fixo e âncora do Elo?"
    assert prompter.offered(question) == [STOCKFISH_PATH, NO_STOCKFISH, BACK, QUIT]
    assert prompter.selected(question) == NO_STOCKFISH


def test_stockfish_path_is_asked_again_until_it_exists(runs: Path, stockfish_in) -> None:
    stockfish_in("/opt/stockfish")
    output = console()
    argv, _ = wizard(
        runs,
        NEW_RUN,
        NO_PRESET,
        DEFAULT,
        STOCKFISH_PATH,
        "/nada/stockfish",
        '"/opt/stockfish"',
        DEFAULT,
        RUN_NOW,
        output=output,
    )
    assert argv == ["--stockfish", "/opt/stockfish", "--generations", "100"]
    assert "Não achei um executável em '/nada/stockfish'" in printed(output)


def test_environment_variable_turns_stockfish_on_without_a_flag(
    runs: Path, stockfish_in, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STOCKFISH_ENV, "/opt/stockfish")
    output = console()
    argv, prompter = wizard(
        runs, NEW_RUN, NO_PRESET, DEFAULT, STOCKFISH_FROM_ENV, DEFAULT, RUN_NOW, output=output
    )
    assert argv == ["--generations", "100"]
    # O comando não desliga o Stockfish com a variável definida: "sem Stockfish" não aparece.
    assert prompter.offered("Qual Stockfish entra na liga?") == [
        STOCKFISH_FROM_ENV,
        STOCKFISH_PATH,
        BACK,
        QUIT,
    ]
    assert "tire a variável do ambiente" in printed(output)


def test_population_below_two_and_invalid_numbers_are_asked_again(runs: Path, stockfish_in) -> None:
    output = console()
    argv, _ = wizard(
        runs,
        NEW_RUN,
        NO_PRESET,
        OTHER,
        "1",
        "dez",
        "10",
        NO_STOCKFISH,
        OTHER,
        "0",
        "5",
        RUN_NOW,
        output=output,
    )
    assert argv == ["--population", "10", "--generations", "5"]
    assert printed(output).count("Digite um número inteiro a partir de 2.") == 2
    assert "Digite um número inteiro a partir de 1." in printed(output)


# ── Continuar uma execução ──────────────────────────────────────────────────


def test_continuing_the_current_phase_skips_stockfish_in_a_run_without_it(
    runs: Path, stockfish_in
) -> None:
    run = save_run(runs, "20261222-103000", checkpoints=(1, 2, 9, 10))
    argv, prompter = wizard(runs, "20261222-103000", KEEP_PHASE, DEFAULT, RUN_NOW)
    assert argv == ["--resume", str(run.checkpoints_dir / "checkpoint-10"), "--generations", "100"]
    assert not any("Stockfish" in question for question in prompter.questions())


def test_continuing_with_a_new_phase_and_a_preset(runs: Path, stockfish_in) -> None:
    run = save_run(runs, "20261222-103000", phase=TrainingPhase(preset="explore"))
    argv, _ = wizard(runs, "20261222-103000", OPEN_PHASE, "refine", OTHER, "50", RUN_NOW)
    checkpoint = str(run.checkpoints_dir / "checkpoint-2")
    assert argv == ["--resume", checkpoint, "--new-phase", "--preset", "refine"] + [
        "--generations",
        "50",
    ]


def test_new_phase_without_preset_goes_back_to_the_base_config(runs: Path, stockfish_in) -> None:
    run = save_run(runs, "20261222-103000", phase=TrainingPhase(preset="explore"))
    argv, _ = wizard(runs, "20261222-103000", OPEN_PHASE, NO_PRESET, DEFAULT, RUN_NOW)
    checkpoint = str(run.checkpoints_dir / "checkpoint-2")
    assert argv == ["--resume", checkpoint, "--new-phase", "--generations", "100"]


def test_continuing_a_run_with_stockfish_asks_where_it_is(runs: Path, stockfish_in) -> None:
    stockfish_in("stockfish")
    run = save_run(runs, "20261222-103000", stockfish=True)
    argv, prompter = wizard(runs, "20261222-103000", KEEP_PHASE, STOCKFISH_AUTO, DEFAULT, RUN_NOW)
    checkpoint = str(run.checkpoints_dir / "checkpoint-2")
    assert argv == ["--resume", checkpoint, "--stockfish", "auto", "--generations", "100"]
    # Ligar o Stockfish é da criação: ao continuar não há "sem Stockfish".
    assert NO_STOCKFISH not in prompter.offered("Onde está o Stockfish desta execução?")


def test_only_runs_that_can_continue_are_offered_newest_first(runs: Path, stockfish_in) -> None:
    save_run(runs, "20261220-090000")
    save_run(runs, "20261222-103000", phase=TrainingPhase(start_generation=5, preset="refine"))
    save_run(runs, "20261221-120000", checkpoints=())  # sem checkpoint
    broken = save_run(runs, "20261223-080000")
    broken.settings_path.write_text("{", encoding="utf-8")  # training.json que não carrega
    (runs / "notas.txt").write_text("", encoding="utf-8")

    assert [run.name for run in list_runs(runs)] == ["20261222-103000", "20261220-090000"]
    _, prompter = wizard(runs, QUIT)
    assert prompter.offered("Treino novo ou continuar um que existe?") == [
        NEW_RUN,
        "20261222-103000",
        "20261220-090000",
        QUIT,
    ]
    (newest,) = [run for run in list_runs(runs) if run.name == "20261222-103000"]
    assert newest.describe() == "2 gerações, fase desde a geração 5, preset refine"


def test_without_runs_dir_only_a_new_run_is_offered(runs: Path, stockfish_in) -> None:
    _, prompter = wizard(runs, QUIT)
    assert prompter.offered("Treino novo ou continuar um que existe?") == [NEW_RUN, QUIT]


# ── Voltar e sair ───────────────────────────────────────────────────────────


def test_back_returns_to_the_previous_step(runs: Path, stockfish_in) -> None:
    save_run(runs, "20261222-103000")
    argv, _ = wizard(runs, NEW_RUN, BACK, "20261222-103000", KEEP_PHASE, DEFAULT, RUN_NOW)
    assert argv[0] == "--resume"


def test_back_from_the_summary_reopens_the_generations(runs: Path, stockfish_in) -> None:
    argv, _ = wizard(
        runs, NEW_RUN, NO_PRESET, DEFAULT, NO_STOCKFISH, DEFAULT, BACK, OTHER, "7", RUN_NOW
    )
    assert argv == ["--generations", "7"]


def test_back_skips_the_steps_that_do_not_apply(runs: Path, stockfish_in) -> None:
    save_run(runs, "20261222-103000")
    # Execução sem Stockfish: voltar das gerações cai na fase, e não no Stockfish.
    _, prompter = wizard(runs, "20261222-103000", KEEP_PHASE, BACK, KEEP_PHASE, DEFAULT, RUN_NOW)
    assert prompter.questions().count("O que fazer com a fase do treino?") == 2


def test_going_from_a_run_to_a_new_one_leaves_the_phase_behind(runs: Path, stockfish_in) -> None:
    save_run(runs, "20261222-103000")
    argv, _ = wizard(
        runs,
        "20261222-103000",
        OPEN_PHASE,
        "explore",
        BACK,  # nas gerações: volta para a fase
        BACK,  # na fase: volta para o treino
        NEW_RUN,
        NO_PRESET,
        DEFAULT,
        NO_STOCKFISH,
        DEFAULT,
        RUN_NOW,
    )
    assert argv == ["--generations", "100"]


def test_ctrl_c_in_a_prompt_leaves_without_argv(runs: Path, stockfish_in) -> None:
    output = console()
    argv, _ = wizard(runs, NEW_RUN, KeyboardInterrupt, output=output)
    assert argv == []
    assert "Saiu sem rodar nada." in printed(output)


def test_quit_choice_leaves_without_argv(runs: Path, stockfish_in) -> None:
    argv, _ = wizard(runs, NEW_RUN, NO_PRESET, QUIT)
    assert argv == []


def test_summary_shows_the_equivalent_command(runs: Path, stockfish_in) -> None:
    output = console()
    wizard(runs, NEW_RUN, "explore", DEFAULT, NO_STOCKFISH, DEFAULT, RUN_NOW, output=output)
    assert "uv run evochess-train --preset explore --generations 100" in printed(output)


def test_command_line_can_be_pasted_in_the_shell_of_the_system() -> None:
    checkpoint = str(Path("runs") / "a" / "checkpoint-1")
    stockfish = str(Path("Program Files") / "stockfish")
    line = command_line(["--resume", checkpoint, "--stockfish", stockfish])
    quote = '"' if os.name == "nt" else "'"
    assert line == (
        "uv run evochess-train --resume runs/a/checkpoint-1 "
        f"--stockfish {quote}Program Files/stockfish{quote}"
    )


# ── Execução ────────────────────────────────────────────────────────────────


def test_an_error_shows_the_command_to_run_again(runs: Path) -> None:
    def failing(argv: list[str]) -> None:
        raise SystemExit(2)

    output = console()
    execute(["--generations", "5"], output, runs, failing)
    text = printed(output)
    assert "O treino parou com erro (código 2)." in text
    assert "Rodar de novo depois de corrigir  uv run evochess-train --generations 5" in text


def test_an_interrupted_new_run_shows_how_to_continue(runs: Path) -> None:
    def interrupted(argv: list[str]) -> None:
        save_run(runs, "20261223-100000", checkpoints=(1, 2, 3))
        raise KeyboardInterrupt

    output = console()
    execute(["--stockfish", "auto", "--generations", "5"], output, runs, interrupted)
    text = printed(output)
    assert "Treino interrompido; o último checkpoint ficou salvo." in text
    checkpoint = runs / "20261223-100000" / "checkpoints" / "checkpoint-3"
    command = command_line(["--resume", str(checkpoint), "--stockfish", "auto"])
    assert f"Continuar o treino  {command}" in text


def test_main_without_arguments_in_a_terminal_opens_the_wizard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    opened: list[bool] = []
    monkeypatch.setattr(sys, "stdin", Terminal())
    monkeypatch.setattr(sys, "stdout", Terminal())
    monkeypatch.setattr(interactive, "guided_training", lambda: opened.append(True))
    monkeypatch.setattr(train_module, "run_train", lambda argv: pytest.fail("rodou a CLI"))
    main([])
    assert opened == [True]


def test_continuing_a_real_run_through_the_wizard(runs: Path, stockfish_in) -> None:
    main(
        [
            "--generations",
            "1",
            "--seed",
            "3",
            "--out-dir",
            str(runs),
            "--population",
            "4",
            "--games-per-bot",
            "2",
            "--hall-games",
            "0",
            "--max-plies",
            "10",
            "--workers",
            "1",
            "--ruler-games",
            "2",
        ]
    )
    (root,) = runs.iterdir()
    argv, _ = wizard(runs, root.name, KEEP_PHASE, OTHER, "1", RUN_NOW)
    output = console()
    execute(argv, output, runs, lambda argv: run_train([*argv, "--workers", "1"]))
    assert (RunDir(root).checkpoints_dir / "checkpoint-2").exists()
    checkpoint = root / "checkpoints" / "checkpoint-2"
    assert command_line(["--resume", str(checkpoint)]) in printed(output)
