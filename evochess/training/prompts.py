"""Perguntas do passo a passo do `evochess-train`: o contrato e a versão em questionary."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class Choice:
    """Uma opção: `label` é o que aparece na tela, `value` é o que a pergunta devolve."""

    label: str
    value: str


class Prompter(Protocol):
    """Esc ou Ctrl+C numa pergunta levanta KeyboardInterrupt."""

    def select(
        self, question: str, choices: Sequence[Choice], *, default: str | None = None
    ) -> str:
        """Devolve o `value` da opção escolhida; `default` é o `value` já selecionado ao abrir."""
        ...

    def text(self, question: str, *, default: str = "") -> str: ...


class QuestionaryPrompter:
    def select(
        self, question: str, choices: Sequence[Choice], *, default: str | None = None
    ) -> str:
        # questionary só carrega quando há pergunta: quem passa opções não paga o import
        import questionary
        from prompt_toolkit.key_binding import KeyBindings

        options = [questionary.Choice(title=choice.label, value=choice.value) for choice in choices]
        extra: dict[str, Any] = {}
        if default is not None:
            extra["default"] = next((option for option in options if option.value == default), None)
        prompt = questionary.select(question, choices=options, **extra)
        # O select guarda os atalhos num KeyBindings que a aplicação expõe; o Esc entra ao lado do
        # Ctrl+C.
        bindings = prompt.application.key_bindings
        assert isinstance(bindings, KeyBindings)
        _abort_on_escape(bindings)
        return _answer(prompt.ask())

    def text(self, question: str, *, default: str = "") -> str:
        import questionary
        from prompt_toolkit.key_binding import KeyBindings

        bindings = KeyBindings()
        _abort_on_escape(bindings)
        return _answer(questionary.text(question, default=default, key_bindings=bindings).ask())


def _abort_on_escape(bindings: Any) -> None:
    from prompt_toolkit.keys import Keys

    # eager: o Esc age na hora, sem esperar uma sequência de teclas que comece com ele
    @bindings.add(Keys.Escape, eager=True)
    def _(event: Any) -> None:
        event.app.exit(exception=KeyboardInterrupt, style="class:aborting")


def _answer(answer: str | None) -> str:
    # questionary devolve None quando a pergunta é abortada
    if answer is None:
        raise KeyboardInterrupt
    return answer
