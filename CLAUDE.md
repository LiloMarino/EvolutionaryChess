# EvolutionaryChess

Bot de xadrez treinado por evolução (NEAT). Gerenciador: uv.

## Check

```
uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest
```

## Layout

- `evochess/players/`: jogadores (interface `Player` e implementações).
- `evochess/match.py`: partida entre dois jogadores.
- `evochess/training/`: treino evolutivo com NEAT.
- `tests/`: testes com pytest.

## Roadmap

Segue a metodologia feature-roadmap, com `DECISIONS.md` (o porquê) e `ROADMAP.md` (o plano).
O `ROADMAP.md` é gerado por script: não se edita à mão.

## Commits

Só a linha de assunto, no formato `tipo: Descrição em pt-BR`, com a descrição no particípio e a
primeira letra maiúscula, sem escopo. Exemplo: `feat: Criado jogador aleatório`.
