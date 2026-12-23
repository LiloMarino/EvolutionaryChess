# Xadrez evolutivo

Um bot de xadrez que aprende por evolução, sem ninguém ensinar a ele uma jogada: redes neurais
evoluídas pelo [NEAT](https://neat-python.readthedocs.io) ou pelos algoritmos do
[EvoX](https://github.com/EMI-Group/evox) (CMA-ES, PSO) jogam, as melhores sobrevivem e geram as
próximas.

## Por que evolução e não gradiente

O resultado de uma partida é vitória, empate ou derrota. Mudar um peso da rede um pouquinho
quase nunca muda a jogada escolhida, então o resultado fica igual: como função dos pesos, a nota
é uma escada, plana em quase todo lugar. O ajuste por gradiente (Adam) precisa da inclinação e
não sai do lugar num degrau plano. A busca evolutiva só precisa comparar notas: joga, mede,
fica com as melhores.

## Os dois modos de treino

- **Torneio entre bots (o motor do treino):** a população joga entre si, e a nota de cada bot
  sai dos resultados (pontos num torneio, ou um rating como o Elo). Uma geração precisa de
  milhares de partidas, por isso este é o modo que faz o bot evoluir.
- **Contra uma pessoa:** cada partida leva minutos, então uma pessoa joga dezenas de partidas
  por dia, contra os milhares que uma geração pede. Este modo serve para medir e exibir o
  campeão; como sinal de treino, entra como ajuste fino depois do torneio.

## As escolhas

- **O que a rede decide.** Ela dá uma nota de -1 a +1 para uma posição. O bot testa cada jogada
  legal e joga a de melhor nota.
- **A entrada.** 64 números, um por casa, vistos do ponto de vista de quem escolhe a jogada.
- **A nota da partida.** Xeque-mate vale 1, empate vale 0,5. Se a partida é cortada no limite de
  lances, quem decide é o material no tabuleiro, com nota entre 0,1 e 0,9.
- **O motor.** NEAT primeiro. O EvoX fica como experimento.
- **As regras do xadrez.** Jogadas legais, xeque-mate e empates vêm da biblioteca
  [python-chess](https://python-chess.readthedocs.io).

O [DECISIONS.md](DECISIONS.md) guarda o porquê de cada escolha e as alternativas que ficaram como
experimento. O [ROADMAP.md](ROADMAP.md) guarda o plano.

## Como rodar

```
uv sync
uv run evochess-match --seed 7
```

O comando joga uma partida entre dois bots aleatórios, imprime como ela terminou e a nota de cada
lado, e grava o PGN (o formato de partida que qualquer programa de xadrez abre) em
`runs/matches/`.

## Treinar

```
uv run evochess-train --generations 100
```

Sem nenhuma opção (`uv run evochess-train`), num terminal, o comando abre um passo a passo que
pergunta o treino (novo ou continuar), o preset, a população, o Stockfish e as gerações, mostra o
comando equivalente e roda.

O treino grava cada execução numa pasta em `runs/`, com os campeões de cada geração. O
[guia de treino](docs/TRAINING.md) explica as opções do torneio, os presets de mutação (explore e
refine), o passo a passo, como trocar uma chave do config e como retomar uma execução abrindo uma fase nova. O
notebook `notebooks/analysis.ipynb` mostra em gráficos como cada execução evoluiu e compara
execuções entre si (veja "Analisar as execuções" no guia).

## Jogar contra o bot

```
uv run evochess-play
```

O comando sobe um servidor local e imprime o endereço (por padrão http://127.0.0.1:8000). A tela
deixa escolher a cor, o adversário (o RandomPlayer ou um campeão de qualquer geração salva nas
execuções de `runs/`, ajustável com `--runs-dir`) e começar uma nova partida: as peças se arrastam
no tabuleiro, as casas legais aparecem ao pegar uma peça e a promoção pergunta a peça. Ao fim da
partida, o botão "Baixar PGN" grava a partida. A aba "Rever partida" abre uma partida salva, das
gravadas em `runs/matches` pelo `evochess-match` ou um `.pgn` do computador, e anda por ela lance a
lance (clicando na lista de lances ou com as setas do teclado). O tabuleiro é o
[cm-chessboard](https://github.com/shaack/cm-chessboard), carregado de um CDN: a tela precisa de
internet.
