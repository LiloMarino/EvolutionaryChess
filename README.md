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

## Perguntas em aberto

- **O que a rede decide.** Duas formas: a rede escolhe a jogada direto, ou a rede dá uma nota à
  posição e uma busca curta (olhar 1 ou 2 lances à frente, minimax) escolhe a jogada de melhor
  nota. A segunda é como os programas de xadrez funcionam e deixa para a rede só o julgamento
  da posição.
- **A entrada.** O tabuleiro tem 64 casas e 12 tipos de peça (6 de cada cor): 768 entradas de
  0 ou 1, grande para o NEAT, que começa com redes pequenas. Alternativas: entradas resumidas
  (material, mobilidade, segurança do rei) ou começar só com parte das ligações.
- **A nota (fitness).** Torneio entre bots tem duas armadilhas conhecidas. Pedra-papel-tesoura:
  A ganha de B, B de C e C de A, e ninguém é "o melhor". E a corrida sem régua: a população
  melhora junto, e a nota relativa não mostra se o nível subiu. Saídas usuais: jogar também
  contra campeões de gerações passadas (hall da fama) e medir o campeão de cada geração contra
  um adversário fixo, como um motor de xadrez num nível limitado ou um jogador que joga ao acaso.
- **O motor.** NEAT (estrutura e pesos), EvoX numa rede de forma fixa, ou os dois. Cada nota é
  uma ou mais partidas inteiras, então o custo por avaliação é alto e a escolha depende de
  quantas partidas por segundo o simulador aguenta.

As regras do xadrez (jogadas legais, xeque-mate, empates) vêm de uma biblioteca pronta, como a
[python-chess](https://python-chess.readthedocs.io).
