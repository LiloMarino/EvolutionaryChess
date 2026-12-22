# Decisões — Xadrez evolutivo

Companion do [ROADMAP.md](ROADMAP.md). Aqui mora o **porquê**: as necessidades (`N#`) que movem o
projeto e as decisões transversais (`D#`) que condicionam os itens. O **o quê** e **em que ordem**
(itens `F#` e marcos `M#`) mora no ROADMAP, que é gerado por script. Os dois concordam sempre
sobre IDs e status: quem muda um `N#`/`D#` aqui espelha no ROADMAP na mesma alteração.

**Última mudança:** planejados os marcos de padronização com o Function-Predictor (presets de
mutação, fases e notebook de análise) e da régua mais dura.

## Contexto

Um bot de xadrez que aprende por evolução, sem ninguém ensinar uma jogada: redes neurais evoluídas
jogam entre si, as melhores sobrevivem e geram as próximas. O README explica por que evolução e não
gradiente. O projeto começa do zero, em Python, sem código ainda.

## Necessidades

**N1. Saber se a evolução sozinha produz um bot que joga xadrez de verdade ⭐**
A pergunta central do projeto: sem ensinar nenhuma jogada, só selecionando quem vence, a população
chega a jogar melhor do que o acaso? E até onde vai?

**N2. Saber se o bot está melhorando de geração em geração**
A nota do torneio é relativa (todo mundo melhora junto e a nota não mostra o nível). Preciso de uma
régua fixa que diga se o campeão de hoje joga melhor que o de ontem.

**N3. Jogar contra o bot numa tela bonita**
Jogar contra o campeão como num site de xadrez moderno: arrastar a peça, ver o último lance
destacado e as casas onde a peça pode ir.

**N4. Rever as partidas que os bots jogaram**
Ver lance a lance como o bot joga, para entender o que ele aprendeu e onde erra.

**N5. Saber qual modelagem faz o bot evoluir melhor**
As escolhas de entrada, saída e motor evolutivo começam com uma opção cada; as alternativas
merecem ser testadas contra a escolhida, com a mesma régua.

## Decisões

### D1 — Regras do xadrez vêm do python-chess
**Status:** ✅ Decidida

**Decisão:** Jogadas legais, xeque-mate, empates e o formato PGN vêm da biblioteca
[python-chess](https://python-chess.readthedocs.io). O projeto é em Python.
**Por quê:** as regras do xadrez têm casos chatos (roque, en passant, promoção, repetição) que a
biblioteca já resolve e testa. Ela também lê e escreve PGN (`chess.pgn`), o formato padrão de
arquivo de partida, que abre em qualquer visualizador.
**Consequências:** a simulação roda na CPU, um lance de cada vez; a velocidade de partidas por
segundo é medida no spike F6.

### D2 — Todo participante de uma partida é um Player
**Status:** ✅ Decidida

**Decisão:** Uma classe abstrata `Player` com um método `choose_move(board) -> move`. Cada tipo de
participante é uma especialização: `RandomPlayer`, `NetworkPlayer`, `HumanPlayer` agora;
`MaterialPlayer` e `StockfishPlayer` ficam para depois. Os modos (treino, régua, jogar contra
pessoa, rever partida) não são código separado: cada um é uma combinação de quem joga e do que se
faz com o resultado.
**Por quê:** a partida, o torneio e a tela de jogo passam a funcionar com qualquer participante.
Um adversário novo é uma classe nova, sem mexer no resto.

### D3 — A rede dá nota à posição; o bot joga a jogada de melhor nota
**Status:** ✅ Decidida

**Decisão:** A rede tem **uma saída**: uma nota de -1 a +1 para um tabuleiro, "quão bom isto está
para mim". Para escolher a jogada, o bot aplica cada jogada legal da posição, pede a nota do
tabuleiro resultante e joga a de maior nota (busca de profundidade 1; mais fundo é a F19).
**Por quê:** a lista de jogadas legais é completa (a melhor jogada sempre está nela), então a rede
nunca produz jogada ilegal e não gasta evolução aprendendo as regras; só aprende a julgar. É também
como pessoas e motores de xadrez jogam: imaginam cada lance, olham o resultado, escolhem.
**Consequências:** na geração 0 as notas são aleatórias e o bot joga como um dado; o sentido das
notas vem da seleção. A alternativa de 3–4 saídas (peça, linha e coluna de destino) fica como
experimento na F15.

### D4 — Entrada: 64 números, um por casa, do ponto de vista de quem escolhe
**Status:** ✅ Decidida

**Decisão:** Uma entrada por casa do tabuleiro. Cada número é uma peça: peão 1, cavalo 2, bispo 3,
torre 4, dama 5, rei 6, casa vazia 0. As peças do bot que está escolhendo a jogada são positivas e
as do adversário, negativas. Quando o bot joga de pretas, o tabuleiro é espelhado (a fileira 8 vira
a 1), para que o lado dele fique sempre embaixo.
**Por quê:** 64 entradas deixam a rede inicial pequena, bom para o NEAT, que começa com redes
mínimas. O ponto de vista fixo faz a rede aprender uma coisa só ("minhas peças, meu lado embaixo")
em vez de uma estratégia para cada cor.
**Consequências:** a rede lê o código como tamanho (rei 6 "vale" 6 peões) e precisa de neurônios
escondidos para separar as peças. As representações alternativas (768 entradas de 0 ou 1, entradas
resumidas) ficam como experimento na F16.

### D5 — Nota de cada partida: mate vale tudo, material decide a partida cortada
**Status:** ✅ Decidida

**Decisão:** Cada partida dá a cada lado uma nota de 0 a 1:
- **Xeque-mate:** 1 para quem deu, 0 para quem levou. A partida acaba na hora.
- **Empate pelas regras** (afogamento, repetição, regra dos 50 lances, material insuficiente): 0,5.
- **Partida cortada no limite de lances:** decidida pela diferença de material (peão 1, cavalo 3,
  bispo 3, torre 5, dama 9; o meu menos o dele): `0,5 + 0,4 × diferença / 39`, limitada entre 0,1
  e 0,9. Sem vantagem dá 0,5; nenhuma vantagem de material alcança a nota de um mate.
- **Xeque não pontua.**

A nota do bot no torneio é a média das notas das partidas dele.
**Por quê:** bots fracos raramente dão mate, e sem o corte quase toda partida empata e todo mundo
fica com a mesma nota. O material separa "perdeu por pouco" de "perdeu por muito" e dá à evolução
algo para selecionar desde cedo. Xeque fica de fora porque a evolução otimiza o que se mede: se
xeque pontua, o bot aprende a dar xeques inúteis, até entregando peças por eles.
**Consequências:** o bot tende a jogar de forma materialista (valoriza capturar mais do que
posição). 39 é o material inicial de cada lado sem o rei.

### D6 — Motor: NEAT primeiro
**Status:** ✅ Decidida

**Decisão:** A evolução usa o [NEAT](https://neat-python.readthedocs.io) (biblioteca neat-python),
que evolui a estrutura e os pesos da rede. O [EvoX](https://github.com/EMI-Group/evox) (CMA-ES,
PSO numa rede de forma fixa) fica como experimento na F17.
**Por quê:** o custo do treino está em simular partidas na CPU, não no algoritmo evolutivo. A
vantagem principal do EvoX, avaliar a população inteira de uma vez na GPU, quase some aqui. O que
acelera é rodar partidas em paralelo nos núcleos da CPU, e isso vale para os dois.
