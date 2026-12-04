<!-- ARQUIVO GERADO POR scripts/roadmap.py (skill feature-roadmap) -- NÃO EDITAR À MÃO. -->

> ⚠️ **Este arquivo é gerado automaticamente — não edite manualmente.** Toda mudança (inserir/atualizar/concluir/descartar/remover um item, cadastrar ou atualizar uma necessidade/decisão/marco, o cabeçalho) passa por `scripts/roadmap.py` (ver `SKILL.md`); uma edição direta aqui é sobrescrita sem aviso na próxima regeneração.

# Roadmap — Xadrez evolutivo

> Kanban do projeto, segue a metodologia da skill `feature-roadmap`. Companion: [DECISIONS.md](DECISIONS.md) — lá está o "porquê" (necessidades `N#` e decisões `D#`); aqui fica só o "o quê construir, em que ordem e em que estado está".
>
> **Regra de sincronização:** os dois documentos usam os mesmos IDs (`N#`, `D#`) e devem sempre concordar sobre a decisão vigente de cada item.
>
> **Última mudança (2026-12-03):** Roadmap iniciado a partir do README, com as decisões de modelagem.

## Glossário

> Descrição completa de cada `N#`/`D#` em `DECISIONS.md`; `F#` é espelho do kanban abaixo. "Condiciona" é derivado dos cards: as `F#` que citam aquele `N#`/`D#`.

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **N1** | — | Saber se a evolução sozinha produz um bot que joga xadrez de verdade | — | [F2](#f2), [F3](#f3), [F5](#f5), [F6](#f6), [F7](#f7), [F10](#f10), [F19](#f19), [F20](#f20) | — | — | — |
| **N2** | — | Saber se o bot está melhorando de geração em geração | — | [F8](#f8), [F11](#f11), [F12](#f12), [F13](#f13), [F18](#f18) | — | — | — |
| **N3** | — | Jogar contra o bot numa tela bonita | — | [F9](#f9), [F18](#f18), [F20](#f20) | — | — | — |
| **N4** | — | Rever as partidas que os bots jogaram | — | [F3](#f3), [F14](#f14) | — | — | — |
| **N5** | — | Saber qual modelagem faz o bot evoluir melhor | — | [F15](#f15), [F16](#f16), [F17](#f17) | — | — | — |
| [**F12**](#f12) | Feature | MaterialPlayer | — | — | Baixo | Bom | 💤 |
| [**F13**](#f13) | Feature | StockfishPlayer com força limitada | — | — | Médio | Médio | 💤 |
| [**F14**](#f14) | Feature | Rever partidas na tela web | — | — | Médio | Médio | 💤 |
| [**F15**](#f15) | Spike | Saída de 3–4 números: a rede aponta a jogada direto | — | — | — | — | 🔍 |
| [**F16**](#f16) | Spike | Comparar representações de entrada | — | — | Médio | Bom | 💤 |
| [**F17**](#f17) | Spike | EvoX numa rede de forma fixa | — | — | — | — | 🔍 |
| [**F18**](#f18) | Feature | Bot fala UCI | — | — | Médio | Bom | 💤 |
| [**F19**](#f19) | Feature | Olhar 2 lances à frente (minimax) | — | — | Médio | Bom | 💤 |
| [**F20**](#f20) | Feature | Ajuste fino com partidas contra pessoas | — | — | — | — | 🔍 |

<details>
<summary><strong>Concluído / decidido / descartado (17 itens — clique pra expandir)</strong></summary>

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **D1** | — | Regras do xadrez vêm do python-chess | — | [F1](#f1), [F3](#f3) | — | — | ✅ |
| **D2** | — | Todo participante de uma partida é um Player | — | [F2](#f2), [F9](#f9) | — | — | ✅ |
| **D3** | — | A rede dá nota à posição; o bot joga a jogada de melhor nota | — | [F5](#f5), [F15](#f15), [F19](#f19) | — | — | ✅ |
| **D4** | — | Entrada: 64 números, um por casa, do ponto de vista de quem escolhe | — | [F5](#f5), [F16](#f16) | — | — | ✅ |
| **D5** | — | Nota de cada partida: mate vale tudo, material decide a partida cortada | — | [F3](#f3), [F7](#f7) | — | — | ✅ |
| **D6** | — | Motor: NEAT primeiro | — | [F7](#f7), [F17](#f17) | — | — | ✅ |
| [**F1**](#f1) | Manutenção | Esqueleto do projeto Python | M1 | — | — | — | ✅ |
| [**F2**](#f2) | Feature | Interface Player e RandomPlayer | M1 | — | — | — | ✅ |
| [**F3**](#f3) | Feature | Partida entre dois jogadores, com nota e PGN | M1 | — | — | — | ✅ |
| [**F4**](#f4) | Docs | README aponta para as decisões | M1 | — | — | — | ✅ |
| [**F5**](#f5) | Feature | NetworkPlayer | M2 | — | — | — | ✅ |
| [**F6**](#f6) | Spike | Medir quantas partidas por segundo o simulador aguenta | M2 | — | — | — | ✅ |
| [**F7**](#f7) | Feature | Treino por torneio com NEAT | M2 | — | — | — | ✅ |
| [**F8**](#f8) | Feature | Régua: campeão de cada geração contra o RandomPlayer | M2 | — | — | — | ✅ |
| [**F9**](#f9) | Feature | HumanPlayer e tela web para jogar contra o bot | M3 | — | — | — | ✅ |
| [**F10**](#f10) | Feature | Hall da fama no torneio | M4 | — | — | — | ✅ |
| [**F11**](#f11) | Feature | Liga de campeões com Elo | M4 | — | — | — | ✅ |

</details>

---

## 🚦 Livre pra pegar

> Derivado do grafo de dependências: os itens que podem ser pegos agora, com toda dependência já ✅. A ordem segue o plano: primeiro os itens de cada versão (ou marco) na ordem dele, depois o resto pelo "Destrava", que é quantos itens em aberto esperam por aquele, direta ou indiretamente. 💤 (sem prioridade) e 🚫 não entram.

| ID | Tipo | Resumo | Marco | Destrava | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**F15**](#f15) | Spike | Saída de 3–4 números: a rede aponta a jogada direto | — | 0 | — | — | 🔍 |
| [**F17**](#f17) | Spike | EvoX numa rede de forma fixa | — | 0 | — | — | 🔍 |
| [**F20**](#f20) | Feature | Ajuste fino com partidas contra pessoas | — | 0 | — | — | 🔍 |

---

## 🧭 Marcos

### M1 — Partida entre bots aleatórios

> **Objetivo:** Rodar uma partida RandomPlayer × RandomPlayer com nota e PGN.
>
> **Serve:** N4
>
> **Progresso:** 4/4 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F1**](#f1) | Manutenção | Esqueleto do projeto Python | — | ✅ Concluído |
| 2 | [**F2**](#f2) | Feature | Interface Player e RandomPlayer | — | ✅ Concluído |
| 3 | [**F3**](#f3) | Feature | Partida entre dois jogadores, com nota e PGN | — | ✅ Concluído |
| 4 | [**F4**](#f4) | Docs | README aponta para as decisões | — | ✅ Concluído |

### M2 — Primeira evolução

> **Objetivo:** Rodar o NEAT por várias gerações e ver no gráfico se o campeão vence o aleatório cada vez mais.
>
> **Serve:** N1, N2
>
> **Progresso:** 4/4 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F5**](#f5) | Feature | NetworkPlayer | — | ✅ Concluído |
| 2 | [**F6**](#f6) | Spike | Medir quantas partidas por segundo o simulador aguenta | — | ✅ Concluído |
| 3 | [**F7**](#f7) | Feature | Treino por torneio com NEAT | — | ✅ Concluído |
| 4 | [**F8**](#f8) | Feature | Régua: campeão de cada geração contra o RandomPlayer | — | ✅ Concluído |

### M3 — Jogar contra o campeão

> **Objetivo:** Jogar no navegador contra o campeão de qualquer geração.
>
> **Serve:** N3
>
> **Progresso:** 1/1 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F9**](#f9) | Feature | HumanPlayer e tela web para jogar contra o bot | — | ✅ Concluído |

### M4 — Régua de verdade

> **Objetivo:** Medir a força do campeão por Elo, mesmo depois que ele passa a vencer sempre o aleatório.
>
> **Serve:** N1, N2
>
> **Progresso:** 2/2 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F10**](#f10) | Feature | Hall da fama no torneio | — | ✅ Concluído |
| 2 | [**F11**](#f11) | Feature | Liga de campeões com Elo | — | ✅ Concluído |

### Sem marco

> Os itens ⏳ e 🔍 que ainda não entraram em nenhum marco, do que mais destrava trabalho para o que menos ("Destrava" é quantos itens em aberto esperam por aquele). É daqui que sai o próximo marco; os 💤 ficam só no kanban.

| ID | Tipo | Resumo | Serve | Depende de | Destrava | Status |
| --- | --- | --- | --- | --- | --- | --- |
| [**F15**](#f15) | Spike | Saída de 3–4 números: a rede aponta a jogada direto | N5 | [F7](#f7), [F8](#f8) | 0 | 🔍 Em avaliação |
| [**F17**](#f17) | Spike | EvoX numa rede de forma fixa | N5 | [F7](#f7), [F8](#f8) | 0 | 🔍 Em avaliação |
| [**F20**](#f20) | Feature | Ajuste fino com partidas contra pessoas | N1, N3 | [F9](#f9) | 0 | 🔍 Em avaliação |

---

## ⏳ Pendente

> Nenhum item neste status.

---

## 🔍 Em avaliação

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Falta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **F15** | Spike | Saída de 3–4 números: a rede aponta a jogada direto | N5 | D3 | — | [F7](#f7), [F8](#f8) | Como a saída vira jogada legal e como desfazer a ambiguidade de qual peça |
| **F17** | Spike | EvoX numa rede de forma fixa | N5 | D6 | — | [F7](#f7), [F8](#f8) | Forma da rede e se o EvoX rende com avaliação por partida na CPU |
| **F20** | Feature | Ajuste fino com partidas contra pessoas | N1, N3 | — | — | [F9](#f9) | O mecanismo: como poucas partidas humanas viram sinal de treino |

<a id="f15"></a>
**F15 — Saída de 3–4 números: a rede aponta a jogada direto.** Pergunta: uma rede que diz qual peça mover e para qual linha e coluna evolui tão bem quanto a nota de posição da D3? Falta definir como a saída vira jogada legal (a combinação produzida quase sempre é ilegal: arredondar para a casa mais próxima? para a jogada legal de menor distância?) e como desfazer a ambiguidade de "qual peça" quando há duas do mesmo tipo. Critério: mesma régua (F8/F11), mesmo número de gerações e de partidas que a D3.

<a id="f17"></a>
**F17 — EvoX numa rede de forma fixa.** Pergunta: CMA-ES ou PSO numa rede de forma fixa evolui melhor que o NEAT da D6 com o mesmo número de partidas? Falta definir a forma da rede (ex.: 64 → 16 → 1, cerca de 1 mil pesos) e se o EvoX roda bem quando a avaliação é uma partida na CPU, fora do lote na GPU para o qual ele foi feito. CMA-ES guarda uma tabela que cresce com o quadrado do número de pesos, então redes grandes pedem a versão separável.

<a id="f20"></a>
**F20 — Ajuste fino com partidas contra pessoas.** Depois do torneio, usar partidas contra pessoas como sinal de treino. Falta definir o mecanismo: com dezenas de partidas por dia contra milhares por geração, a nota de cada bot fica com amostra pequena demais. Candidatos: só os poucos melhores jogam contra pessoas e a nota delas desempata o torneio; ou as partidas humanas viram posições de abertura para o torneio.

---

## 💤 Sem prioridade

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Esforço | Risco | Valor | Custo-benefício |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F12** | Feature | MaterialPlayer | N2 | — | — | [F2](#f2) | Baixo | Baixo | Médio | Bom |
| **F13** | Feature | StockfishPlayer com força limitada | N2 | — | — | [F2](#f2), [F11](#f11) | Médio | Médio | Médio | Médio |
| **F14** | Feature | Rever partidas na tela web | N4 | — | — | [F9](#f9) | Médio | Baixo | Baixo | Médio |
| **F16** | Spike | Comparar representações de entrada | N5 | D4 | — | [F7](#f7), [F8](#f8) | Médio | Médio | Médio | Bom |
| **F18** | Feature | Bot fala UCI | N2, N3 | — | — | [F5](#f5) | Médio | Baixo | Médio | Bom |
| **F19** | Feature | Olhar 2 lances à frente (minimax) | N1 | D3 | — | [F5](#f5) | Médio | Médio | Médio | Bom |

<a id="f12"></a>
**F12 — MaterialPlayer.** Adversário fixo intermediário para a régua: aplica cada jogada legal e escolhe a que deixa a maior diferença de material (peão 1, cavalo 3, bispo 3, torre 5, dama 9), com sorteio entre as empatadas. Entra como segundo degrau da régua da F8 (aleatório → material), mais difícil de saturar que o aleatório.

<a id="f13"></a>
**F13 — StockfishPlayer com força limitada.** Usa o Stockfish (motor de xadrez gratuito) pelo `chess.engine` do python-chess, com `UCI_LimitStrength` e `UCI_Elo` no mínimo (cerca de 1320) ou `Skill Level` baixo e pouco tempo por lance. Entra na liga da F11 como segunda âncora, com Elo conhecido: o Elo do campeão passa a ser comparável com o de pessoas.

<a id="f14"></a>
**F14 — Rever partidas na tela web.** Na tela da F9, carregar um PGN salvo (F3) e avançar ou voltar lance a lance, com a lista de lances ao lado. Hoje o PGN já abre em qualquer visualizador (inclusive a análise do lichess), por isso sem prioridade.

<a id="f16"></a>
**F16 — Comparar representações de entrada.** Pergunta: os 64 códigos da D4 são a melhor entrada? Candidatos: 768 entradas de 0 ou 1 (uma por casa × tipo de peça, cada peça separada desde o início, rede 12× maior) e entradas resumidas (~20 números: material por tipo, mobilidade, xeque, peões passados, controle do centro). Roda o treino da F7 com cada uma, mesmo orçamento de partidas, e compara pela régua (F8) e pela liga com Elo (F11).

<a id="f18"></a>
**F18 — Bot fala UCI.** UCI é o protocolo padrão que interfaces e ferramentas de xadrez usam para conversar com motores. Um executável `evochess-uci` carrega o campeão e responde aos comandos UCI (`uci`, `position`, `go`, `bestmove`). Com isso o bot joga em interfaces prontas (Arena, Cute Chess), roda partidas contra o Stockfish pela `cutechess-cli`, e pode virar uma conta de bot no lichess (via lichess-bot), ganhando um Elo real contra pessoas.

<a id="f19"></a>
**F19 — Olhar 2 lances à frente (minimax).** Hoje o bot olha só a própria jogada (D3, profundidade 1). Com profundidade 2: para cada jogada minha, considera todas as respostas do adversário e fica com a pior para mim; escolho a jogada cujo pior caso é o melhor. Implementado como parâmetro `depth` do NetworkPlayer, com poda alfa-beta (pula ramos que já não podem mudar a escolha). Custa cerca de 30× mais avaliações por lance, então o spike F6 é refeito com a profundidade 2.

---

## ✅ Concluído

| ID | Tipo | Resumo | Serve | D# | Marco |
| --- | --- | --- | --- | --- | --- |
| **F1** | Manutenção | Esqueleto do projeto Python | — | D1 | M1 |
| **F2** | Feature | Interface Player e RandomPlayer | N1 | D2 | M1 |
| **F3** | Feature | Partida entre dois jogadores, com nota e PGN | N1, N4 | D1, D5 | M1 |
| **F4** | Docs | README aponta para as decisões | — | — | M1 |
| **F5** | Feature | NetworkPlayer | N1 | D3, D4 | M2 |
| **F6** | Spike | Medir quantas partidas por segundo o simulador aguenta | N1 | — | M2 |
| **F7** | Feature | Treino por torneio com NEAT | N1 | D5, D6 | M2 |
| **F8** | Feature | Régua: campeão de cada geração contra o RandomPlayer | N2 | — | M2 |
| **F9** | Feature | HumanPlayer e tela web para jogar contra o bot | N3 | D2 | M3 |
| **F10** | Feature | Hall da fama no torneio | N1 | — | M4 |
| **F11** | Feature | Liga de campeões com Elo | N2 | — | M4 |

<a id="f1"></a>
**F1 — Esqueleto do projeto Python.** `pyproject.toml` com o pacote `evochess`, dependências `chess` (python-chess) e `neat-python`, `pytest` para testes e um `.gitignore` de Python. Estrutura inicial: `evochess/players/`, `evochess/match.py`, `evochess/training/`. Confere-se com `pytest` rodando um teste vazio e `python -c "import chess, neat"`. Serve de base para todos os outros itens (D1).

<a id="f2"></a>
**F2 — Interface Player e RandomPlayer.** Classe abstrata `Player` com `choose_move(board: chess.Board) -> chess.Move` e um `name` para o PGN (D2). `RandomPlayer` sorteia entre `board.legal_moves`, com semente opcional para reproduzir partidas. É o primeiro adversário fixo da régua (F8) e o oponente de teste da tela de jogo.

<a id="f3"></a>
**F3 — Partida entre dois jogadores, com nota e PGN.** `play_match(white, black, max_plies, opening_plies)` alterna `choose_move` até mate, empate pelas regras ou o limite de lances, e devolve o resultado (como terminou, diferença de material, nota de cada lado pela D5). As primeiras `opening_plies` jogadas (2–4) são sorteadas: dois bots determinísticos jogando do início fariam sempre a mesma partida, e a abertura variada torna cada partida diferente. Salva a partida em PGN com `chess.pgn.Game.from_board`, com os nomes dos jogadores e como ela terminou.
**Aceite:** uma partida RandomPlayer × RandomPlayer termina, tem a nota calculada e o PGN abre num visualizador comum.

<a id="f4"></a>
**F4 — README aponta para as decisões.** Para quem chega ao repositório. A seção "Perguntas em aberto" do README é substituída por um resumo de uma linha de cada escolha (saída, entrada, nota da partida, motor), com link para o DECISIONS.md e o ROADMAP.md, que guardam o porquê e o plano.

<a id="f5"></a>
**F5 — NetworkPlayer.** Recebe uma rede (o genoma do NEAT já convertido) e escolhe a jogada pela D3: para cada jogada legal, aplica no tabuleiro, codifica o resultado em 64 números pela D4 (peças de quem escolhe positivas, tabuleiro espelhado quando joga de pretas), pede a nota à rede e joga a de maior nota; empate de nota é desfeito por sorteio. A codificação fica numa função própria `encode_board(board, perspective)` com testes (posição inicial vista das brancas e das pretas dá o mesmo vetor).

<a id="f6"></a>
**F6 — Medir quantas partidas por segundo o simulador aguenta.** Pergunta: quanto custa uma partida, e quantas cabem numa geração? Mede RandomPlayer × RandomPlayer e NetworkPlayer × NetworkPlayer (rede pequena de NEAT), com 1 processo e com um processo por núcleo (multiprocessing), para limites de 100 e 200 lances. Critério: com o número medido, escolher tamanho da população, partidas por bot e limite de lances para que uma geração leve poucos minutos numa máquina comum; o resultado vira a configuração padrão da F7.
**Resultado** (`evochess-bench`, 200 partidas por combinação, 6 núcleos): NetworkPlayer × NetworkPlayer faz 5 partidas/s com 1 processo e 22 com 6 (limite de 200 plies; 7 e 32 com limite de 100); RandomPlayer × RandomPlayer faz 70 e 230. Os 6 processos rendem cerca de 4,4×. Numa partida de rede, a codificação do tabuleiro leva cerca de 65% do tempo, a rede 21% e as regras do xadrez 12%. Padrão da F7, para uma geração de cerca de 2 minutos: população 200, 20 partidas por bot (10 adversários, ida e volta) e limite de 200 plies, ou seja 2.000 partidas, cerca de 90 s, mais as 20 da régua. A folga cobre o crescimento das redes.

<a id="f7"></a>
**F7 — Treino por torneio com NEAT.** Cada geração: cada bot joga K partidas contra adversários sorteados da própria população, metade de brancas e metade de pretas (as brancas têm vantagem), e a nota dele é a média das notas das partidas (D5). As partidas rodam em paralelo, uma por núcleo. Usa o neat-python (D6) com configuração de 64 entradas e 1 saída; salva checkpoint a cada geração e o campeão (genoma de maior nota) num arquivo por geração, para a régua (F8) e a tela de jogo (F9). Tamanho da população, K e limite de lances vêm do spike F6.

<a id="f8"></a>
**F8 — Régua: campeão de cada geração contra o RandomPlayer.** Depois de cada geração, o campeão joga N partidas (ex.: 20, metade de cada cor) contra o RandomPlayer, fora da nota do torneio. Registra vitórias, empates e derrotas num CSV por geração e gera um gráfico (matplotlib) da porcentagem de pontos ao longo das gerações, sempre com o tamanho da amostra ("18 de 20", e não só "90%"). É a primeira resposta da N2; essa régua satura quando o campeão passa a vencer sempre, e a partir daí quem mede é a liga com Elo (F11).
**Aceite:** o gráfico sai sozinho ao fim do treino e mostra uma geração por ponto.

<a id="f9"></a>
**F9 — HumanPlayer e tela web para jogar contra o bot.** `evochess-play` sobe um servidor FastAPI que serve uma página com o cm-chessboard (MIT, por CDN com versão fixa, sem build de JS): arrastar a peça, animação, último lance destacado, pontinhos nas casas legais e promoção com escolha da peça. O `HumanPlayer.choose_move` publica o estado e espera o lance que chega do navegador por WebSocket; a partida roda numa thread com o mesmo laço da F3 (D2), sem lances de abertura sorteados e sem limite de lances (`max_plies=None`). Na tela: escolher a cor e o adversário (o RandomPlayer ou o campeão de qualquer geração de uma execução da F7), nova partida e baixar o PGN no fim. O servidor só aceita execução e geração que estão na listagem de `--runs-dir`, nunca um caminho vindo do navegador.

<a id="f10"></a>
**F10 — Hall da fama no torneio.** Parte das partidas de cada bot, por geração, é contra campeões de gerações passadas, guardados pela F7. Protege contra dois problemas do torneio entre irmãos: o pedra-papel-tesoura (A ganha de B, B de C, C de A) e o esquecimento (a população perde uma habilidade que nenhum irmão atual testa). Configurável por contagem par: `--hall-games` (padrão 4 das 20 partidas, sempre menor que `--games-per-bot`) e `--hall-size` (padrão 10 campeões sorteados por geração entre os de `0..g-1`, com a seed da execução e da geração). Cada partida contra o hall vem num par de cores com a mesma abertura; só a nota do bot conta, e ela continua sendo a média de todas as partidas dele. Na geração 0 não há hall. Uma execução gravada antes do hall retoma sem ele, e as duas flags ficam travadas no `--resume`.

<a id="f11"></a>
**F11 — Liga de campeões com Elo.** Elo é um número de força em que a diferença entre dois jogadores prevê o placar: com 200 pontos de diferença, o mais forte faz cerca de 76% dos pontos; com 400, cerca de 91%; com 0, 50%. O número sozinho não diz nada, só a diferença, então precisa de uma âncora: o RandomPlayer vale 0. A cada `--league-every` gerações (padrão 5; 0 desliga), o campeão da geração entra na liga e joga `--league-games` partidas (padrão 6, metade de cada cor) contra cada um de até `--league-opponents` membros anteriores sorteados (padrão 8) e contra o RandomPlayer. O placar de cada partida é a nota de 0 a 1 da D5. Os ratings de todos saem de um ajuste global por máxima verossimilhança, refeito a cada rodada com todas as partidas da liga; cada par que se enfrentou ganha 1 empate fictício, para que 100% dos pontos não vire Elo infinito. Saídas na pasta da execução: `league.csv` (as partidas; retomar regrava a rodada sem duplicar), `elo.csv` (o Elo de cada membro no ajuste mais recente) e `elo.png` (o Elo do campeão por geração, com a escala explicada), mais a linha "Liga: …" impressa depois da régua. Se a curva sobe, o campeão novo vence os antigos, mesmo depois que a régua da F8 saturou. Uma execução gravada antes da liga retoma sem ela, e as flags ficam travadas no `--resume`.

---

## 🚫 Descartado

> Nenhum item neste status.
