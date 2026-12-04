<!-- MANTIDO POR scripts/roadmap.py (skill feature-roadmap) -- entradas chegam só pelo comando `archive`. -->

# Arquivo morto — Roadmap — Xadrez evolutivo

> Itens encerrados que saíram de [DECISIONS.md](DECISIONS.md) e do roadmap pelo comando `archive`, com o bloco do porquê e o card do kanban como estavam: itens concluídos ou descartados, decisões substituídas, marcos entregues, necessidades que o usuário deu por atendidas. O argumento de cada descarte mora aqui: um item novo é procurado neste arquivo antes de ser proposto.

## Itens concluídos

### F1 · arquivado em 2026-12-04

*Kanban:* Esqueleto do projeto Python · Manutenção · ✅ Concluído · decisões D1 · marco M1

**F1 — Esqueleto do projeto Python.** `pyproject.toml` com o pacote `evochess`, dependências `chess` (python-chess) e `neat-python`, `pytest` para testes e um `.gitignore` de Python. Estrutura inicial: `evochess/players/`, `evochess/match.py`, `evochess/training/`. Confere-se com `pytest` rodando um teste vazio e `python -c "import chess, neat"`. Serve de base para todos os outros itens (D1).

### F2 · arquivado em 2026-12-04

*Kanban:* Interface Player e RandomPlayer · Feature · ✅ Concluído · atende N1 · decisões D2 · marco M1 · dependência de F12, F13

**F2 — Interface Player e RandomPlayer.** Classe abstrata `Player` com `choose_move(board: chess.Board) -> chess.Move` e um `name` para o PGN (D2). `RandomPlayer` sorteia entre `board.legal_moves`, com semente opcional para reproduzir partidas. É o primeiro adversário fixo da régua (F8) e o oponente de teste da tela de jogo.

### F3 · arquivado em 2026-12-04

*Kanban:* Partida entre dois jogadores, com nota e PGN · Feature · ✅ Concluído · atende N1, N4 · decisões D1, D5 · marco M1

**F3 — Partida entre dois jogadores, com nota e PGN.** `play_match(white, black, max_plies, opening_plies)` alterna `choose_move` até mate, empate pelas regras ou o limite de lances, e devolve o resultado (como terminou, diferença de material, nota de cada lado pela D5). As primeiras `opening_plies` jogadas (2–4) são sorteadas: dois bots determinísticos jogando do início fariam sempre a mesma partida, e a abertura variada torna cada partida diferente. Salva a partida em PGN com `chess.pgn.Game.from_board`, com os nomes dos jogadores e como ela terminou.
**Aceite:** uma partida RandomPlayer × RandomPlayer termina, tem a nota calculada e o PGN abre num visualizador comum.

### F4 · arquivado em 2026-12-04

*Kanban:* README aponta para as decisões · Docs · ✅ Concluído · marco M1

**F4 — README aponta para as decisões.** Para quem chega ao repositório. A seção "Perguntas em aberto" do README é substituída por um resumo de uma linha de cada escolha (saída, entrada, nota da partida, motor), com link para o DECISIONS.md e o ROADMAP.md, que guardam o porquê e o plano.

### F5 · arquivado em 2026-12-04

*Kanban:* NetworkPlayer · Feature · ✅ Concluído · atende N1 · decisões D3, D4 · marco M2 · dependência de F18, F19

**F5 — NetworkPlayer.** Recebe uma rede (o genoma do NEAT já convertido) e escolhe a jogada pela D3: para cada jogada legal, aplica no tabuleiro, codifica o resultado em 64 números pela D4 (peças de quem escolhe positivas, tabuleiro espelhado quando joga de pretas), pede a nota à rede e joga a de maior nota; empate de nota é desfeito por sorteio. A codificação fica numa função própria `encode_board(board, perspective)` com testes (posição inicial vista das brancas e das pretas dá o mesmo vetor).

### F6 · arquivado em 2026-12-04

*Kanban:* Medir quantas partidas por segundo o simulador aguenta · Spike · ✅ Concluído · atende N1 · marco M2

**F6 — Medir quantas partidas por segundo o simulador aguenta.** Pergunta: quanto custa uma partida, e quantas cabem numa geração? Mede RandomPlayer × RandomPlayer e NetworkPlayer × NetworkPlayer (rede pequena de NEAT), com 1 processo e com um processo por núcleo (multiprocessing), para limites de 100 e 200 lances. Critério: com o número medido, escolher tamanho da população, partidas por bot e limite de lances para que uma geração leve poucos minutos numa máquina comum; o resultado vira a configuração padrão da F7.
**Resultado** (`evochess-bench`, 200 partidas por combinação, 6 núcleos): NetworkPlayer × NetworkPlayer faz 5 partidas/s com 1 processo e 22 com 6 (limite de 200 plies; 7 e 32 com limite de 100); RandomPlayer × RandomPlayer faz 70 e 230. Os 6 processos rendem cerca de 4,4×. Numa partida de rede, a codificação do tabuleiro leva cerca de 65% do tempo, a rede 21% e as regras do xadrez 12%. Padrão da F7, para uma geração de cerca de 2 minutos: população 200, 20 partidas por bot (10 adversários, ida e volta) e limite de 200 plies, ou seja 2.000 partidas, cerca de 90 s, mais as 20 da régua. A folga cobre o crescimento das redes.

### F7 · arquivado em 2026-12-04

*Kanban:* Treino por torneio com NEAT · Feature · ✅ Concluído · atende N1 · decisões D5, D6 · marco M2 · dependência de F15, F17, F16

**F7 — Treino por torneio com NEAT.** Cada geração: cada bot joga K partidas contra adversários sorteados da própria população, metade de brancas e metade de pretas (as brancas têm vantagem), e a nota dele é a média das notas das partidas (D5). As partidas rodam em paralelo, uma por núcleo. Usa o neat-python (D6) com configuração de 64 entradas e 1 saída; salva checkpoint a cada geração e o campeão (genoma de maior nota) num arquivo por geração, para a régua (F8) e a tela de jogo (F9). Tamanho da população, K e limite de lances vêm do spike F6.

### F8 · arquivado em 2026-12-04

*Kanban:* Régua: campeão de cada geração contra o RandomPlayer · Feature · ✅ Concluído · atende N2 · marco M2 · dependência de F15, F17, F16

**F8 — Régua: campeão de cada geração contra o RandomPlayer.** Depois de cada geração, o campeão joga N partidas (ex.: 20, metade de cada cor) contra o RandomPlayer, fora da nota do torneio. Registra vitórias, empates e derrotas num CSV por geração e gera um gráfico (matplotlib) da porcentagem de pontos ao longo das gerações, sempre com o tamanho da amostra ("18 de 20", e não só "90%"). É a primeira resposta da N2; essa régua satura quando o campeão passa a vencer sempre, e a partir daí quem mede é a liga com Elo (F11).
**Aceite:** o gráfico sai sozinho ao fim do treino e mostra uma geração por ponto.

### F9 · arquivado em 2026-12-04

*Kanban:* HumanPlayer e tela web para jogar contra o bot · Feature · ✅ Concluído · atende N3 · decisões D2 · marco M3 · dependência de F20, F14

**F9 — HumanPlayer e tela web para jogar contra o bot.** `evochess-play` sobe um servidor FastAPI que serve uma página com o cm-chessboard (MIT, por CDN com versão fixa, sem build de JS): arrastar a peça, animação, último lance destacado, pontinhos nas casas legais e promoção com escolha da peça. O `HumanPlayer.choose_move` publica o estado e espera o lance que chega do navegador por WebSocket; a partida roda numa thread com o mesmo laço da F3 (D2), sem lances de abertura sorteados e sem limite de lances (`max_plies=None`). Na tela: escolher a cor e o adversário (o RandomPlayer ou o campeão de qualquer geração de uma execução da F7), nova partida e baixar o PGN no fim. O servidor só aceita execução e geração que estão na listagem de `--runs-dir`, nunca um caminho vindo do navegador.

### F10 · arquivado em 2026-12-04

*Kanban:* Hall da fama no torneio · Feature · ✅ Concluído · atende N1 · marco M4

**F10 — Hall da fama no torneio.** Parte das partidas de cada bot, por geração, é contra campeões de gerações passadas, guardados pela F7. Protege contra dois problemas do torneio entre irmãos: o pedra-papel-tesoura (A ganha de B, B de C, C de A) e o esquecimento (a população perde uma habilidade que nenhum irmão atual testa). Configurável por contagem par: `--hall-games` (padrão 4 das 20 partidas, sempre menor que `--games-per-bot`) e `--hall-size` (padrão 10 campeões sorteados por geração entre os de `0..g-1`, com a seed da execução e da geração). Cada partida contra o hall vem num par de cores com a mesma abertura; só a nota do bot conta, e ela continua sendo a média de todas as partidas dele. Na geração 0 não há hall. Uma execução gravada antes do hall retoma sem ele, e as duas flags ficam travadas no `--resume`.

### F11 · arquivado em 2026-12-04

*Kanban:* Liga de campeões com Elo · Feature · ✅ Concluído · atende N2 · marco M4 · dependência de F13

**F11 — Liga de campeões com Elo.** Elo é um número de força em que a diferença entre dois jogadores prevê o placar: com 200 pontos de diferença, o mais forte faz cerca de 76% dos pontos; com 400, cerca de 91%; com 0, 50%. O número sozinho não diz nada, só a diferença, então precisa de uma âncora: o RandomPlayer vale 0. A cada `--league-every` gerações (padrão 5; 0 desliga), o campeão da geração entra na liga e joga `--league-games` partidas (padrão 6, metade de cada cor) contra cada um de até `--league-opponents` membros anteriores sorteados (padrão 8) e contra o RandomPlayer. O placar de cada partida é a nota de 0 a 1 da D5. Os ratings de todos saem de um ajuste global por máxima verossimilhança, refeito a cada rodada com todas as partidas da liga; cada par que se enfrentou ganha 1 empate fictício, para que 100% dos pontos não vire Elo infinito. Saídas na pasta da execução: `league.csv` (as partidas; retomar regrava a rodada sem duplicar), `elo.csv` (o Elo de cada membro no ajuste mais recente) e `elo.png` (o Elo do campeão por geração, com a escala explicada), mais a linha "Liga: …" impressa depois da régua. Se a curva sobe, o campeão novo vence os antigos, mesmo depois que a régua da F8 saturou. Uma execução gravada antes da liga retoma sem ela, e as flags ficam travadas no `--resume`.

## Marcos

### M1 · arquivado em 2026-12-04

*Marco:* Partida entre bots aleatórios · serve N4 · itens F1, F2, F3, F4

> **Objetivo:** Rodar uma partida RandomPlayer × RandomPlayer com nota e PGN.

### M2 · arquivado em 2026-12-04

*Marco:* Primeira evolução · serve N1, N2 · itens F5, F6, F7, F8

> **Objetivo:** Rodar o NEAT por várias gerações e ver no gráfico se o campeão vence o aleatório cada vez mais.

### M3 · arquivado em 2026-12-04

*Marco:* Jogar contra o campeão · serve N3 · itens F9

> **Objetivo:** Jogar no navegador contra o campeão de qualquer geração.

### M4 · arquivado em 2026-12-04

*Marco:* Régua de verdade · serve N1, N2 · itens F10, F11

> **Objetivo:** Medir a força do campeão por Elo, mesmo depois que ele passa a vencer sempre o aleatório.
