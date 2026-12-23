<!-- ARQUIVO GERADO POR scripts/roadmap.py (skill feature-roadmap) -- NÃO EDITAR À MÃO. -->

> ⚠️ **Este arquivo é gerado automaticamente — não edite manualmente.** Toda mudança (inserir/atualizar/concluir/descartar/remover um item, cadastrar ou atualizar uma necessidade/decisão/marco, o cabeçalho) passa por `scripts/roadmap.py` (ver `SKILL.md`); uma edição direta aqui é sobrescrita sem aviso na próxima regeneração.

# Roadmap — Xadrez evolutivo

> Kanban do projeto, segue a metodologia da skill `feature-roadmap`. Companion: [DECISIONS.md](DECISIONS.md) — lá está o "porquê" (necessidades `N#` e decisões `D#`); aqui fica só o "o quê construir, em que ordem e em que estado está".
>
> **Regra de sincronização:** os dois documentos usam os mesmos IDs (`N#`, `D#`) e devem sempre concordar sobre a decisão vigente de cada item.
>
> **Arquivo morto:** [DECISIONS_ARCHIVE.md](DECISIONS_ARCHIVE.md) — itens encerrados saem dos dois documentos pra lá, inteiros. Consulta por ID.
>
> **Última mudança (2026-12-23):** Concluído o passo a passo guiado do evochess-train (F24), que fecha o marco da padronização.

## Glossário

> Descrição completa de cada `N#`/`D#` em `DECISIONS.md`; `F#` é espelho do kanban abaixo. "Condiciona" é derivado dos cards: as `F#` que citam aquele `N#`/`D#`.

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **N1** | — | Saber se a evolução sozinha produz um bot que joga xadrez de verdade | — | [F19](#f19), [F20](#f20) | — | — | — |
| **N2** | — | Saber se o bot está melhorando de geração em geração | — | [F12](#f12), [F13](#f13), [F18](#f18), [F22](#f22), [F23](#f23) | — | — | — |
| **N3** | — | Jogar contra o bot numa tela bonita | — | [F18](#f18), [F20](#f20) | — | — | — |
| **N4** | — | Rever as partidas que os bots jogaram | — | [F14](#f14) | — | — | — |
| **N5** | — | Saber qual modelagem faz o bot evoluir melhor | — | [F15](#f15), [F16](#f16), [F17](#f17), [F21](#f21), [F22](#f22), [F24](#f24) | — | — | — |
| [**F15**](#f15) | Spike | Saída de 3–4 números: a rede aponta a jogada direto | — | — | — | — | 🔍 |
| [**F16**](#f16) | Spike | Comparar representações de entrada | — | — | Médio | Bom | 💤 |
| [**F17**](#f17) | Spike | EvoX numa rede de forma fixa | — | — | — | — | 🔍 |
| [**F18**](#f18) | Feature | Bot fala UCI | — | — | Médio | Bom | 💤 |
| [**F19**](#f19) | Feature | Olhar 2 lances à frente (minimax) | — | — | Médio | Bom | 💤 |
| [**F20**](#f20) | Feature | Ajuste fino com partidas contra pessoas | — | — | — | — | 🔍 |

<details>
<summary><strong>Concluído / decidido / descartado (13 itens — clique pra expandir)</strong></summary>

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **D1** | — | Regras do xadrez vêm do python-chess | — | — | — | — | ✅ |
| **D2** | — | Todo participante de uma partida é um Player | — | — | — | — | ✅ |
| **D3** | — | A rede dá nota à posição; o bot joga a jogada de melhor nota | — | [F15](#f15), [F19](#f19) | — | — | ✅ |
| **D4** | — | Entrada: 64 números, um por casa, do ponto de vista de quem escolhe | — | [F16](#f16) | — | — | ✅ |
| **D5** | — | Nota de cada partida: mate vale tudo, material decide a partida cortada | — | — | — | — | ✅ |
| **D6** | — | Motor: NEAT primeiro | — | [F17](#f17) | — | — | ✅ |
| [**F12**](#f12) | Feature | MaterialPlayer | M6 | — | — | — | ✅ |
| [**F13**](#f13) | Feature | StockfishPlayer com força limitada | M6 | — | — | — | ✅ |
| [**F14**](#f14) | Feature | Rever partidas na tela web | M6 | — | — | — | ✅ |
| [**F21**](#f21) | Feature | Presets de mutação e fases no treino | M5 | — | — | — | ✅ |
| [**F22**](#f22) | Feature | Notebook de análise de execuções | M5 | — | — | — | ✅ |
| [**F23**](#f23) | Feature | Elo da liga gravado no arquivo do campeão | M6 | — | — | — | ✅ |
| [**F24**](#f24) | Feature | Passo a passo guiado do evochess-train | M5 | — | — | — | ✅ |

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

### M5 — Padronização com o Function-Predictor

> **Objetivo:** Treinar com presets de mutação e fases e analisar as execuções num notebook, no mesmo padrão do Function-Predictor
>
> **Serve:** N2, N5
>
> **Progresso:** 3/3 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F21**](#f21) | Feature | Presets de mutação e fases no treino | — | ✅ Concluído |
| 2 | [**F22**](#f22) | Feature | Notebook de análise de execuções | — | ✅ Concluído |
| 3 | [**F24**](#f24) | Feature | Passo a passo guiado do evochess-train | — | ✅ Concluído |

### M6 — Régua mais dura

> **Objetivo:** Medir o campeão contra adversários mais fortes que o aleatório, com um Elo comparável ao de pessoas
>
> **Serve:** N2
>
> **Progresso:** 4/4 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F12**](#f12) | Feature | MaterialPlayer | — | ✅ Concluído |
| 2 | [**F13**](#f13) | Feature | StockfishPlayer com força limitada | — | ✅ Concluído |
| 3 | [**F23**](#f23) | Feature | Elo da liga gravado no arquivo do campeão | — | ✅ Concluído |
| 4 | [**F14**](#f14) | Feature | Rever partidas na tela web | — | ✅ Concluído |

### Sem marco

> Os itens ⏳ e 🔍 que ainda não entraram em nenhum marco, do que mais destrava trabalho para o que menos ("Destrava" é quantos itens em aberto esperam por aquele). É daqui que sai o próximo marco; os 💤 ficam só no kanban.

| ID | Tipo | Resumo | Serve | Depende de | Destrava | Status |
| --- | --- | --- | --- | --- | --- | --- |
| [**F15**](#f15) | Spike | Saída de 3–4 números: a rede aponta a jogada direto | N5 | — | 0 | 🔍 Em avaliação |
| [**F17**](#f17) | Spike | EvoX numa rede de forma fixa | N5 | — | 0 | 🔍 Em avaliação |
| [**F20**](#f20) | Feature | Ajuste fino com partidas contra pessoas | N1, N3 | — | 0 | 🔍 Em avaliação |

---

## ⏳ Pendente

> Nenhum item neste status.

---

## 🔍 Em avaliação

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Falta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **F15** | Spike | Saída de 3–4 números: a rede aponta a jogada direto | N5 | D3 | — | — | Como a saída vira jogada legal e como desfazer a ambiguidade de qual peça |
| **F17** | Spike | EvoX numa rede de forma fixa | N5 | D6 | — | — | Forma da rede e se o EvoX rende com avaliação por partida na CPU |
| **F20** | Feature | Ajuste fino com partidas contra pessoas | N1, N3 | — | — | — | O mecanismo: como poucas partidas humanas viram sinal de treino |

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
| **F16** | Spike | Comparar representações de entrada | N5 | D4 | — | — | Médio | Médio | Médio | Bom |
| **F18** | Feature | Bot fala UCI | N2, N3 | — | — | — | Médio | Baixo | Médio | Bom |
| **F19** | Feature | Olhar 2 lances à frente (minimax) | N1 | D3 | — | — | Médio | Médio | Médio | Bom |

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
| **F12** | Feature | MaterialPlayer | N2 | — | M6 |
| **F13** | Feature | StockfishPlayer com força limitada | N2 | — | M6 |
| **F14** | Feature | Rever partidas na tela web | N4 | — | M6 |
| **F21** | Feature | Presets de mutação e fases no treino | N5 | — | M5 |
| **F22** | Feature | Notebook de análise de execuções | N2, N5 | — | M5 |
| **F23** | Feature | Elo da liga gravado no arquivo do campeão | N2 | — | M6 |
| **F24** | Feature | Passo a passo guiado do evochess-train | N5 | — | M5 |

<a id="f12"></a>
**F12 — MaterialPlayer.** `MaterialPlayer` (em `evochess/players/`) aplica cada jogada legal e escolhe a que deixa a maior vantagem de material para quem joga (peão 1, cavalo 3, bispo 3, torre 5, dama 9; xeque-mate vence qualquer captura), com sorteio reproduzível entre as empatadas. A tabela de material passou para `evochess/material.py`, usada também pela nota da partida cortada. Na régua, o campeão de cada geração joga `--ruler-games` partidas contra o aleatório e o mesmo número, com as mesmas aberturas, contra o MaterialPlayer; o resultado vai para `ruler_material.csv` e `ruler_material.png`, no formato do `ruler.csv`, que não mudou (o resultado contra o aleatório é igual ao de antes para a mesma semente). O notebook mostra as duas curvas e compara a régua do material entre execuções. Limitação: a régua passou a custar o dobro de partidas por geração.

<a id="f13"></a>
**F13 — StockfishPlayer com força limitada.** `StockfishPlayer` (em `evochess/players/`) abre o Stockfish pelo `chess.engine`, com `UCI_LimitStrength` e `UCI_Elo`, e recusa Elo fora do intervalo do executável. Na liga entram três jogadores fixos, com as mesmas aberturas: aleatório, MaterialPlayer (sempre) e Stockfish (quando ligado por `--stockfish CAMINHO`, `--stockfish auto` ou `EVOCHESS_STOCKFISH`). Com Stockfish, ele é a âncora única, fixa no `--stockfish-elo` (padrão 1320), e o aleatório e o MaterialPlayer têm Elo livre; sem ele, a âncora segue o aleatório em 0. Elo e tempo por lance (`--stockfish-time`, padrão 0,1 s) ficam no `training.json` e travados no `--resume`; o caminho do executável não é gravado. Cada worker abre um motor só, sob demanda. Os Elos dos fixos vão para `elo_fixed.csv` e aparecem como linhas no `elo.png` e no notebook. Limitações: o `UCI_Elo` é calibrado em partidas mais longas, então com 0,1 s por lance o Stockfish joga um pouco abaixo do número; as partidas contra ele não se reproduzem exatamente pela semente; o fechamento do motor nos workers usa um gancho interno do CPython (`threading._register_atexit`).

<a id="f14"></a>
**F14 — Rever partidas na tela web.** A aba "Rever partida" (`/rever`, ao lado de "Jogar") abre um PGN da lista de `runs/matches` ou do computador e anda por ele lance a lance, no layout da variante 2 do desenho com a impeccable: tabuleiro à esquerda, painel à direita com a escolha da partida, quem jogou, o resultado com o término, a tabela de lances (nº, brancas, pretas) e as setas. Clicar num lance vai à posição; ← → e Home/End navegam; o último lance fica marcado. O servidor resolve o PGN com o python-chess (`evochess/web/review.py`; rotas `GET /api/matches`, `GET /api/matches/{nome}` só para nomes da listagem, `POST /api/pgn` com limite de 1 MB). A pedido do dono, o seletor de partida virou um dropdown próprio no estilo do shadcn (duas linhas por partida, teclado e leitores de tela), e os controles das duas telas deixaram de parecer nativos (selects com chevron, botões de 40 px, "Nova partida" como primário), com espaçamentos mais próximos. Estados: nenhuma partida aberta, `runs/matches` vazio e arquivo inválido. Limitações: de um arquivo com várias partidas, só a primeira é lida; a tela de jogo com adversário campeão deixa o tabuleiro abaixo da dobra em 1366×768.

<a id="f21"></a>
**F21 — Presets de mutação e fases no treino.** O `evochess-train` ganhou `--preset` (explore e refine, em `evochess/training/presets/`, só com as chaves que diferem do `neat_config.ini`), `--set chave=valor` repetível e `--new-phase` no `--resume`. A ordem é base, preset, `--set`; chave inexistente é recusada com a lista das válidas, e `num_inputs`, `num_outputs`, `pop_size` e `seed` são recusadas dizendo de onde vêm. Cada execução grava `phases.json` (geração de início, preset, cópia dos valores do preset e `--set` de cada fase); retomar com preset ou `--set` diferentes da fase atual é recusado mostrando gravado × pedido, e `--new-phase` abre a fase na geração do checkpoint e passa o config dela ao `restore_checkpoint`. Execução antiga retoma como fase única sem preset. Lógica em `neat_setup.py` (montagem do config da fase) e `run_dir.py` (fases); guia em `docs/TRAINING.md`. Limitação: os números dos presets são um ponto de partida, sem treino longo que os compare.

<a id="f22"></a>
**F22 — Notebook de análise de execuções.** `notebooks/analysis.ipynb` não treina: lê as execuções de `runs/` (ou de `EVOCHESS_RUNS`) e mostra os parâmetros e as fases, a nota máxima e média do torneio, as espécies e o tamanho da rede do campeão, a régua contra o aleatório, o Elo da liga e a comparação de várias execuções (régua e Elo lado a lado), com as trocas de fase marcadas nos gráficos. A lógica mora em `evochess/analysis.py`; o treino passou a gravar `generations.csv` (nota máxima e média, espécies, nós e conexões do campeão, segundos), regravado sem duplicar ao retomar. Execução antiga sem esse arquivo, ou com a liga desligada, mostra uma frase no lugar do gráfico. O notebook vai para o git sem saídas, e um teste o executa inteiro com nbclient (cerca de 3 s) e confere que ele está limpo; `notebook` entrou no grupo dev. Limitação: o Elo de execuções diferentes só compartilha a âncora (aleatório = 0), então a comparação de Elo entre elas é aproximada.

<a id="f23"></a>
**F23 — Elo da liga gravado no arquivo do campeão.** Depois do ajuste de cada rodada da liga, o campeão da geração é regravado em `champions/gen-NNNN.pkl` com `league_elo` e `league_anchor` (por exemplo "Stockfish 1320") no próprio genoma; os campeões de rodadas anteriores ficam com o valor da rodada deles. A gravação parte do arquivo, não do genoma vivo na população, para o Elo não passar a outras gerações. `champion_elo(genome)` lê o valor (None para campeão fora da liga ou de execução antiga); a tela de jogo mostra "Geração 40 · Elo 812" na lista de campeões, e o resumo do notebook cita o Elo gravado do último campeão da liga. A liga roda nas mesmas gerações e nada muda na nota do torneio nem na seleção. Limitação: a lista de campeões da tela abre os arquivos das gerações de rodada a cada chamada.

<a id="f24"></a>
**F24 — Passo a passo guiado do `evochess-train`.** `uv run evochess-train` sem opções, num terminal, abre o passo a passo (`evochess/training/interactive.py`, uma função por passo, com Voltar e Sair) e termina rodando o treino; com qualquer opção, ou fora de um terminal, o comando segue como antes. As perguntas passam pelo contrato `Prompter` de `prompts.py`, cuja versão em questionary só importa quando há pergunta; `rich` desenha o resumo. O corpo do antigo `main` virou `run_train(argv)`, que o passo a passo chama, então as validações continuam num lugar só. Os passos são treino (novo ou continuar uma execução de `runs/`, da mais nova para a mais velha, sempre do último checkpoint; fica de fora a execução sem checkpoint ou com `training.json` que não carrega), fase ao continuar (manter ou abrir uma nova com preset ou sem preset), opções do treino novo (preset e população, a partir de 2), Stockfish (em treino novo: o do PATH, o da variável `EVOCHESS_STOCKFISH`, um caminho digitado ou sem ele, que some quando a variável está definida porque o comando não tem como desligá-lo; ao continuar, só nas execuções que têm o Stockfish, onde ele está), gerações (o número vai sempre no comando, porque o comando vazio abriria o passo a passo) e o resumo com o comando equivalente e "Rodar?". Depois do treino, inclusive interrompido pelo Ctrl+C, "Próximos passos" mostra o notebook, o `evochess-play` e o comando que continua do último checkpoint; depois de um erro, o comando para rodar de novo. `tests/test_interactive.py` percorre treino novo e continuado com um dublê do `Prompter`, mais Voltar, Sair, Ctrl+C, números e caminhos inválidos, a lista de execuções e a variável do Stockfish, e continua pelo passo a passo uma execução de verdade. Dependências novas: `questionary` e `rich`. Guia em `docs/TRAINING.md`.

Os comandos mostrados saem prontos para colar no shell do sistema (no Windows, com barra normal e aspas duplas). Os workers do pool ignoram o Ctrl+C: quem interrompe é o processo principal, que derruba o pool e mostra os próximos passos.

Limitações: `--set`, `--seed`, `--workers`, `--out-dir`, os parâmetros do torneio, do hall e da liga e o Elo e o tempo do Stockfish continuam só na linha de comando.

---

## 🚫 Descartado

> Nenhum item neste status.
