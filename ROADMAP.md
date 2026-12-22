<!-- ARQUIVO GERADO POR scripts/roadmap.py (skill feature-roadmap) -- NÃO EDITAR À MÃO. -->

> ⚠️ **Este arquivo é gerado automaticamente — não edite manualmente.** Toda mudança (inserir/atualizar/concluir/descartar/remover um item, cadastrar ou atualizar uma necessidade/decisão/marco, o cabeçalho) passa por `scripts/roadmap.py` (ver `SKILL.md`); uma edição direta aqui é sobrescrita sem aviso na próxima regeneração.

# Roadmap — Xadrez evolutivo

> Kanban do projeto, segue a metodologia da skill `feature-roadmap`. Companion: [DECISIONS.md](DECISIONS.md) — lá está o "porquê" (necessidades `N#` e decisões `D#`); aqui fica só o "o quê construir, em que ordem e em que estado está".
>
> **Regra de sincronização:** os dois documentos usam os mesmos IDs (`N#`, `D#`) e devem sempre concordar sobre a decisão vigente de cada item.
>
> **Arquivo morto:** [DECISIONS_ARCHIVE.md](DECISIONS_ARCHIVE.md) — itens encerrados saem dos dois documentos pra lá, inteiros. Consulta por ID.
>
> **Última mudança (2026-12-22):** Marcos M5 (padronização com o Function-Predictor: presets, fases e notebook) e M6 (régua mais dura: F12 e F13) planejados.

## Glossário

> Descrição completa de cada `N#`/`D#` em `DECISIONS.md`; `F#` é espelho do kanban abaixo. "Condiciona" é derivado dos cards: as `F#` que citam aquele `N#`/`D#`.

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **N1** | — | Saber se a evolução sozinha produz um bot que joga xadrez de verdade | — | [F19](#f19), [F20](#f20) | — | — | — |
| **N2** | — | Saber se o bot está melhorando de geração em geração | — | [F12](#f12), [F13](#f13), [F18](#f18), [F22](#f22) | — | — | — |
| **N3** | — | Jogar contra o bot numa tela bonita | — | [F18](#f18), [F20](#f20) | — | — | — |
| **N4** | — | Rever as partidas que os bots jogaram | — | [F14](#f14) | — | — | — |
| **N5** | — | Saber qual modelagem faz o bot evoluir melhor | — | [F15](#f15), [F16](#f16), [F17](#f17), [F21](#f21), [F22](#f22) | — | — | — |
| [**F12**](#f12) | Feature | MaterialPlayer | M6 | — | Baixo | Bom | ⏳ |
| [**F13**](#f13) | Feature | StockfishPlayer com força limitada | M6 | — | Médio | Médio | ⏳ |
| [**F14**](#f14) | Feature | Rever partidas na tela web | — | — | Médio | Médio | 💤 |
| [**F15**](#f15) | Spike | Saída de 3–4 números: a rede aponta a jogada direto | — | — | — | — | 🔍 |
| [**F16**](#f16) | Spike | Comparar representações de entrada | — | — | Médio | Bom | 💤 |
| [**F17**](#f17) | Spike | EvoX numa rede de forma fixa | — | — | — | — | 🔍 |
| [**F18**](#f18) | Feature | Bot fala UCI | — | — | Médio | Bom | 💤 |
| [**F19**](#f19) | Feature | Olhar 2 lances à frente (minimax) | — | — | Médio | Bom | 💤 |
| [**F20**](#f20) | Feature | Ajuste fino com partidas contra pessoas | — | — | — | — | 🔍 |
| [**F21**](#f21) | Feature | Presets de mutação e fases no treino | M5 | — | Médio | Bom | ⏳ |
| [**F22**](#f22) | Feature | Notebook de análise de execuções | M5 | — | Médio | Bom | ⏳ |

<details>
<summary><strong>Concluído / decidido / descartado (6 itens — clique pra expandir)</strong></summary>

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **D1** | — | Regras do xadrez vêm do python-chess | — | — | — | — | ✅ |
| **D2** | — | Todo participante de uma partida é um Player | — | — | — | — | ✅ |
| **D3** | — | A rede dá nota à posição; o bot joga a jogada de melhor nota | — | [F15](#f15), [F19](#f19) | — | — | ✅ |
| **D4** | — | Entrada: 64 números, um por casa, do ponto de vista de quem escolhe | — | [F16](#f16) | — | — | ✅ |
| **D5** | — | Nota de cada partida: mate vale tudo, material decide a partida cortada | — | — | — | — | ✅ |
| **D6** | — | Motor: NEAT primeiro | — | [F17](#f17) | — | — | ✅ |

</details>

---

## 🚦 Livre pra pegar

> Derivado do grafo de dependências: os itens que podem ser pegos agora, com toda dependência já ✅. A ordem segue o plano: primeiro os itens de cada versão (ou marco) na ordem dele, depois o resto pelo "Destrava", que é quantos itens em aberto esperam por aquele, direta ou indiretamente. 💤 (sem prioridade) e 🚫 não entram.

| ID | Tipo | Resumo | Marco | Destrava | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**F21**](#f21) | Feature | Presets de mutação e fases no treino | M5 · 1º | 1 | Médio | Bom | ⏳ |
| [**F12**](#f12) | Feature | MaterialPlayer | M6 · 1º | 0 | Baixo | Bom | ⏳ |
| [**F13**](#f13) | Feature | StockfishPlayer com força limitada | M6 · 2º | 0 | Médio | Médio | ⏳ |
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
> **Progresso:** 0/2 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F21**](#f21) | Feature | Presets de mutação e fases no treino | — | ⏳ Pendente |
| 2 | [**F22**](#f22) | Feature | Notebook de análise de execuções | [F21](#f21) | ⏳ Pendente |

### M6 — Régua mais dura

> **Objetivo:** Medir o campeão contra adversários mais fortes que o aleatório, com um Elo comparável ao de pessoas
>
> **Serve:** N2
>
> **Progresso:** 0/2 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F12**](#f12) | Feature | MaterialPlayer | — | ⏳ Pendente |
| 2 | [**F13**](#f13) | Feature | StockfishPlayer com força limitada | — | ⏳ Pendente |

### Sem marco

> Os itens ⏳ e 🔍 que ainda não entraram em nenhum marco, do que mais destrava trabalho para o que menos ("Destrava" é quantos itens em aberto esperam por aquele). É daqui que sai o próximo marco; os 💤 ficam só no kanban.

| ID | Tipo | Resumo | Serve | Depende de | Destrava | Status |
| --- | --- | --- | --- | --- | --- | --- |
| [**F15**](#f15) | Spike | Saída de 3–4 números: a rede aponta a jogada direto | N5 | — | 0 | 🔍 Em avaliação |
| [**F17**](#f17) | Spike | EvoX numa rede de forma fixa | N5 | — | 0 | 🔍 Em avaliação |
| [**F20**](#f20) | Feature | Ajuste fino com partidas contra pessoas | N1, N3 | — | 0 | 🔍 Em avaliação |

---

## ⏳ Pendente

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Esforço | Risco | Valor | Custo-benefício |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F12** | Feature | MaterialPlayer | N2 | — | M6 | — | Baixo | Baixo | Médio | Bom |
| **F13** | Feature | StockfishPlayer com força limitada | N2 | — | M6 | — | Médio | Médio | Médio | Médio |
| **F21** | Feature | Presets de mutação e fases no treino | N5 | — | M5 | — | Médio | Baixo | Médio | Bom |
| **F22** | Feature | Notebook de análise de execuções | N2, N5 | — | M5 | [F21](#f21) | Médio | Baixo | Alto | Bom |

<a id="f12"></a>
**F12 — MaterialPlayer.** Adversário fixo intermediário para a régua: aplica cada jogada legal e escolhe a que deixa a maior diferença de material (peão 1, cavalo 3, bispo 3, torre 5, dama 9), com sorteio entre as empatadas. Entra como segundo degrau da régua da F8 (aleatório → material), mais difícil de saturar que o aleatório.

<a id="f13"></a>
**F13 — StockfishPlayer com força limitada.** Usa o Stockfish (motor de xadrez gratuito) pelo `chess.engine` do python-chess, com `UCI_LimitStrength` e `UCI_Elo` no mínimo (cerca de 1320) ou `Skill Level` baixo e pouco tempo por lance. Entra na liga da F11 como segunda âncora, com Elo conhecido: o Elo do campeão passa a ser comparável com o de pessoas.

<a id="f21"></a>
**F21 — Presets de mutação e fases no treino.** Traz o jeito de configurar do Function-Predictor para o `evochess-train`. O `neat_config.ini` continua sendo a base, e `evochess/training/presets/` ganha `explore.ini` e `refine.ini`, cada um só com as chaves que diferem da base e a primeira linha descrevendo o preset. **explore** (estrutura mexendo muito): força de mutação de peso e bias 1,0, `conn_add_prob` 0,7, `conn_delete_prob` 0,3, `node_add_prob` 0,4, `node_delete_prob` 0,1. **refine** (estrutura quase parada, ajuste fino dos pesos, para depois de explorar): força 0,1, sem substituição de peso e bias, `conn_add_prob`/`conn_delete_prob` 0,05, `node_add_prob`/`node_delete_prob` 0,02, `max_stagnation` 50. A população não entra nos presets: continua no `--population` (padrão 200) e travada na execução. Flags novas: `--preset NOME` e `--set chave=valor` (repetível; recusa chave que não existe na base e as fixadas pelo tabuleiro e pela execução: `num_inputs`, `num_outputs`, `pop_size`). Ordem: base, preset, `--set`. Cada execução grava `phases.json`, uma fase por trecho (geração de início, preset, cópia das chaves do preset lidas quando a fase abriu, `--set`). No `--resume`, pedir preset ou `--set` diferentes da fase atual é recusado mostrando o gravado e o pedido; `--new-phase` abre uma fase nova na geração do checkpoint só com o que o comando pede, e o config da fase vai para o `Checkpointer.restore_checkpoint`. Execução gravada antes disso vira uma fase única sem preset. Módulos: `neat_setup.py` (montar o config da fase), `run_dir.py` (fases), `train.py` (CLI). Testes: montagem do config, recusa de chave inválida, retomada com e sem `--new-phase` em escala pequena. O guia `docs/TRAINING.md` explica os comandos. Serve N5.

<a id="f22"></a>
**F22 — Notebook de análise de execuções.** Como no Function-Predictor: um notebook só, `notebooks/analysis.ipynb`, que não treina; lê execuções salvas em `runs/` e mostra cada uma e a comparação entre elas. A lógica mora em `evochess/analysis.py` (carregar a execução, montar as tabelas e os gráficos) e o notebook só chama e explica, em português simples. Para ter a curva de cada geração, o treino passa a gravar `generations.csv` (nota máxima e média, espécies, nós e conexões do campeão, segundos), ao lado dos `ruler.csv`, `league.csv` e `elo.csv` que já existem; execução antiga sem esse arquivo mostra só o resto. Seções: parâmetros e fases da execução (F21), nota do torneio, espécies e tamanho da rede por geração com as trocas de fase marcadas, régua contra o aleatório, Elo da liga, e a comparação de várias execuções (régua e Elo lado a lado, eixo em gerações). O notebook vai para o git sem saídas, e um teste roda o notebook numa execução pequena gerada no próprio teste e confere que ele está limpo. `notebook` entra no grupo dev. Serve N2 e N5.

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
| **F14** | Feature | Rever partidas na tela web | N4 | — | — | — | Médio | Baixo | Baixo | Médio |
| **F16** | Spike | Comparar representações de entrada | N5 | D4 | — | — | Médio | Médio | Médio | Bom |
| **F18** | Feature | Bot fala UCI | N2, N3 | — | — | — | Médio | Baixo | Médio | Bom |
| **F19** | Feature | Olhar 2 lances à frente (minimax) | N1 | D3 | — | — | Médio | Médio | Médio | Bom |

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

> Nenhum item neste status.

---

## 🚫 Descartado

> Nenhum item neste status.
