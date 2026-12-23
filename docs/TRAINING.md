# Guia de treino

Como treinar o bot com o `evochess-train`, escolher o jeito de mutar as redes e retomar uma
execução parada.

## O comando básico

```
uv run evochess-train --generations 100
```

Cada chamada cria uma pasta nova em `runs/` (o nome é a data e a hora) e roda as gerações
pedidas. A cada geração a população joga um torneio entre si, o melhor bot vira o campeão da
geração e o progresso aparece numa linha por geração. A primeira linha impressa diz a pasta, a
semente e a fase em vigor (explicada abaixo).

## O passo a passo guiado

```
uv run evochess-train
```

Sem nenhuma opção, num terminal, o comando abre um passo a passo que pergunta e roda o treino:

1. **Treino:** um treino novo ou continuar uma execução de `runs/`, da mais nova para a mais
   velha, sempre do último checkpoint. A lista mostra as gerações já jogadas, a fase e se a
   execução tem o Stockfish na liga; execução sem checkpoint ou com `training.json` que não
   carrega fica de fora.
2. **Fase** (ao continuar): manter a fase atual ou abrir uma fase nova com um preset (ou sem
   preset, só o `neat_config.ini`).
3. **Opções do treino novo:** o preset e o tamanho da população.
4. **Stockfish:** em treino novo, se o Stockfish entra na liga (o do PATH, o da variável
   `EVOCHESS_STOCKFISH` ou um caminho digitado); ao continuar uma execução que tem o Stockfish,
   onde ele está nesta máquina. Com a variável definida, todo treino novo leva o Stockfish, e o
   passo a passo avisa.
5. **Duração:** o número de gerações desta sessão.
6. **Resumo:** o comando equivalente e "Rodar?".

As setas escolhem, Enter confirma, "Voltar" volta um passo e Esc, Ctrl+C ou "Sair" saem sem rodar
nada. Depois do treino aparecem os próximos passos: o notebook, a tela de jogo e o comando que
continua do último checkpoint (ou o que repete o treino, depois de um erro). Com qualquer opção,
ou fora de um terminal, vale a linha de comando, e o resto das opções (`--set`, `--seed`,
`--workers`, `--out-dir`, os parâmetros do torneio e da liga, o Elo e o tempo do Stockfish) fica
só nela.

## As opções do torneio

Elas valem só na criação da execução; ao retomar, os valores são os gravados na pasta.

| Opção | O que faz | Padrão |
| --- | --- | --- |
| `--population` | quantos bots há em cada geração | 200 |
| `--games-per-bot` | partidas de cada bot por geração (número par) | 20 |
| `--hall-games` | dessas partidas, quantas são contra campeões de gerações passadas | 4 |
| `--hall-size` | quantos campeões antigos são sorteados por geração | 10 |
| `--max-plies` | limite de lances por partida | 200 |
| `--ruler-games` | partidas do campeão contra cada adversário da régua (o jogador aleatório e o de material), com as mesmas aberturas | 20 |
| `--league-every` | a cada quantas gerações o campeão joga a liga com Elo (0 desliga) | 5 |
| `--league-opponents` | campeões antigos enfrentados em cada rodada da liga | 8 |
| `--league-games` | partidas contra cada adversário da liga (campeões antigos e jogadores fixos) | 6 |
| `--stockfish-elo` | Elo do Stockfish na liga (só com o Stockfish ligado, veja abaixo) | 1320 |
| `--stockfish-time` | segundos por lance do Stockfish | 0,1 |
| `--seed` | semente do sorteio, para repetir uma execução | sorteada |

Duas opções valem em qualquer chamada: `--workers` (quantos processos jogam as partidas, padrão
é o número de núcleos) e `--out-dir` (a pasta das execuções, padrão `runs`).

## Presets de mutação

O arquivo `evochess/training/neat_config.ini` é a base: guarda todos os valores do NEAT. Um
preset troca só algumas chaves dela, as que mudam o quanto as redes variam de uma geração para a
outra. Os presets ficam em `evochess/training/presets/`, e a primeira linha de cada um diz para
que serve (o `--help` mostra essa linha).

- **explore**: mutação forte de pesos e muita mudança de estrutura (ligações e nós novos
  aparecem e somem com frequência). Serve para o começo do treino, quando ainda vale testar
  formas de rede bem diferentes.
- **refine**: a estrutura quase não muda, e os pesos mudam pouco de cada vez. Também dá mais
  tempo a uma espécie parada antes de ela ser descartada (50 gerações em vez de 20). Serve para
  depois de explorar, para ajustar as redes que já jogam razoavelmente.

Sem `--preset`, o treino usa só a base.

```
uv run evochess-train --generations 50 --preset explore
```

## Trocar uma chave com `--set`

`--set chave=valor` troca uma chave do config do NEAT, pelo nome sem a seção. Pode repetir:

```
uv run evochess-train --preset explore --set node_add_prob=0.3 --set conn_delete_prob=0.2
```

A ordem é: base, depois o preset, depois os `--set`. Uma chave que não existe é recusada, com a
lista das chaves válidas. Algumas chaves não mudam por aqui: `num_inputs` e `num_outputs` vêm do
tabuleiro (64 casas, uma nota), `pop_size` vem do `--population` e `seed` vem do `--seed`.

## Retomar e abrir uma fase nova

Cada geração grava um checkpoint em `checkpoints/`. Para continuar de onde parou:

```
uv run evochess-train --generations 50 --resume runs/20261222-103000/checkpoints/checkpoint-50
```

A execução é dividida em fases: cada fase é um trecho de gerações com o mesmo preset e os mesmos
`--set`. Retomar sem mais nada continua a fase atual, com os valores dela. Pedir outro `--preset`
ou outros `--set` ao retomar é recusado, mostrando o que foi gravado e o que foi pedido, para não
misturar dois treinos sem querer.

Para mudar de preset no meio do caminho, use `--new-phase`. A fase nova começa na geração do
checkpoint e vale só com o que o comando pede (nada é herdado da fase anterior):

```
uv run evochess-train --generations 50 --preset explore
uv run evochess-train --generations 50 --resume runs/20261222-103000/checkpoints/checkpoint-50 --new-phase --preset refine
```

No exemplo, as gerações 0 a 49 rodam com o explore e as gerações 50 a 99 com o refine.

## Stockfish na liga

Na liga, o campeão também joga contra jogadores fixos: o aleatório e o de material, sempre, e o
Stockfish, se você pedir. O Stockfish é um motor de xadrez gratuito, instalado à parte, e joga
com a força limitada pelo próprio motor. Com ele, o Elo da liga é ancorado no Stockfish (1320
fixo, por padrão), e o Elo do campeão fica na escala aproximada de pessoas. Sem ele, a âncora é o
jogador aleatório em 0, e o Elo só mede a distância do acaso.

Para instalar, baixe o Stockfish no site oficial (stockfishchess.org). No Linux também há o
pacote `stockfish` da distribuição. No Windows, baixe o executável, descompacte e passe o
caminho do `.exe`.

| Opção | O que faz | Padrão |
| --- | --- | --- |
| `--stockfish CAMINHO` | liga o Stockfish na liga; `--stockfish auto` procura `stockfish` no PATH | a variável `EVOCHESS_STOCKFISH`; sem ela, sem Stockfish |
| `--stockfish-elo` | Elo do Stockfish, que fica fixo e é a âncora | 1320 (o mínimo do Stockfish 16) |
| `--stockfish-time` | segundos por lance do Stockfish | 0,1 |

```
uv run evochess-train --generations 100 --stockfish "C:\stockfish\stockfish-windows-x86-64.exe"
```

O Elo e o tempo ficam gravados na execução e não mudam ao retomar. O caminho não fica gravado,
porque muda de uma máquina para outra: ao retomar uma execução com Stockfish, passe o caminho de
novo com `--stockfish` (ou deixe a variável `EVOCHESS_STOCKFISH` definida). O Stockfish só joga
na liga, então pedi-lo com `--league-every 0` é recusado.

Duas ressalvas:

- O `UCI_Elo` do Stockfish é calibrado em partidas mais longas. Com 0,1 s por lance, ele joga um
  pouco abaixo do número pedido, então o Elo do campeão sai um pouco acima do que seria.
- Custo: cada rodada da liga ganha `--league-games` partidas contra o Stockfish, e cada lance
  dele leva o tempo de `--stockfish-time`. Com os padrões (6 partidas, 0,1 s por lance, até 200
  lances por partida, metade deles do Stockfish), são até uns 60 s de processador a mais por
  rodada, divididos entre os workers.

## O que fica na pasta da execução

| Arquivo | O que guarda |
| --- | --- |
| `neat_config.ini` | o config base, já com o tamanho da população; sem preset |
| `training.json` | as opções do torneio e a semente |
| `phases.json` | as fases: geração de início, preset, valores do preset e os `--set` |
| `checkpoints/` | o estado do treino a cada geração, para retomar |
| `champions/` | o campeão de cada geração, que a tela de jogo (`evochess-play`) carrega; os que jogaram a liga levam no arquivo o Elo da rodada e a âncora dela |
| `generations.csv` | uma linha por geração: nota máxima e média do torneio, espécies, nós e conexões do campeão e o tempo da geração |
| `ruler.csv` e `ruler.png` | a régua: o campeão contra o jogador aleatório, geração a geração |
| `ruler_material.csv` e `ruler_material.png` | o segundo degrau da régua: o campeão contra o jogador de material, que faz a jogada que deixa mais material para ele, no mesmo formato |
| `league.csv`, `elo.csv` e `elo.png` | a liga de campeões e o Elo de cada um |
| `elo_fixed.csv` | o Elo dos jogadores fixos da liga (o aleatório, o de material e, se ligado, o Stockfish) em cada rodada |

O Elo gravado no arquivo de um campeão é o que o ajuste da rodada em que ele entrou na liga deu a
ele. As rodadas seguintes refazem o ajuste com todas as partidas, e o número dele no `elo.csv` pode
mudar; o do arquivo fica como era naquela rodada. A tela de jogo mostra esse Elo ao lado da
geração.

O `phases.json` guarda uma cópia dos valores do preset do momento em que a fase abriu: mudar o
arquivo do preset depois não muda uma fase já gravada. Uma execução criada antes das fases (sem
`phases.json`) retoma como uma fase só, sem preset.

Ao retomar de um checkpoint, as gerações dele em diante são jogadas de novo: o
`generations.csv`, o `ruler.csv`, o `ruler_material.csv`, o `league.csv` e o `elo_fixed.csv`
trocam as linhas dessas gerações pelas novas.

## Analisar as execuções

O notebook `notebooks/analysis.ipynb` lê as execuções gravadas em `runs/` e mostra cada uma em
gráficos, sem treinar nada:

```
uv run jupyter notebook notebooks/analysis.ipynb
```

Na célula Setup, `RUN` escolhe a execução (o nome da pasta; sem nome, a mais nova) e `COMPARE`
as execuções da comparação (sem nomes, as 5 mais novas). Para ler outra pasta que não `runs/`,
defina a variável de ambiente `EVOCHESS_RUNS` antes de abrir o Jupyter. As seções:

1. **A execução**: as opções do torneio e as fases.
2. **O torneio**: a nota máxima e a média de cada geração. A nota é relativa aos irmãos da
   geração, então não mostra sozinha se o bot ficou mais forte.
3. **Espécies e tamanho da rede**: quantas espécies há e quantos nós e conexões tem a rede do
   campeão.
4. **A régua**: os pontos do campeão contra o jogador aleatório e contra o de material, geração
   a geração.
5. **O Elo da liga**: o Elo de cada campeão da liga, com uma linha para cada jogador fixo; a
   âncora é o Stockfish, se a execução o tem, senão o jogador aleatório em 0.
6. **Comparar execuções**: as duas réguas e o Elo de várias execuções lado a lado.

Os gráficos de uma execução marcam com uma linha pontilhada onde cada fase começa. Uma execução
antiga sem `generations.csv`, ou com a liga desligada, mostra só as seções que têm dado.
