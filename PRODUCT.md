# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Uma pessoa só, o dono do projeto, no próprio computador. Ela roda o app localmente (`evochess-play`) para jogar contra os campeões e rever partidas, e o treino (`evochess-train`) para evoluir os bots.

## Product Purpose
Acompanhar um bot de xadrez que aprende só por evolução: jogar contra os campeões de cada geração e rever as partidas para entender o que o bot aprendeu e onde ele erra. Sucesso é conseguir ver, pela régua, pelo Elo e pelas próprias partidas, se a evolução produz um bot que joga de verdade.

## Positioning
Nenhuma jogada é ensinada: redes evoluídas por NEAT jogam torneios entre si, e só a seleção pelo resultado das partidas as melhora.

## Operating Context
Uso local, sem hospedagem e sem custo recorrente. As partidas ficam em arquivos PGN (`runs/matches/` e os baixados pela tela de jogo); as execuções do treino ficam em `runs/`.

## Capabilities and Constraints
Interface em português do Brasil. As regras do xadrez vêm do python-chess; o tabuleiro é o cm-chessboard, carregado de um CDN, então a tela precisa de internet. O servidor é FastAPI com HTML, CSS e JavaScript sem etapa de build.

## Brand Commitments
A tela de jogo já existente define o visual: fundo bege claro, fonte do sistema, coluna central e as casas do cm-chessboard. Telas novas seguem esse visual; o dono aceita um visual simples e prefere validar telas novas antes da implementação.

## Evidence on Hand
Partidas reais geradas pelo próprio projeto (`evochess-match`, tela de jogo). Não há usuários, depoimentos nem números externos.
