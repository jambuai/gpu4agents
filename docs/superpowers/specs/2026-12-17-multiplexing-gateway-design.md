# Gateway multiplexador único — design

**Status:** proposta, aguardando aprovação do dono. Nada construído.
**Data:** 2026-12-17
**Contexto:** sucede o 0.20.0 (gateway por-projeto, porta por-projeto). O dono apontou que N gateways em N portas é um anti-padrão: gateway, pela definição canônica, é uma porta de entrada única que roteia pra vários recursos atrás dela. Este documento desenha esse gateway único.

## O problema

Hoje cada projeto gpu sobe seu próprio processo de gateway numa porta loopback própria. Pro enxame (um projeto gpu por endpoint da frota, Claude Code headless em cada), isso vira N processos e N portas — exatamente a dor de ciclo de vida que o 0.20.0 tapou (colisão de porta, `gateway stop`, destroy que para o gateway). O 0.20.0 deixou o modelo por-projeto **correto**, mas não mudou o modelo.

O gateway faz duas coisas, e só a segunda exige estado por-projeto:
1. **Traduz** o protocolo Anthropic do Claude Code pro backend OpenAI do modelo (adapter `anthropic`/`anthropic-openai`, normalização de `reasoning_effort`, tool calls).
2. Dá um **endereço loopback estável** que segue a máquina quando ela é re-alugada (o IP muda, o endereço local não).

Nada disso precisa de um processo por projeto. Um processo só, roteando por projeto, entrega as duas.

## A arquitetura (B)

Um **daemon por usuário/máquina**, uma porta loopback, que roteia por **prefixo de caminho**:

```
ANTHROPIC_BASE_URL = http://127.0.0.1:18090/<slug-do-projeto>
```

O Claude Code concatena `/v1/messages` no `ANTHROPIC_BASE_URL`, então a requisição chega como `/<slug>/v1/messages`. O gateway tira o prefixo `<slug>`, encontra o projeto, aplica o adapter **daquele** projeto e encaminha pro upstream atual **daquele** projeto.

- **`<slug>`** é o mesmo id estável de projeto que o systemd já usa (`service._slug`: basename + hash do path). Não colide entre projetos, é estável no tempo.
- **Resolução projeto → upstream:** o gateway lê o registro de projetos (o mesmo `register_project` que o `gpu setup` já popula em `gpu_home`) e, por rota, carrega `gpu.yaml` + `.gpu/state.json` daquele projeto pra obter endpoint, chave e modelo atuais. Reusa o `EndpointSource` que já existe, um por rota, com o mesmo TTL (segue a máquina re-alugada sem reiniciar o daemon).
- **Config de tradução continua por-projeto:** `gpu.yaml` mantém `gateway.adapter` e `gateway.reasoning_effort` (modelos diferem). O que o `gpu.yaml` **perde** é o `listen` por-projeto — o endereço agora é do usuário, não do projeto.
- **Porta única:** com um só gateway, uma porta fixa default (18090) volta a ser segura. Ajustável num config de usuário (não no `gpu.yaml`).

### Ciclo de vida

- `gpu gateway start` sobe o **único** daemon (foreground; o unit systemd roda isso). `gpu gateway install` vira um unit **por-usuário** (como o timer de sweep já é), não mais por-projeto.
- `gpu claude` garante que o daemon está de pé e aponta o Claude Code pra `http://127.0.0.1:PORT/<slug-deste-projeto>`. Sem processo novo por projeto.
- `gpu gateway stop` para o daemon (o pidfile do 0.20.0, agora em `gpu_home`, não em `.gpu/`). `gpu gateway status` lista as **rotas** (projetos) e o upstream de cada uma, além de `pid`/`listening`.
- Rota de um projeto desconhecido ou sem máquina pronta → **503 com o motivo** ("projeto X: rode gpu setup"), não um erro opaco.

### O que sobrevive do 0.20.0

- `gpu gateway stop`, `gateway status` com `pid`, e o stdout limpo no `gpu claude` (notícias no stderr) valem igual — agora sobre um daemon só.
- O que é **substituído:** `listen` por-projeto no `gpu.yaml` e a flag `--gateway-listen` do `gpu init --claude`. Viram config de usuário (porta do daemon) + prefixo por projeto. É pré-1.0, o único consumidor é o enxame e ele fixa `>=`; carregar o modo antigo como fallback é custo sem dono — **minha recomendação é substituir limpo**, não manter os dois (decisão sua, abaixo).

## Prós e contras

**A favor (B):** uma coisa pra subir e parar; acaba a colisão de porta e o ciclo de vida de N processos; o nome "gateway" passa a caber; o enxame aponta todos os Claude Code numa porta só, variando o caminho.

**Contra (B):** vira componente compartilhado — se cair, derruba todos os endpoints (mitigado por `Restart=always`, que já é o padrão do unit); o daemon precisa ler o registro e o estado de todos os projetos (mais responsabilidade num lugar só); um `<slug>` no `ANTHROPIC_BASE_URL` é um detalhe a documentar.

## Decisões minhas (de engenharia, já tomadas neste design)

1. Roteamento por prefixo de caminho no `ANTHROPIC_BASE_URL`, usando o `_slug` de projeto existente.
2. Um daemon por usuário (unit systemd por-usuário), porta única default 18090, ajustável em config de usuário.
3. `gpu.yaml` mantém `gateway.adapter` e `reasoning_effort`; perde `listen`.
4. Resolução projeto→upstream via registro de projetos + `state.json`/`gpu.yaml`, um `EndpointSource` por rota com o TTL atual.
5. 503 com motivo pra rota desconhecida ou máquina não-pronta.

## Decisões suas (não decido por você)

1. **Prioridade/timing.** Construir isto é um novo ciclo de build+teste local. O supervisor pediu pausa pela carga da máquina (acai-chatcontas-api tem prioridade); você liberou só pro 0.20.0. Faço agora, ou depois do acai?
2. **Migração do 0.20.0.** Substituir limpo (recomendo) — `listen` por-projeto e `--gateway-listen` somem, viram config de usuário + prefixo — ou manter o modo por-projeto como fallback por um tempo? O enxame fixa `>=0.20.0` e ainda não acoplou nada; a janela pra trocar limpo é agora.
3. **Nome.** Mantemos `gpu gateway` pro daemon (agora cabe), ou você quer outro nome pro conceito por-projeto que sobra (a config de adapter no gpu.yaml)?

## O que fica pro plano (se aprovado)

Roteador por prefixo no `GatewayServer` (hoje ele serve uma rota só); um `MultiEndpointSource` que mapeia `slug → EndpointSource` lendo o registro; `service.py` passa a unit por-usuário; `gpu claude` e `gpu init --claude` ajustados ao novo endereço; migração/mensagem pros `gpu.yaml` com `listen` antigo; docs (SKILL.md, SERVING/gateway docs) e o `gpu env` expondo o `base_url` com prefixo. Tudo TDD, como o 0.20.0.
