# Runbook: do zero ao Claude Code rodando num modelo seu

São 8 passos e uns 20 minutos. Na nossa rodada de validação, a máquina ficou pronta em 5 min 30 s numa RTX 3090 a $0,217/h. No fim, o Claude Code conversa com um modelo open-weights numa GPU que você alugou. Ele fala com a GPU por um endpoint local em `127.0.0.1:18090`, o `gpu gateway`, que nós construímos para traduzir o protocolo da Anthropic para o do vLLM. Depois de 15 minutos sem uso, a máquina sai do ar sozinha. O aluguel corre enquanto ela estiver de pé, e o passo 7 desliga tudo.

Precisa de Linux ou macOS (no Windows, WSL), `curl`, uma conta num provedor de GPU (Vast.ai, RunPod ou Lambda) com algum crédito, uma conta gratuita no Hugging Face e o Claude Code instalado. Não precisa de conta da Anthropic: o modelo é seu.

## 1. Instalar

```bash
curl -fsSL https://gpu4agents.jambu.ai/install.sh | sh -s -- --agent claude
```

Abra um terminal novo e confira: `gpu --version` mostra 0.15.2 ou mais. Se `gpu` rodar outra coisa (o plugin git do Oh My Zsh faz `gpu` virar `git push upstream`), use `gpu4agents` no lugar de `gpu` em todos os passos.

## 2. Conectar as contas

Rode estes comandos no seu terminal, um de cada vez, e não no chat de um agente: a chave entra num campo oculto.

```bash
gpu login        # escolha o provedor e cole a chave dele
gpu login --hf   # cole um token do Hugging Face (tipo Read): https://huggingface.co/settings/tokens
gpu login --check
```

O `--check` confirma as duas contas e mostra o saldo, por exemplo `Vast.ai is connected`, `Credit: $1.61` e `Hugging Face: connected as <seu-usuário>`. As chaves ficam em `~/.gpu/credentials`, na sua máquina. O token do Hugging Face libera modelos gated, como o Llama, desde que você aceite a licença na página do modelo.

## 3. Escolher o modelo e criar o projeto

O Claude Code usa ferramentas o tempo todo, então o modelo precisa de *tool calling*:

```bash
gpu inspect-model huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2
```

A saída traz a VRAM sugerida (22 GB aqui), o contexto nativo (32768) e a linha `tool calling` (`hermes`). Se essa linha vier vazia, escolha outro modelo. Usamos este Qwen 7B "abliterated" porque ele não tem a camada de recusa: responde o que um modelo comercial costuma suavizar ou recusar.

Crie o projeto numa pasta sua. Em `/tmp` o projeto se perde e a máquina fica órfã, cobrando.

```bash
mkdir meu-modelo && cd meu-modelo
gpu init --model huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2 --claude
gpu validate
```

O `--claude` escreve no `gpu.yaml` o gateway, o tool calling e uma janela de 32k. Sem ele, o padrão de 16k não cabe nem o prompt e as ferramentas do Claude Code. Antes de gastar, confira os tetos em `budget:` e o `idle_timeout` em `lifecycle:`. O `gpu validate` checa tudo sem alugar nada.

## 4. Escolher a oferta

```bash
gpu offers
```

```text
┃ OFFER    ┃ GPU      ┃ N ┃ VRAM  ┃ DISK   ┃ $/H    ┃ REGION         ┃
│ 62480528 │ RTX 3090 │ 1 │ 24 GB │ 151 GB │ $0.170 │ California, US │
```

Anote o número da coluna `OFFER`. Uma sessão do Claude Code cobra pelo tempo de relógio, então o `$/H` é o número que importa. O `gpu init` dimensiona a VRAM pelo próprio modelo: um 7B cabe numa placa de 24 GB por centavos de dólar a hora, enquanto um modelo de 27B pede uns 74 GB (uma A100 ou H100 de 80 GB, a partir de ~$1,20/h). Para esses, ajuste `budget.max_hourly_cost_usd` no `gpu.yaml` antes do `offers`. Em modelos com atenção linear (Qwen 3.5 ou mais novo, Jamba, Mamba), prefira placas Ampere ou mais novas: num teste nosso, uma Quadro RTX 8000 (Turing) não subiu o vLLM e uma RTX A6000 subiu de primeira.

## 5. Alugar e subir o modelo

```bash
gpu setup --offer 62480528
```

O `--offer` aluga só aquela placa, pelo preço cotado ou menos. A cada 15 segundos o comando mostra o que o vLLM está fazendo:

```text
  starting 247s (gives up in 352s) | Starting torch.compile
  starting 280s (gives up in 319s) | Capturing CUDA graphs (FULL): 40%
+ runtime ready: http://151.237.25.16:22363
```

Se o modelo não subir, o `gpu` guarda o log do servidor em `.gpu/logs/setup-failure-<id>.log`, mostra as últimas linhas e destrói a máquina para não cobrar. Na validação, um host ruim falhou assim e o segundo subiu em 5 minutos: rode `gpu offers` e `gpu setup --offer <id>` de novo com outra oferta. Se você interromper com Ctrl-C, `gpu setup` retoma a mesma máquina; não crie outro projeto.

## 6. Abrir o Claude Code

Na pasta do projeto:

```bash
gpu claude
```

O `gpu claude` sobe o gateway se ele não estiver rodando. Depois abre o `claude` apontado para o modelo, com a janela e o limite de saída que cabem nele. Opções depois de `gpu claude` vão direto para o `claude`. Sem tela, para scripts e agentes:

```bash
gpu claude -p "Crie work/notas.md com um resumo deste projeto" --permission-mode acceptEdits
```

Na validação, essa chamada criou o arquivo pela ferramenta Write do Claude Code, servida pelo modelo da GPU, em 14,7 s.

No Linux, `gpu gateway install` deixa o gateway como serviço do systemd, para ele subir sozinho e sobreviver a reboot. No macOS, o `gpu claude` cuida disso a cada vez.

## 7. Usar a mesma GPU por qualquer ferramenta OpenAI

O modelo também atende pela API da OpenAI, para LangChain, Open WebUI, scripts seus ou qualquer cliente compatível:

```bash
eval "$(gpu env)"   # define OPENAI_BASE_URL, OPENAI_API_KEY e JAMBU_MODEL_ID
curl -s $OPENAI_BASE_URL/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$JAMBU_MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"oi\"}]}"
```

A chave é da máquina e muda a cada aluguel; rode `gpu env` de novo depois de um novo `setup`.

## 8. Desligar

```bash
gpu destroy    # pede confirmação (--yes pula); baixa antes qualquer resultado de job pendente
gpu ls         # confirme que não sobrou nada rodando ou parado na conta
```

Se você esquecer, o watchdog tira a máquina do ar depois de 15 minutos sem uso. Na Vast.ai ela é destruída, porque máquina parada continua cobrando o disco. Para voltar a trabalhar, rode `gpu setup --offer <id>` de novo com uma oferta nova: o endereço do gateway continua o mesmo.

## Quando algo dá errado

| Sintoma | O que fazer |
| --- | --- |
| `gpu login --check` sai com 5 | Conta não conectada: `gpu login` |
| `Vast.ai did not accept this key` | A chave foi copiada errada: copie de novo em https://cloud.vast.ai/manage-keys/ e rode `gpu login` |
| `gpu setup` falha no boot | Leia `.gpu/logs/setup-failure-<id>.log`. Host ruim: tente outra oferta. Arquitetura sem suporte ou VRAM curta: troque o modelo ou a placa |
| Claude Code recebe 503 ou `upstream unreachable` | A máquina saiu do ar por ociosidade. `gpu status` confirma; `gpu offers` e `gpu setup --offer <id>` sobem outra |
| `cannot bind 127.0.0.1:18090` | A porta está ocupada: suba o gateway em outra porta com `gpu gateway start --listen host:porta` (e reinstale o serviço com `gpu gateway install` se usar o unit do systemd). O gateway é um só por usuário e multiplexa os projetos pelo prefixo `/<projeto>`; não há mais `gateway.listen` por projeto no `gpu.yaml`. |
| Ferramentas não disparam | `gpu status` mostra `tools=<parser>`. Ajuste `runtime.tool_call_parser` e rode `gpu setup --recreate` |
| Máquina esquecida na conta | `gpu ls`, depois `gpu adopt <id>` e `gpu destroy` |

Mais detalhes: [CLAUDE_CODE.md](CLAUDE_CODE.md), [USAGE.md](USAGE.md) e [CONFIG.md](CONFIG.md).
