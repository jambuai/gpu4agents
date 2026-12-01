# Runbook: do zero ao Claude Code rodando num modelo seu

São 7 passos e uns 20 minutos, a maior parte esperando o primeiro boot do modelo. No fim, o Claude Code conversa com um modelo open-weights numa GPU que você alugou. Ele fala com a GPU por um endpoint local em `127.0.0.1:18090`, o `gpu gateway`, que nós construímos para traduzir o protocolo da Anthropic para o do vLLM. Depois de 15 minutos sem uso, a máquina sai do ar sozinha. O aluguel corre enquanto ela estiver de pé, e o passo 7 desliga tudo.

Precisa de Linux ou macOS (no Windows, WSL), `curl`, uma conta num provedor de GPU (Vast.ai, RunPod ou Lambda) e o Claude Code instalado e logado.

## 1. Instalar

```bash
curl -fsSL https://gpu4agents.jambu.ai/install.sh | sh -s -- --agent claude
```

Abra um terminal novo e confira: `gpu --version` mostra 0.15.0 ou mais. Se `gpu` rodar outra coisa (o plugin git do Oh My Zsh faz `gpu` virar `git push upstream`), use `gpu4agents` no lugar de `gpu` em todos os passos.

## 2. Conectar a conta do provedor

```bash
gpu login           # escolhe o provedor e guarda a chave em ~/.gpu/credentials
gpu login --check   # saída 0 = conectado
```

A chave fica na sua máquina.

## 3. Escolher o modelo e criar o projeto

O Claude Code usa ferramentas o tempo todo, então o modelo precisa de *tool calling*:

```bash
gpu inspect-model Qwen/Qwen2.5-7B-Instruct
```

A saída traz a VRAM sugerida, o contexto nativo e a linha `tool calling`. Se essa linha vier vazia, escolha outro modelo. Para um modelo gated (Llama, por exemplo), exporte `HF_TOKEN` antes deste passo e do `setup`.

Crie o projeto numa pasta sua. Em `/tmp` o projeto se perde e a máquina fica órfã, cobrando.

```bash
mkdir meu-modelo && cd meu-modelo
gpu init --model Qwen/Qwen2.5-7B-Instruct --claude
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

Anote o número da coluna `OFFER`. Uma sessão do Claude Code cobra pelo tempo de relógio, então o `$/H` é o número que importa. Em modelos com atenção linear (Qwen 3.5 ou mais novo, Jamba, Mamba), prefira placas Ampere ou mais novas: num teste nosso, uma Quadro RTX 8000 (Turing) não subiu o vLLM e uma RTX A6000 subiu de primeira.

## 5. Alugar e subir o modelo

```bash
gpu setup --offer 62480528
```

O `--offer` aluga só aquela placa, pelo preço cotado ou menos. Na primeira vez o comando espera de 5 a 15 minutos, entre baixar os pesos e subir o vLLM. Se você interromper com Ctrl-C, `gpu setup` de novo retoma a mesma máquina; não crie outro projeto.

## 6. Abrir o Claude Code

Na pasta do projeto:

```bash
gpu claude
```

O `gpu claude` sobe o gateway se ele não estiver rodando. Depois abre o `claude` apontado para o modelo, com a janela e o limite de saída que cabem nele. Argumentos depois de `gpu claude` vão direto para o `claude` (por exemplo, `gpu claude -p "explique este repo"`).

No Linux, `gpu gateway install` deixa o gateway como serviço do systemd, para ele subir sozinho e sobreviver a reboot. No macOS, o `gpu claude` cuida disso a cada vez.

## 7. Desligar

```bash
gpu destroy    # para de cobrar; baixa antes qualquer resultado de job pendente
gpu ls         # confirme que não sobrou nada rodando ou parado na conta
```

Se você esquecer, o watchdog tira a máquina do ar depois de 15 minutos sem uso. Na Vast.ai ela é destruída, porque máquina parada continua cobrando o disco. Para voltar a trabalhar, rode `gpu setup --offer <id>` de novo com uma oferta nova: o endereço do gateway continua o mesmo.

## Quando algo dá errado

| Sintoma | O que fazer |
| --- | --- |
| `gpu login --check` sai com 5 | Conta não conectada: `gpu login` |
| `gpu setup` falha no boot | `gpu logs` mostra o log do vLLM. Os casos comuns são arquitetura sem suporte e VRAM curta |
| Claude Code recebe 503 ou `upstream unreachable` | A máquina saiu do ar por ociosidade. `gpu status` confirma; `gpu offers` e `gpu setup --offer <id>` sobem outra |
| `cannot bind 127.0.0.1:18090` | A porta está ocupada: troque `gateway.listen` no `gpu.yaml` |
| Ferramentas não disparam | `gpu status` mostra `tools=<parser>`. Ajuste `runtime.tool_call_parser` e rode `gpu setup --recreate` |
| Máquina esquecida na conta | `gpu ls`, depois `gpu adopt <id>` e `gpu destroy` |

Mais detalhes: [CLAUDE_CODE.md](CLAUDE_CODE.md), [USAGE.md](USAGE.md) e [CONFIG.md](CONFIG.md).
