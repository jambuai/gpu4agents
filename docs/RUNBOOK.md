# Runbook — Claude Code com um modelo próprio

Este guia leva você da instalação do GPU for Agents a uma sessão do Claude Code
conectada a um modelo open-weights compatível, hospedado em uma GPU alugada.

Se você quer servir uma API, executar código remoto ou processar uma fila,
comece pelo [guia de workflows](WORKFLOWS.md).

![Visão geral do GPU for Agents](media/platform.svg)

## 1. Preparar o ambiente

- Linux ou macOS (Windows: WSL).
- Claude Code instalado separadamente.
- Conta em um provedor de GPU, com crédito ou forma de pagamento configurada.
- Conta no Hugging Face e token somente se o modelo escolhido exigir acesso.

Instale o CLI e a integração do agente:

```bash
curl -fsSL https://gpu4agents.jambu.ai/install.sh | sh -s -- --agent claude
```

Abra um novo terminal e rode `gpu --version`. O conjunto de recursos deste guia
considera a versão 0.33.0 ou posterior. Caso seu shell tenha um alias chamado
`gpu`, use o comando equivalente `gpu4agents`.

## 2. Conectar o provedor

No seu terminal (não no chat):

```bash
gpu login
gpu login --check
```

Vast.ai, RunPod e Lambda têm adaptadores integrados. Para um modelo protegido,
`gpu login --hf` configura um token do Hugging Face depois que você aceita as
condições de acesso aplicáveis. Nunca compartilhe chaves no prompt.

Até aqui, nenhuma GPU foi alugada.

## 3. Criar o projeto e verificar o modelo

Use uma pasta persistente que você controla. Para uma primeira sessão de
programação, escolha um modelo de instruções com suporte a ferramentas:

```bash
mkdir -p ~/gpu-workspace/first-claude-project
cd ~/gpu-workspace/first-claude-project
gpu inspect-model Qwen/Qwen2.5-7B-Instruct
gpu init --model Qwen/Qwen2.5-7B-Instruct --claude
```

O `gpu.yaml` descreve o projeto. Revise o modelo, a janela de contexto,
o limite de preço por hora, o orçamento da sessão, o timeout de ociosidade
e o tempo máximo de vida antes de prosseguir.

Consulte o [guia de seleção de modelos](CHOOSING_A_MODEL.md) e a
[referência de configuração](CONFIG.md). Suporte ao protocolo não significa
equivalência de qualidade entre modelos, nem garante que ferramentas funcionem
com qualquer checkpoint.

## 4. Escolher a GPU

```bash
gpu validate
gpu offers
```

Esses comandos verificam configuração, capacidade e preço sem iniciar aluguel.
O recomendador também estima VRAM e taxa de decode a partir do modelo,
contexto, concorrência e orçamento.

![Dimensionamento e medição](media/sizing.svg)

A recomendação é uma estimativa. Caso você opte por aplicar sugestões com
`gpu recommend --write`, revise as alterações (incluindo possíveis opções de
quantização) antes de provisionar. O benchmark roda somente após o modelo
estar disponível e consome tempo de GPU pago.

## 5. Provisionar e abrir a sessão

Depois de revisar e aprovar a oferta e os limites:

```bash
gpu setup
gpu claude
```

O primeiro comando aluga a máquina, inicia o runtime e aguarda o modelo
responder. O segundo abre o Claude Code conectado ao modelo configurado.
O gateway local mantém rotas separadas por projeto e adapta o protocolo quando
necessário.

Para acompanhar o boot sem bloquear o terminal, a alternativa é
`gpu setup --no-wait`, seguida de `gpu eta` e `gpu wait --ready`.

Comece com uma tarefa de programação delimitada, por exemplo: revise um
módulo, proponha uma alteração e valide o resultado com a suíte de testes.
Revise as permissões do cliente e os artefatos gerados.

## 6. Observar a sessão

| Comando | Finalidade |
| --- | --- |
| `gpu status` | Estado do projeto, saúde, custo e carga de serving quando disponível |
| `gpu eta` | Etapa do boot ou estimativa de readiness |
| `gpu logs` | Logs do runtime e diagnóstico |
| `gpu dashboard` | Visão de instâncias e operações do provedor |
| `gpu benchmark` | Throughput medido do endpoint (opcional; utiliza a GPU ativa) |

Um modelo pode estar disponível sem ter desempenho adequado para seu projeto.
Avalie latência, qualidade das respostas e o comportamento de ferramentas
com tarefas conhecidas antes de adotá-lo.

## 7. Encerrar e confirmar a liberação

Saia do Claude Code, depois:

```bash
gpu destroy
gpu ls
```

O watchdog também aplica os limites de ociosidade e tempo de vida configurados.
Uma carga ativa pode manter a máquina aberta, mas não cancela os limites rígidos.
Confirme no provedor a liberação de compute e armazenamento; instâncias paradas
podem continuar cobrando disco, dependendo do provedor e da política.

## Diagnóstico

| Situação | Próxima verificação |
| --- | --- |
| Provedor não conectado | `gpu login --check` |
| Boot atrasado | `gpu eta`, logs e estado do provedor |
| Setup falhou | Consulte os logs preservados e a compatibilidade do modelo, runtime e GPU |
| Endpoint indisponível | `gpu status`, saúde do runtime e `gpu gateway status` |
| Missão longa some por ociosidade | Trabalho de fundo que não bate no endpoint parece ocioso; `gpu keepalive` segura a máquina (lease; os limites rígidos continuam valendo) |
| Ferramentas não funcionam | Confirme suporte do modelo e do cliente em um teste simples |
| Dúvida sobre cobrança | `gpu ls` e painel do provedor |

Referências: [Workflows](WORKFLOWS.md), [Configuração](CONFIG.md),
[Operações](USAGE.md), [Ciclo de vida](LIFECYCLE.md).
