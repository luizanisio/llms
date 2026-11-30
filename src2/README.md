# `src2/` — scripts auxiliares e de experimentação

Esta pasta reúne código **fora do pipeline principal**: protótipos, scripts de depuração,
utilitários de ambiente para o cluster, experimentos com o Unsloth e notebooks didáticos de fine-tuning. Nada aqui é necessário para
replicar os experimentos de `experimentos/`. O pipeline de treinamento, predição e avaliação está
em [`src/`](../src/README.md).

> ⚠️ Estes scripts não são mantidos junto com o pipeline principal. Vários dependem do
> **Unsloth**, que não faz parte do ambiente de `src/requirements.txt`. Instale-o à parte
> (`pip install unsloth`), de preferência num env separado, porque ele costuma exigir versões
> próprias de `torch`, `transformers` e `trl`.

## Ambiente e cluster

| Arquivo | O que faz |
|---|---|
| `_job_cuda_teste.sh` | Job Slurm que roda o `lbds-ambiente --extras treino` num nó com GPU, para conferir o ambiente do cluster. |
| `_job_cuda_flash.sh` | Job Slurm que reinstala o PyTorch (`cu128`) e o `src/requirements.txt`, compila o `flash-attn` para H100 (`TORCH_CUDA_ARCH_LIST="9.0"`) e roda o `lbds-ambiente --extras treino`. |
| `inst_deps_treina.py` | Instalador de dependências pensado para o Google Colab (inclui o Unsloth). |

Os dois jobs usam os caminhos, o env conda e o e-mail de notificação do cluster da PUCPR. Ajuste as
linhas `#SBATCH`, o `conda activate` e os caminhos antes de usar em outro cluster.

## Experimentos com Unsloth

Requerem `pip install unsloth`.

| Arquivo | O que faz |
|---|---|
| `treinar_gemma3.py` | Fine-tuning de Gemma-3 com Unsloth + TRL `SFTTrainer`, configurado por YAML. Se o YAML informado não existir, cria um modelo de configuração e encerra (`python treinar_gemma3.py CONFIG.yaml [--gpu 1]`). |
| `exportar_gguf.py` | Exporta um modelo (merged ou LoRA) para GGUF com o Unsloth (`python exportar_gguf.py <modelo_dir> --quantization q4_k_m`). Para o caminho sem Unsloth (HF safetensors → `llama.cpp` → Ollama), veja o [`docs/treinamento_ollama.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/treinamento_ollama.md) do lb-ds. |
| `util_prompt.py` | Classes `Prompt` e `UtilLLM` para carregar modelos locais (Gemma, Qwen, DeepSeek, Llama…) e gerar respostas, via Transformers ou Unsloth. |
| `generate.py` | Chat interativo no terminal usando `util_prompt.py` (`python generate.py gemma-3-4b-it [unsloth]`). Lê o `HF_TOKEN` do `.env`. |
| `teste_cuda.py` | Mostra as versões de PyTorch, Transformers e Unsloth e se a CUDA está disponível. |
| `debug_dataset_format.py`, `debug_template.py` | Aplicam o chat template do Unsloth a uma conversa de exemplo e imprimem o texto formatado, para inspecionar a tokenização. |

## Notebooks de experimentação (`notebooks/`)

Notebooks didáticos e independentes: fazem um fine-tuning simples célula a célula, sem usar o código
de `src/`. Os dois baixam do GitHub o mesmo dataset de perguntas e respostas sobre o PUIL
([`notebooks/puil_treinamento.txt`](notebooks/puil_treinamento.txt)) e comparam as respostas do modelo
antes e depois do treino. Para rodar o pipeline real do projeto no Colab, use o notebook do
[mini experimento PUIL](../experimentos/puil-mini-experimento/README_MINI_EXPERIMENTO.md).

| Notebook | O que faz | Colab |
|---|---|---|
| [`Passo_a_Passo_LLM_Fine_Tuning_2025.ipynb`](notebooks/Passo_a_Passo_LLM_Fine_Tuning_2025.ipynb) | Fine-tuning LoRA com HF Transformers + PEFT: escolha do modelo, chat template, treino com `Trainer` e testes antes e depois. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main/src2/notebooks/Passo_a_Passo_LLM_Fine_Tuning_2025.ipynb) |
| [`Passo_a_Passo_Unsloth_LLM_Fine_Tuning_2025.ipynb`](notebooks/Passo_a_Passo_Unsloth_LLM_Fine_Tuning_2025.ipynb) | O mesmo roteiro com Unsloth, que reduz o uso de memória e permite treinar em GPUs menores. A primeira célula instala o Unsloth. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main/src2/notebooks/Passo_a_Passo_Unsloth_LLM_Fine_Tuning_2025.ipynb) |

## Outros

| Arquivo | O que faz |
|---|---|
| `util_agentes.py` | Protótipo de orquestração de agentes com base de conhecimento (`<BASE_CONHECIMENTO>`), serviços e tarefa (`<TAREFA>`), com recuperação por TF-IDF (`scikit-learn`, opcional). Diagrama das classes em [`util_agentes-diagramas.md`](util_agentes-diagramas.md). |
| `util_ckan_teste.py` | Testes unitários (`unittest`) de [`src/util_ckan.py`](../src/util_ckan.py): filtros do `UtilCkan` e obtenção de íntegras pelo `UtilCkanIntegra`. Precisa dos dados do CKAN baixados (ver [`src/util_ckan.md`](../src/util_ckan.md)). Roda de qualquer pasta: `python src2/util_ckan_teste.py`. |
| `dummy_input.csv` | Exemplo mínimo de arquivo de divisão por dificuldade (`id`, `dificuldade`, `soma_pontuacoes`). |
