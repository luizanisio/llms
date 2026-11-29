
Autor: Luiz Anísio
Fonte: https://github.com/luizanisio/llms/tree/main/src

> **Extração, comparação e avaliação foram separadas no pacote [`lb-ds`](https://github.com/luizanisio/lb-ds)**
> (`pip install lb-ds`). Esta pasta contém o pipeline de **treinamento**; os experimentos
> chamam o pacote pelas CLIs `lbds-extrair`, `lbds-comparar` e `lbds-avaliar`.
> O código anterior à separação está na tag `pre-lbds` deste repositório.

## Contents

### Utilities (específicos deste projeto)

| File / Module | Role |
|---|---|
| `util_tiktoken.py` | Token counting via tiktoken for cost estimation (training reports) |
| `util_ckan.py` | CKAN dataset loading and API interaction (coleta do dataset STJ / Summa) |

### Módulos movidos para o pacote `lb-ds`

| Antigo (`src/`) | Novo (`lbds`) | CLI |
|---|---|---|
| `util.py`, `util_print.py`, `util_menu_opcoes.py`, `util_pandas.py`, `util_graficos.py`, `util_sysinfo.py` | `lbds.core.util`, `.print_utils`, `.menu`, `.pandas_utils`, `.graficos`, `.sysinfo` | — |
| `util_vllm_batch.py`, `util_vllm_batch_view.py` | `lbds.extracao.batch`, `lbds.extracao.batch_view` | `lbds-extrair` |
| `util_openai.py` | `lbds.extracao.clientes_api` | — |
| `treinar_vllm_inference.py` | `lbds.extracao.vllm_inference` | — |
| `comparar_extracoes.py` (+ `_util`, `_graficos`, `_baycomp`, `_exemplo`) | `lbds.comparacao.pipeline` (+ `dataset`, `graficos`, `baycomp_runner`, `templates`) | `lbds-comparar` |
| `util_json*.py` | `lbds.comparacao.json_analise`, `json_carga`, `json_dados`, `json_divisoes`, `json_exemplos`, `json_graficos`, `json_relatorio` | — |
| `util_bertscore.py`, `util_sbert.py` | `lbds.comparacao.bertscore`, `lbds.comparacao.sbert` | — |
| `util_analise_estatistica.py`, `util_est_bayesiana.py` | `lbds.comparacao.estatistica`, `lbds.comparacao.bayesiana` | — |
| `realizar_avaliacoes.py`, `realizar_avaliacoes_graficos.py` | `lbds.avaliacao.pipeline`, `lbds.avaliacao.graficos` | `lbds-avaliar` |

Removidos: `util_bertscore_service.py` (sem uso) e `util/get_git.py` (substituído por `pip install lb-ds`).
`util_prompt.py` foi movido para `src2/`.

### Training Pipeline (Unsloth / HF / vLLM)

| File / Module | Role |
|---|---|
| `treinar_unsloth.py` | Main fine-tuning class (`LLMsTrainer`) using Unsloth + QLoRA/full |
| `treinar_unsloth_actions.py` | CLI action dispatcher (`--info`, `--stats`, `--treinar`, `--reset`, etc.) |
| `treinar_unsloth_pipeline.py` | Curriculum learning pipeline with unified state/metrics tracking |
| `treinar_unsloth_util.py` | YAML config loader/validator (`YamlTreinamento`) and folder-based dataset loader |
| `treinar_unsloth_dataset.py` | Dataset loading, validation, and preparation for curriculum-based training |
| `treinar_unsloth_datasets_relatorio.py` | Dataset inspection and statistical report generator |
| `treinar_unsloth_chat.py` | Chat template manager (template selection, dataset formatting, train-on-responses-only) |
| `treinar_unsloth_export.py` | Export and inference engine — predict (HF/vLLM/Unsloth), interactive inference, LoRA merge |
| `treinar_unsloth_fusao.py` | Weights fusion utilities (merge checkpoints and progressive unfreezing boundaries) |
| `treinar_unsloth_avaliar.py` | Evaluation and statistics for trained models |
| `treinar_unsloth_graficos.py` | Chart generation for training metrics (loss curves, token-distribution boxplots) |
| `treinar_unsloth_report.py` | Markdown report generator for training runs |
| `treinar_unsloth_historico.py` | Training history manager — versioned YAML snapshots, event log files |
| `treinar_unsloth_logging.py` | Centralized logging configuration (levels, timestamps, file + console output) |
| `treinar_unsloth_monitor.py` | Resource monitor — continuous RAM/GPU tracking during predictions |
| `treinar_unsloth_dicas.py` | Inline documentation hints injected into YAML configuration files |
| `treinar_model_loader.py` | Model loading via HF Transformers + PEFT (base & LoRA), 4-bit/8-bit quantization. |
| `treinar_chat_templates.py` | Native HF chat-template module — auto-detects template by model family |
| `treinar_realizar_predicoes.py` | Prediction and interactive inference classes for LLM models (HF, vLLM via `lbds.extracao.vllm_inference`, Unsloth, Ollama) |
| `treinar_to_ollama.py` | Ollama Modelfile generator for importing merged HF models into Ollama |

### Componentes Secundários (`src2/`)

| File / Module | Role |
|---|---|
| `util_agentes.py` | Agent orchestration helpers (planning, memory, directed review) |
| `util_prompt.py` | Legacy local HF/Unsloth prompt helper (`Prompt`, `UtilLLM`) used by `generate.py` / `teste_cuda.py` |
| `util_ckan_teste.py` | Test scripts for CKAN dataset fetching |
| `teste_ambiente.py`, `teste_cuda.py` | Environment and CUDA checks |
| `treinar_gemma3.py` | Gemma-3 specific fine-tuning configuration |
| `exportar_gguf.py` | GGUF export utility using Unsloth for quantized conversion |
| `inst_deps_treina.py` | Automated dependency installer for training (Colab-aware) |
| `generate.py` | Entry point for running single-prompt and JAMEX pipelines |
| `debug_dataset_format.py` | Debug script — simulates dataset loading and chat-template formatting |
| `debug_template.py` | Debug script — applies chat template to inspect formatted conversation output |

Os testes das utilidades de comparação/avaliação migraram para `lb-ds/tests/`.

### Documentation

| File | Description |
|---|---|
| `treinar_unsloth.md` | Full documentation for the training package (Gemma-3, Deepseek, Llama, Qwen fine-tuning via YAML) |
| `treinar_unsloth_unfreeze_fusao.md` | Progressive unfreezing and fusion documentation |
| `treinar_readme_ollama.md` | Step-by-step guide to export a model to HF safetensors, convert to GGUF, and import into Ollama |
| `util_ckan.md` | Documentation for the CKAN data handling utilities |

Documentação de extração, comparação e avaliação (incluindo as regras de comparação de campos
vazios): [`lb-ds/docs`](https://github.com/luizanisio/lb-ds/tree/main/docs).

### Requirements

| File | Description |
|---|---|
| `requirements.txt` | Python dependencies (training stack + `lb-ds` sem extras) |
| `requirements-unsloth.txt` | Python dependencies specific to the Unsloth training pipeline |

## Important

- O arquivo `.env` fica na **raiz** do projeto (`llms/.env`); use `llms/.env_template` como modelo.
  Ele é encontrado por busca ascendente a partir da pasta do YAML e do diretório atual, tanto pelo
  treino quanto pelas CLIs `lbds-*`. Os valores do `.env` sobrescrevem variáveis já exportadas no ambiente.

# Liger Kernel e Múltiplas GPUs (Device Map Auto)

O framework de treinamento possui integração nativa e flexível com o **Liger Kernel** para reduzir consideravelmente o consumo de VRAM através de fusão de operações (Fused RoPE, Fused RMSNorm, Fused Cross Entropy). 

No entanto, o Liger Kernel possui limitações inerentes de *device mismatch* na `CrossEntropyLoss` quando os parâmetros e os dados de entrada são divididos entre múltiplas GPUs (ex: `device_map="auto"`). Além disso, a ausência do *Flash Attention 2* pode gerar erros numéricos (`NaN`) ao computar o loss durante a validação caso a Cross Entropy do Liger esteja habilitada.

### Comportamento Automático do Model Loader

Para tornar a experiência fluida sem perda de recursos, a ferramenta adota as seguintes **medidas de segurança automáticas**:

1. Se `liger_kernel: true` for configurado e o framework detectar o uso de múltiplas GPUs (via `device_map="auto"`), ele **desligará a Fused Cross Entropy do Liger automaticamente**.
2. O mesmo comportamento de fallback se aplica caso o `flash_attention_2` esteja **desativado**.

**Impacto Prático:**
- Isso permite que você divida os tensores do modelo em 2 ou mais GPUs sem travar o treinamento com RuntimeError!
- Você **continua se beneficiando da economia de VRAM** trazida pelo Fused RMSNorm, Fused SwiGLU e Fused RoPE do Liger Kernel nas camadas internas do Transformer.
- O treinamento e o cálculo de loss na validação (`eval_loss`) ocorrerão corretamente, pois o framework retornará o controle da perda para o HuggingFace usando a `CrossEntropyLoss` padrão e propagando os tensores no ambiente Multi-GPU da forma esperada.

# Full Finetuning vs LoRA: Evitando Explosão de Loss (NaN/Inf)

O framework suporta tanto treinamento via adaptadores quantizados (QLoRA) quanto atualização total dos pesos (Full Finetuning). No entanto, o Full Finetuning de grandes LLMs (como Qwen 1.5B/7B) em sequências longas exige configuração cuidadosa para evitar instabilidade numérica e colapso de perda (Loss `NaN` ou Infinito).

### Dicas Críticas para Full Finetuning:

1. **Precisão Nativa e o Parâmetro `nbits`**:
   Full Finetuning exige que os pesos do modelo sejam totalmente atualizáveis, ou seja, não podem estar em matrizes quantizadas (4-bits ou 8-bits). 
   - **Automação do Framework**: Ao configurar uma divisão do currículo com `tipo: "full"`, o framework **automaticamente força `nbits=16`**, descarrega o modelo quantizado da memória e recarrega a rede em **`torch.bfloat16`** nativo para aquela etapa. Portanto, não é necessário fixar `nbits: 16` globalmente no YAML se for usar um currículo com divisões.
   - **Importância do bfloat16**: Essa precisão de 16-bits é essencial. Antes, tentar misturar pesos em `float32` com o otimizador `adamw_8bit` causava overflow nos tensores e explodia o loss imediatamente em sequências longas.
2. **Ajuste o Learning Rate drasticamente para baixo**:
   Enquanto o LoRA funciona perfeitamente com `learning_rate: 0.0002` (2e-4), aplicar essa mesma taxa a 100% dos parâmetros da rede (Full FT) é o erro mais comum. As correções dos gradientes se tornam tão grandes que corrompem o modelo em um único passo.
   - **Para Full Finetuning:** Sempre utilize algo entre **`5e-6`** e **`1e-5`**. Se o seu YAML tiver partições/divisões do tipo `full`, defina a taxa local `learning_rate: 5e-06` nelas.
3. **Clipagem de Gradiente (`max_grad_norm`)**:
   Caso continue observando pequenos espasmos no loss durante o Full FT, você pode configurar o clipe global de gradiente no YAML na chave de treinamento:
   ```yaml
   treinamento:
     max_grad_norm: 1
   ```
   Isso limitará o tamanho máximo do passo de atualização, salvando o modelo de divergências catastróficas.


## Instalação rápida do ambiente
> Mais detalhes em experimentos/README.md

```bash
# 1. Cria e ativa o ambiente
conda create -n luizbat02 python=3.12.11 -y
conda activate luizbat02
# 2. Força a âncora do PyTorch no CUDA 12.8 (o vllm==0.18.1 exige torch==2.10.0)
pip install "torch==2.10.0" torchvision --index-url https://download.pytorch.org/whl/cu128
pip install vllm==0.18.1 triton==3.6.0
# 3. Instala todo o resto (a partir da raiz llms/)
TMPDIR=/var/tmp pip install -r ./src/requirements.txt
# 4. Pacote lb-ds (extração, comparação e avaliação): já vem do PyPI pelo requirements.txt.
#    Opcional, para desenvolvimento local com o repositório irmão (DEPOIS dos requirements):
pip install -e ../lb-ds

```