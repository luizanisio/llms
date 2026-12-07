
Autor: Luiz Anísio
Fonte: https://github.com/luizanisio/llms/tree/main/src

> **Treinamento, extração, comparação e avaliação estão no pacote [`lb-ds`](https://github.com/luizanisio/lb-ds)**
> (`pip install lb-ds`). Os experimentos chamam o pacote pelas CLIs `lbds-treinar`, `lbds-predizer`,
> `lbds-extrair`, `lbds-comparar` e `lbds-avaliar`. Esta pasta guarda os coletores de dados específicos
> deste projeto e a definição do ambiente. O código anterior às separações está nas tags `pre-lbds`
> (extração, comparação e avaliação) e `pre-lbds-treino` (treinamento) deste repositório.

## Contents

### Utilities (específicos deste projeto)

| File / Module | Role |
|---|---|
| `util_ckan.py` | CKAN dataset loading and API interaction (coleta do dataset STJ / Summa) |
| `util_ckan_teste.py` | Testes do `util_ckan.py`: offline com cache sintética e de integração com dados reais (grava só em `ckan_playground/`) |

### Módulos movidos para o pacote `lb-ds`

| Antigo (`src/`) | Novo (`lbds`) | CLI |
|---|---|---|
| `util.py`, `util_print.py`, `util_menu_opcoes.py`, `util_pandas.py`, `util_graficos.py`, `util_sysinfo.py` | `lbds.core.util`, `.print_utils`, `.menu`, `.pandas_utils`, `.graficos`, `.sysinfo` | — |
| `util_vllm_batch.py`, `util_vllm_batch_view.py` | `lbds.extracao.batch`, `lbds.extracao.batch_view` | `lbds-extrair` |
| `util_openai.py` | `lbds.extracao.clientes_api` | — |
| `treinar_vllm_inference.py` | `lbds.extracao.vllm_inference` | — |
| `treinar_revisar_saidas.py` | `lbds.extracao.revisar_saidas` | `lbds-extrair --revisar` |
| `comparar_extracoes.py` (+ `_util`, `_graficos`, `_baycomp`, `_exemplo`) | `lbds.comparacao.pipeline` (+ `dataset`, `graficos`, `baycomp_runner`, `templates`) | `lbds-comparar` |
| `util_json*.py` | `lbds.comparacao.json_analise`, `json_carga`, `json_dados`, `json_divisoes`, `json_exemplos`, `json_graficos`, `json_relatorio` | — |
| `util_bertscore.py`, `util_sbert.py` | `lbds.comparacao.bertscore`, `lbds.comparacao.sbert` | — |
| `util_analise_estatistica.py`, `util_est_bayesiana.py` | `lbds.comparacao.estatistica`, `lbds.comparacao.bayesiana` | — |
| `realizar_avaliacoes.py`, `realizar_avaliacoes_graficos.py` | `lbds.avaliacao.pipeline`, `lbds.avaliacao.graficos` | `lbds-avaliar` |
| `treinar.py` | `lbds.treinamento.trainer` (motor `LLMsTrainer`) e `lbds.treinamento.cli` | `lbds-treinar` |
| `treinar_avaliar.py`, `treinar_realizar_predicoes.py`, `treinar_export.py` | `lbds.treinamento.avaliar`, `.predicoes`, `.export` | `lbds-predizer` |
| `treinar_util.py`, `treinar_dataset.py`, `treinar_pipeline.py`, `treinar_fusao.py` | `lbds.treinamento.config`, `.dataset`, `.pipeline`, `.fusao` | — |
| `treinar_actions.py`, `treinar_datasets_relatorio.py`, `treinar_dicas.py`, `treinar_historico.py`, `treinar_report.py` | `lbds.treinamento.actions`, `.datasets_relatorio`, `.dicas`, `.historico`, `.report` | — |
| `treinar_graficos.py`, `treinar_monitor.py`, `treinar_logging.py` | `lbds.treinamento.graficos`, `.monitor`, `.logging` | — |
| `treinar_model_loader.py`, `treinar_chat_templates.py`, `treinar_to_ollama.py` | `lbds.treinamento.model_loader`, `.chat_templates`, `.to_ollama` | — |
| `treinar_consolidar_graficos.py` | `lbds.treinamento.consolidar_graficos` | `lbds-treinar --consolidar-graficos` |
| `util_tiktoken.py` | `lbds.treinamento.tiktoken_utils` | — |
| `teste_ambiente.py` | `lbds.ambiente` (perfil de treino) | `lbds-ambiente --extras treino` |

Removidos: `util_bertscore_service.py` (sem uso) e `util/get_git.py` (substituído por `pip install lb-ds`).
`util_prompt.py` foi movido para `src2/`.

### Componentes Secundários (`src2/`)

Scripts auxiliares e de experimentação fora do pipeline principal (jobs de ambiente do cluster,
experimentos com Unsloth, notebooks didáticos, protótipos). Veja [`src2/README.md`](../src2/README.md).

Os testes das utilidades de treino, comparação e avaliação estão em `lb-ds/tests/`.

### Documentation

| File | Description |
|---|---|
| `util_ckan.md` | Documentation for the CKAN data handling utilities |
| [`ckan_playground/README.md`](ckan_playground/README.md) | Tutorial do `util_ckan.py` com YAMLs prontos, do dataset de um processo à reconstrução do dataset do summa-experimento |
| [`ckan_playground/01_reconstrucao_summa.ipynb`](ckan_playground/01_reconstrucao_summa.ipynb) | Notebook que reconstrói o dataset do summa-experimento a partir das listas de documentos versionadas |
| [`ckan_playground/02_exploracao_filtros.ipynb`](ckan_playground/02_exploracao_filtros.ipynb) | Notebook com os filtros do `util_ckan.py`, espelhos de acórdão e exploração do dataset do summa |
| [`README_lb-ds.md`](README_lb-ds.md) | Uso do pacote `lb-ds` neste projeto, correspondência dos comandos antigos e verificações das separações |

Documentação do treinamento (antigos `treinar.md`, `treinar_unfreeze_fusao.md` e
`treinar_readme_ollama.md`) e de extração, comparação e avaliação:
[`lb-ds/docs`](https://github.com/luizanisio/lb-ds/tree/main/docs) (`treinamento.md`,
`treinamento_unfreeze_fusao.md`, `treinamento_ollama.md`, ...).

### Requirements

| File | Description |
|---|---|
| `requirements.txt` | Python dependencies (training stack + `lb-ds` sem extras) |
| `requirements_sem_versao.txt` | Same packages without pinned versions (see `experimentos/README.md`) |
| `requirements_mini.txt` | Minimal set without the training stack (torch/transformers), for API-based extraction and comparison |

## Important

- O arquivo `.env` fica na **raiz** do projeto (`llms/.env`); use `llms/.env_template` como modelo.
  Ele é encontrado pelas CLIs `lbds-*` (inclusive o treino) por busca ascendente a partir da pasta
  do YAML e do diretório atual. Os valores do `.env` sobrescrevem variáveis já exportadas no ambiente.

# Notas sobre o treinamento (`lbds-treinar`)

As seções abaixo resumem cuidados práticos do treino. A documentação completa está em
[`docs/treinamento.md`](https://github.com/luizanisio/lb-ds/blob/main/docs/treinamento.md) do lb-ds.

## Liger Kernel e Múltiplas GPUs (Device Map Auto)

O framework de treinamento possui integração nativa e flexível com o **Liger Kernel** para reduzir consideravelmente o consumo de VRAM através de fusão de operações (Fused RoPE, Fused RMSNorm, Fused Cross Entropy). 

No entanto, o Liger Kernel possui limitações inerentes de *device mismatch* na `CrossEntropyLoss` quando os parâmetros e os dados de entrada são divididos entre múltiplas GPUs (ex: `device_map="auto"`). Além disso, a ausência do *Flash Attention 2* pode gerar erros numéricos (`NaN`) ao computar o loss durante a validação caso a Cross Entropy do Liger esteja habilitada.

#### Comportamento Automático do Model Loader

Para tornar a experiência fluida sem perda de recursos, a ferramenta adota as seguintes **medidas de segurança automáticas**:

1. Se `liger_kernel: true` for configurado e o framework detectar o uso de múltiplas GPUs (via `device_map="auto"`), ele **desligará a Fused Cross Entropy do Liger automaticamente**.
2. O mesmo comportamento de fallback se aplica caso o `flash_attention_2` esteja **desativado**.

**Impacto Prático:**
- Isso permite que você divida os tensores do modelo em 2 ou mais GPUs sem travar o treinamento com RuntimeError!
- Você **continua se beneficiando da economia de VRAM** trazida pelo Fused RMSNorm, Fused SwiGLU e Fused RoPE do Liger Kernel nas camadas internas do Transformer.
- O treinamento e o cálculo de loss na validação (`eval_loss`) ocorrerão corretamente, pois o framework retornará o controle da perda para o HuggingFace usando a `CrossEntropyLoss` padrão e propagando os tensores no ambiente Multi-GPU da forma esperada.

## Full Finetuning vs LoRA: Evitando Explosão de Loss (NaN/Inf)

O framework suporta tanto treinamento via adaptadores quantizados (QLoRA) quanto atualização total dos pesos (Full Finetuning). No entanto, o Full Finetuning de grandes LLMs (como Qwen 1.5B/7B) em sequências longas exige configuração cuidadosa para evitar instabilidade numérica e colapso de perda (Loss `NaN` ou Infinito).

#### Dicas Críticas para Full Finetuning:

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
# 4. Pacote lb-ds (treinamento, extração, comparação e avaliação): já vem do PyPI pelo requirements.txt.
#    Opcional, para desenvolvimento local com o repositório irmão (DEPOIS dos requirements):
pip install -e ../lb-ds
# 5. Verifica o ambiente (pacotes, GPU, SDPA e variáveis do treino)
lbds-ambiente --extras treino
```
