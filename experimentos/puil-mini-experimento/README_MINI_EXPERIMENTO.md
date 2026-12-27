# Puil Mini Experimento

Este diretório contém os scripts e configurações para um mini experimento rápido com modelos locais treinados ou base (como o Qwen2.5) para analisar extrações e respostas abertas no contexto jurídico (Classe Processual PUIL).

Esse projeto é muito simples e tem como objetivo principal **testar o ambiente e validar a corretude dos códigos de treinamento, extração e comparação**. Usa o `Qwen2.5-0.5B-Instruct` com uma janela de contexto de apenas 256 tokens e roda inteiro numa GPU de 12 GB como a RTX 3060.

## ☁️ Rodar no Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main/experimentos/puil-mini-experimento/puil_mini_colab.ipynb)

O notebook [`puil_mini_colab.ipynb`](puil_mini_colab.ipynb) executa os passos abaixo de ponta a ponta,
com os mesmos YAMLs desta pasta:

- clona o repositório e instala as versões fixadas do projeto;
- baixa o modelo base;
- treina os quatro testes;
- extrai as respostas com vLLM;
- compara as respostas com o gabarito;
- mostra os resultados e gera um `.zip` para download.

Requer GPU **L4 ou A100**; a T4 não tem bfloat16. O campo `VERSAO` do formulário escolhe a branch ou a
tag a clonar. O mesmo notebook roda fora do Colab, num ambiente já preparado conforme
[experimentos/README.md](../README.md): ele usa o repositório local e pula a instalação.

---

## 🚀 Roteiro de Replicação (Passo a Passo)

### 1. Configuração do Ambiente
> ⚠️ **Antes de começar:** Certifique-se de ter configurado o ambiente Python e as bibliotecas (PyTorch, vLLM, Flash-Attention, etc.).  
👉 **Leia as instruções completas no arquivo central: [experimentos/README.md](../README.md)**

**Modelo base.** Os YAMLs procuram o `Qwen2.5-0.5B-Instruct` em cada pasta de `misc.pastas_modelos`,
na ordem, e usam a primeira que contém o modelo. A última opção é `llms/_models/`. Para baixá-lo
ali (a partir da raiz `llms/`, ~1 GB):
```bash
python _models/baixar.py --modelo Qwen/Qwen2.5-0.5B-Instruct --pasta _models
```
Para testar o modelo antes de começar (os scripts pedem para escolher um dos modelos da pasta):
```bash
python _models/testar.py        # com Transformers, usado no treino
python _models/testar_vllm.py   # com vLLM, usado na extração
```

### 2. Preparação do Dataset
Diferente de experimentos maiores, os dados do PUIL já vêm pré-processados e encontram-se prontos na pasta `dados/` (ex: `entrada_puil.csv` e `prompt_puil.txt`). Não há necessidade de executar nenhum script complexo de pré-processamento para iniciar os testes.

### 3. Extração de Dados com Modelos Base (Baseline)
Embora os arquivos atuais foquem na extração após o treinamento, uma extração baseline (usando o modelo base original em zero-shot) pode ser facilmente realizada. Para isso, crie um YAML similar aos outros de extração (como o da etapa 05), apenas removendo o caminho do adaptador LoRA.
*Nota: Como o objetivo deste mini-experimento é validar a pipeline de execução dos códigos, a etapa de baseline pode ser pulada sem prejuízos técnicos se o seu foco for apenas checar o fluxo de fine-tuning.*

### 4. Treinamento
São quatro testes, cada um exercitando uma parte da máquina de estados do treino. O nome
`puil_<teste>` se repete nas três etapas: na pasta de saída do 04, no `.parquet` do 05 e no rótulo
do 06. O cabeçalho de cada `04_treinar_puil_<teste>.yaml` traz as etapas efetivas e os valores de
referência.

| Teste (`04_treinar_puil_…`) | Análogo ao protocolo | O que valida | eval_loss (best) de referência |
| :-- | :-- | :-- | :-- |
| `full` | **c** (Full FT direto) | Full FT 16b, fallback SDPA, salvamento do modelo completo | 3.568324 |
| `lora` | **b** (QLoRA direto, r=8) | LoRA 4b (NF4), atenção eager, salvamento do adaptador | 2.905559 |
| `lora_full` | **d5** (Full → LoRA, 3 etapas) | Recarga com troca de quantização 4↔16 bits, continuação do adaptador, troca de divisão, merge LoRA→base | 3.851118 |
| `lora_etapas` | **d21** (fundido, em 4 bits) | Modo fusão: 7 etapas num único `trainer.train()`, filtro por faixa de ID, melhor checkpoint global | 3.778387 |

Referência: RTX 3060 12 GB, `src/requirements.txt` (TRL 1.7.0), 30/11/2026. Os testes só
verificam o mecanismo. As etapas usam faixas de ID ou 50% dos dados, não níveis de dificuldade,
então os números não dizem nada sobre o efeito do currículo.

Para rodar (dentro desta pasta):
```bash
lbds-treinar --treinar 04_treinar_puil_full.yaml          # inicia ou continua
lbds-treinar --treinar 04_treinar_puil_full.yaml --reset  # apaga o treino anterior e treina do zero
```
O `treinar.sh` roda os três treinos principais em sequência. O `job_treinar_puil.sh` é a versão
para Slurm (`sbatch`) e usa os caminhos do cluster da PUCPR; ajuste-os antes de usar.

> **VRAM:** na RTX 3060, o pico de memória reservada é de ~4,5 GB no `full`, ~4,7 GB no `lora_full`
> e abaixo de 3 GB nos testes só com LoRA. Os YAMLs usam `loss_type: nll` em vez do `chunked_nll`
> (padrão do TRL ≥ 1.7), que gasta mais VRAM com contexto curto. A escolha vem de quando o mini
> experimento usava o Qwen2.5-1.5B, cujo Full FT estourava os 12 GB com o `chunked_nll`.

### 5. Extração de Dados com Modelos Treinados
Após o treino, use o motor de inferência (vLLM em batch) para extrair as respostas utilizando os novos pesos treinados. O processamento em lote é invocado através das configurações da etapa 05.
```bash
lbds-extrair --config 05_extracao_treino_puil_full.yaml
lbds-extrair --config 05_extracao_treino_puil_lora.yaml
lbds-extrair --config 05_extracao_treino_puil_lora_full.yaml
lbds-extrair --config 05_extracao_treino_puil_lora_etapas.yaml
```
Os arquivos gerados (`.parquet`) contendo as predições do modelo serão salvos na pasta `saidas/`.
A extração retoma de onde parou e pula os itens já extraídos. Depois de retreinar, apague ou
renomeie o `.parquet` correspondente para extrair de novo.

*Dica rápida:* Não é necessário colocar caminhos absolutos nas configurações. O experimento pode aproveitar a chave `misc.pastas_modelos_treinados` nos arquivos `.yaml` para buscar dinamicamente as saídas na sua rede local ou máquina!

### 6. Geração das Comparações dos Resultados
Por último, para validar se a lógica de pontuação está operando bem, use o arquivo `06_comparar_treinos.yaml` para comparar os resultados gerados nos arquivos `.parquet` com o gabarito (coluna `completion` de `dados/saida_puil.csv`). As 100 perguntas incluem as de treino: o resultado valida o pipeline, não mede generalização.
```bash
lbds-comparar --config 06_comparar_treinos.yaml
```

---

## 🛠️ Comparação de Saídas de Texto Livre (Não-JSON)

Se o modelo foi treinado para gerar um texto livre em vez de um JSON estruturado (como é o caso desse mini experimento), a engine de avaliação vai converter a saída de texto puro em um JSON padronizado no formato `{"resposta": <texto puro>}`, permitindo o uso do pacote de comparação. 

Para habilitar isso, certifique-se de configurar a flag `saida_json: false` no YAML da comparação (`06_comparar_treinos.yaml`), por exemplo:

```yaml
configuracao_comparacao:
  campos_parquet:
    saida_json: false
  campos:
    bertscore:
      - "(global)"
```

**Como funciona internamente?**
- Ao ativar `saida_json: false`, o motor de extração lê os arquivos de resultados dos modelos e injeta todo o conteúdo bruto dentro de uma chave virtual chamada `"resposta"`.
- A engine usará esse conteúdo íntegro para calcular as métricas agregadas sob a diretiva de campo `(global)`, como a similaridade semântica (BERTScore, SBERT) e métricas lexicais (ROUGE), ignorando eventuais falhas comuns de parsing de JSON.