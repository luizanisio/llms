# LLMs 2025-2027

Este repositório contém pacotes e utilitários para treinamento, avaliação, uso e comparação de Large Language Models (LLMs), com foco inicial na família Gemma, Qwen, Deepseek e Llama.
- o repositório está armazenando códigos usados no meu mestrado em informática, na área de inteligência artificial, e está sendo atualizado constantemente, então pode não refletir as versões atuais em alguns momentos.
- ao final do experimento, uma tag será gerada para congelar o código que vai refletir fielmente o que foi utilizado na pesquisa.
- os exemplos para uso em notebooks na nuvem são simples, o iteal é baixar o projeto em um env específico e fazer os experimentos no computador.

## 📄 Trabalhos relacionados

- **SAC 2027** — *Decomposing the Curriculum Effect in LLM Fine-Tuning: A Controlled Study of Progressive Strategies Across Domains and Languages* (42nd ACM/SIGAPP Symposium on Applied Computing, no prelo). Pacote de replicação congelado, com configurações, resultados agregados e figuras dos 28 protocolos de fine-tuning progressivo nos três cenários (acórdãos do STJ, PubMed 20k RCT e SemClinBr): [curriculum-effect-sac2027](https://github.com/luizanisio/curriculum-effect-sac2027).
- **PROPOR 2026** — *Agent Orchestration - LLM for Legal Metadata Extraction: A Comparative Analysis of Efficiency and Precision* (17th International Conference on Computational Processing of Portuguese, ACL Anthology). Pipeline multiagente JAMEX para extração de metadados de acórdãos do STJ, com o baseline de prompt único, o preparo dos dados e a avaliação: [agent-orchestration-2026](https://github.com/luizanisio/agent-orchestration-2026).

## 📁 Estrutura do Projeto

O código de treinamento, extração, comparação e avaliação está no pacote [`lb-ds`](https://github.com/luizanisio/lb-ds), usado pelas CLIs abaixo. Este repositório guarda os experimentos: YAMLs, preparo dos corpora, scripts de análise e resultados.

- **Treinamento (`lbds-treinar`)**: Realiza fine-tuning de modelos com HuggingFace Transformers + PEFT + TRL, configurado por arquivos YAML. Suporta Curriculum Learning (múltiplas etapas com metas customizadas de Loss ou Épocas), LoRA/QLoRA, Full Fine-Tuning, descongelamento progressivo e checkpoints automáticos. 👉 **[Ler Documentação Completa](https://github.com/luizanisio/lb-ds/blob/main/docs/treinamento.md)**.
- **Predição e estatísticas do treino (`lbds-predizer`)**: Gera estatísticas de tokens, informações do treino, predições com HuggingFace Transformers, vLLM ou Ollama e o merge LoRA + base. 👉 **[Ler Documentação Completa](https://github.com/luizanisio/lb-ds/blob/main/docs/treinamento.md)**.
- **Extração, Comparação e Avaliação**: extração em lote (`lbds-extrair`), comparação de extrações contra um gabarito com ROUGE, BERTScore, SBERT e Levenshtein, estatística frequentista e bayesiana e geração de divisões de treino por dificuldade (`lbds-comparar`), e validação de juízes LLM contra avaliadores humanos (`lbds-avaliar`).
- **Código anterior às separações**: tags `pre-lbds` (extração, comparação e avaliação) e `pre-lbds-treino` (treinamento, `src/treinar*.py`). Correspondência dos comandos antigos em [`src/README_lb-ds.md`](./src/README_lb-ds.md).
- **`src/`**: coletor do Portal de Dados Abertos do STJ (`util_ckan.py`) e definição do ambiente (`requirements*.txt`). 👉 **[Ver `src/README.md`](./src/README.md)**.
- **Scripts auxiliares e de experimentação (`src2/`)**: jobs de verificação do ambiente no cluster, experimentos com Unsloth, notebooks didáticos de fine-tuning e protótipos, fora do pipeline principal. 👉 **[Ver `src2/README.md`](./src2/README.md)**.

## 🚀 Guias e Planejamentos (Para Pesquisadores e Desenvolvedores)

- 📝 **[Limitações conhecidas e roadmap](https://github.com/luizanisio/lb-ds/blob/main/docs/treinamento.md)**: as seções *Limitações Técnicas Operacionais Conhecidas* e *Próximas Funcionalidades / Roadmap* de `docs/treinamento.md` (lb-ds) descrevem como estender o código, os comportamentos anormais conhecidos dos motores integrados (e.g. exceções em Tensor Parallelism Multi-GPU com vLLM) e os próximos desenvolvimentos pretendidos.
- 🔬 **[Replicação dos experimentos](./experimentos/README.md)**: ambiente, passo a passo e desenho dos protocolos.

---

## 🧪 Experimente no Colab

### Mini experimento PUIL (GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main/experimentos/puil-mini-experimento/puil_mini_colab.ipynb)

O notebook clona este repositório e roda o mini experimento de ponta a ponta com o código real do
projeto: quatro treinos curtos do Qwen2.5-0.5B-Instruct (Full FT, QLoRA, transições LoRA ↔ Full e
fusão do curriculum learning), a extração das respostas com vLLM e a comparação com o gabarito pelo
pacote `lb-ds`. Requer GPU **L4 ou A100** no Colab e leva cerca de 1 hora. Detalhes em
[`README_MINI_EXPERIMENTO.md`](./experimentos/puil-mini-experimento/README_MINI_EXPERIMENTO.md).

### Dataset do STJ e reconstrução do summa (sem GPU)

| Notebook | | Conteúdo |
| :-- | :-- | :-- |
| [`01_reconstrucao_summa.ipynb`](./src/ckan_playground/01_reconstrucao_summa.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main/src/ckan_playground/01_reconstrucao_summa.ipynb) | Refaz o dataset do summa-experimento (22.471 acórdãos em 12 folds) a partir do Portal de Dados Abertos do STJ. Baixa cerca de 5 GB e leva perto de 1 hora |
| [`02_exploracao_filtros.ipynb`](./src/ckan_playground/02_exploracao_filtros.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main/src/ckan_playground/02_exploracao_filtros.ipynb) | Filtros do coletor `util_ckan.py` com exemplos pequenos, espelhos de acórdão e exploração do dataset do summa |

Os dois usam o coletor [`util_ckan.py`](./src/util_ckan.py); o roteiro completo, com YAMLs prontos, está em
[`src/ckan_playground/README.md`](./src/ckan_playground/README.md).

---

## ⚙️ Instalação rápida do ambiente

> O PyTorch com CUDA **não está no PyPI padrão** — deve ser instalado manualmente com o índice do PyTorch. Instalar sem isso resultará na versão CPU do torch.
> Guia completo, versões registradas por máquina e solução de problemas: [`experimentos/README.md`](./experimentos/README.md#️-ambiente).

### 1. Verificar o driver CUDA

```bash
nvidia-smi        # coluna "CUDA Version" no canto superior direito — versão máxima suportada pelo driver
```

O stack validado (torch 2.10.0 + vLLM 0.18.1) usa o índice `cu128` e exige driver com CUDA ≥ 12.8.
Índices mais antigos (`cu124`, `cu121`, …) exigem outras versões de torch/vLLM e não foram testados neste projeto.

### 2. Criar o ambiente conda

```bash
conda create -n treina python=3.12.11 -y   # Python 3.13 também funciona
conda activate treina
```

### 3. Instalar o PyTorch e o vLLM

```bash
pip install "torch==2.10.0" torchvision "setuptools==80.10.2" "fsspec<=2026.4.0" --index-url https://download.pytorch.org/whl/cu128
pip install vllm==0.18.1 triton==3.6.0
```

### 4. Instalar os demais pacotes (inclui o `lb-ds`, do PyPI)

```bash
TMPDIR=/var/tmp pip install -r src/requirements.txt
# opcional, para desenvolver o pacote lb-ds junto (repositório irmão, modo editável, DEPOIS dos requirements):
pip install -e ../lb-ds
```

### 5. Verificar o ambiente

```bash
lbds-ambiente --extras treino
```

O verificador do lb-ds confere pacotes e versões, CUDA, GPU, backends SDPA e flash attention e as variáveis de ambiente (sem exibir os valores), e indica o que instalar para o que estiver faltando.

---

## Extração, comparação e avaliação (pacote `lb-ds`)
Os utilitários de extração em lote, comparação de extrações e validação de juízes LLM foram
separados no pacote [`lb-ds`](https://github.com/luizanisio/lb-ds), instalável em qualquer
ambiente (inclusive no Colab), sem precisar clonar este repositório:
```python
!pip install lb-ds            # base leve (APIs remotas, ROUGE/Levenshtein, estatística)
# !pip install "lb-ds[bert]"  # + BERTScore/SBERT
```
```bash
lbds-extrair  config_extracao.yaml     # extração em lote (APIs remotas ou vLLM local)
lbds-comparar config_comparacao.yaml   # comparação multi-métrica + estatística
lbds-avaliar  --grupos juiz:llm humanos:humano --bayes   # juiz LLM × humanos
```
Veja o README do pacote para o passo a passo com exemplos.


## Agradecimentos

À **Pontifícia Universidade Católica do Paraná (PUCPR)** e ao Programa de Pós-Graduação em
Informática (PPGIa), onde este trabalho é desenvolvido como parte do mestrado do autor, sob
orientação do **Prof. Dr. Jean Paul Barddal** e do **Prof. Dr. Emerson Cabrera Paraiso**.

Ao **Superior Tribunal de Justiça (STJ)**, pela publicação das decisões e dos metadados no
[Portal de Dados Abertos](https://dadosabertos.web.stj.jus.br/group/jurisprudencia).

Ao **Dr. Amilar Domingos Moreira Martins**, autor do SUMMA, o resumo estruturado de acórdãos usado no
[`summa-experimento`](./experimentos/summa-experimento/README_SUMMA_EXPERIMENTO.md): a tarefa, o prompt de extração e
o esquema de 16 campos. Mestre e doutor com trabalhos em direito e inteligência artificial: a dissertação de mestrado
[*Agrupamento automático de documentos jurídicos com uso de inteligência artificial*](https://repositorio.idp.edu.br/entities/publication/25bc7ca9-a2c3-4d50-9d32-9c6d0d71ce1c)
(IDP, 2018) e a tese de doutorado *Limites Constitucionais à Inteligência Artificial e Limites dos Limites*. Trabalhos do autor no
[perfil](https://www.escavador.com/sobre/277362353/amilar-domingos-moreira-martins).

## Desenvolvimento e uso de IA

Este projeto foi concebido e desenvolvido pelo autor ao longo de 2025 e 2026. Modelos de
fronteira de IA generativa foram empregados como ferramenta auxiliar para revisar, refinar
e contribuir para a estabilidade e a consistência do código e da documentação, especialmente
nas etapas finais antes da publicação dos resultados dos experimentos.

*This project was designed and developed by the author across 2025 and 2026. Frontier
generative AI models were used as an auxiliary tool to review, refine, and support the
stability and consistency of the code and documentation, particularly in the closing stages
prior to publishing the final experimental results.*
