# LLMs 2025

Este repositório contém pacotes e utilitários para treinamento, avaliação, uso e comparação de Large Language Models (LLMs), com foco inicial na família Gemma, Qwen, Deepseek e Llama.
- o repositório está armazenando códigos usados em pesquisa científica na área de inteligência artificial e está sendo atualizado constantemente, mas pode não refletir as versões atuais em alguns momentos.
- ao final do experimento, uma tag será gerada para congelar o código que vai refletir fielmente o que foi utilizado na pesquisa.
- os exemplos para uso em notebooks na nuvem são simples, o iteal é baixar o projeto em um env específico e fazer os experimentos no computador.

## 📁 Estrutura do Projeto (`src/`)

Os scripts principais de execução estão organizados na pasta `src/`:

- **Treinamento (`treinar.py`)**: Realiza fine-tuning de modelos com HuggingFace Transformers + PEFT + TRL, configurado por arquivos YAML. Suporta Curriculum Learning (múltiplas etapas com metas customizadas de Loss ou Épocas), LoRA/QLoRA, Full Fine-Tuning, descongelamento progressivo e checkpoints automáticos. 👉 **[Ler Documentação Completa](./src/treinar.md)**.
- **Avaliação (`treinar_avaliar.py`)**: Gera estatísticas de tokens, valida arquivos divisões e orquestra execuções de validação pontuais e em lote de inferência. 👉 **[Ler Documentação Completa](./src/treinar.md)**.
- **Predição (`treinar_realizar_predicoes.py`)**: Motor unificado de inferência com CLI desacoplado, com suporte a HuggingFace Transformers, vLLM e API do Ollama.
- **Extração, Comparação e Avaliação (pacote [`lb-ds`](https://github.com/luizanisio/lb-ds))**: extração em lote (`lbds-extrair`), comparação de extrações contra um gabarito com ROUGE, BERTScore, SBERT e Levenshtein, estatística frequentista e bayesiana e geração de divisões de treino por dificuldade (`lbds-comparar`), e validação de juízes LLM contra avaliadores humanos (`lbds-avaliar`). O código anterior à separação está na tag `pre-lbds`.
- **Scripts auxiliares e de experimentação (`src2/`)**: jobs de verificação do ambiente no cluster, experimentos com Unsloth, notebooks didáticos de fine-tuning e protótipos, fora do pipeline principal. 👉 **[Ver `src2/README.md`](./src2/README.md)**.

## 🚀 Guias e Planejamentos (Para Pesquisadores e Desenvolvedores)

- 📝 **[Limitações conhecidas e roadmap](./src/treinar.md)**: as seções *Limitações Técnicas Operacionais Conhecidas* e *Próximas Funcionalidades / Roadmap* de `src/treinar.md` descrevem como estender o código, os comportamentos anormais conhecidos dos motores integrados (e.g. exceções em Tensor Parallelism Multi-GPU com vLLM) e os próximos desenvolvimentos pretendidos.
- 🔬 **[Replicação dos experimentos](./experimentos/README.md)**: ambiente, passo a passo e desenho dos protocolos.

---

## 🧪 Experimente no Colab: mini experimento PUIL

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main/experimentos/puil-mini-experimento/puil_mini_colab.ipynb)

O notebook clona este repositório e roda o mini experimento de ponta a ponta com o código real do
projeto: quatro treinos curtos do Qwen2.5-1.5B-Instruct (Full FT, QLoRA, transições LoRA ↔ Full e
fusão do curriculum learning), a extração das respostas com vLLM e a comparação com o gabarito pelo
pacote `lb-ds`. Requer GPU **L4 ou A100** no Colab e leva de 30 a 45 minutos. Detalhes em
[`README_MINI_EXPERIMENTO.md`](./experimentos/puil-mini-experimento/README_MINI_EXPERIMENTO.md).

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
python src/teste_ambiente.py
```

O script confere todos os pacotes, versões, CUDA, GPU e flash attention, e exibe dicas de instalação para o que estiver faltando.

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
