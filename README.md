# LLMs 2025

Este repositório contém pacotes e utilitários para treinamento, avaliação, uso e comparação de Large Language Models (LLMs), com foco inicial na família Gemma, Qwen, Deepseek e Llama.
- o repositório está armazenando códigos usados em pesquisa científica na área de inteligência artificial e está sendo atualizado constantemente, mas pode não refletir as versões atuais em alguns momentos.
- ao final do experimento, uma tag será gerada para congelar o código que vai refletir fielmente o que foi utilizado na pesquisa.
- os exemplos para uso em notebooks na nuvem são simples, o iteal é baixar o projeto em um env específico e fazer os experimentos no computador.

## 📁 Estrutura do Projeto (`src/`)

Os scripts principais de execução estão organizados na pasta `src/`:

- **Treinamento (`treinar_unsloth.py`)**: Realiza fine-tuning de modelos usando Unsloth e arquivos YAML de configuração. Suporta Curriculum Learning (múltiplas etapas com metas customizadas de Loss ou Épocas), LoRA e checkpoints automáticos. 👉 **[Ler Documentação Completa](./src/treinar_unsloth.md)**.
- **Avaliação (`treinar_unsloth_avaliar.py`)**: Gera estatísticas de tokens, valida arquivos divisões e orquestra execuções de validação pontuais e em lote de inferência. 👉 **[Ler Documentação Completa](./src/treinar_unsloth.md)**.
- **Predição (`treinar_realizar_predicoes.py`)**: Motor unificado de inferência com CLI desacoplado suportando otimizações avançadas em HuggingFace, vLLM, API Local do Unsloth e API do Ollama.
- **Extração, Comparação e Avaliação (pacote [`lb-ds`](https://github.com/luizanisio/lb-ds))**: extração em lote (`lbds-extrair`), comparação de extrações contra um gabarito com ROUGE, BERTScore, SBERT e Levenshtein, estatística frequentista e bayesiana e geração de divisões de treino por dificuldade (`lbds-comparar`), e validação de juízes LLM contra avaliadores humanos (`lbds-avaliar`). O código anterior à separação está na tag `pre-lbds`.

## 🚀 Guias e Planejamentos (Para Pesquisadores e Desenvolvedores)

- 📝 **[Guia de Contribuição e Futuras Funcionalidades](./src/treinar_TODO_PLANEJAMENTO.md)**: Documentação central sobre como estender o código, limitações e comportamento anormais conhecidos dos motores integrados (e.g. exceções em Tensor Parallelism Multi-GPU com vLLM) e os próximos desenvolvimentos pretendidos.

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
python src2/teste_ambiente.py
```

O script confere todos os pacotes, versões, CUDA, GPU e flash attention, e exibe dicas de instalação para o que estiver faltando.

---

## 🛠️ Instalação Básica e Guias de Referência em Notebooks (Colab)

-  Notebook com exemplo para treinamento: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main//ntb_treinamento/Passo_a_Passo_LLM_Fine_Tuning_2025.ipynb)
> ⚠️ Importante, por questões de otimização e compatibilidade de pacotes, não estou mais usando unsloth, a documentação será atualizada em breve para refletir as versões atuais do código.<br>

> 💡 Escolha o modelo de acordo com sua GPU no colab. A A100 é sempre a melhor escolha. A L4 dá para treinar modelos pequenos.<br>
- Notebook com exemplo de treinamento com **Unsloth** - amplia o leque de treinamento em GPUs com menos memória: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main//ntb_treinamento/Passo_a_Passo_Unsloth_LLM_Fine_Tuning_2025.ipynb)

> 💡 **Instalação manual do unsloth.** Consultar: [Unsloth Notebooks](https://docs.unsloth.ai/get-started/unsloth-notebooks)
```python
#@title Instalando Unsloth (Colab)
import os, re
from IPython.display import clear_output
try:
  import unsloth
  print("✅ Unsloth e vllm OK _o/")
  import transformers
  print("✅ Transformers OK _o/")
except ImportError as e:
    clear_output()
    # Do this only in Colab notebooks! Otherwise use pip install unsloth
    import torch; v = re.match(r"[0-9\.]{3,}", str(torch.__version__)).group(0)
    xformers = "xformers==" + ("0.0.32.post2" if v == "2.8.0" else "0.0.29.post3")
    !pip install --no-deps bitsandbytes accelerate {xformers} peft trl triton cut_cross_entropy unsloth_zoo
    !pip install sentencepiece protobuf "datasets>=3.4.1,<4.0.0" "huggingface_hub>=0.34.0" hf_transfer
    !pip install --no-deps unsloth
    !pip install transformers==4.55.4
    !pip install --no-deps trl==0.22.2
    clear_output()
    import unsloth
    print('✅ Instalação do Unsloth e Transformers concluídas _o/')
```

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
