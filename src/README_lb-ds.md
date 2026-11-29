# Pacote `lb-ds`

O pacote **`lb-ds`** ([PyPI](https://pypi.org/project/lb-ds/) ·
[GitHub](https://github.com/luizanisio/lb-ds)) surgiu durante o desenvolvimento dos
experimentos deste repositório. Ele reúne as ferramentas de **extração em lote** com LLMs, de
**comparação de extrações** (métricas, estatística frequentista e bayesiana) e de **validação de
juízes LLM** contra avaliadores humanos.

Esse código foi extraído daqui para um pacote próprio por três motivos:

- **Uso independente:** outras pesquisas podem usá-lo com `pip install lb-ds`, sem clonar este
  projeto nem instalar o ambiente de treinamento.
- **Versionamento:** cada versão publicada é fixa, e os relatórios registram a versão que os
  gerou.
- **Manutenção:** o pacote evolui separado do código de treinamento.

## Uso neste projeto

| Antes (`src/`) | Agora (`lb-ds`) |
|---|---|
| `python ../../src/util_vllm_batch.py --config X.yaml` | `lbds-extrair X.yaml` |
| `python ../../src/comparar_extracoes.py --config X.yaml` | `lbds-comparar X.yaml` |
| `python ../../src/realizar_avaliacoes.py --grupos ...` | `lbds-avaliar --grupos ...` |

- O treinamento (`treinar_*.py`) continua neste repositório e importa do pacote os utilitários
  comuns (`lbds.core`, `lbds.extracao`).
- A versão usada está fixada em [`requirements.txt`](requirements.txt). Para desenvolver os dois
  juntos, instale o repositório irmão em modo editável e sem extras: `pip install -e ../lb-ds`.
- A correspondência entre os módulos antigos e os novos está em [`README.md`](README.md).
- O código anterior à separação está na tag `pre-lbds` deste repositório.

## Verificação da separação

Antes da separação, o código original e o pacote foram executados lado a lado sobre os dados
dos experimentos:

| Verificação | Resultado |
|---|---|
| Validação Likert (`avaliacao_llm_humana`, com `--bayes`) | 40 de 40 arquivos idênticos |
| Comparação do PUIL (ROUGE, BERTScore e SBERT recalculados do zero, estatística frequentista e bayesiana) | métricas idênticas; o que diferiu também diferia entre duas execuções do código original |
| `--view` e `--prompt` da extração; `--datasets` do treino | saídas idênticas |

## Diferenças em relação ao código anterior

- **Divisões treino/validação/teste** (`divisoes/` do `lbds-comparar`) agora são reprodutíveis. O
  sorteio não depende mais da ordem de processamento. Por isso, regerar as divisões produz um
  sorteio **diferente** das já salvas nos experimentos (que seguem válidas e não foram alteradas).
- **Ordem das linhas** da comparação: segue a ordem de entrada dos documentos. Antes variava
  entre execuções e podia mudar o arredondamento na 4ª casa dos relatórios.
- **`.env`**: fica na raiz do projeto (`llms/.env`, modelo em `llms/.env_template`). É encontrado
  por busca ascendente a partir da pasta do YAML e do diretório atual, e seus valores sobrescrevem
  as variáveis já exportadas.
- **`lbds-extrair --prompt`**: não grava nada. O `util_vllm_batch.py` antigo regenerava o resumo e
  os gráficos da saída quando não havia itens pendentes.

## Servidores (H100/Slurm e H200)

1. Clonar o `lb-ds` ao lado do `llms` e instalar no **mesmo ambiente do treino**, sem extras e com
   o freeze da máquina como restrição. No cluster, fazer isso no nó de login:
   `pip install -e ../lb-ds -c experimentos/freeze_<maquina>.txt` (ou a versão do PyPI).
2. Mover `src/.env` para `llms/.env`. Enquanto não mover, o treino ainda encontra `src/.env`.
3. Conferir com `lbds-ambiente`, que mostra pacotes, GPU/CUDA e variáveis de ambiente (sem os
   valores) e indica o que instalar.
4. Os scripts `job_*.sh` já chamam `python -m lbds extrair|comparar` e param no início se o pacote
   não estiver instalado. A versão usada fica registrada no log do job.
