# Pacote `lb-ds`

O pacote **`lb-ds`** ([PyPI](https://pypi.org/project/lb-ds/) ·
[GitHub](https://github.com/luizanisio/lb-ds)) surgiu durante o desenvolvimento dos
experimentos deste repositório. Ele reúne as ferramentas de **extração em lote** com LLMs, de
**comparação de extrações** (métricas, estatística frequentista e bayesiana), de **validação de
juízes LLM** contra avaliadores humanos e, a partir da versão 0.2.0, de **treinamento** (LoRA/QLoRA,
Full FT, curriculum, descongelamento progressivo e fusão).

Esse código foi extraído daqui para um pacote próprio por três motivos:

- **Uso independente:** outras pesquisas podem usá-lo com `pip install lb-ds`, sem clonar este
  projeto nem instalar o ambiente de treinamento.
- **Versionamento:** cada versão publicada é fixa, e os relatórios registram a versão que os
  gerou.
- **Manutenção:** o pacote evolui separado dos YAMLs, dos dados e dos resultados dos experimentos,
  que continuam neste repositório.

## Uso neste projeto

| Antes (`src/`) | Agora (`lb-ds`) |
|---|---|
| `python ../../src/util_vllm_batch.py --config X.yaml` | `lbds-extrair X.yaml` |
| `python ../../src/comparar_extracoes.py --config X.yaml` | `lbds-comparar X.yaml` |
| `python ../../src/realizar_avaliacoes.py --grupos ...` | `lbds-avaliar --grupos ...` |
| `python ../../src/treinar.py --treinar X.yaml` | `lbds-treinar --treinar X.yaml` |
| `python ../../src/treinar.py --datasets X.yaml` | `lbds-treinar --datasets X.yaml` |
| `python ../../src/treinar_avaliar.py X.yaml --info` (e `--stats`, `--predict`, `--merge`) | `lbds-predizer X.yaml --info` |
| `python ../../src/treinar_realizar_predicoes.py X.yaml --engine vllm --predict` | `lbds-predizer X.yaml --predict --engine vllm` |
| `python ../../src/treinar_util.py X.yaml --interativo` | `lbds-treinar X.yaml --corrigir` (e `--validar`, `--criar-exemplo`) |
| `python ../../src/treinar_revisar_saidas.py ./saida` | `lbds-extrair --revisar ./saida` |
| `python ../../src/treinar_consolidar_graficos.py` | `lbds-treinar --consolidar-graficos` |
| `python src/teste_ambiente.py` | `lbds-ambiente --extras treino` |

- O treinamento passou para o pacote na versão 0.2.0 (`lbds.treinamento`). O código que treinou
  os experimentos (`src/treinar*.py`) está na tag `pre-lbds-treino` deste repositório.
- A versão usada está fixada em [`requirements.txt`](requirements.txt). Para desenvolver os dois
  juntos, instale o repositório irmão em modo editável e sem extras: `pip install -e ../lb-ds`.
- A correspondência entre os módulos antigos e os novos está em [`README.md`](README.md).
- O código anterior à separação da extração, comparação e avaliação está na tag `pre-lbds`.

## Verificação da separação

Antes da separação, o código original e o pacote foram executados lado a lado sobre os dados
dos experimentos:

| Verificação | Resultado |
|---|---|
| Validação Likert (`avaliacao_llm_humana`, com `--bayes`) | 40 de 40 arquivos idênticos |
| Comparação do PUIL (ROUGE, BERTScore e SBERT recalculados do zero, estatística frequentista e bayesiana) | métricas idênticas; o que diferiu também diferia entre duas execuções do código original |
| `--view` e `--prompt` da extração; `--datasets` do treino | saídas idênticas |

### Verificação da migração do treino (0.2.0)

O código da tag `pre-lbds-treino` e o `lbds.treinamento` foram executados na RTX 3060 sobre os
mesmos dados e modelos (puil-mini com o Qwen2.5-0.5B-Instruct e um YAML de cada experimento):

| Verificação | Resultado |
|---|---|
| `--datasets` (summa d21, pubmed d18, semclinbr d12, puil) | relatórios e console idênticos |
| `--info` e `--graficos` | idênticos (os PNGs, byte a byte), exceto data e leituras de CPU/RAM |
| Treinos Full FT (`full`, `lora_full`) | `eval_loss` idêntico em todas as avaliações |
| Treinos LoRA em 4 bits (`lora`, `lora_etapas`) | dentro do ruído medido entre duas execuções do código original (até ~0,013 no melhor `eval_loss`) |
| Predição com vLLM | 10 de 10 respostas idênticas |
| Merge 16 bits (LoRA e Full) | `.safetensors` idênticos byte a byte |
| Predição HF (greedy) | não reprodutível nem no código original; as diferenças seguem o mesmo padrão |
| `lbds-extrair --revisar` | `RESUMO_EXTRACOES.md` idêntico |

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
- **`lbds-treinar --consolidar-graficos`**: confere a convenção `NomeModelo(<protocolo>)` e para com
  erro, sem copiar nada, se uma pasta de treino não tiver o protocolo no nome ou se um protocolo se
  repetir (o script antigo pulava essas pastas, e um gráfico podia sobrescrever outro). Ignora as
  exportações `(merged_*)`/`(export_*)` do `--merge`.
- **`lbds-treinar --dicas`** sozinho encerra depois de injetar as dicas (antes abria o menu interativo).
- **`RESUMO_TREINO.md`** e o log do treino registram a versão do lb-ds e de torch, transformers,
  trl e peft.

## Servidores (H100/Slurm e H200)

1. Clonar o `lb-ds` ao lado do `llms` e instalar no **mesmo ambiente do treino**, sem extras e com
   o freeze da máquina como restrição. No cluster, fazer isso no nó de login:
   `pip install -e ../lb-ds -c experimentos/freeze_<maquina>.txt` (ou a versão do PyPI).
2. Mover `src/.env` para `llms/.env`: as CLIs, inclusive o `lbds-treinar`, não procuram em `src/`.
3. Conferir com `lbds-ambiente --extras treino`, que mostra pacotes, GPU/CUDA, backends SDPA e
   variáveis de ambiente (sem os valores) e indica o que instalar.
4. Os scripts `job_*.sh` chamam `python -m lbds extrair|comparar|treinar` e param no início se o
   pacote não estiver instalado. A versão usada fica registrada no log do job.
