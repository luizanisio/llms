# Plano de Extração do Pipeline de Treinamento para o Pacote `lb-ds`

> **Versão alvo do pacote:** `lb-ds` `0.2.0`  
> **Status:** concluído em 30/11/2026: `lb-ds` 0.2.0 publicado no PyPI (tag `v0.2.0`), com o treinamento; o `llms` usa `lbds-treinar` e `lbds-predizer`. Ver a Seção 9.  
> **Objetivo:** Incorporar o pipeline genérico de treinamento (`src/treinar*.py` + `src/util_tiktoken.py` + documentação de treino) ao pacote [`lb-ds`](https://github.com/luizanisio/lb-ds), consolidando um artefato único e versionado para a dissertação e o artigo, enquanto o repositório `llms` permanece como a instanciação reproduzível dos experimentos (YAMLs, preparo dos corpora — incluindo `util_ckan.py` —, scripts de análise específicos e resultados).

---

## 1. Princípios e Restrições

1. **`pip install lb-ds` continua 100% leve:** sem `torch`, `transformers`, `peft`, `trl`, `datasets`, `bitsandbytes`, `vllm` nem `liger-kernel` no núcleo base. Quem usa apenas extração por API, comparação ou avaliação não pode ser impactado.
2. **Paridade verificável (zero regressão):** antes de qualquer movimentação de código, congelar uma tag de segurança no `llms` e coletar um baseline de referência (`--datasets`, `--info`, `--graficos` e um treino completo no `puil-mini-experimento`), repetindo a metodologia já usada na primeira extração (ver [`README_lb-ds.md`](./README_lb-ds.md)).
3. **Separar empacotamento de refatoração pesada:** migrar os módulos de treino preservando a lógica 1:1 (alterando apenas o estritamente necessário para empacotamento: imports internos, *lazy imports* / remoção de `sys.exit()` no import, resolução de `.env` e caminhos relativos). Qualquer fatiamento interno de `treinar.py` (4.650 linhas) deve ficar para uma etapa posterior, após a paridade comprovada.
4. **Fronteira limpa entre framework e experimento:** tudo que é específico de domínio ou do desenho experimental da dissertação permanece no `llms` (em especial `util_ckan.py`, específico do Portal de Dados Abertos do STJ).

---

## 2. Inventário e Destino dos Arquivos (`src/`)

### 2.1 Módulos que migram para `lb-ds` (`lbds/treinamento/` e auxiliares)

| Origem (`llms/src/`) | Linhas | Destino proposto (`lb-ds`) | Papel |
|---|---:|---|---|
| `treinar.py` | 4.650 | `lbds/treinamento/trainer.py` + `lbds/treinamento/cli.py` | Motor `LLMsTrainer` (LoRA/QLoRA, Full FT, CL, unfreeze, fusão) separado do entrypoint CLI leve |
| `treinar_actions.py` | 390 | `lbds/treinamento/actions.py` | Orquestração de ações (`executar_treinar`, `executar_reset`, `executar_injetar_dicas`) |
| `treinar_avaliar.py` | 1.284 | `lbds/treinamento/avaliar.py` | CLI `lbds-predizer`: `--info`, `--stats`, `--predict*`, `--modelo`, `--merge` e geração de gráficos estatísticos |
| `treinar_chat_templates.py` | 386 | `lbds/treinamento/chat_templates.py` | Detecção de chat template por arquitetura + `DataCollator` completion-only |
| `treinar_dataset.py` | 912 | `lbds/treinamento/dataset.py` | Carga/validação de divisões (`divisao_*.csv`), `dataset_filtro`, `eval_global` |
| `treinar_datasets_relatorio.py` | 259 | `lbds/treinamento/datasets_relatorio.py` | Relatório dry-run (`--datasets`) |
| `treinar_dicas.py` | 184 | `lbds/treinamento/dicas.py` | Injeção de comentários de ajuda no YAML (`--dicas`) |
| `treinar_export.py` | 1.925 | `lbds/treinamento/export.py` | Merge LoRA+Base, zip, exportação e suporte a predições |
| `treinar_fusao.py` | 707 | `lbds/treinamento/fusao.py` | Fusão de etapas, fronteiras virtuais e gating de LR por camada |
| `treinar_graficos.py` | 1.837 | `lbds/treinamento/graficos.py` | Gráficos de loss, tokens, eficiência e uso de hardware |
| `treinar_historico.py` | 536 | `lbds/treinamento/historico.py` | Versionamento de YAMLs, snapshot de exemplos e `modelo_info` |
| `treinar_logging.py` | 292 | `lbds/treinamento/logging.py` | Configuração centralizada de logging colorido (arquivo + console) |
| `treinar_model_loader.py` | 540 | `lbds/treinamento/model_loader.py` | Carregamento HF/PEFT, 4/8/16-bit, Liger Kernel e Flash Attention / SDPA |
| `treinar_monitor.py` | 360 | `lbds/treinamento/monitor.py` | Monitoramento em background de RAM/VRAM |
| `treinar_pipeline.py` | 554 | `lbds/treinamento/pipeline.py` | Estado unificado do curriculum, whitelist `_CHAVES_ETAPA_VALIDAS` e `training_metrics.jsonl` |
| `treinar_realizar_predicoes.py` | 1.385 | `lbds/treinamento/predicoes.py` | Engines de inferência unificadas (HF, vLLM via `lbds.extracao.vllm_inference`, Ollama) |
| `treinar_report.py` | 632 | `lbds/treinamento/report.py` | Gerador de `RESUMO_TREINO.md` |
| `treinar_to_ollama.py` | 184 | `lbds/treinamento/to_ollama.py` | Geração de `Modelfile` para importação no Ollama |
| `treinar_util.py` | 1.835 | `lbds/treinamento/config.py` | `YamlTreinamento`, validação interativa, cálculo de batch/tokens, `calcular_rouge_l` |
| `util_tiktoken.py` | 274 | `lbds/core/tiktoken_utils.py` *(ou `lbds/treinamento/tiktoken_utils.py`)* | Contagem de tokens (opcional; hoje importado apenas em `treinar_report.py:128`) |

### 2.2 Utilitários de fronteira (decididos, ver Seção 7)

| Arquivo (`llms/src/`) | Linhas | Diagnóstico | Decisão |
|---|---:|---|---|
| `treinar_revisar_saidas.py` | 581 | **Não depende de treino:** revisa `.parquet` gerados por `lbds-extrair` usando apenas `pandas` e `lbds.core.print_utils`. Citado nos comentários de `06_compara_todos.yaml`. | Mover para `lbds/extracao/revisar_saidas.py` e expor como `lbds-extrair --revisar CAMINHO` (pasta ou `.parquet`; `--detalhes` mantém o `-d` atual). Não exige YAML e não colide com as flags atuais do `lbds-extrair` (`--config`/posicional, `--init`, `--prompt`, `--view`, `--env`, `--version`). |
| `treinar_consolidar_graficos.py` | 191 | Coleta PNGs de `NomeModelo(<protocolo>)/treinamento/` e opcionalmente chama `treinar.py --graficos` via subprocesso. Depende da convenção `(<protocolo>)` nos nomes de pastas, mas hoje **pula em silêncio** as subpastas fora dela, e dois treinos com o mesmo protocolo geram o mesmo nome em `graficos/` (um sobrescreve o outro). | Incorporar ao `lb-ds` como `lbds-treinar --consolidar-graficos` (`lbds/treinamento/consolidar_graficos.py`), conferindo a convenção antes de copiar: uma subpasta com `treinamento/` sem `(<protocolo>)` no fim do nome, ou um protocolo repetido entre subpastas, encerra com erro listando as pastas, sem copiar nada. Subpastas sem `treinamento/` (como a própria `graficos/`) continuam ignoradas. |
| `teste_ambiente.py` | 285 | Verifica o ambiente GPU completo do projeto: CUDA/GPU, Flash Attention, pilha de treino (`torch`, `transformers`, `accelerate`, `bitsandbytes`, `trl`, `peft`, `datasets`), otimizadores de VRAM, inferência, `lb-ds`, métricas, utilitários e chaves de API, e indica `src/requirements.txt` para instalar o que faltar. É o verificador citado em `README.md` e `experimentos/README.md`. O `lbds-ambiente` atual cobre só o pacote, `torch`/CUDA e as variáveis de ambiente; a extensão prevista na Seção 4.1 é justamente a parte de treino deste script. | Usar como referência para estender o `lbds-ambiente` (Fase 1) e removê-lo do `llms` na Fase 3, trocando as referências por `lbds-ambiente`. |

### 2.3 Arquivos que permanecem no `llms`

- **`src/util_ckan.py` e `src/util_ckan.md`:** coletor específico do Portal de Dados Abertos do STJ (análogo a `util_pubmed.py` e `util_semclinbr.py`). Permanece em `llms/src/` (decisão 4 da Seção 7).
- **`experimentos/summa_qualifica/`:** histórico da qualificação, fora desta migração. Seus scripts continuam chamando `src/treinar*.py` e só funcionam a partir da tag `pre-lbds-treino`.
- **`src2/` inteira:** scripts legados/diagnósticos (`teste_cuda.py`, `treinar_gemma3.py`, `exportar_gguf.py`, `util_agentes.py`, `util_prompt.py`, `debug_*.py`, `inst_deps_treina.py`, `util_ckan_teste.py`).
- **`src/requirements*.txt` e `experimentos/freeze_*.txt`:** definição congelada do ambiente GPU da dissertação, passando a fixar `lb-ds==0.2.0`.
- **Scripts e configs específicos dos experimentos:** `experimentos/*/04_treinar_*.yaml`, `job_*.sh`, `gerar_divisao_blocos_d18.py`, `tabela_experimentos.py`, `07_avaliacao_llm.py`, `07_avaliar_ner.py`, `08_baseline_clinicalnerpt.py`, `ntb_estatistica/`.

### 2.4 Documentação que migra para `lb-ds/docs/`

- `src/treinar.md` → `lb-ds/docs/treinamento.md`
- `src/treinar_unfreeze_fusao.md` → `lb-ds/docs/treinamento_unfreeze_fusao.md`
- `src/treinar_readme_ollama.md` → `lb-ds/docs/treinamento_ollama.md`

---

## 3. Desenho das CLIs e Subcomandos

### Atenção crítica: colisão de nome com `lbds-avaliar`

O pacote `lb-ds` já possui o comando `lbds-avaliar` (`lbds.avaliacao.pipeline`), dedicado à validação de juízes LLM × avaliadores humanos. Portanto, `treinar_avaliar.py` **não pode** receber esse nome.

Por outro lado, a auditoria das flags mostra **zero colisão** entre `treinar.py` e `treinar_avaliar.py`:
- **`treinar.py`:** `config`, `--treinar`, `--datasets`, `--reset`, `--dicas`, `--graficos`, `--log-level`
- **`treinar_avaliar.py`:** `config`, `--info`, `--stats`, `--predict`, `--predict-treino`, `--predict-validacao`, `--predict-teste`, `--predict-dataset`, `--modelo`, `--merge`, `--base`, `--quant`, `--zip`, `--log-level`
- **`treinar_util.py` (CLI):** `--interativo`, `--criar-exemplo`

### Interface CLI (decidida: duas CLIs explícitas)

Espelha a separação atual entre `treinar.py` e `treinar_avaliar.py`, sem colisão de flags:
- `lbds-treinar` / `python -m lbds treinar` → treino, dry-run (`--datasets`), reset, dicas, gráficos, consolidação de gráficos (`--consolidar-graficos`, Seção 2.2) e validação/exemplo de YAML (CLI de `treinar_util.py`).
- `lbds-predizer` / `python -m lbds predizer` → `--info`, `--stats`, `--predict*`, `--modelo N`, `--merge` (hoje `treinar_avaliar.py`).
- A revisão de saídas fica em `lbds-extrair --revisar` (Seção 2.2), sem CLI própria.

O pacote passa a ter 5 CLIs principais (`lbds-extrair`, `lbds-comparar`, `lbds-treinar`, `lbds-predizer`, `lbds-avaliar`), além dos utilitários `lbds-ambiente` e `lbds-exemplos`.

> **Padronização de argumentos:** `lbds-treinar` e `lbds-predizer` aceitam o YAML tanto de forma **posicional** (`lbds-treinar 04_treinar_d1.yaml --treinar`) quanto via **`--config`** (`lbds-treinar --config 04_treinar_d1.yaml --treinar`), mantendo simetria com `lbds-extrair` e `lbds-comparar` e compatibilidade com os `job_treinar_*.sh`.

---

## 4. Estratégia de Dependências, Extras (`pyproject.toml`) e *Lazy Imports*

### 4.1 Extras no `pyproject.toml` do `lb-ds`

Como o PyTorch com CUDA **não está no PyPI padrão** (requer `--index-url https://download.pytorch.org/whl/cu128`) e `vllm` trava a versão de `torch`/`triton` (ver [`../experimentos/README.md`](../experimentos/README.md#️-ambiente)):

- **Base (`pip install lb-ds`):** inalterada e leve. `rouge-score` (usado por `calcular_rouge_l` em `treinar_util.py`) já faz parte da base.
- **Extra `treino` (`pip install "lb-ds[treino]"`):**
  - Inclui o stack Python de alto nível: `transformers>=4.57,<5`, `peft>=0.18`, `trl>=1.0`, `datasets>=4.0`, `accelerate>=1.0`, `bitsandbytes>=0.49`, `tiktoken`, `psutil`, `hf_transfer`, `huggingface_hub`.
  - **Não fixar `torch`, `vllm`, `flash-attn` nem `liger-kernel` como dependências rígidas do extra** (ou documentar explicitamente a ordem: instalar `torch+CUDA` e `vllm` primeiro, e depois `pip install "lb-ds[treino]"` ou `pip install lb-ds` sem extras com `requirements.txt`, evitando que o `pip` sobrescreva o `torch+cu128` por uma build CPU).
- **`lbds-ambiente`:** estender o diagnóstico existente para reportar também o perfil de treino (`torch` + CUDA + GPU, `transformers`, `peft`, `trl`, `datasets`, `bitsandbytes`, `liger-kernel`, `flash-attn`/SDPA, `vllm`, `tiktoken`, `psutil`) e imprimir os comandos exatos de instalação do que faltar.

### 4.2 Refatoração obrigatória de *Lazy Imports* e *Side Effects*

Auditoria dos pontos que hoje quebram o uso leve ou executam efeitos colaterais no `import`:

1. **`treinar.py` (linhas 69–166):**
   - **Problema atual:** executa no topo do módulo `import torch`, importa `treinar_model_loader` (que importa `torch`, `transformers`, `peft`), executa `sys.exit(1)` no `ImportError` de `datasets`, `trl`, `transformers` e `peft`, e aplica um monkey-patch global em `trl.trainer.utils.entropy_from_logits` e `trl.trainer.sft_trainer.entropy_from_logits` no momento do `import`.
   - **Correção:**
     - Separar `_cli()` em `lbds/treinamento/cli.py` **sem nenhum import de GPU no topo**. Ações leves (`--help`, `--datasets`, `--dicas`, `--graficos`, `--validar`, `--criar-exemplo`) passam a funcionar instantaneamente, inclusive em máquinas sem `torch`/`trl`.
     - Substituir os `sys.exit(1)` de nível de módulo por um verificador `_exigir_dependencias_treino()` que lança `ImportError` informativo na API Python (capturado e formatado com `sys.exit(1)` apenas na CLI, sugerindo `lbds-ambiente`).
     - Encapsular o monkey-patch `entropy_from_logits` em uma função idempotente `_aplicar_patch_trl_liger()`, chamada apenas imediatamente antes de instanciar `SFTTrainer`.
2. **`treinar_actions.py:26`, `treinar_avaliar.py:44`, `treinar_export.py:38`:**
   - Mover `import torch` do topo do arquivo para dentro das funções que efetivamente usam `torch` / `torch.cuda`, liberando `--info`, `--stats`, `--reset`, `--dicas` e `--graficos` de exigir PyTorch no import.
3. **`treinar_model_loader.py` e `treinar_chat_templates.py`:**
   - Manter fora de `lbds/__init__.py` e `lbds/treinamento/__init__.py` (import sob demanda ou `__getattr__` lazy em `lbds/treinamento/__init__.py`).

---

## 5. Pontos Técnicos Específicos a Corrigir na Migração

1. **Busca do `.env` sem `_PASTA_SRC`:**
   - `treinar.py:4647-4648`, `treinar_avaliar.py:1282-1283` e `treinar_realizar_predicoes.py:1355-1356` usam `os.path.dirname(os.path.abspath(__file__))` para localizar `llms/.env`.
   - Instalado em `site-packages`, `__file__` não fica mais dentro de `llms/`. Substituir pela busca ascendente padrão de `UtilEnv.carregar_env` a partir da pasta do YAML e do CWD (mesmo padrão já adotado em `lbds-extrair` e `lbds-comparar`).
2. **Remoção de hacks em `sys.path`:**
   - Remover `sys.path.insert(0, _SRC_DIR)` em `treinar_realizar_predicoes.py:51-53` e `treinar_revisar_saidas.py:27-29`.
3. **Cache offline em `util_tiktoken.py`:**
   - `util_tiktoken.py:70-79` procura `tiktoken_cache` relativo a `__file__`. Alterar para respeitar `TIKTOKEN_CACHE_DIR` (se já definido), fallback para `./tiktoken_cache` ou cache padrão do `tiktoken`, sem depender de escrita/leitura dentro de `site-packages`.
4. **`treinar_consolidar_graficos.py` → `lbds-treinar --consolidar-graficos`:**
   - Linha 96 procura `Path(__file__).resolve().parent / "treinar.py"`. Trocar para `[sys.executable, "-m", "lbds", "treinar", str(yaml_path), "--graficos"]` (ou chamada direta a `gerar_graficos_estatisticos`).
   - Trocar os `continue` de `listar_pngs()` (subpasta sem `(<protocolo>)`) pela validação da Seção 2.2: coletar todas as violações (sem protocolo e protocolo repetido) e lançar um único erro com a lista, antes de copiar qualquer arquivo.
5. **Versionamento registrado nos artefatos de treino:**
   - Registrar `lbds.versao_completa()` no `RESUMO_TREINO.md` (`report.py`) e no log inicial do treino, mantendo rastreabilidade equivalente à dos relatórios de comparação e dos `job_*.sh`.
6. **Dependências circulares entre módulos:**
   - Preservar os imports tardios já existentes nos ciclos (`actions` ↔ `trainer` ↔ `export` ↔ `avaliar`, `monitor` → `graficos`, `historico`/`monitor` → `config`) ao reescrever `from treinar_*` para `from lbds.treinamento.*`.
7. **Mensagens de ajuda e epílogos:**
   - Atualizar todas as referências internas em `epilog`, `description` e mensagens de erro de `python treinar.py` / `treinar_avaliar.py` para `lbds-treinar` e `lbds-predizer` (ex.: o epílogo do `treinar.py` indica "use: treinar_avaliar.py" para avaliação e predição). No `treinar_avaliar.py`, tirar também a lista "Ações disponíveis" do epílogo, que repete as opções já listadas pelo `argparse` (no `treinar.py` isso foi corrigido antes da tag).
8. **Limpeza paralela opcional no `lb-ds` (commit separado):**
   - Aproveitar o ciclo `0.2.0` para remover a chave legada `familia` dos templates de comparação e a coluna vazia `familia_modelo` de `lbds/comparacao/json_divisoes.py`, ajustando a âncora de reordenação de colunas (`idx_familia` → índice de `nome_modelo`, fallback `1`) para que `chaves`, `chaves_peso`, `token_total` e `token_output` continuem logo após `nome_modelo`.

---

## 6. Roteiro de Execução em Fases

### Fase 0 — Congelamento e Baseline de Paridade (no `llms`)
1. Migrar o `puil-mini-experimento` para o `Qwen2.5-0.5B-Instruct`. O Full FT do 1.5B fica no limite dos 12 GB da RTX 3060 (~12 GB reservados) e estoura quando o Windows ocupa mais VRAM, o que impediria a paridade local dos testes `full` e `lora_full`. Retreinar, extrair e comparar os quatro testes e atualizar os valores de referência nos cabeçalhos dos YAMLs 04, no `README_MINI_EXPERIMENTO.md`, no notebook do Colab e nos READMEs que citam o modelo.
2. Commitar no `llms` o estado revisado: pós-rename `treinar_unsloth*.py` → `treinar*.py`, `lb-ds` `0.1.1` fixado nos requirements, `treinar.py --help` sem a lista de opções repetida no epílogo e puil-mini no 0.5B.
3. Criar a tag `pre-lbds-treino` no `llms` para preservar 100% da rastreabilidade do código que executou os experimentos originais.
4. Salvar baseline local (em pasta temporária fora do git) com o código da tag:
   - Saída de `python ../../src/treinar.py --datasets` em 1 YAML de cada experimento (`summa`, `pubmed`, `semclinbr`, `puil`).
   - Saída de `python ../../src/treinar_avaliar.py --info` em 1 YAML de referência.
   - Saída de `python ../../src/treinar.py --graficos` numa **cópia** de um treino do `puil-mini-experimento` (o comando regrava os PNGs na pasta do treino).
   - `eval_loss` dos quatro testes do puil-mini (0.5B) em **duas rodadas** na RTX 3060 (a do passo 1 vale como a primeira). A diferença entre elas mede o ruído da GPU e define a tolerância da paridade na Fase 2.
   - **Resultado (30/11/2026):** baseline em `experimentos/puil-mini-experimento/treinos_local/_baseline_pre_lbds_treino/` (fora do git; `RESUMO_BASELINE.md` e o script `baseline_fase0.sh`). `full` e `lora_full` repetiram o `eval_loss` exato; `lora` e `lora_etapas` (LoRA em 4 bits) variaram até 0.006 no melhor `eval_loss` e até 0.012 por avaliação. Tolerância adotada: `full` e `lora_full` idênticos; `lora` e `lora_etapas` com |Δ best| ≤ 0.01 e |Δ| por avaliação ≤ 0.02. Os PNGs de `--graficos` têm o mesmo md5 em duas execuções.

### Fase 1 — Incorporação no Repositório `lb-ds` (branch `feat/treinamento`)
> **Antes de trocar de branch:** o env `lbds` usa o `lb-ds` em modo editável (`/mnt/d/wsl_dev/lb-ds`), então qualquer `lbds-comparar` local passa a rodar o código da branch. Esperar o fim das comparações locais com a `0.1.1` ou movê-las para o servidor, com `lb-ds==0.1.1` do PyPI.

1. Criar a estrutura `lbds/treinamento/` (com `__init__.py` leve) e copiar os módulos mapeados na Seção 2.1 (+ `util_tiktoken.py`, `treinar_revisar_saidas.py` em `lbds/extracao/` e `treinar_consolidar_graficos.py`, conforme a Seção 2.2).
2. Reescrever todos os imports internos `treinar_*` / `util_tiktoken` para o namespace `lbds.*`.
3. Separar `cli.py`, aplicar *lazy imports* (Seção 4.2) e corrigir os pontos técnicos da Seção 5 (`.env`, `sys.path`, `tiktoken_cache`, patch TRL/Liger, registro de versão).
4. Registrar os entry points `lbds-treinar` e `lbds-predizer` no `pyproject.toml` e os subcomandos `treinar` e `predizer` em `lbds/__main__.py`.
5. Adicionar o extra `[treino]` no `pyproject.toml` e expandir `lbds-ambiente` para checar o perfil de treino, tomando `llms/src/teste_ambiente.py` como referência (Seção 2.2).
6. Migrar e atualizar a documentação (`docs/treinamento*.md` e `README.md` do `lb-ds`).

### Fase 2 — Testes e Verificação de Paridade
1. **Suite automatizada CPU-only (`lb-ds/tests/`, rodando em CI sem GPU):**
   - Teste de leveza em ambiente limpo **sem `torch`/`transformers`/`trl`**: `import lbds`, `lbds-extrair --help`, `lbds-comparar --help`, `lbds-avaliar --help`, `lbds-treinar --help`, `lbds-predizer --help` devem passar sem erro.
   - Teste de mensagem amigável quando `--treinar` é chamado sem o stack de treino instalado.
   - Testes unitários de `YamlTreinamento` (validação, `grad_batch_size`, `dataset_filtro`, whitelist `_CHAVES_ETAPA_VALIDAS`, `--dicas`, criação de exemplo).
   - Testes unitários de `DatasetTreinamento` (carga de `divisao_*.csv`, `carregar_divisao_completa`, `verificar_eval_global_necessario`, migração de nomes antigos de colunas).
   - Testes unitários de `fusao.py` (cortes de etapa, spans, curva de gating de LR), `pipeline.py`, `historico.py`, `report.py`, `graficos.py`, `to_ollama.py` e `revisar_saidas.py` (via `lbds-extrair --revisar`).
   - Testes de `consolidar_graficos.py`: erro ao encontrar subpasta com `treinamento/` sem `(<protocolo>)` e ao repetir protocolo (sem copiar nada), e pasta `graficos/` ignorada.
2. **Validação de paridade na GPU local (RTX 3060, `pip install -e ../lb-ds`):**
   - Comparar linha a linha as saídas de `lbds-treinar --datasets`, `lbds-predizer --info` e `lbds-treinar --graficos` contra o baseline da Fase 0.
   - Rodar `puil-mini-experimento` (`full`, `lora`, `lora_full`, `lora_etapas`, 0.5B) via `lbds-treinar` e confirmar `eval_loss` dentro da tolerância medida na Fase 0 e estrutura de artefatos idêntica (`RESUMO_TREINO.md`, `training_metrics.jsonl`, gráficos).
   - Rodar predição (`lbds-predizer --predict`) e merge (`lbds-predizer --merge`) no modelo PUIL para validar `avaliar.py`, `export.py` e `predicoes.py` (HF e vLLM).

### Fase 3 — Atualização do Repositório `llms`
1. Remover de `llms/src/` os módulos migrados (`treinar*.py`, `util_tiktoken.py`, `treinar*.md`), mantendo `util_ckan.py`, `util_ckan.md`, `requirements*.txt`, `README.md`, `README_lb-ds.md` e `src2/`. Remover também o `teste_ambiente.py`, já coberto pelo `lbds-ambiente` estendido na Fase 1.
2. Atualizar os **16 scripts shell de treinamento** para o padrão já adotado em `job_compara_*.sh` (checagem `python -c "import lbds"`, log de `lbds.versao_completa()` e execução via `python -m lbds treinar --treinar "$BASE_DIR/$CONFIG"`):
   - `experimentos/pubmed-experimento/`: `job_treinar.sh`, `job_treinar_bc.sh`, `job_treinar_bs_d910.sh`, `job_treinar_d0509.sh`, `job_treinar_d1015.sh`, `job_treinar_d1618.sh`, `job_treinar_d1920.sh`, `job_treinar_d1ab.sh`, `job_treinar_d_mini.sh`
   - `experimentos/semclinbr-experimento/`: `job_treinar_b_d12.sh`, `job_treinar_d13_d25.sh`, `treinar_tudo.sh`
   - `experimentos/summa-experimento/`: `job_treinar_bc.sh`, `job_treinar_d12.sh`
   - `experimentos/puil-mini-experimento/`: `job_treinar_puil.sh`, `treinar.sh`
3. Atualizar os comandos citados em comentários e páginas de apoio:
   - cabeçalhos de `04_treinar_*.yaml` (`# Executar com: lbds-treinar --treinar ...`);
   - cabeçalhos de `06_compara_todos.yaml` (`python ../../src/treinar_revisar_saidas.py ./saida` → `lbds-extrair --revisar ./saida`);
   - `treinos/graficos.md` (summa, pubmed, semclinbr) e `experimentos/README_PASSO_A_PASSO.md` (`python ../../src/treinar_consolidar_graficos.py` → `lbds-treinar --consolidar-graficos`).
4. Atualizar o notebook `experimentos/puil-mini-experimento/puil_mini_colab.ipynb`: `python src/teste_ambiente.py` → `lbds-ambiente --extras treino` e `python ../../src/treinar.py` → `lbds-treinar`.
   - `experimentos/summa-experimento/summa_dataset_sem_prompt.ipynb` importa `UtilTikToken` de `src/util_tiktoken.py` (via `sys.path`): trocar por `from lbds.treinamento.tiktoken_utils import UtilTikToken`.
   - Antes de usar `lbds-treinar --consolidar-graficos` no `puil-mini-experimento/treinos_local/`, remover as cópias `_bkp_*` e `_teste_renomeacao_*` e as pastas do 1.5B: elas repetem os protocolos `(puil_*)` e a consolidação para com erro (comportamento esperado da decisão 3).
5. Trocar `python .../src/teste_ambiente.py` por `lbds-ambiente` em `src2/_job_cuda_teste.sh`, `src2/_job_cuda_flash.sh` e na descrição deles em `src2/README.md`.
6. Atualizar toda a documentação do `llms` (citações de `treinar_avaliar.py` passam a `lbds-predizer`):
   - `README.md`, `src/README.md`, `src/README_lb-ds.md` (incluindo tabela de verificação de paridade do treinamento)
   - `experimentos/README.md`, `experimentos/README_PASSO_A_PASSO.md`, `experimentos/INFORMACOES_TREINAMENTO.md` e os READMEs de cada experimento.
   - Em `README.md` e `experimentos/README.md`, a verificação do ambiente passa de `python src/teste_ambiente.py` para `lbds-ambiente`.

### Fase 4 — Release `0.2.0` e Empacotamento Final para Dissertação / Artigo
1. Atualizar versão do `lb-ds` para `0.2.0`, revisar `CHANGELOG.md`, construir sdist/wheel e publicar no PyPI + tag `v0.2.0` + GitHub Release.
2. Em um ambiente conda limpo, validar a instalação do zero seguindo o guia de `README.md` com `lb-ds==0.2.0` vindo do PyPI (sem repositório editável) e rodar `lbds-ambiente --extras treino` + `lbds-treinar --datasets` **no puil-mini** (os experimentos summa, pubmed e semclinbr têm dados consolidados e não devem ser executados).
3. Fixar `lb-ds==0.2.0` em `llms/src/requirements.txt` e commitar/taggear a versão final de submissão no `llms`.
4. *(Opcional, recomendado para o artigo e a dissertação)* Ativar integração Zenodo para emitir DOI citável tanto da release `lb-ds v0.2.0` (framework) quanto da tag final do `llms` (experimentos).

---

## 7. Decisões (todas fechadas antes da Fase 1)

| # | Decisão | Opções | Situação |
|---|---|---|---|
| 1 | **CLI de `treinar_avaliar.py`** | **(A)** Unificar tudo em `lbds-treinar` (zero conflito de flags) vs. **(B)** Criar `lbds-predizer` separado | ✅ **(B)** `lbds-treinar` + `lbds-predizer`: mantém a separação treino × pós-treino já familiar (Seção 3). |
| 2 | **`treinar_revisar_saidas.py`** | **(A)** `lbds-revisar` vs. **(B)** `lbds-extrair --revisar` | ✅ **(B)** `lbds-extrair --revisar` (módulo `lbds.extracao.revisar_saidas`). |
| 3 | **`treinar_consolidar_graficos.py`** | **(A)** Manter em `llms/experimentos/` vs. **(B)** Incluir em `lbds-treinar --consolidar-graficos` | ✅ **(B)**, adotando `NomeModelo(<protocolo>)` como convenção do pacote: conferida antes de copiar e com erro quando não for seguida (Seção 2.2). |
| 4 | **`util_ckan.py`** | **(A)** Manter em `llms/src/` vs. **(B)** Mover para `llms/experimentos/summa-experimento/` | ✅ **(A)** Manter em `llms/src/`. |
| 5 | **Remoção de `familia` / `familia_modelo`** | Release `0.2.0` | ✅ Já estava feita antes da 0.1.0 (commit `53bee45` do lb-ds), com o teste `test_colunas_de_chaves_e_tokens_logo_apos_nome_modelo` garantindo a ordem das colunas. Só os CSVs de saída antigos em `lb-ds/exemplos/*/compara/` ainda têm a coluna. |
| 6 | **`teste_ambiente.py`** | **(A)** Substituir por `lbds-ambiente` estendido com o perfil de treino vs. **(B)** Manter em `llms/src/` | ✅ **(A)**: evita dois verificadores de ambiente com listas de pacotes que divergem com o tempo. |

---

## 8. Critérios de Conclusão (Definition of Done)

- [x] Tag `pre-lbds-treino` criada no `llms` antes da remoção dos arquivos de `src/`.
- [x] `pip install lb-ds` em ambiente sem GPU/PyTorch instala sem puxar `torch`/`transformers`/`trl` e passa toda a suite de testes CPU-only (`pytest`).
- [x] `lbds-treinar --datasets` e `--graficos` e `lbds-predizer --info` reproduzem o baseline da Fase 0 nos YAMLs dos experimentos.
- [x] Treino completo do `puil-mini-experimento` (0.5B) via `lbds-treinar` reproduz o `eval_loss` de referência dentro da tolerância medida na Fase 0 e passa em `lbds-predizer --predict` e `--merge`.
- [x] `lbds-extrair --revisar` e `lbds-treinar --consolidar-graficos` reproduzem a saída dos scripts atuais, e a consolidação encerra com erro quando a convenção `(<protocolo>)` não é seguida.
- [x] `lbds-ambiente` cobre o perfil de treino do `teste_ambiente.py`.
- [x] Todos os `job_treinar_*.sh`, YAMLs, notebooks e READMEs do `llms` atualizados e sem referências quebradas a `src/treinar*.py` e `src/teste_ambiente.py` (exceto `experimentos/summa_qualifica/`, histórico; ver Seção 2.3).
- [x] `lb-ds==0.2.0` publicado no PyPI, fixado em `llms/src/requirements.txt` e validado em ambiente limpo.

---

## 9. Registro da Execução

### Fase 0 (30/11/2026)
- Tag `pre-lbds-treino` criada localmente em `f558c94` (anotada; falta o push).
- Baseline coletado (ver o resultado na Fase 0, passo 4).

### Fase 1 (30/11/2026, branch `feat/treinamento` do `lb-ds`, sem commit)
- Módulos copiados para `lbds/treinamento/` com os nomes da Seção 2.1 (`util_tiktoken.py` → `lbds/treinamento/tiktoken_utils.py`), `treinar_revisar_saidas.py` → `lbds/extracao/revisar_saidas.py` e `treinar_consolidar_graficos.py` → `lbds/treinamento/consolidar_graficos.py`. Imports reescritos para `lbds.treinamento.*`.
- `lbds/treinamento/cli.py` (`lbds-treinar`) reúne o antigo `_cli()` do `treinar.py`, a CLI do `treinar_util.py` e a consolidação. Ações: `--treinar`, `--reset`, `--datasets`, `--dicas`, `--graficos`, `--consolidar-graficos [PASTA]`, `--validar`, `--corrigir` (antigo `--interativo` do `treinar_util.py`) e `--criar-exemplo`. `--dicas` sozinho agora encerra (antes caía no menu interativo).
- `lbds-predizer` (`avaliar.main`) ganhou `--engine {hf,vllm,ollama}`, que substitui o `__main__` de teste do `treinar_realizar_predicoes.py` (`--engine vllm --predict`, citado no `treinar.md`). Os demais `__main__` de teste (`monitor`, `tiktoken_utils`, `datasets_relatorio`, `config`) foram removidos.
- Imports pesados: o motor (`trainer.py`) chama `exigir_stack_treino()` (em `lbds/treinamento/__init__.py`) e lança `ImportError` com instruções; `actions`, `avaliar` e `export` importam o `torch` dentro das funções; o `tiktoken_utils` importa o `transformers` só ao carregar um tokenizador. O patch do TRL virou `_aplicar_patch_trl_liger()`, chamado antes de instanciar o `SFTTrainer`.
- `.env` pela busca padrão das CLIs (`--env`, pasta do YAML, CWD); `sys.path.insert` removidos; cache do tiktoken por `TIKTOKEN_CACHE_DIR` ou `./tiktoken_cache`.
- Versão registrada no log do treino (`lb-ds`, `torch`, `transformers`, `trl`, `peft`) e no rodapé do `RESUMO_TREINO.md` ("Gerado automaticamente por lbds-treinar (lb-ds X)").
- Entry points `lbds-treinar` e `lbds-predizer`, subcomandos `treinar` e `predizer` em `python -m lbds`, `lbds-extrair --revisar [CAMINHO] [--detalhes]`.
- Extra `[treino]` (sem torch, vLLM, flash-attn e liger-kernel) e `lbds-ambiente --extras treino`: pacotes do extra, torch implícito, liger-kernel/flash-attn/triton como recomendados (aviso, não erro), GPU com memória e compute capability, backends SDPA e variáveis do treino.
- Documentação: `docs/treinamento.md`, `docs/treinamento_unfreeze_fusao.md`, `docs/treinamento_ollama.md`, índice em `docs/README.md` e README do pacote.

### Fase 2 (30/11/2026, parcial)
- Paridade na RTX 3060 com `lbds-treinar`/`lbds-predizer` (saídas em `_paridade_lbds_treino/`, apagada depois da conclusão; os scripts `paridade_fase2.sh`, `paridade_predicao.sh`, `comparar_paridade.py` e `comparar_predicao.py` ficaram na pasta do baseline):
  - `--datasets` (summa d21, pubmed d18, semclinbr d12, puil lora_etapas): relatório e console idênticos ao baseline.
  - `--info`: idêntico, exceto as leituras de CPU/RAM do momento. `--graficos`: PNGs com o mesmo md5.
  - Treinos: `full` e `lora_full` com `eval_loss` idêntico ao baseline em todas as avaliações; `lora_etapas` a 0.008 (r1) e 0.002 (r2); `lora` a 0.013 (r1) e 0.009 (r2). Nas três execuções do `lora` (r1, r2, lb-ds) a amplitude do melhor `eval_loss` é 0.0127, então para os testes em 4 bits a tolerância de 0.01 contra uma única rodada é apertada; sugestão: 0.02.
  - Estrutura de arquivos idêntica. O `--reset` não apaga `treinamento/info.md` (deixado por um `--info` anterior), também no código antigo.
- `lbds-extrair --revisar` reproduz console e `RESUMO_EXTRACOES.md` do `treinar_revisar_saidas.py` (só a hora difere).
- Testes CPU-only: `tests/test_treinamento.py` (help e mensagem amigável sem o stack, ImportError no import do motor, consolidação de gráficos, `--revisar`, cache do tiktoken, YAML de exemplo e aviso de chave desconhecida na etapa), `test_import_leve.py` com os módulos de treino e `test_ambiente.py` com o extra `[treino]`. Suíte completa: 336 testes passando (sem os marcados `bert`).
- Testes unitários (`tests/test_treinamento_unidades.py`, mini-experimento sintético no formato do puil): etapas com `dataset_filtro`, `carregar_divisao_completa`, `verificar_eval_global_necessario`, mensagens com template, `--datasets` e `--graficos` de ponta a ponta sem o stack de treino, `CurriculumTracker` (retomada e conclusão), fusão (config, validação, gating com modelo falso, hash/resume, dataset fundido), histórico e template do Ollama. Suíte completa: 358 testes passando (sem `bert`).
- `--consolidar-graficos` ignora as pastas `(merged_*)`/`(export_*)` do `lbds-predizer --merge`, que copiam o `treinamento/` do treino de origem (senão duplicariam os gráficos ou acusariam o protocolo `merged_16bit` repetido).
- Achado anterior à migração: `CurriculumTracker.marcar_falha()` apaga os offsets acumulados (épocas, instâncias, tokens) na retomada após falha em etapa ≥ 1. Só contabilidade; nenhum experimento afetado. Detalhes e correção proposta em `lb-ds/TODO_CORRECAO_RETOMADA.md` (fora do git), para depois da paridade.
- Predição e merge (`_baseline_pre_lbds_treino/paridade_predicao.sh` e `comparar_predicao.py`): HF no `full` e no `lora`, vLLM no `lora` e merge 16 bits do `lora` e do `full`, código antigo × `lbds-predizer`, com uma rodada extra do HF no `lora` (4 bits) para medir o ruído. Resultado:
  - **vLLM** (`--predict --engine vllm`, LoRA): 10/10 respostas idênticas.
  - **Merge 16 bits** (`--merge --quant 16bit`): `.safetensors` idênticos byte a byte no `lora` (merged) e no `full` (export). O `Modelfile` só muda na referência à documentação (`docs/treinamento_ollama.md`).
  - **HF greedy** (`--predict`): a geração HF não é reprodutível nem no código antigo. No `full` (bf16, SDPA, Liger), duas execuções do código antigo não repetem nenhuma das 10 respostas; no `lora` (4 bits), repetem 8 de 10. Antigo × lbds tem o mesmo perfil (`full` 0/10; `lora` 7/10 e 9/10), com divergência nas mesmas posições das respostas. Os prompts (tokens de entrada) são idênticos. Conclusão: diferenças de ruído numérico, não de código. As extrações dos experimentos usam o vLLM (`lbds-extrair`), que é reprodutível.

### Fase 3 (30/11/2026, `main` do `llms`, sem commit)
- Removidos de `src/`: os 21 `treinar*.py`, `util_tiktoken.py`, `teste_ambiente.py` e os `treinar*.md` (26 arquivos). Ficam `util_ckan.py`, `util_ckan.md`, `requirements*.txt`, `README.md`, `README_lb-ds.md` e este plano. Nenhum script de experimento importava esses módulos (só o `summa_qualifica`, histórico).
- 16 scripts shell: `python -m lbds treinar`, checagem `import lbds` e registro de `lbds.versao_completa()` no log; `SRC_DIR` removido onde ficou sem uso (`bash -n` em todos).
- 105 YAMLs (summa, pubmed, semclinbr, puil): só linhas de comentário — `# Executar com: lbds-treinar ...`, `lbds-extrair --revisar ./saida` nos `06_compara_todos.yaml`, `(lbds/treinamento/config.py)` nas dicas do semclinbr e `docs/treinamento_unfreeze_fusao.md do lb-ds` nos summa d21–d23. Conferido pelo diff: nenhuma linha de configuração mudou.
- `treinos/graficos.md` (summa, pubmed, semclinbr) e `README_PASSO_A_PASSO.md`: `lbds-treinar --consolidar-graficos`.
- Notebooks: `puil_mini_colab.ipynb` (`lbds-treinar`, `lbds-ambiente --extras treino`, links para `docs/treinamento.md` do lb-ds) e `summa_dataset_sem_prompt.ipynb` (`from lbds.treinamento.tiktoken_utils import UtilTikToken`, sem `sys.path`). Células não reexecutadas.
- `src2/_job_cuda_teste.sh` e `_job_cuda_flash.sh`: `python -m lbds ambiente --extras treino`.
- Documentação: `README.md`, `src/README.md` (tabela de módulos movidos com o treino), `src/README_lb-ds.md` (comandos antigos → novos, verificação da migração do treino, diferenças, servidores), `experimentos/README.md`, `README_PASSO_A_PASSO.md`, `INFORMACOES_TREINAMENTO.md`, `README_filtros.md`, READMEs do pubmed e do puil, `semclinbr-experimento/04_treinar__resumo.md`, `.env_template` e comentários de `tabela_experimentos.py` e dos `requirements*.txt`.
- Teste no puil: `python -m lbds treinar --datasets 04_treinar_puil_lora_etapas.yaml` (forma usada pelos jobs) gera o relatório e registra a versão do lb-ds.
- Pendente para a Fase 4: os requirements ainda fixam `lb-ds==0.1.1`, que não tem `lbds-treinar`. Até a 0.2.0, ambientes instalados pelos requirements (servidor, Colab) precisam do lb-ds da branch `feat/treinamento`.

### Fase 4 (30/11/2026, preparação do passo 1 na branch `feat/treinamento` do lb-ds, sem push)
- `d13bee6` corrige os offsets acumulados na retomada após falha ou queda de etapa (`lb-ds/TODO_CORRECAO_RETOMADA.md`): além do `marcar_falha()`, o `iniciar_etapa()` também regravava o estado sem os offsets. Testes novos falham no código anterior; o puil `lora_full` retreinado repete os 28 `eval_loss` e os acumulados da paridade.
- `37e0ce0` prepara a v0.2.0: versão, `CHANGELOG.md` (0.1.0, 0.1.1 e 0.2.0), `CITATION.cff`, descrição e palavras-chave com o treinamento, `MANIFEST.in` com os `.jsonl` dos testes.
- Decisão 5 (`familia`): nada a fazer (ver a Seção 7).
- Build local (`python -m build`, sem upload): wheel com os 23 módulos de `lbds/treinamento/`, `revisar_saidas` e os 7 entry points; metadados 0.2.0 com o extra `[treino]`; sdist com `CHANGELOG.md`, docs e dados de teste. Suíte completa: 360 testes passando (sem `bert`).
- Falta (usuário): merge da `feat/treinamento` na `main` do lb-ds, push, tag `v0.2.0`, publicação no PyPI e GitHub Release; depois os passos 2 a 4.
- Publicação (usuário): `5556121` (o `test_template_ollama` é pulado sem `transformers`, como no CI, que instala só `lb-ds[dev]`; conferido num venv limpo: 354 passed, 9 skipped), `c035ab7` (data no `CHANGELOG.md`), tag `v0.2.0` e publicação pelo `publish.yml` (TestPyPI → PyPI).
- Validação em ambiente limpo: puil-mini no Colab com o `lb-ds` 0.2.0 instalado do PyPI (sem repositório editável).
- `llms`: `lb-ds==0.2.0` nos requirements (`a14596d`); push da `main` depois da publicação.

