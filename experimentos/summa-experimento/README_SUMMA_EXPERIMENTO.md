> **Autoria do SUMMA.** O SUMMA, resumo estruturado de acórdãos usado neste experimento (a tarefa, o prompt de
> extração em `dados/prompt_summa_raw.txt` e o esquema de 16 campos), é de autoria do **Dr. Amilar Domingos Moreira
> Martins**, mestre e doutor com trabalhos em direito e inteligência artificial: a dissertação de mestrado
> [*Agrupamento automático de documentos jurídicos com uso de inteligência artificial*](https://repositorio.idp.edu.br/entities/publication/25bc7ca9-a2c3-4d50-9d32-9c6d0d71ce1c)
> (IDP, 2018) e a tese de doutorado *Limites Constitucionais à Inteligência Artificial e Limites dos Limites*. Trabalhos do autor no
> [perfil](https://www.escavador.com/sobre/277362353/amilar-domingos-moreira-martins).

> **Numeração.** O número de cada passo é o prefixo dos arquivos dele (`01_*` a `09_*`), como no
> [passo a passo geral](../README_PASSO_A_PASSO.md).

# Passo 01 - Dataset

O primeiro passo é extrair os textos dos acórdãos do portal de dados abertos do STJ. Utilizamos o CKAN para gerar um arquivo `.parquet` com os metadados e os textos selecionados.

Usando o script `util_ckan.py`, utilizamos o arquivo de configuração da extração (`01_extracao.yaml`) para gerar o arquivo `.parquet` contendo os textos extraídos e os metadados dos processos.

**Comando:**
```bash
python ../../src/util_ckan.py --config 01_extracao.yaml --contar   # só conta
python ../../src/util_ckan.py --config 01_extracao.yaml
```

As listas de documentos de cada fold estão em `dados/filtro_documentos_experimento_summa.csv` (folds 1–11)
e `dados/filtro_documentos_experimento_summa_fold12.csv` (fold 12). Para reconstruir o dataset exato a
partir delas, use o notebook [`01_reconstrucao_summa.ipynb`](../../src/ckan_playground/01_reconstrucao_summa.ipynb),
que também roda no Colab, sem GPU: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luizanisio/llms/blob/main/src/ckan_playground/01_reconstrucao_summa.ipynb)
Volume, comparação com o parquet usado no experimento e diferenças esperadas:
[reconstruindo o dataset do summa-experimento](../../src/ckan_playground/README.md#8-reconstruindo-o-dataset-do-summa-experimento).

**Composição dos dados:**
- **Grupo 1:** Dados selecionados para o experimento com 22k documentos estratificados com distância do cosseno de no mínimo `0.15` usando o modelo Athos do STJ. Os 19.712 usados no experimento (folds 1–10) são de 2022–2024, mais 23 acórdãos de janeiro a março de 2025 (18 de treino, 5 de teste).
- **Grupo 2:** Novos documentos posteriores ao treinamento de qualquer um dos modelos utilizados. Conjunto escolhido: acórdãos publicados em `25/05/2026`.

> TODO: Implementar na extração a opção de considerar a distância do cosseno e qtd de itens para extrair, permitindo reprodutibilidade de diversidade diretamente no script de extração.

---

# Passo 02 - Geração de Dados de Treino e Teste

Nesta etapa, geramos os dados processados utilizando os diferentes modelos configurados.

## 2.1 Professor: OpenRouter (Qwen3-235B)
A extração de dados via API OpenRouter para a destilação de conhecimento do modelo Qwen3-235B assegura a propriedade intelectual ao pesquisador, permitindo o uso para treinamento de modelos, conforme os Termos de Serviço vigentes. Foram configuradas as diretrizes restritivas de privacidade, incluindo o opt-out de compartilhamento de dados e o uso de rotas de *Zero Data Retention*, para impedir o aprimoramento de modelos de terceiros.

### Configurações do modelo professor:
- **Versão do modelo:** `qwen/qwen3-235b-a22b-2507:poor`
- **Provider:** `{"quantizations": ["fp8"]}`
- o sufixo :poor ativa no OpenRouter a busca por deployments mais baratos para o mesmo modelo, reduzindo a prioridade do pedido e podendo aumentar o tempo para extração.

**Variáveis de Ambiente:**
- `PESSOAL_OPENROUTER_API_KEY`
- `OPENROUTER_EXTRA`

**Comando:**
```bash
lbds-extrair --config 02_summa_235b.yaml
```

## 2.2 Aluno: Modelo local com vLLM (CISIA - PUCPR)
- **Versão do modelo:** `qwen/Qwen2.5-7B-Instruct`
- **max_model_len:** 38912
- **tensor_parallel_size:** 1
- **dtype:** "auto"
- **quantization:** bitsandbytes
- **load_format:** bitsandbytes
- 1xGPU H100

O modelo precisa estar na máquina antes da extração e do treino. Veja como [baixar e testar o modelo base](../README_PASSO_A_PASSO.md#modelo-base-baixar-e-testar).

**Variáveis de Ambiente (opcional):**
- `HF_TOKEN`

**Comando:**
```bash
lbds-extrair --config 02_summa_7b_hpc.yaml
```

## 2.3 Referência: GPT-5
- **API:** Azure
- **Versão do modelo:** `gpt-5-2025-08-07`
- **Configurações:** Reasoning=Médio / Verbose=Low (extração de referência); como **juiz LLM** usa Reasoning=Médio / Verbose=Low (ver `avaliacao_llm_humana/02_extracao_70.yaml`)

**Variáveis de Ambiente:**
- `OA_KEY`
- `OA_CONTROLE`

**Comando:**
```bash
lbds-extrair --config 02_summa_gpt5.yaml
```

## 2.4 Sabiá-4 (fora das análises)
- **API:** Maritaca (`sabia-4` ou `sabia-4-2026-01-06`); treinamento até 08/2024; janela 128k
- **Cobertura:** só o fold 12, com 468 dos 471 documentos
- **Uso:** nenhum. O Sabiá-5 participa do estudo só como juiz (Passo 07), não como extrator.

**Comando:**
```bash
lbds-extrair --config 02_summa_sabia4.yaml
```

---

# Passo 03 - Realizar comparação entre o professor (ou dados raw) e o modelo base sem treinamento
A realização da comparação gera um arquivo de divisão de treino, teste e validação, que será utilizado nas próximas etapas. 
Outro resultado da comparação é o nível de dificuldade de cada instância de acordo com a performance do modelo base e da quantidade de chaves do item.
Esse arquivo pode ser usado diretamente para o arquivo yaml de treinamento para configuração dos níveis de dificuldade e alvo (treino, teste e avaliação)

```bash
lbds-comparar --config 03_compara_q235_full.yaml
```

**Falhas do zero-shot na divisão.** O YAML usa `ignorar_erro_extracao: true`. Das 143 extrações inválidas do Qwen 7B
sem ajuste:
- **114 ficaram fora da divisão:** 100 dos folds 1–10, 12 do fold 11 e 2 do fold 12;
- **29 permaneceram, todas na faixa difícil:** 27 nos folds 1–10 (15 de treino, 2 de validação e 10 de teste) e 2 no
  fold 11. O motivo de não terem sido excluídas não está registrado.

Por isso, o teste principal subestima a taxa de falhas do `A`. As comparações dos passos 06 e 09 usam
`ignorar_erro_extracao: false`: ali, toda saída inválida conta.

> O [artigo do SAC 2027](https://doi.org/10.1145/3863959.3873286) diz que as falhas de formatação são mantidas como
> instâncias difíceis. Isso vale para o PubMed e o SemClinBr; no Summa, vale só para as 27 acima.

---

# Passo 04 - Treinamento

O modelo-alvo é o **Qwen2.5-7B-Instruct**, que permite validar o framework CL+PT em um modelo de maior capacidade que o experimento PubMed (1.5B), testando escalabilidade.

> 📖 **A malha completa é a mesma dos três experimentos**: 28 protocolos de treinamento (`b`, `c`, `b16` e `d1`–`d25`) + o modelo sem ajuste (`A`), mais o controle auxiliar `b16r8` e as réplicas de calibração `d1a`/`d1b`. O mapa completo, as seis questões de pesquisa e os 12 recortes estão em [README_protocolos.md](../README_protocolos.md) e na tabela gerada automaticamente [RESUMO_EXPERIMENTOS.md](../RESUMO_EXPERIMENTOS.md). As tabelas abaixo cobrem apenas as cinco camadas iniciais (`b`, `c`, `d1`–`d10`); os protocolos `b16`, `b16r8`, `d11`–`d25`, `d1a` e `d1b` seguem os YAMLs homônimos do PubMed/SemClinBr.

As cinco camadas iniciais:

## Perguntas de pesquisa

| Pergunta | Descrição | Recortes (`06_compara_todos.yaml`) |
|---|---|---|
| **Q1** | Efeito do ajuste fino: FT (qualquer variante) produz ganho sobre baseline zero-shot? | `Q1_ajuste_fino` |
| **Q2** | Efeito do CL: a progressão de dificuldade melhora sobre FT direto — e o ganho persiste quando a segmentação é controlada? | `Q2a_cl_controlado`, `Q2b_cl_puro`, `Q2c_granularidade` |
| **Q3** | Direção do escalonamento: FF→LoRA vs LoRA→FF produz desempenhos distintos, com e sem CL? | `Q3a_direcao_com_cl`, `Q3b_direcao_sem_cl` |
| **Q4** | Decomposição: o ganho vem do CL, do escalonamento ou da combinação? | `Q4a_decomposicao`, `Q4b_unfreeze` |
| **Q5** | Direção do currículo: a ordem fácil→difícil importa vs difícil→fácil? | `Q5_anti_curriculo` |
| **Q6** | Custo da fronteira entre etapas: desaparece quando a fronteira é virtual? | `Q6a_fusao`, `Q6b_fusao_granular`, `Q6c_transicao_regime` |

## Camada 1 — Baselines (sem CL, sem escalonamento)

| Proto | Modo | Etapas | Arquivo treino |
|---|---|---|---|
| **A** | Zero-shot (sem treino) | — | — |
| **b** | LoRA direto (dataset completo) | LoRA-completo | `04_treinar_b.yaml` |
| **c** | FF direto (dataset completo) | FF-completo | `04_treinar_c.yaml` |

## Camada 2 — Experimentais (CL + escalonamento de capacidade)

| Proto | Pace | Direção | Etapas | Arquivo treino |
|---|---|---|---|---|
| **D1** | etapas | FF→LoRA | FF-fácil → LoRA-médio → LoRA-difícil → LoRA-completo | `04_treinar_d1.yaml` |
| **D2** | etapas | LoRA→FF | LoRA-fácil → LoRA-médio → LoRA-difícil → FF-completo | `04_treinar_d2.yaml` |
| **D3** | acumulado | FF→LoRA | FF-(≤3) → LoRA-(≤7) → LoRA-tudo | `04_treinar_d3.yaml` |
| **D4** | acumulado | LoRA→FF | LoRA-(≤3) → LoRA-(≤7) → FF-tudo | `04_treinar_d4.yaml` |

## Camada 3 — Ablação: escalonamento sem CL

| Proto | Modo | Etapas | Arquivo treino |
|---|---|---|---|
| **D5** | FF→LoRA, sem progressão | FF-completo → LoRA-completo | `04_treinar_d5.yaml` |
| **D6** | LoRA→FF, sem progressão | LoRA-completo → FF-completo | `04_treinar_d6.yaml` |

## Camada 4 — Ablação: CL sem escalonamento (LoRA-only)

| Proto | Pace | Etapas | Arquivo treino |
|---|---|---|---|
| **D7** | etapas | LoRA-fácil → LoRA-médio → LoRA-difícil → LoRA-completo | `04_treinar_d7.yaml` |
| **D8** | acumulado | LoRA-(≤3) → LoRA-(≤7) → LoRA-tudo | `04_treinar_d8.yaml` |

## Camada 5 — Ablação: anti-currículo (direção inversa, LoRA-only)

| Proto | Pace | Etapas | Arquivo treino |
|---|---|---|---|
| **D9** | etapas | LoRA-completo → LoRA-difícil → LoRA-médio → LoRA-fácil | `04_treinar_d9.yaml` |
| **D10** | acumulado | LoRA-(>7) → LoRA-(>3) → LoRA-tudo | `04_treinar_d10.yaml` |

## Design fatorial

|  | Sem escal. | FF→LoRA | LoRA→FF |
|---|---|---|---|
| **Sem CL** | b, c | D5 | D6 |
| **CL por etapas** | D7 | D1 | D2 |
| **CL acumulado** | D8 | D3 | D4 |
| **Anti-CL etapas** | D9 | — | — |
| **Anti-CL acumulado** | D10 | — | — |

## Parâmetros que variam entre protocolos

| Parâmetro | Valor | Protocolos |
|---|---|---|
| `learning_rate`, etapas LoRA | `2e-5` | todos |
| `learning_rate`, etapas Full | `5e-6` | todos, exceto a etapa de estabilização do `D15` (`1e-6`) e a última etapa de `D19` e `D20` (`3e-6`) |
| `warmup_steps` | 5 | `b`, `b16`, `b16r8`, `c`, `D1`–`D15` |
| `warmup_steps` | 100 | `D16`–`D25` |
| `max_grad_norm` | 1,0 (padrão do lb-ds) | todos, exceto `D19`, `D20` e `D25` |
| `max_grad_norm` | 0,3 | `D19`, `D20`, `D25` |

O efeito dessas diferenças sobre os recortes está em [README_protocolos.md](../README_protocolos.md).

> O artigo do SAC 2027 informa `3e-6` para o regime de unfreeze. Esse valor é só o da última etapa de `D19` e `D20`; as
> três primeiras usam `5e-6`, nos três experimentos.

---

# Passo 05 - Extração com Modelos Treinados

Após a conclusão do treinamento, os modelos ajustados estão salvos em `treinos/`. Para extrair as informações do conjunto de teste com esses pesos treinados, usamos as configurações `05_extracao_*_teste.yaml`.

```bash
# Exemplo para protocolo D1:
lbds-extrair --config 05_extracao_d1_teste.yaml
```

Saídas com JSON inválido são refeitas em até 20 tentativas. As que ainda falham continuam no teste com a nota mínima:
0 nas métricas automáticas e 1 no juiz.

---

# Passo 06 - Comparação dos Resultados

Comparamos as extrações geradas contra o gabarito do professor (Qwen3-235B-A22B-2507). O processo lê os parquets de saída, aplica métricas automáticas (BERTScore e SBERT com o encoder jurídico `stjiris/bert-large-portuguese-cased-legal-mlm-mkd-nli-sts-v1`, ROUGE-L/2, Levenshtein) sobre os campos e os agregados virtuais `Likert` (6 campos críticos) e `MetaDados` (4 campos literais), e roda a análise estatística por recorte: **bayesiana** (`baycomp.CorrelatedTTest`, ROPE calibrada por campo, limiar 0,95) como análise principal e frequentista (Friedman/Wilcoxon-Holm/Nemenyi) apenas exploratória.

| Arquivo | Modelos incluídos | Propósito |
|---|---|---|
| `06_compara_d1ab.yaml` | D1, D1a, D1b | Calibração da ROPE por campo (`00_rope_sugerido.md`) — transcrever para `rope_por_campo` |
| `06_compara_todos.yaml` | A, b, b16, b16r8, c, D1–D25 | Relatório completo: 12 recortes (Q1–Q6) + `Panorama_Geral` (descritivo), ver [README_protocolos.md §5](../README_protocolos.md) |

```bash
lbds-comparar --config 06_compara_d1ab.yaml    # calibra a ROPE
lbds-comparar --config 06_compara_todos.yaml   # compara todos os protocolos
```

---

# Passo 07 - Juiz LLM

O juiz dá uma nota Likert de 1 a 4 a cada extração do teste, comparada com a íntegra do acórdão e sem usar o professor
como gabarito. As notas são geradas e analisadas pelo `07_avaliacao_llm.py`, fora do `lbds-comparar`.

```bash
python 07_avaliacao_llm.py --protocolos d1 --tokens   # estima os tokens antes
python 07_avaliacao_llm.py --protocolos d1 d1a d1b    # avalia (retoma se interrompido)
python 07_avaliacao_llm.py --resumo                   # resumo com a ROPE calibrada nas réplicas
```

- **Juiz principal:** GPT-5 (`gpt-5-2025-08-07`, reasoning médio), com ROPE de 0,0307. O `sabia5` e o `glm52` verificam
  se as conclusões dependem do juiz, cada um com a própria ROPE.
- **Passadas:** uma por protocolo. As 3 rodadas existem só em `avaliacao_llm_humana/`, na validação do juiz.
- **ROPE no artigo:** o [artigo do SAC 2027](https://doi.org/10.1145/3863959.3873286) usa 0,0314, calculada antes de o
  `D1b` ser reavaliado com a inferência posterior ao retreino. A troca para 0,0307 não muda nenhum veredito do artigo.

Parâmetros, perfis de juiz e retomada: [07_avaliacao_llm.md](07_avaliacao_llm.md). Cobertura e resultados de cada juiz:
[INFORMACOES_TREINAMENTO.md §5.2](../INFORMACOES_TREINAMENTO.md).

---

# Passo 08 - Teste final no fold 12: desenho e extração

O SUMMA é o único dos experimentos com um conjunto posterior ao corte de
treinamento dos modelos envolvidos: o **fold 12**, com acórdãos publicados em
25/05/2026. Este passo traz o desenho do teste e a extração; a comparação e a leitura
estão no [Passo 09](#passo-09---teste-final-no-fold-12-comparação-e-leitura).

Os acórdãos do conjunto principal podem estar no pré-treino dos modelos. O artigo do
SAC 2027 registra essa limitação e deixa para trabalhos futuros a avaliação em decisões
posteriores ao corte. O fold 12 faz essa avaliação.

## 8.1 Por que ele existe e onde ele está hoje

Todos os 32 YAMLs de treino e os 31 de extração de teste declaram
`dataset_filtro: {"fold": "<=10"}` no bloco `curriculum.entrada` / `entrada.filtro`.
O filtro atua no carregamento, antes de qualquer etapa, e é por isso que o corpus
efetivo do experimento é **19.712** e não as 22.155 linhas do arquivo de divisão:

| Conjunto | Na divisão | Após `fold <= 10` |
|---|---:|---:|
| Treino | 15.508 | **13.788** |
| Validação | 2.217 | **1.976** |
| Teste | 4.430 | **3.948** |
| **Total** | 22.155 | **19.712** |

Os 2.443 descartados são os folds 11 e 12. O **fold 12 tem 471 documentos**, todos
com gabarito do professor (Qwen3-235B) já gerado e JSON válido — nenhum deles
entrou em treino, validação ou teste de nenhum protocolo.

> ⚠️ **A coluna `alvo` do fold 12 é lixo.** O sorteio da divisão marcou 327 como
> treino, 48 como validação e 94 como teste, mas o filtro `fold <= 10` os removeu
> antes de qualquer uso. Os **471 são igualmente inéditos**. Filtrar por
> `alvo: teste` aqui reduziria o conjunto a 94 documentos e jogaria fora 80% do
> poder estatístico sem nenhum ganho.

**Uso anterior.** 22 dos 471 documentos entraram na validação do juiz contra
avaliadores humanos (`avaliacao_llm_humana/`), só com extrações do `A`, do professor
e do GPT-5. Nenhuma saída dos protocolos treinados foi usada ali.

## 8.2 Desenho: duas análises independentes

O fold 12 **não é somado** ao conjunto de teste. Somar os 471 aos 3.948 estreitaria
o posterior em apenas ~5% (√(3948/4419) = 0,945) e, em troca, eliminaria a
possibilidade de qualquer afirmação out-of-time. São duas análises separadas, sob a
**mesma ROPE**:

| | Análise principal | Confirmatória out-of-time |
|---|---|---|
| Documentos | 3.948 (fold ≤ 10, `alvo: teste`) | 471 (fold 12, **todos**) |
| Período | 2022–2024, mais 5 acórdãos de 2025 | 2026 (posterior ao cutoff) |
| Protocolos extraídos | todos | todos |
| Recortes | os 12 — 104 contrastes | 2 pré-especificados — 12 contrastes, mais 3 de controle entre as réplicas; demais protocolos só em tabela descritiva |
| ROPE | calibrada em D1/D1a/D1b sobre os 3.948 | **a mesma**, sem recalibração |
| Papel de D1/D1a/D1b | calibração da ROPE | controle negativo: não devem sair como diferentes entre si |
| Papel | os vereditos do trabalho | replicação sob documentos não memorizáveis |

**Por que só dois recortes.** Rodar os 104 contrastes em 471 documentos gastaria o
holdout em multiplicidade. Os dois escolhidos carregam as afirmações centrais e já
trazem o próprio controle:

- **`Q2a_cl_controlado`** (`B16`, `D16`, `D18`, `D17`) — ordenação × efeito de bloco
  × custo de fronteira. O `D18` (blocos aleatórios) é o controle negativo: se a
  ordenação replicar em 2026 e os blocos aleatórios não, a confirmação é forte.
- **`Q4b_unfreeze`** (`B`, `C`, `D20`, `D19`) — sinergia CL+PT por descongelamento.

Os outros protocolos são extraídos para a tabela descritiva (média e intervalo por
protocolo). Ela não sustenta veredito sobre pares fora dos dois recortes.

**ROPE fixa.** A ROPE diz qual diferença é irrelevante na prática, e isso não depende
do número de documentos. Recalibrá-la nos 471 a alargaria só por falta de amostra e
usaria o conjunto de teste final para definir o critério que o julga. Valores
herdados da análise principal:

| Medida | ROPE |
|---|---:|
| Métricas automáticas (`rope` / `Likert` / `MetaDados`) | 0,0179 / 0,0153 / 0,0179 |
| Juiz GPT-5 (notas 1–4) | 0,0307 |
| Juiz sabia5 (notas 1–4) | 0,0492 |

**O que esperar com 471 documentos.** O desvio-padrão posterior escala com 1/√n e
fica ~2,9× mais largo que na análise principal. Em amostras de 471 documentos
sorteadas do teste principal, com a ROPE fixa (104 contrastes):

| Medida | Diferenças confirmadas | Equivalências confirmadas |
|---|---:|---:|
| Juiz GPT-5 | 79% | 0% |
| Juiz sabia5 | 95% | 0% |
| BERTScore, `Likert` | 90% | 65% |
| BERTScore, `MetaDados` | 84% | 76% |
| ROUGE-L, `Likert` | 98% | 71% |

Nas notas dos juízes, **não há poder para declarar equivalência**: esses pares sairão
`incerto`, o que é falta de poder e não falha de replicação. As diferenças do
teste principal viraram `equivalente` em 0,0% das amostras. A simulação supõe documentos
parecidos com os do teste principal, e as métricas automáticas usam a comparação de
14/10/2026: são valores indicativos.

**Juízes LLM.** Previstos: GPT-5 e sabia5, sob demanda, conforme custo e tempo.
A cobertura é decidida por esses critérios **antes** de olhar as notas do fold 12,
nunca em função delas. Se não couber avaliar todos, a prioridade é: os 8 protocolos
dos dois recortes; `D1`, `D1a` e `D1b` (controle negativo); `A`, professor e GPT-5
(referências). Cada juiz usa um único modelo e
configuração em todos os protocolos. O juiz sabia5 usa o `mt:S5`, porque o `mt:S5-free` do teste
principal, com o qual a ROPE dele foi calibrada, foi desativado em 18/11/2026.

## 8.3 Extração

Situação: desenho e scripts prontos, execução pendente. No cluster, `job_fold12.sh` roda a
extração e, se ela ficar completa, a comparação do Passo 09.

```bash
python 08_avalia_fold12.py --conferir                 # confere modelos e IDs, sem gravar nada
python 08_avalia_fold12.py                            # extrai (ou retoma) todos os protocolos
```

São extraídos os 31 protocolos nos 471 documentos, com `08_avalia_fold12.py`. Os
pesos são os mesmos da análise principal, sem retreino. A configuração de cada
protocolo é derivada do `05_extracao_<p>_teste.yaml` em um YAML temporário, e só
mudam o filtro e a saída:
```yaml
entrada:
  filtro:
    dataset_filtro: {"fold": 12}   # sem filtro_externo: a coluna alvo não vale aqui
saida:
  arquivo: "saida12/saida_qwen7b(d19)_fold12.parquet"
```
`A`, professor e GPT-5 já têm os 471 documentos extraídos: são recortados das
saídas completas, sem nova inferência. O registro de cada extração (origem, modelo,
versão do lb-ds, erros) fica em `saida12/extracoes_fold12.csv`.

---

# Passo 09 - Teste final no fold 12: comparação e leitura

```bash
lbds-comparar --config 09_compara_fold12.yaml
python 08_avalia_fold12.py --graficos                 # opcional: só redesenha os gráficos da comparação
python 07_avaliacao_llm.py --fold12 --tokens          # estima os tokens antes de chamar o juiz
python 07_avaliacao_llm.py --fold12 --protocolos b b16 c d16 d17 d18 d19 d20 d1 d1a d1b a prof base
```

## 9.1 Roteiro

1. **Comparar** com `09_compara_fold12.yaml`: modelos, campos e métricas do
   `06_compara_todos.yaml`, a ROPE de 8.2 e só os recortes `Q2a_cl_controlado` e
   `Q4b_unfreeze`, mais os 3 contrastes de `Controle_replicas` (`D1`, `D1a`, `D1b`).
   O YAML já trata dois cuidados:
   - filtrar por `dados/filtro_documentos_experimento_summa_fold12.csv` (471), e não
     pela divisão (469): os 2 ausentes dela são os que o zero-shot errou, e
     excluí-los favoreceria o `A`;
   - usar `pasta_parquet: "compara12/"`: o cache de `compara/` é identificado pelo
     nome do parquet e ignora o filtro.

   Para redesenhar só os gráficos, por exemplo depois de atualizar o `lb-ds`, use
   `08_avalia_fold12.py --graficos`. Notas e estatísticas não são recalculadas. O script
   recusa se faltar alguma extração ou se houver extração mais nova que a planilha. O custo até
   o checkpoint do modelo gravado exige um `lb-ds` posterior ao 0.2.1; a versão não altera a
   extração nem as notas.
2. **Avaliar com os juízes**, sob demanda, com `07_avaliacao_llm.py --fold12`. As
   notas ficam em `avaliacao_llm_fold12/<juiz>/`, sem alterar `saida/` nem `saida12/`.
3. **Reportar os dois períodos lado a lado**, mesmos contrastes em duas colunas
   (principal / 2026), com diferença média, intervalo de credibilidade de 95%,
   direção e veredito. Distinguir no texto `incerto` por falta de poder de
   `equivalente` — são leituras diferentes.

> A comparação e os juízes são **de uso único**. O valor do fold 12 vem de nenhum resultado
> dos protocolos nele ter orientado decisões. Rodar, não gostar do resultado e
> reselecionar protocolos, recortes, juízes ou ROPE destrói o holdout.

## 9.2 Leitura dos resultados

**Deriva de distribuição não invalida os contrastes.** Acórdãos de 2026 podem
diferir dos do conjunto principal por outros motivos além do tempo (matéria, redação,
composição do colegiado). Mas a análise é sobre **diferenças pareadas por
documento** entre protocolos: uma deriva que afete todos os protocolos igualmente
cancela no delta. O que ela muda são os escores absolutos, não os contrastes — a
menos que interaja com o protocolo, o que já seria achado. Reportar os escores
absolutos dos dois períodos torna a deriva visível e mensurável.

**Não comparar escores absolutos entre períodos sem normalizar por faixa.** A
estratificação de dificuldade do fold 12 é 162 fácil / 179 médio / 128 difícil
(34/38/27%), contra os 30/40/30 do conjunto principal, porque os percentis foram
calculados globalmente. Isso não afeta os contrastes (pareados dentro do mesmo
conjunto), mas desaconselha a leitura direta entre períodos.

**A referência das métricas automáticas é o professor, não humano.** O que elas confirmam é que
*a concordância com o professor persiste em documentos posteriores ao cutoff* — não
que a qualidade persiste. Mesma ressalva de referência fraca da análise principal.
Os juízes LLM avaliam cada extração contra a íntegra, sem usar o professor como
gabarito, e por isso complementam essa leitura.

**O que isso entrega.** Um controle de contaminação out-of-time sobre documentos
que nenhum dos modelos envolvidos poderia ter memorizado, respondendo
antecipadamente à crítica de que os ganhos do currículo vieram do pré-treino.

---

# Observações Importantes (Dicas de Treinamento)

- **Falhas de extração na comparação**: `ignorar_erro_extracao` decide se as saídas inválidas contam. Com `false`, elas entram com nota 0 e, na divisão, caem na faixa difícil. Com `true`, os documentos com falha são ignorados. O Summa usou `true` na divisão (Passo 03) e `false` nas comparações dos protocolos (Passos 06 e 09).
- **Full Finetuning (Ex: Protocolo C)**: 
  - **Precisão Automática:** O treinamento exige que o modelo seja carregado em pesos nativos e destravados de meia precisão (bfloat16). Para facilitar, ao definir `tipo: "full"` na divisão de currículo do YAML, o framework tem inteligência de **automaticamente forçar `nbits=16`** e recarregar o modelo da VRAM na precisão correta para você, desativando a quantização.
  - **Learning Rate (CRÍTICO):** A taxa de aprendizado do Full FT deve ser menor que a de LoRA: aqui, `5e-6` contra `2e-5`. Taxas altas demais no Full FT explodem os gradientes (Loss NaN ou Inf).
  - **Contexto (max_seq_length):** Em sequências muito longas (ex: 8192, 16384), a instabilidade numérica é amplificada. Certifique-se de que a `learning_rate` está correta na divisão do YAML, pois ela sobrescreve a global. Se a instabilidade persistir, reduza o `max_grad_norm` (padrão 1,0); `D19`, `D20` e `D25` usam 0,3.
- **Liger Kernel Inteligente (Múltiplas GPUs e SDPA)**:
  - O framework possui uma inteligência embarcada para garantir que o **Liger Kernel** calcule a perda corretamente e sem erros (como os problemas de `NaN` no `eval_loss` ou travamentos por *device mismatch*).
  - **Uso sem Flash Attention 2:** Se o `flash_attention_2` não estiver disponível no servidor, a atenção padrão (SDPA) será usada. O sistema desativará automaticamente a *Fused Cross Entropy* do Liger, evitando o bug de `NaN` em 16-bits. É recomendado instalar o flash attention 2 para reduzir consideravelmente o uso de VRAM.
  - **Uso com Múltiplas GPUs:** Ao treinar em 2 ou mais GPUs (`device_map="auto"`), a *Fused Cross Entropy* também é desligada automaticamente para permitir que os parâmetros fluam de forma segura e paralela.
  - Nas duas situações de adaptação, você continua se beneficiando da **economia de VRAM** nas outras operações do Liger (RMSNorm, RoPE, SwiGLU) sem precisar mexer em nada, mas o flash attention 2 combinado com o liger kernel vão economizar VRAM e permitir o treino FF do Qwen 7b em uma H200.

  ## Anotações e Decisões de Projeto
  Apesar de ser possível ultrapassar o limite de 32k no treinamento, foram apenas 22 instâncias de treino e 4 de validação removidas por excederem o tamanho em função dos tokens especiais de formatação.
  A melhor estratégia parece ser focar no treino de instâncias que respeitam o limite base do modelo para evitar criar complicadores para replicação do experimento, dado que qualidade deve estar acima de quantidade.
  > será avaliado como os exemplos acima de 32k se comportam nos testes
  > também serão avaliados como os exemplos de baixa similaridade com o GPT5 se comportam nos testes.

  **Decisões e Parâmetros Extraídos para a Dissertação:**
  - **Estratégia de Amostragem:** O Grupo 1 foi estratificado utilizando distância do cosseno (mínimo de 0.15 via modelo Athos/STJ) para garantir diversidade. O Grupo 2 adotou um corte temporal posterior (acórdãos de 25/05/2026) para evitar *data leakage* durante a avaliação.
  - **Destilação Segura:** A escolha da API do OpenRouter com diretrizes de *Zero Data Retention* garantiu a não retenção de dados e a manutenção da propriedade intelectual. Aceitou-se intencionalmente um trade-off de tempo de resposta via sufixo `:poor` para viabilizar custos do projeto.
  - **Falhas de Formato do Modelo Base:** A divisão foi gerada com `ignorar_erro_extracao: true`. Das 143 falhas do zero-shot, 114 ficaram fora e 29 entraram como casos difíceis (Passo 03).
  - **Estabilidade do Full Finetuning:** Taxas comuns de LoRA explodem o gradiente no Full FT. As etapas Full usam `5e-6`, com as exceções da tabela do Passo 04. O clip de gradientes é 1,0, e 0,3 só em `D19`, `D20` e `D25`.
  - **Engenharia de Hardware/VRAM:** Para gerenciar incompatibilidades de *device mismatch* e `NaN` em 16-bits, optou-se pela desativação cirúrgica da *Fused Cross Entropy* do Liger Kernel em setups multicore ou sem Flash Attention 2, sem perder o ganho de memória nas camadas subjacentes.
