# SemClinBr — prompt de extração e desenho de avaliação

Instanciação do framework CL+PT sobre o corpus **SemClinBr**
(Oliveira et al., *J Biomed Semantics* 2022;13:13 — 1.000 notas clínicas pt-br,
65.129 entidades, 11.263 relações, 100 STYs do UMLS + `Abbreviation` + `Negation`,
2 RTYs: `associated_with` e `negation_of`).

> Os números acima são os do artigo. O release público (`SemClinBr-xml-public-v1`)
> traz **45 508 anotações** nos 1.000 XMLs — é sobre esse total que as taxas de
> §2.1 são calculadas.

Experimento **isolado**: avaliação própria, comparação interna entre protocolos e
comparação externa contra os sistemas publicados sobre o mesmo corpus. 

**Passos do experimento.** O número de cada passo é o prefixo dos arquivos dele. As seções deste
README são temáticas e têm numeração própria: §6 não é o passo 06.

| Passo | Arquivos | Onde está explicado |
|---|---|---|
| 01 Dados | `util_semclinbr.py` | §3, §2.1 e [01_extracao.md](01_extracao.md) |
| 02 Modelo base | `02_semclinbr_7b.yaml` | §1 (prompt) |
| 03 Divisão e dificuldade | `03_compara_gold_full.yaml` | §3, "Quem define treino / teste / validação" |
| 04 Treino | `04_treinar_<p>.yaml` | §2.4 (warmup) e [README_protocolos.md](../README_protocolos.md) |
| 05 Extração no teste | `05_extracao_<p>_teste.yaml` | [passo a passo geral](../README_PASSO_A_PASSO.md) |
| 06 Comparação | `06_compara_d1ab.yaml`, `06_compara_todos.yaml` | §6, Trilha 1 |
| 07 NER-F1 | `07_avaliar_ner.py`, `07_avaliar_ner.yaml` | §6, Trilha 2, §6.1 e §7 |
| 08 Baseline externo | `08_baseline_clinicalnerpt.py`, `08_baseline_clinicalnerpt.yaml` | §2.2 e §5 |

Os comandos de cada passo estão no [passo a passo geral](../README_PASSO_A_PASSO.md), que trata o 08 como parte da etapa 07.
O modelo base, `Qwen2.5-7B-Instruct`, precisa estar na máquina antes do passo 02. Veja como
[baixar e testar o modelo base](../README_PASSO_A_PASSO.md#modelo-base-baixar-e-testar).

---

## 1. Prompt

```text
Extract the structured clinical annotations from the clinical note below in tag <NOTE></NOTE>.

Use only the following semantic types as tags:
Body Location or Region; Body Part, Organ, or Organ Component; Organic Chemical;
Pharmacologic Substance; Quantitative Concept; Qualitative Concept; Temporal Concept;
Intellectual Product; Medical Device; Drug Delivery Device; Disease or Syndrome;
Finding; Injury or Poisoning; Sign or Symptom; Patient or Disabled Group;
Professional or Occupational Group; Population Group; Health Care Related Organization;
Laboratory or Test Result; Clinical Attribute; Diagnostic Procedure; Health Care Activity;
Therapeutic or Preventive Procedure; Abbreviation; Negation.

Return a valid JSON object matching the following schema exactly:
{
  "entities": [
    {
      "id": "integer — sequential, starting at 1, following the order of appearance in the text",
      "text": "string — the span exactly as it appears in the text",
      "tag": "string — semantic type of the span; multiple types separated by |",
      "abbr": "string — expanded form when the span is an abbreviation"
    }
  ],
  "relations": [
    {
      "annotation1": "integer — id of the source entity",
      "annotation2": "integer — id of the target entity",
      "reltype": "string — associated_with or negation_of"
    }
  ]
}

If no entity or relation is present, return an empty list. If a field does not apply, return an empty string. Do not hallucinate information.
Make sure to extract the spans exactly as they appear in the original text, preserving spelling, accentuation and casing, and to list them in the order in which they appear in the text.

<NOTE>
<<--TEXTO-->>
</NOTE>
```

### Por que o inventário de rótulos está presente

Os sistemas com que se compara — CRF de Souza et al. e BioBERTpt de Schneider
et al. — são *sequence labelers* supervisionados: conhecem o conjunto de rótulos
por construção. Um protocolo que precisasse adivinhar o inventário produziria um
número baixo por um motivo alheio à capacidade do modelo, inviabilizando a
comparação externa. Fornecer o vocabulário iguala essa condição.

**Escopo da lista.** Os 25 rótulos acima cobrem a maior parte das anotações.
O prompt real (`dados/prompt_semclinbr.txt`) usa o inventário derivado do
corpus: **89 rótulos** (`dados/inventario_semclinbr.csv`), com cobertura 1,0 —
ver §3, "Inventário de rótulos".

### Idioma

Instrução em inglês. O vocabulário de saída é integralmente inglês (nomes de STY
do UMLS, `associated_with`, `negation_of`); traduzir só a moldura criaria mistura
sem ganho. 

---

## 2. Decisões de projeto

| Questão | Decisão | Justificativa |
|---|---|---|
| Offsets (`start`/`end`) | **Fora do JSON**; resolvidos por pós-processamento determinístico | LLM autorregressiva não conta caracteres de forma confiável; a contagem viraria ruído de métrica, não sinal de extração |
| `id` das anotações | LLM gera **1..n** em ordem de aparição | Viabiliza o alinhamento por cursor; os ids originais (1259, 1260…) são arbitrários e não avaliáveis |
| Nomes dos campos | `tag`, `abbr`, `annotation1`, `annotation2`, `reltype` | Atributos nativos do XML — a conversão JSON→XML fica quase identidade |
| `tag` multi-rótulo | **String com `\|`**, como no XML | Evita divergência de formato entre gabarito e alvo |
| Canonicalização | `text` reescrito a partir do offset após alinhar | O span é a autoridade, não a cópia do modelo; garante round-trip exato |

### 2.1. Limpeza de offsets do corpus

Os offsets de anotação do SemClinBr são inconsistentes. `parse_semclinbr_xml`
os corrige em **duas etapas**: primeiro decide em que espaço o documento gravou
os offsets, depois fixa a posição de cada entidade numa **passada única**
(`resolver_span`), sempre validando contra o atributo `text` do XML.

**Etapa 1 — espaço de offsets (por documento).** Parte do corpus grava offsets
sobre o texto CRLF original, parte sobre o texto LF (pós-normalização XML 1.0
§2.11). `_escolher_espaco_offsets` pontua **todas** as anotações do documento
nos dois espaços e fica com o que validar mais; empate mantém LF (conservador).
Resultado: **421 documentos em CRLF**, 579 em LF.

> Duas condições tornam a pontuação sensível e por isso ela percorre **todas**
> as anotações com a comparação tolerante de `_spans_compativeis`: anotações
> que caem antes da primeira quebra de linha validam nos dois espaços e não
> discriminam nada, e documentos com entidades XML duplamente escapadas
> (`&amp;gt;`) não casam contra o atributo `text` cru. Amostrar poucas
> anotações, ou comparar sem tolerância, escolhe LF indevidamente em 26
> documentos — 932 anotações perdidas.

**Etapa 2 — passada única de ajuste (`resolver_span`).** Para cada entidade,
da correção nula à maior, parando na primeira que valida:

| Ordem | Ajuste | O que corrige | Entidades |
|---|---|---|---|
| 1 | `exata` | offset já correto | 45 061 (99,02%) |
| 2 | `trim` | whitespace nas bordas do span | 0 (0,00%) |
| 3 | `shift` | borda deslocada em até **`raio_ajuste` caracteres** para a esquerda e/ou direita | 421 (0,93%) |
| 4 | `descartada` | nenhum candidato valida — entidade removida | 26 (0,06%) |

**Preservadas: 45 482 de 45 508 (99,94%)**, com `raio_ajuste=2` (o padrão).
As relações que referenciam entidades descartadas também são removidas
(11 458 relações preservadas).

O deslocamento é dominado por um padrão único: **387 casos de `(−1, 0)`**, a
borda esquerda um caractere adiantada (`"ORADA"` anotado para `"CORADA"`), mais
18 de `(−1, −1)`; o raio 2 acrescenta 16 casos (9 de `(−2, 0)`, 3 de `(−2, −2)`,
3 de `(−2, −1)`, 1 de `(−1, −2)`). O raio é parametrizável
(`parse_semclinbr_xml(..., raio_ajuste=2)`); `raio_ajuste=1` cobre só o erro de
um caractere e `0` desliga o ajuste. O relatório sempre imprime o raio efetivo.

O `trim` nunca resgata uma entidade sozinho (0 casos) porque a comparação com o
atributo `text` já ignora whitespace — mas ele **é** carregado: atua em 43 spans
*depois* do deslocamento, encostando a borda no token (`"IRC "` → `"IRC"`).

**Critério de validação e descarte:** o span resultante é comparado com o
atributo `text` do XML ignorando whitespace e entidades XML (`&gt;`, `&lt;`,
`&amp;`) — a ferramenta de anotação tokeniza o atributo ao salvar (`"35 , 7ºC"`
em vez de `"35,7ºC"`). As 26 descartadas restantes são irrecuperáveis de fato: o
texto foi editado após a anotação (ex: doc 8965, atributo `"TRAUMATISMOS NAO
ESPECIFICADOS"` contra o span `"TRAUMATISMOS MULTIPLOS NAO ESPECIFICADOS"`).

**Invariante garantida:** toda entidade preservada satisfaz
`_spans_compativeis(texto[start:end], text)`. O parquet de treinamento é gerado
a partir desses offsets já corrigidos — `xml_to_target_json` reescreve o campo
`text` a partir do span, então o gabarito carrega o texto real da nota.

**Relatório de qualidade:** cada exportação (parquet/CSV) gera um `.md` com o
mesmo nome base (`dados/semclinbr.md`, `saidas/saida_semclinbr_gold.md`) com o
resumo acima, a distribuição dos deslocamentos aplicados e a lista individual
das entidades ajustadas e descartadas.

### 2.2. Comparação com baseline externo (ClinicalNERpt)

Para contextualizar a performance dos nossos modelos (LLM generativa),
comparamos com os **modelos ClinicalNERpt** do HAILab-PUCPR
(`pucpr/clinicalnerpt-*` no HuggingFace), que são sequence labelers
(BertForTokenClassification) fine-tunados sobre o BioBERTpt com dados do
SemClinBr.

**Estrutura da comparação:** o script [`08_baseline_clinicalnerpt.py`](file:///mnt/d/wsl_dev/llms/experimentos/semclinbr-experimento/08_baseline_clinicalnerpt.py)
gera uma **tabela mestra consolidada invertida**:
- **Linhas:** protocolos (ClinicalNERpt, A até D25 e Gold).
- **Colunas:** as 6 categorias clínicas cobertas pelos modelos baseline: 4 Semantic Types (Farmaco, Doenca, Diag., Dispositivo) e 2 Semantic Groups (Quimicos, Desordens), além da coluna de Média Macro.
- **Células:** no padrão `Micro F1 (Mediana F1)`.
- **Exportação:** Markdown ([`comparacao_baseline.md`](file:///mnt/d/wsl_dev/llms/experimentos/semclinbr-experimento/saidas/avaliacao_ner/comparacao_baseline.md)), Planilha Excel ([`comparacao_baseline.xlsx`](file:///mnt/d/wsl_dev/llms/experimentos/semclinbr-experimento/saidas/avaliacao_ner/comparacao_baseline.xlsx)) e CSV.

**Tratamento de Subwords do BERT:** os modelos do HuggingFace rotulam subwords
WordPiece com prefixos `B-` em fragmentos contíguos (ex.: `prop`, `##of`, `##ol`).
A função `merge_contiguous_tokens` unifica automaticamente fragmentos adjacentes
para reconstruir os spans de palavras completas, evitando fragmentação espúria.

**Limitações importantes do baseline:**
1. **Cobertura parcial de STYs:** Cada `clinicalnerpt-*` cobre apenas **1 tipo de entidade ou grupo**. Foram avaliados 6 modelos especialistas contra os nossos modelos LLM, que extraem todas as 89 categorias do SemClinBr e suas relações simultaneamente.
2. **Split de treino desconhecido:** Schneider et al. não publicaram a divisão treino/teste usada para treinar os clinicalnerpt. Não há garantia de que o split de teste não esteve no treino original deles.

---

### 2.3. Achado Metodológico: O Teto Empírico (0.998) do Gabarito Gold e a Ambiguidade Posicional

Na tabela mestra de comparação, o protocolo **Gold** atinge **0.998** de Micro F1 (em vez de 1.0000). Este comportamento foi rigorosamente auditado e documenta uma característica fundamental da avaliação de LLMs generativas:

1. **Comparação 100% Simétrica:** Para manter a integridade da comparação, o protocolo Gold **não** foi avaliado lendo as coordenadas físicas de caractere diretamente do XML. Ele passou pelo mesmo pipeline de todos os modelos LLM:
   $$\text{XML Gold} \;\longrightarrow\; \text{JSON puro (apenas texto e tipo)} \;\xrightarrow{\text{alinhar\_entidades}}\; \text{Busca de spans no texto}$$

2. **Identificação Semântica Perfeita (100%):** O gabarito via JSON recuperou **100% das entidades e classes clínicas** (575 de 575 farmacológicos, 415 de 415 procedimentos, 322 de 322 dispositivos — $Pred == Gold$). Não há erro de extração ou classificação.

3. **Origem da Diferença (0,2%): Ambiguidade Posicional de Termos Repetidos:**
   A métrica *Strict Match* exige correspondência exata de coordenadas de caractere (`start` e `end`). Quando termos idênticos ou siglas ultra-curtas aparecem múltiplas vezes no mesmo prontuário, a ausência de coordenadas no JSON gera uma ambiguidade posicional inevitável:
   - **Termos Aninhados e Prefixos (ex.: Doc 9197):** O texto contém `"CURATIVO TIPO CAPACETE"` (pos. 102..124) e, adiante, a palavra `"CURATIVO"` isolada (pos. 126..134). No XML, ambas foram anotadas. Ao alinhar a menção avulsa `"CURATIVO"` a partir do JSON, o alinhador encontrou o prefixo em 102..110, gerando um pequeno deslocamento de span.
   - **Siglas e Letras Curtas Repetidas (ex.: Docs 9048, 9159, 9782):** Siglas de 1 a 2 letras como `"RX"` (*RX CONTROLE* vs. *RX* avulso), `"AP"` (*Aparelho Pleuropulmonar* / *Ausculta Pulmonar*) ou `"A"` ocorrem diversas vezes no texto clínico (muitas vezes como palavras ou preposições comuns). O alinhador textual pode selecionar uma ocorrência anterior àquela que o anotador humano marcou especificamente.

4. **Consequência Teórica (*Upper Bound*):**
   O valor de **0.998 representa o teto empírico máximo** de qualquer arquitetura generativa baseada em extração textual pura sobre o SemClinBr: 0,2% das discrepâncias posicionais são intrínsecas à colisão de strings idênticas no mesmo documento quando desvinculadas de coordenadas no JSON.

### 2.4. Warmup proporcional ao tamanho do corpus (D16–D25)

**Problema.** Os protocolos D16–D25 foram desenhados com `warmup_steps: 100`
(rampa após reset de otimizador, padrão ReLoRA), valor calibrado para o PubMed e
o SUMMA. O SemClinBr tem ~21× menos steps por protocolo (697 documentos de treino
contra 13.788 no SUMMA), e o mesmo valor absoluto ficou maior que as etapas: em D16–D20
o warmup ocupava 114–357% de cada etapa e o LR **nunca atingiu o pico** (máx.
27–87% de 2e-5); na fusão (D21–D25) ocupava 57% (D21–D23) e 21% (D24–D25) do run.
Os treinos originais desses protocolos **não são comparáveis** aos mesmos
protocolos no PubMed e no SUMMA.

**Correção.** `warmup_steps: 5` e `fusao.warmup_grupo_steps: 5` em D16–D25. O
critério é preservar a **forma da curva de LR em função do progresso do treino**
(fração dos steps em warmup), não o número absoluto de steps. O princípio da tese
é aplicar protocolos idênticos em cada experimento, e não comparar experimentos
diretamente; protocolo idêntico, aqui, significa a mesma oportunidade de
aprendizado relativa:

| Etapa / run | PubMed (warmup 100) | SUMMA (warmup 100) | SemClinBr original (100) | SemClinBr corrigido (5) |
|---|---|---|---|---|
| D16 `completo-n` | 100/938 = 10,7% | 100/861 = 11,6% | 227% | 5/44 = 11,4% |
| D17/D19 `fácil` | 100/560 = 17,9% | 100/516 = 19,4% | 357% | 5/28 = 17,9% |
| D17/D19 `médio` | 100/752 = 13,3% | 100/692 = 14,5% | 278% | 5/36 = 13,9% |
| D18 `bloco-n` | ~16% | ~17% | 333% | 5/30 = 16,7% |
| D17–D19 `completo` | 100/1876 = 5,3% | 100/1722 = 5,8% | 114% | 5/88 = 5,7% |
| D21–D23 (fusão) | 100/3749 = 2,7% | 100/3442 = 2,9% | 57% | 5/175 = 2,9% |
| D24–D25 (fusão) | 100/10291 = 0,97% | 100/9467 = 1,06% | 21% | 5/478 = 1,05% |

Steps reais extraídos do evento `train_begin` de `training_metrics.jsonl`.
`warmup_grupo_steps` (rampa de cada grupo ao acordar no gating) segue a mesma
razão (100/21 ≈ 5).

**Efeito nas análises.**

- Dentro do SemClinBr, os protocolos A (b, c, D1–D15, warmup 5) e B (D16–D25)
  passam a ter o mesmo warmup absoluto: o confundimento de warmup nos recortes
  Q2a, Q4b, Q6a e Q6b desaparece aqui, mas permanece no PubMed e no SUMMA (5 ×
  100). O confundimento de clipping (0.3 em D19, D20, D25) não muda.
- Ressalva inversa, não corrigida: na família A, warmup 5 ocupa ~0,1% do run no
  PubMed/SUMMA e ~3% no SemClinBr (até 50% da etapa de 10 steps em D11/D12). O
  efeito é pequeno, pois o pico é atingido em 5 steps em todos os casos; os
  protocolos foram mantidos como estão e a diferença é declarada aqui.
- Os treinos originais com warmup 100 devem ser preservados renomeados (ex.:
  `(d16)_warmup100`) como registro; os resultados reportados no artigo e na
  dissertação usam a versão corrigida.


---

## 3. Preparação do dataset (`CorpusSemClinBr`)

```python
from util_semclinbr import CorpusSemClinBr

corpus = CorpusSemClinBr("dados/SemClinBr-xml-public-v1")
corpus.inventario_tags()
corpus.exportar("dados/")
```

### Quem define treino / teste / validação

**Uma única fonte: `dados/divisao_Gold_Qwen7B.csv`, gerada pelo passo 03**
(`03_compara_gold_full.yaml`). A comparação calcula a dificuldade de cada
documento a partir das métricas do modelo base contra o gabarito e grava, num
só arquivo, as colunas `id`, `alvo` (`treino` / `teste` / `validacao`),
`dificuldade` e `dificuldade_int`. Todos os passos seguintes se apoiam nele, e
**apenas nos ids que constam nele**:

| Passo | Como consome a divisão |
|---|---|
| 04 — treino | `curriculum.divisao[].arquivo: dados/divisao_Gold_Qwen7B.csv`, com `dataset_filtro: {"dificuldade": ...}` por bloco curricular |
| 05 — extração no teste | `entrada.filtro.filtro_externo` → `arquivo: divisao_Gold_Qwen7B.csv`, `dataset_filtro: {"alvo": "teste"}` |
| 06 — comparação | `configuracao_comparacao.filtro` → mesmo arquivo, `dataset_filtro: {"alvo": "teste"}` |
| 07 — avaliação NER | `corpus.divisao` / `corpus.split` |
| 08 — baseline externo | `corpus.divisao` / `corpus.split` |

`util_semclinbr.py` **não divide o corpus** e a divisão **não é coluna do
parquet** — é sempre o arquivo do passo 03. Manter uma única fonte é o que
impede data leakage: duas divisões sorteadas independentemente sobre o mesmo
corpus divergem, e um filtro que use a divisão errada monta um "teste" com
documentos que o modelo viu no treino.

**Ordem de execução:** `python util_semclinbr.py` → 02 (extração do modelo
base sobre os 1.000 documentos) → 03 (**gera a divisão**) → 04 → 05 → 06 / 07 / 08.

### Inventário de rótulos

`inventario_tags()` deriva os 89 rótulos do prompt do **corpus inteiro**, não de
um split. O prompt é, portanto, uma propriedade do corpus, fixada antes de
existir qualquer divisão.

Isso é deliberado, e é o que mantém a comparação controlada. O protocolo A
(zero-shot, `saida_semclinbr_7b.parquet`) não é só o instrumento que calibra a
dificuldade no passo 03: ele é `baseline: true` no passo 06, comparado contra B,
C e todos os D*. Num desenho pareado, o prompt é o estímulo — se o baseline
rodasse com um inventário e os tratamentos com outro, a diferença entre eles
deixaria de ser atribuível só ao protocolo. Derivar o inventário do treino
também seria circular: a saída de A define a dificuldade, que define o split,
que definiria os rótulos do treino, que definiriam o prompt que gerou a saída
de A.

**O custo, declarado.** Quatro STYs do corpus ocorrem apenas no split de teste
— `Physical Object` (×2), `Behavior`, `Regulation or Law`, `Social Behavior` —,
somando **5 de 8.699 anotações de teste (0,06%)**. Listá-los no prompt é
vazamento de *metadado*, não de rótulo por instância: o prompt não informa qual
documento tem qual rótulo. Na prática os modelos ajustados sequer conseguem
emiti-los, porque esses tipos nunca aparecem nos alvos de treino — o efeito
real fica abaixo desse teto já desprezível.

A cobertura do inventário é, assim, **1,0**: nenhuma anotação do corpus tem
rótulo fora do prompt.

### Dataset gerado

| Coluna | Conteúdo |
|---|---|
| `id` | nome do arquivo XML, sem extensão |
| `texto` | conteúdo de `<TEXT>` |
| `resposta` | gabarito JSON serializado, com os offsets já corrigidos (§2.1) |
| `prompt` | prompt com o inventário e o texto injetados (só com `incluir_prompt=True`) |
| *extras* | `n_entidades`, `n_relacoes`, `n_rotulos_distintos`, `n_multirotulo`, `n_chars`, `n_tags_fora_do_prompt` |

As colunas extras alimentam o componente estrutural do proxy $S_i$ e podem ser
descartadas se não forem usadas.

### Arquivos de saída

| Arquivo | Papel |
|---|---|
| `semclinbr.parquet` (ou `.csv`) | o dataset acima |
| `semclinbr.md` | relatório de qualidade das anotações (§2.1) |
| `prompt_semclinbr.txt` | prompt com o inventário já injetado |
| `inventario_semclinbr.csv` | `rotulo`, `frequencia_corpus` |
| `saidas/saida_semclinbr_gold.parquet` | gabarito no formato do framework (`chave`, `resposta`, `erro`) — é o `modelo_base` dos passos 03 e 06 |
| `saidas/saida_semclinbr_gold.md` | o mesmo relatório de qualidade, junto do gabarito |

Nenhum arquivo de divisão é gerado aqui. O prompt é gravado junto com os dados
de propósito: **o inventário é derivado do corpus**, então sem esse arquivo o
experimento não é reprodutível.

---

## 4. Pipeline

```
XML original ──parse_semclinbr_xml──> Documento (com offsets)
                                        │
                                        ├─> xml_to_target_json ──> gabarito (ids 1..n, sem offsets)
                                        │                              │
                                        │                        prompt + gabarito
                                        │                              │
                                        │                         [SFT / inferência]
                                        │                              ▼
                                        │                     avaliar_documento(...)
                                        │                              │
                                        │            uma linha de métricas por (doc, protocolo, seed)
                                        │                              ▼
                                        │                    análise estatística pareada
                                        │
                                        └─> json_para_xml ──> saída no formato nativo do corpus
```

**Alinhamento.** A busca de cada entidade parte do `start` da anterior (não do
`end`), permitindo spans aninhados (`CURATIVO` dentro de `CURATIVO COM CARVÃO
ATIVADO`) sem quebrar a ordem. Cascata: exata → tolerante a espaços → fuzzy
(0,90) → global → falha.

**Duas taxas de robustez**, reportadas à parte para não virarem F1 zero
silencioso: *falha de parsing JSON* e *não-alinhamento* (span alucinado).

---

## 5. Comparação com o SemClinBr original

### 5.1 O que é comparável

| Sistema original | Métrica | Valor | Nossa métrica correspondente |
|---|---|---|---|
| Souza et al. (CRF) — Pharmacologic Substance | F1 exact | 0,84 | `avaliar_por_sty(modo="strict")` |
| Souza et al. (CRF) — Abbreviation | F1 exact | 0,71 | idem |
| Souza et al. (CRF) — SGR Disorder | F1 exact | 0,76 | `avaliar_por_sgr(modo="flexible")` |
| Souza et al. (CRF) — SGR Procedure | F1 exact | 0,70 | idem |
| BioBERTpt vs. CRF | Δ | +2,1 acc / +11,2 rec / +7,4 F1 | delta entre protocolos |
| Dalloux et al. — pista de negação | F1 | 92,63 | `avaliar_por_sty` no rótulo `Negation` |
| Dalloux et al. — escopo (parcial / exato) | F1 | 84,78 / 83,25 | `avaliar_relacoes` em `negation_of` |

### 5.2 O confundidor que precisa ser declarado

**Os números publicados não vêm do mesmo split.** Souza et al. usaram
"different fragments of our corpus and different annotation granularities";
o BioBERTpt tampouco documenta um split idêntico ao que você vai montar. Uma
tabela lado a lado é, portanto, **indicativa, não controlada** — e isso precisa
estar escrito na legenda, não escondido.

Duas formas de transformar isso em contraste real, em ordem de custo:

1. **Rodar o BioBERTpt no seu split de teste.** O modelo é público
   (`pucpr/biobertpt-clin` / `pucpr/biobertpt-all` no HuggingFace); um fine-tune
   de NER sobre o seu split de treino custa minutos de GPU e produz o baseline
   supervisionado **na mesma partição**, avaliado pelas mesmas quatro métricas.
   Isso converte a comparação externa em contraste pareado legítimo, elegível
   para Wilcoxon junto com os demais protocolos.
2. **Reimplementar o CRF** (sklearn-crfsuite, features do artigo de Souza et al.)
   como segundo baseline supervisionado no mesmo split. Mais barato ainda, e
   ancora o extremo inferior.

Recomendação: fazer (1). Com BioBERTpt-no-seu-split, a tabela de resultados passa
a ter um baseline de referência da literatura *dentro* do desenho pareado, e os
números publicados viram apenas contexto na discussão.

### 5.3 O IAA não é teto

Tentador usar IAA strict = 0,708 como teto de desempenho. O próprio artigo
desautoriza: cita Reidsma e Carletta ao afirmar que algoritmos de ML toleram
dados de baixa confiabilidade e que métricas de acordo são preditores fracos de
desempenho, e reproduz Roberts et al. — o IAA entre anotadores duplos não
fornece limite superior para o sistema, apenas indica quão difícil é a tarefa
de reconhecimento. Trate o IAA como **referência de dificuldade**, não como
teto; um protocolo que supere 0,708 em strict não está "acima do humano".

### 5.4 Segmentação gold/silver

O silver (387 docs, IAA ≤ 0,67) é ruído de rótulo conhecido. Decisão:

- **(a)** só gold no teste, gold+silver no treino — protege a validade da
  métrica final e ainda testa o CL sob ruído;
- **(b)** estratificar por gold/silver em todos os splits e reportar as faixas
  separadas — o contraste vira achado sobre robustez a ruído de rótulo.

Recomendação: **(a)** como principal, **(b)** como análise secundária.

---

## 6. Variável primária e análise inferencial

Duas trilhas sobre as **mesmas saídas** (`saidas/*.parquet`):

**Trilha 1 — `06_compara_todos.yaml` (comum aos três experimentos).** Métricas
ROUGE-L e ROUGE-2 sobre os agregados virtuais `Entidades` (entities.text/tag/abbr —
alvo atômico), `Relacoes` (relations.reltype — alvo composto) e `(global)`; os ids
(`id`, `annotation1`, `annotation2`) ficam fora de propósito. É a trilha que ordena o
currículo (passo 03) e alimenta a **análise bayesiana por recorte** (análise
principal: `baycomp.CorrelatedTTest`, ROPE calibrada por campo via
`06_compara_d1ab.yaml`, limiar 0,95); Friedman/Wilcoxon/Nemenyi só exploratórios.

**Trilha 2 — `07_avaliar_ner.py` / `07_avaliar_ner.yaml` (específica do corpus).**
F1 de reconhecimento de entidades por documento, para comparabilidade com os
sistemas publicados:

| Item | Definição |
|---|---|
| Unidade de análise | documento de teste (desenho pareado: todos os protocolos veem os mesmos documentos) |
| **Variável primária da trilha** | **F1 strict por documento** (`f1_strict`) |
| Complementares | lenient, flexible, relaxed, span exato/parcial, F1 de relações |
| Estatística | Friedman + Wilcoxon (Holm) + $r = \lvert z \rvert / \sqrt{n}$ — **exploratória** (P6: o bayesiano da trilha 1 é a fonte dos vereditos) |
| Robustez | taxa de falha de parsing e taxa de não-alinhamento por protocolo |
| Piso de viabilidade | 0,70 (`piso_viabilidade`), fixado antes dos resultados |

Escolha do strict como primária: é a métrica mais exigente e a que menos depende
do mapeamento STY→SGR (que é uma escolha nossa, não do corpus). Declarar a
hierarquia antes de olhar os resultados; divergências entre strict e relaxed são
**achados** sobre onde o erro se concentra (fronteira de span vs. escolha de
rótulo), não inconsistências.

### 6.1. Como a avaliação NER é executada (`07_avaliar_ner.py`)

O script [`07_avaliar_ner.py`](file:///mnt/d/wsl_dev/llms/experimentos/semclinbr-experimento/07_avaliar_ner.py) é a implementação da **Trilha 2** — produz F1 de reconhecimento de entidades por documento, comparável aos sistemas publicados sobre o SemClinBr. Roda **em paralelo** ao passo 06 (que mede similaridade textual via ROUGE/BERTScore), consumindo os **mesmos parquets de saída** dos passos 02 e 05.

```
python 07_avaliar_ner.py --config 07_avaliar_ner.yaml
```

#### 6.1.1. Entradas

| Entrada | Origem | Papel |
|---|---|---|
| Parquets de saída (`saidas/*.parquet`) | Passos 02 (modelo base) e 05 (modelos treinados) | Predições brutas — cada linha tem `chave` (id do documento) e `resposta` (JSON gerado pela LLM) |
| XMLs do corpus (`dados/SemClinBr-xml-public-v1/`) | Corpus original | Gabarito **com offsets de caractere** — é a autoridade posicional |
| Divisão (`dados/divisao_Gold_Qwen7B.csv`) | Passo 03 | Define quais ids são `teste`; traz a coluna `dificuldade` para o recorte por faixa (§7.3) |
| SemGroups (opcional) | UMLS `SemGroups.txt` | Mapa STY→SGR oficial; sem ele, vale o mapa embutido em `util_semclinbr.py` |

O YAML [`07_avaliar_ner.yaml`](file:///mnt/d/wsl_dev/llms/experimentos/semclinbr-experimento/07_avaliar_ner.yaml) declara todos os caminhos, as colunas dos parquets (`campos_parquet: {id: chave, resposta: resposta}`), a métrica primária (`f1_strict`), as métricas complementares, o piso de viabilidade (`0.70`) e a lista de protocolos avaliados (A, B, B16, B16R8, C, D1–D25) — cada um apontando para o parquet correspondente.

#### 6.1.2. Pipeline por documento

Para cada documento de teste e cada protocolo, o pipeline segue a cadeia:

```
resposta bruta (string JSON)
        │
  carregar_predicao()          ← faz parse do JSON; se falhar → falha_parsing=True, F1=0
        │
  alinhar_entidades()          ← busca os spans no texto: exata → tolerante → fuzzy → global
        │
  avaliar(gold, pred, modo)    ← computa P/R/F1 para cada um dos 4 modos
        │
  avaliar_spans(gold, pred)    ← F1 de detecção de span (ignorando rótulo)
        │
  avaliar_relacoes(doc, pred)  ← F1 de relações (ancoradas em span, não em id)
        │
  avaliar_documento()          ← consolida TUDO numa única linha de métricas
```

**`carregar_predicao()`** tenta fazer parse do JSON bruto gerado pela LLM. Se o JSON é inválido ou está ausente, o documento é marcado com `falha_parsing=True` e **todos os F1 são zerados** — mas a falha é contabilizada separadamente na `taxa_falha_parsing`, sem virar F1 zero silencioso.

**`alinhar_entidades()`** recebe o texto do documento e a lista de entidades previstas (que têm `text` e `tag` mas **não** offsets de caractere). Busca cada span no texto original em cascata: **(1)** match exato → **(2)** match tolerante a espaços → **(3)** busca fuzzy (ratio ≥ 0,90) → **(4)** busca global (do início do texto) → **(5)** falha. A busca parte do `start` da entidade anterior (cursor), não do `end`, permitindo spans aninhados (ex.: `"CURATIVO"` dentro de `"CURATIVO COM CARVÃO ATIVADO"`). Ao alinhar, o campo `text` é **reescrito** a partir do offset encontrado — o span do texto original é a autoridade, não a cópia do modelo.

#### 6.1.3. Os quatro modos de matching (F1 por entidade)

Cada modo define duas dimensões: **(a)** exigência de span e **(b)** granularidade de rótulo.

| Modo | Span | Rótulo | Interpretação |
|---|---|---|---|
| **strict** | Exato (`start == start` e `end == end`) | STY exato (conjunto idêntico de tags) | A mais exigente — **variável primária** |
| **lenient** | Parcial (sobreposição → meio-acerto) | STY exato | Isola o erro de **fronteira de span** |
| **flexible** | Exato | SGR (Semantic Group — agrupamento mais amplo) | Isola o erro de **granularidade de rótulo** dentro do mesmo grupo |
| **relaxed** | Parcial | SGR | A mais tolerante — mede o reconhecimento "semântico" geral |

Adicionalmente:
- **`f1_strict_overlap`**: como o strict, mas aceita **interseção não-vazia** de conjuntos de rótulos em vez de igualdade exata — diagnóstico de erro de multi-rótulo.
- **`f1_span_exato` / `f1_span_parcial`**: F1 de detecção de span **ignorando** o rótulo — quanto da capacidade de detecção é puramente posicional.
- **`f1_relacoes`**: F1 de relações, ancoradas nos spans das entidades (não nos ids numéricos). `associated_with` é tratada como simétrica (não-direcionada); `negation_of` é direcionada.

**Matching guloso com prioridade:** para cada entidade do gabarito, o algoritmo procura primeiro um match exato de span entre as predições não usadas; só se não houver match exato (e o modo permitir parcial) é que tenta sobreposição parcial (valendo 0,5 acerto). A precisão usa como denominador as entidades preditas **alinhadas + não-alinhadas** — spans alucinados que não casam com nenhuma posição no texto contam contra a precisão.

#### 6.1.4. Detalhamento por rótulo (STY e SGR)

Além das métricas agregadas por documento, o script computa:

- **`avaliar_por_sty()`** — F1 por *Semantic Type* (modo `strict`): filtra gabarito e predição pelas entidades que contêm cada rótulo e computa P/R/F1, comparável à Fig. 4 de Souza et al.
- **`avaliar_por_sgr()`** — F1 por *Semantic Group* (modo `flexible`): mesma lógica, mas agrupando STYs em SGRs do UMLS, comparável aos resultados de Souza et al. para "Disorder" e "Procedure".

Apenas rótulos **presentes no gabarito** do documento entram na contagem — F1 de um rótulo que o documento não tem mediria alucinação, não reconhecimento.

#### 6.1.5. Saídas produzidas

| Arquivo | Conteúdo | Seção do README |
|---|---|---|
| `compara/ner/metricas_ner.parquet` | Uma linha por (documento × protocolo), com todas as métricas e indicadores de robustez | — |
| `compara/ner/tabela_ancora.csv` | Mediana [IQR] por protocolo, Micro F1, viabilidade com IC 95% Wilson | §7.1 e §7.5 |
| `compara/ner/por_rotulo.csv` | Mediana de F1 por STY e por SGR, por protocolo | §7.2 |
| `compara/ner/por_dificuldade.csv` | Tabela-âncora recortada por faixa de dificuldade (fácil / médio / difícil) | §7.3 |
| `compara/ner/decomposicao_erro.csv` | Diferenças medianas entre pares de modos (lenient−strict, flexible−strict, etc.) | §7.4 |
| `compara/ner/estatisticas/estatistica_*.md` | Friedman + Wilcoxon (Holm) + tamanho de efeito $r$, uma análise por métrica | §6 |
| `compara/ner/estatisticas/cd_*.png` | Diagramas de diferença crítica (Critical Difference) | §6 |

#### 6.1.6. Análise estatística

O script reutiliza `AnaliseEstatistica` (o mesmo módulo do passo 06) para cada métrica:

1. **Pivot**: transforma o dataframe longo em tabela larga (`id_arquivo` × `protocolo`), com os valores da métrica nas células.
2. **Friedman**: teste não-paramétrico para $K \geq 2$ protocolos pareados — testa se pelo menos um protocolo difere.
3. **Wilcoxon pareado** com correção de **Holm**: contraste post-hoc entre cada par de protocolos.
4. **Tamanho de efeito**: $r = |z| / \sqrt{n}$, para interpretar a magnitude da diferença.

Esta estatística é declarada como **exploratória** — o veredito formal do experimento vem da análise bayesiana da Trilha 1 (passo 06).

**ROPE (análise bayesiana).** A ROPE é ancorada na divergência entre os três
treinos do protocolo D1 (`d1`, `d1a`, `d1b`), por campo e por métrica — a menor
margem sob a qual todos os pares de réplicas saem equivalentes ao limiar de 0,95
(`00_rope_sugerido.md`), transcrita à mão para `rope_por_campo`. Ainda pendente
neste experimento (`rope: 0.01` é placeholder).

---

## 7. Análise descritiva da performance dos protocolos

Template a repetir em cada experimento, para que os três capítulos de resultados
sejam lidos em paralelo mesmo sem contraste inferencial entre eles.

### 7.1 Tabela-âncora — desempenho por protocolo

Uma linha por protocolo (A, b, c, D1…, mais BioBERTpt-no-split se implementado):

| Coluna | Conteúdo |
|---|---|
| F1 strict | mediana [IQR] entre documentos |
| F1 lenient / flexible / relaxed | mediana [IQR] |
| Precisão / revocação strict | mediana | permite ver se o protocolo erra por omissão ou por excesso |
| F1 de relações | mediana [IQR] |
| Taxa de falha de parsing | % de documentos |
| Taxa de não-alinhamento | mediana entre documentos |
| Custo | horas de GPU, VRAM de pico |

Medianas e IQR, não médias — as distribuições de F1 por documento são assimétricas
e há massa em zero.

### 7.2 Desempenho por rótulo

O análogo, aqui, da "análise por campo" do SUMMA. Mediana de F1 por STY (25
rótulos) e por SGR (9 grupos), por protocolo. Duas leituras:

- **Perfil de erro**: quais rótulos o CL melhora e quais ele não toca. A Fig. 4
  do artigo dá a expectativa — `Pharmacologic Substance` e `Patient or Disabled
  Group` são fáceis (termos de token único, vocabulário pequeno); `Finding` e
  `Sign or Symptom` são difíceis (alta frequência, interpretações muito
  próximas). Se o seu ranking de dificuldade por rótulo reproduzir o do IAA
  humano, isso é evidência de que o modelo erra onde a tarefa é genuinamente
  ambígua, e não onde o treinamento falhou.
- **Comparação externa**: as quatro células com número publicado (Pharmacologic
  Substance, Abbreviation, SGR Disorder, SGR Procedure).

### 7.3 Desempenho por faixa de dificuldade

Repetir a tabela-âncora nos subconjuntos Fácil / Médio / Difícil do proxy $S_i$.
É onde o CL deveria aparecer, se aparecer: a hipótese do currículo prevê ganho
concentrado nas faixas difíceis. Ganho uniforme entre faixas é achado contra a
explicação curricular e a favor de um efeito genérico de mais treinamento.

### 7.4 Decomposição do erro

Diferença entre pares de métricas, por protocolo, para localizar o erro:

| Contraste | Interpreta |
|---|---|
| lenient − strict | erro de **fronteira de span** |
| flexible − strict | erro de **granularidade de rótulo** dentro do mesmo SGR |
| span exato − strict | quanto do erro é puramente de rotulagem, com span certo |
| relaxed − strict | erro total tolerável |

O artigo relata que o SemClinBr melhorou 16,9% de strict para lenient, contra
3,8–8,6% nos demais corpora — ou seja, os anotadores humanos tiveram dificuldade
específica com fronteiras de span. Se os seus protocolos reproduzirem um salto
dessa ordem, é a mesma dificuldade se manifestando; se não reproduzirem, vale
investigar se o alinhamento automático está normalizando fronteiras que os
humanos deixaram irregulares.

### 7.5 Viabilidade

Proporção de documentos com F1 strict acima de um piso declarado, com IC 95%
Wilson — o análogo do "mediana ≥ 3" do SUMMA. O piso precisa ser fixado *antes*
de ver os resultados; 0,70 é defensável por coincidir com o IAA strict do corpus
(referência de dificuldade, não teto — ver 5.3).

### 7.6 Leitura paralela entre experimentos

Sem teste inferencial cruzado. O que se compara é a **forma** dos resultados:
o ranking de protocolos se mantém nos três experimentos? O ganho do CL se
concentra na faixa difícil nos três? A ordem de escalonamento (FF→LoRA vs.
LoRA→FF) tem o mesmo sinal? Consistência de padrão em três domínios, três
idiomas e três esquemas de saída é evidência de generalidade do framework —
reportada como convergência descritiva, com a ressalva explícita de que não há
teste formal sustentando a comparação entre experimentos.

---

## 8. Pontos de atenção

1. **Direção de `negation_of`.** O artigo não fixa se `annotation1` é a pista ou
   o conceito negado. `auditar_direcao_relacoes()` resolve com um passe nos XMLs;
   ajuste as descrições no esquema se a convenção for a inversa.
2. **Tamanho do corpus.** 997 documentos efetivos (ver item 6), contra 19,7k do
   SUMMA e 20k do PubMed. O número do SUMMA é o corpus **efetivo**: a divisão
   tem 22.155 linhas, mas todos os YAMLs de treino e de extração aplicam
   `dataset_filtro: {"fold": "<=10"}` em `curriculum.entrada`, reservando os
   folds 11 e 12 fora do experimento — restam 19.712 (13.788 / 1.976 / 3.948). Com split 697/103/197 (treino/validação/teste) e 3
   faixas, cada fase curricular fica com ~200 instâncias — pouco para full
   fine-tuning, com alta variância entre execuções esperada. A variância é medida
   pelo trio D1/D1a/D1b e absorvida pela ROPE calibrada (previsão declarada:
   margens mais largas e mais desfechos equivalentes/incertos). Alternativa
   (trabalho futuro): currículo em granularidade de sentença, ao custo de quebrar
   as relações entre entidades de sentenças distintas.
3. **Acesso ao corpus.** Formulário de solicitação com termo de licença para uso
   científico e não comercial. Considere o prazo no cronograma.
4. **Sigilo.** A licença restringe redistribuição — não exponha texto integral em
   apêndices; use os exemplos publicados no artigo (Tabelas 1 e 4), CC BY 4.0.
5. **Tokenização.** Notas em CAIXA ALTA são comuns e fragmentam mais no
   tokenizador do Qwen. Se algum proxy de dificuldade usar contagem de tokens,
   isso vira viés; `n_chars` evita.
6. **Instâncias não anotadas (IDs 8994, 8995, 8996).** Três documentos do corpus
   possuem `<TAGS>` e `<RELATIONS>` vazias nos XMLs originais, resultando em
   gabarito gold `{"entities": [], "relations": []}`. Contudo, seus textos
   contêm dezenas de entidades clínicas evidentes (e.g., "ACIDENTE VASCULAR
   CEREBRAL", "SEPTICEMIA", "GLASGOW 13", "CIRROSE HEPATICA", "PUPILAS
   ISOCÓRICAS", "TRAQUEOSTOMIZADA", termos farmacológicos e dispositivos).
   Trata-se de instâncias **não anotadas**, não de documentos genuinamente vazios.
   **Decisão conservadora:** descartar os três casos do pipeline de comparação e
   treinamento. O método `_filtro_origem` de `lbds.comparacao.json_carga` já os exclui
   automaticamente ao detectar que todos os campos do gabarito são listas vazias,
   reduzindo o corpus efetivo de 1.000 para **997 instâncias** em
   `divisao_Gold_Qwen7B.csv`. Incluí-los introduziria ruído: o gabarito vazio
   puniria injustamente qualquer extração do modelo, distorcendo tanto as métricas
   de dificuldade ($S_i$) quanto o F1 por documento.
7. **Ambiguidade de posicionamento em termos repetidos e teto empírico do alinhador (0.998).**
   Em modelos generativos, a LLM produz texto estruturado (JSON com termo e tipo),
   mas não coordenadas numéricas de caractere (que introduziriam ruído severo se
   geradas autorregressivamente). As coordenadas físicas são recuperadas pela função
   `alinhar_entidades()`. Quando termos idênticos ou siglas ultra-curtas (ex.: "RX",
   "AP", "CURATIVO") ocorrem repetidas vezes na mesma nota clínica, o alinhador
   textual pode ancorar a menção em uma ocorrência anterior ou dentro de uma expressão
   composta prefixada ("CURATIVO" dentro de "CURATIVO TIPO CAPACETE"), gerando
   uma divergência puramente posicional no *Strict Match*. Esse efeito limita
   o gabarito Gold via JSON a **0.998** de Micro F1 (em vez de 1.000), mesmo com
   100% dos termos e classes perfeitamente recuperados. Esse valor deve ser reportado
   como o *upper bound* metodológico para extração baseada em LLM no SemClinBr.
