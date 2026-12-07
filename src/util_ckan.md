# Guia de uso: `util_ckan.py`

`util_ckan.py` coleta acórdãos e decisões do [Portal de Dados Abertos do STJ](https://dadosabertos.web.stj.jus.br)
(API CKAN): baixa e mantém em cache os metadados, os textos integrais (íntegras) e os espelhos de
acórdãos, indexa tudo em mapas locais, aplica filtros e grava datasets em `.parquet`, `.csv` ou `.feather`.

Exemplos executáveis, do mais simples à reconstrução do dataset do summa-experimento:
**[`ckan_playground/README.md`](ckan_playground/README.md)**.

## 1. Mapas e `id_mapa`

Os dois conjuntos do CKAN são ligados por uma chave composta, o `id_mapa`:

```
{numero_registro}.{AAAAMMDD da publicação}.{tipo de decisão}   →   202403674719.20250103.ACÓRDÃO
```

O tipo vem do CKAN em maiúsculas e com acento (`ACÓRDÃO`, `DECISÃO`). No filtro `tipo_decisao`
ele é comparado sem acento e em minúsculas (`acordao`, `decisao`).

Na extração de espelhos com `incluir_integras: true`, cada espelho é cruzado com a íntegra de
mesmo `id_mapa`; o dataset ganha `tem_integra` e `integra`.

**Duplicatas.** Dois documentos do mesmo registro, do mesmo tipo e publicados no mesmo dia (por
exemplo, um agravo interno e os embargos de declaração julgados juntos) geram o mesmo `id_mapa`.
O mapa guarda o primeiro e registra os demais em `mapa_integras_duplicados.json` ou
`mapa_espelhos_duplicados.json`, na pasta da cache. Quando um documento pedido pelo filtro
`documentos` fica de fora por isso (ou por outro motivo), a extração em lote grava
`<saida>_nao_encontrados.csv` com o motivo.

## 2. Cache e downloads

Tudo fica na pasta `download_dir` (padrão `./downloads_stj`):

| Caminho | Conteúdo |
| :-- | :-- |
| `metadados_integras/` | JSONs diários (ou mensais) com os metadados das íntegras |
| `integras/` | ZIPs diários com um `.txt` por documento |
| `espelhos/` | JSONs mensais de espelhos, um por órgão (`T2_20240831.json`) |
| `mapa_integras.json`, `mapa_espelhos.json` | Índices locais usados nas consultas |
| `*.info` | Registro de downloads que falharam (retentados conforme `atualizar_cache_e_mapas`) |

O que é baixado:

- **Metadados das íntegras**: os dos anos de `anos`/`datas`, quando informados; sem esses
  filtros, os de todos os anos (necessários para localizar processos e documentos).
- **ZIPs**: só os que contêm os documentos selecionados, no momento em que os textos são lidos.
- **Espelhos**: todos os meses dos órgãos selecionados. Os arquivos são organizados pelo mês de
  inclusão, não de publicação, por isso o download não é filtrado por ano.

`atualizar_cache_e_mapas` controla a atualização:

| Valor | Comportamento |
| :-- | :-- |
| `true` (padrão) | Confere o CKAN, baixa o que falta ou mudou (tamanho ou data de alteração) e retenta falhas |
| `false` / `null` | Usa só a cache local; nada é baixado, exceto se um mapa ainda não existir. Arquivos locais ainda não indexados (ex.: copiados para a pasta) entram no mapa |
| número (minutos) | Atualiza os mapas se tiverem mais de N minutos ou se algum ano dos filtros (`anos`/`datas`) ainda não estiver no mapa; baixa ZIPs que faltarem; retenta falhas com mais de N minutos |

Um ZIP corrompido na cache é baixado de novo quando o download está permitido. Arquivos já
indexados que o STJ republique só entram no mapa com `atualizar_mapas(forcar=True)`.

## 3. CLI

```bash
python util_ckan.py --assistente [extracao.yaml]      # cria o YAML respondendo perguntas
python util_ckan.py --config extracao.yaml --contar   # conta o que seria extraído
python util_ckan.py --config extracao.yaml            # extrai e grava a saída (+ resumo .md)
python util_ckan.py --config extracao.yaml --view     # amostra do arquivo gerado
python util_ckan.py --info [--download-dir PASTA]     # estado da cache
python util_ckan.py --consultar "REsp 2045705" 202302829818 266239985 [--texto] [--baixar] [--espelhos]
```

Sem argumentos, o script mostra a ajuda. No YAML, caminhos relativos partem da pasta onde o
comando é executado. A estrutura do YAML, com todas as chaves, está na
[referência rápida do playground](ckan_playground/README.md#9-referência-rápida-do-yaml).

Formas aceitas no filtro `processos`:

| Forma | Exemplo | Casa com |
| :-- | :-- | :-- |
| Classe e número | `"REsp 2045705"`, `"AgInt no AREsp 2340841"` | todas as publicações do processo (no espelho, pela classe principal ou completa) |
| Número de registro | `"202302829818"` | todas as publicações do registro |
| `[registro, data]` | `["202403674719", "2025-01-03"]` | publicações do dia |
| `[registro, data, tipo]` | `["202403674719", "2025-01-03", "acordao"]` | uma publicação (tipo com ou sem acento, qualquer caixa) |

Lógica dos filtros: filtros diferentes se combinam com **E**; `processos` e `documentos` se
combinam com **OU** entre si. `classes` casa a palavra inteira (`REsp` pega `EDcl no REsp`, não `AREsp`).
Com `tipo_decisao: "acordao"`, as decisões monocráticas dos processos pedidos ficam de fora.

## 4. Uso em código

```python
from util_ckan import UtilCkan, UtilCkanIntegra

# Íntegras (texto integral + metadados)
integra = UtilCkanIntegra(
    processos={"REsp 2045705", "202403674719"},
    anos={"2024", "2025"},
    download_dir="downloads_stj",
)
itens = integra.consultar_mapa()                 # registros do mapa, sem ler textos
textos = integra.obter_integras()                # {id_mapa: texto}; baixa só os ZIPs necessários
df = integra.gerar_dataset_integras("saidas/integras.parquet")

# Espelhos (metadados ricos e ementa), opcionalmente com a íntegra
ckan = UtilCkan(classes={"HC", "RHC"}, datas={"2024-08-22"}, orgaos=["T5", "T6"],
                download_dir="downloads_stj")
df = ckan.gerar_dataset_espelhos("saidas/hc_rhc.parquet", incluir_integras=True)

ckan.obter_duplicados(df)                        # duplicatas dos id_mapa do DataFrame
ckan.diagnosticar_documentos(encontrados=set())  # motivo de cada documento do filtro fora do resultado
```

Parâmetros dos construtores: `anos`, `datas`, `classes`, `processos`, `documentos`,
`tipos_decisao`, `download_dir`, `atualizar_cache_e_mapas`, `timeout`; `UtilCkan` também aceita
`orgaos` e `colunas` (campos do espelho; padrão em `COLUNAS_ESPELHO_PADRAO`).

O filtro `orgaos` usa o órgão julgador informado em cada espelho (`nomeOrgaoJulgador`), não o
nome do arquivo: o portal já publicou, no lugar de um órgão, o arquivo de outro (por exemplo,
`T1_20240430.json` com espelhos da Segunda Turma). A indexação avisa quando isso acontece.

## 5. Testes

[`util_ckan_teste.py`](util_ckan_teste.py) roda de qualquer pasta e grava apenas em `ckan_playground/`:

```bash
python src/util_ckan_teste.py                    # offline, com cache sintética temporária
CKAN_TESTE_REDE=1 python src/util_ckan_teste.py  # inclui integração com dados reais
```
