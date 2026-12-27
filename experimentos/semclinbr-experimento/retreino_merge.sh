#!/bin/bash
# =============================================================================
# retreino_merge.sh — Retreino dos protocolos com etapas LoRA e Full (SemClinBr)
# =============================================================================
# Motivo e roteiro: TODO_CORRECAO_MERGE_FULL_LORA.md, na raiz do repositório.
#
# - Treina em sequência e PARA no primeiro erro.
# - Antes de começar, confere o lb-ds (>= 0.3.0), os YAMLs, o modelo base e as pastas de saída:
#   se faltar o modelo ou houver treino antigo, nada é executado e os comandos para corrigir são exibidos.
# - Pode ser chamado de novo: treinos concluídos são pulados e o interrompido é retomado.
#
# Uso (com o ambiente do lb-ds ativado, de preferência dentro do tmux):
#   bash retreino_merge.sh
# =============================================================================

set -uo pipefail

# pasta do próprio script (funciona independente de onde for chamado)
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
cd "$SCRIPT_DIR" || exit 1

# Resolver possível erro de I/O no Triton cache
export TRITON_CACHE_DIR="/tmp/triton_cache_$$"

MODELO="Qwen2.5-7B-Instruct"

# Etapas LoRA e Full no mesmo curriculum: exigem o merge corrigido
MISTOS=(
  # Full → LoRA (d1, d1a e d1b calibram a ROPE)
  "d1"
  "d1a"
  "d1b"
  "d3"
  "d5"
  "d11"
  # LoRA → Full
  "d2"
  "d4"
  "d6"
  "d12"
  "d14"
  "d15"
)

# Só etapas Full, sem o problema do merge: retreinados porque faltam no backup
SO_FULL=(
  "d19"
  "d20"
)

PROTOCOLOS=("${SO_FULL[@]}" "${MISTOS[@]}")

pasta_modelo() { echo "treinos/${MODELO}($1)"; }

misto() { [[ " ${MISTOS[*]} " == *" $1 "* ]]; }

# O lb-ds registrou o fim de todas as etapas
finalizado() { grep -qs '"status": *"finished"' "$(pasta_modelo "$1")/curriculum_state.json"; }

# Finalizado, com os pesos na pasta e, nos mistos, com o LoRA incorporado (registro criado na 0.3.0)
concluido() {
  local pasta; pasta=$(pasta_modelo "$1")
  finalizado "$1" || return 1
  compgen -G "$pasta/*.safetensors" > /dev/null || return 1
  if misto "$1"; then
    [ -f "$pasta/lora_mesclado.json" ] || return 1
    ! grep -q '"concluido": *false' "$pasta/lora_mesclado.json" || return 1
  fi
}

echo "=== Iniciando retreino_merge.sh (SemClinBr): $(date) ==="
echo "Host     : $(hostname)"
echo "Pasta    : $SCRIPT_DIR"
echo "Python   : $(which python)"
python - <<'PY' || exit 1
import sys
try:
    import lbds
except ImportError:
    sys.exit(f"ERRO: lb-ds não instalado em {sys.executable}")
print("lb-ds    :", lbds.versao_completa())
if tuple(int(n) for n in lbds.__version__.split(".")[:2]) < (0, 3):
    sys.exit("ERRO: o merge LoRA/Full só está correto a partir do lb-ds 0.3.0")
PY
echo "GPU info :"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || echo "nvidia-smi indisponível"
echo "Disco    : $(df -h --output=avail . | tail -1 | tr -d ' ') livres"
echo "==========================================="

# =============================================================================
# CONFERÊNCIA: feita para todos antes do primeiro treino
# =============================================================================
ANTIGOS=()
for P in "${PROTOCOLOS[@]}"; do
  # Sem o YAML, o lbds-treinar criaria um de exemplo e sairia sem erro
  [ -f "04_treinar_${P}.yaml" ] || { echo "ERRO: 04_treinar_${P}.yaml não encontrado"; exit 1; }
  # Finalizado, mas sem o merge corrigido ou sem os pesos: o lbds-treinar sairia sem treinar
  if finalizado "$P" && ! concluido "$P"; then ANTIGOS+=("$P"); fi
done

if [ ${#ANTIGOS[@]} -gt 0 ]; then
  echo "ERRO: há treinos antigos (ou sem os pesos) nas pastas de saída. Renomeie antes de retreinar:"
  echo ""
  for P in "${ANTIGOS[@]}"; do
    PASTA=$(pasta_modelo "$P")
    echo "mv \"$PASTA\" \"${PASTA}_sem_merge\""
  done
  echo ""
  echo "Nada foi executado."
  exit 1
fi

# Modelo base dos treinos pendentes, procurado como no lbds-treinar. Se faltar, o lb-ds tentaria
# baixar do Hugging Face um repositório com o nome da pasta, que não existe.
PENDENTES=()
for P in "${PROTOCOLOS[@]}"; do concluido "$P" || PENDENTES+=("04_treinar_${P}.yaml"); done

python - "$MODELO" "${PENDENTES[@]}" <<'PY' || exit 1
import json, os, sys
import yaml
from lbds.core.util import Util

modelo, arquivos = sys.argv[1], sys.argv[2:]
aqui = os.getcwd()
encontrados, faltas, listas = set(), {}, []
for arq in arquivos:
    with open(arq, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    nome = cfg["modelo"]["base_model_name"]
    pastas = cfg["misc"]["pastas_modelos"]
    pasta = Util.buscar_caminho_modelo(nome, aqui, pastas, aqui)
    # Pasta criada por um download interrompido: faltam pesos
    pesos = ["model.safetensors"]
    indice = os.path.join(pasta, "model.safetensors.index.json")
    if os.path.isfile(indice):
        with open(indice, encoding="utf-8") as f:
            pesos = sorted(set(json.load(f)["weight_map"].values()))
    ausentes = [a for a in ["config.json", "tokenizer_config.json", *pesos] if not os.path.isfile(os.path.join(pasta, a))]
    if not os.path.isdir(pasta):
        faltas.setdefault(f"'{nome}' não está em nenhuma das pastas: {', '.join(pastas)}", []).append(arq)
        listas += pastas
    elif ausentes:
        faltas.setdefault(f"download incompleto em {pasta} (faltam: {', '.join(ausentes)})", []).append(arq)
        listas.append(os.path.dirname(pasta))
    else:
        encontrados.add(pasta)
if faltas:
    print("ERRO: modelo base não encontrado ou incompleto:")
    for motivo, arqs in faltas.items():
        print(f"  {motivo}\n    ({len(arqs)} YAML(s): {', '.join(arqs)})")
    # Última pasta da lista que existe nesta máquina
    destino = next((p for p in reversed(listas) if os.path.isdir(p)), None)
    if destino is None:
        print("\nNenhuma dessas pastas existe nesta máquina: crie uma delas ou acrescente a sua em misc.pastas_modelos.")
    else:
        baixar = os.path.normpath(os.path.join(aqui, "..", "..", "_models", "baixar.py"))
        print(f'\nPara baixar:\n\npython "{baixar}" --modelo Qwen/{modelo} --pasta "{destino}"')
    sys.exit("\nNada foi executado.")
for pasta in sorted(encontrados):
    print("Modelo base:", pasta)
PY

# =============================================================================
# TREINAMENTO
# =============================================================================
TOTAL=${#PROTOCOLOS[@]}
N=0
for P in "${PROTOCOLOS[@]}"; do
  N=$((N + 1))
  echo "========================================="
  if concluido "$P"; then
    echo "[$N/$TOTAL] ${P}: já concluído. Pulando."
    continue
  fi

  echo "[$N/$TOTAL] ${P}: início em $(date)"
  python -m lbds treinar --treinar "04_treinar_${P}.yaml"
  CODIGO=$?

  if [ $CODIGO -ne 0 ]; then
    echo "ERRO: o treino do ${P} terminou com o código ${CODIGO}: $(date)"
    echo "Sequência interrompida. Depois de corrigir, rode o script de novo para continuar."
    exit 1
  fi
  if ! concluido "$P"; then
    echo "ERRO: o treino do ${P} terminou sem erro, mas o modelo não está completo em $(pasta_modelo "$P")"
    echo "(etapas não finalizadas, pesos ausentes ou LoRA não incorporado). Sequência interrompida: $(date)"
    exit 1
  fi
  echo "[$N/$TOTAL] ${P}: concluído em $(date)"
done

echo "========================================="
echo "=== Retreino concluído, $TOTAL protocolos: $(date) ==="
