#!/bin/bash
# =============================================================================
# retreino_3_treina.sh — Etapas Full dos protocolos LoRA → Full (Summa)
# =============================================================================
# Motivo e roteiro: TODO_CORRECAO_MERGE_FULL_LORA.md, na raiz do repositório.
#
# - Treina só as etapas Full, a partir das pastas montadas pelo retreino_2_prepara_treino.sh.
#   Sem a pasta preparada, para com erro: nunca treina o protocolo desde o início.
# - Treina em sequência e PARA no primeiro erro. Antes de começar, confere o lb-ds (>= 0.3.1, que
#   corrige a retomada entre etapas), os YAMLs e as pastas de todos os protocolos pedidos.
# - Pode ser chamado de novo: treinos concluídos são pulados e o interrompido é retomado.
# - Para dividir entre GPUs, uma chamada por GPU, com protocolos diferentes.
#
# Uso (com o ambiente do lb-ds ativado, de preferência dentro do tmux):
#   bash retreino_3_treina.sh                                  # todos
#   CUDA_VISIBLE_DEVICES=0 bash retreino_3_treina.sh d14       # só estes
# =============================================================================

set -uo pipefail

# pasta do próprio script (funciona independente de onde for chamado)
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
cd "$SCRIPT_DIR" || exit 1

# Resolver possível erro de I/O no Triton cache
export TRITON_CACHE_DIR="/tmp/triton_cache_$$"

MODELO="Qwen2.5-7B-Instruct"

TODOS=("d2" "d4" "d6" "d12" "d14" "d15")

for A in "$@"; do
  [[ " ${TODOS[*]} " == *" $A "* ]] || { echo "ERRO: '$A' não é um dos protocolos deste script: ${TODOS[*]}"; exit 1; }
done
PROTOCOLOS=("$@")
[ ${#PROTOCOLOS[@]} -gt 0 ] || PROTOCOLOS=("${TODOS[@]}")

pasta_modelo() { echo "treinos/${MODELO}($1)"; }

# Montada por inteiro pelo retreino_2_prepara_treino.sh
preparado() { grep -qs '"concluida": *true' "$(pasta_modelo "$1")/montagem.json"; }

# O lb-ds registrou o fim de todas as etapas e os pesos estão na pasta
concluido() {
  local pasta; pasta=$(pasta_modelo "$1")
  preparado "$1" || return 1
  grep -qs '"status": *"finished"' "$pasta/curriculum_state.json" || return 1
  compgen -G "$pasta/*.safetensors" > /dev/null
}

echo "=== Iniciando retreino_3_treina.sh (Summa): $(date) ==="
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
if tuple(int(n) for n in lbds.__version__.split(".")[:3]) < (0, 3, 1):
    sys.exit("ERRO: a retomada entre etapas só está correta a partir do lb-ds 0.3.1")
PY
echo "GPU info :"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || echo "nvidia-smi indisponível"
echo "Disco    : $(df -h --output=avail . | tail -1 | tr -d ' ') livres"
echo "==========================================="

# =============================================================================
# CONFERÊNCIA: feita para todos antes do primeiro treino
# =============================================================================
FALTAM=()
for P in "${PROTOCOLOS[@]}"; do
  # Sem o YAML, o lbds-treinar criaria um de exemplo e sairia sem erro
  [ -f "04_treinar_${P}.yaml" ] || { echo "ERRO: 04_treinar_${P}.yaml não encontrado"; exit 1; }
  preparado "$P" || FALTAM+=("$P")
done

if [ ${#FALTAM[@]} -gt 0 ]; then
  echo "ERRO: pastas não preparadas. Antes de treinar, rode:"
  echo ""
  echo "bash retreino_2_prepara_treino.sh ${FALTAM[*]}"
  echo ""
  echo "Nada foi executado."
  exit 1
fi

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

  # Impede dois treinos na mesma pasta (a trava cai sozinha quando o processo termina)
  exec 9> "treinos/.retreino_${P}.lock"
  if ! flock -n 9; then
    echo "ERRO: ${P} já está sendo treinado por outra execução deste script."
    exit 1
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
    echo "(etapas não finalizadas ou pesos ausentes). Sequência interrompida: $(date)"
    exit 1
  fi
  echo "[$N/$TOTAL] ${P}: concluído em $(date)"
done

echo "========================================="
echo "=== Retreino concluído, $TOTAL protocolos: $(date) ==="
echo ""
echo "Antes de 'lbds-treinar --consolidar-graficos', mova as pastas antigas, que não seguem a convenção de nomes:"
echo "  mkdir -p treinos/erro_merge && mv treinos/*--erro-merge treinos/erro_merge/"
