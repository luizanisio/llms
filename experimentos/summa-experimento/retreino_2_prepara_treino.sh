#!/bin/bash
# =============================================================================
# retreino_2_prepara_treino.sh — Protocolos LoRA → Full (Summa): pasta pronta para as etapas Full
# =============================================================================
# Motivo e roteiro: TODO_CORRECAO_MERGE_FULL_LORA.md, na raiz do repositório.
#
# - Soma o LoRA do melhor checkpoint da última etapa LoRA ao modelo base e grava a pasta nova, com
#   os registros só das etapas LoRA. As etapas Full são treinadas pelo retreino_3_treina.sh.
# - Confere todos os protocolos antes de gravar o primeiro. A pasta "--erro-merge" não é alterada.
# - Não usa GPU. Pode ser chamado de novo: o que já foi preparado é pulado.
#
# Uso (com o ambiente do lb-ds ativado):
#   bash retreino_2_prepara_treino.sh            # prepara todos
#   bash retreino_2_prepara_treino.sh d2 d14     # prepara só estes
# =============================================================================

set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1

TODOS=("d2" "d4" "d6" "d12" "d14" "d15")

for A in "$@"; do
  [[ " ${TODOS[*]} " == *" $A "* ]] || { echo "ERRO: '$A' não é um dos protocolos deste script: ${TODOS[*]}"; exit 1; }
done
[ $# -gt 0 ] || set -- "${TODOS[@]}"

python retreino_monta_pasta.py montar "$@"
