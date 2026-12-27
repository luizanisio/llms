#!/bin/bash
# =============================================================================
# retreino_1_monta_prontos.sh — Protocolos Full → LoRA (Summa): modelo pronto, sem novo treino
# =============================================================================
# Motivo e roteiro: TODO_CORRECAO_MERGE_FULL_LORA.md, na raiz do repositório.
#
# - Soma o LoRA do melhor checkpoint ao modelo Full da pasta "--erro-merge" e grava a pasta nova.
# - Confere todos os protocolos antes de gravar o primeiro. A pasta antiga não é alterada.
# - A montagem não usa GPU. A avaliação usa, e leva cerca de 27 minutos por modelo no Summa.
# - Pode ser chamado de novo: o que já foi montado ou avaliado é pulado.
#
# Uso (com o ambiente do lb-ds ativado):
#   bash retreino_1_monta_prontos.sh                  # monta todos
#   bash retreino_1_monta_prontos.sh d1 d1a d1b       # monta só estes
#   bash retreino_1_monta_prontos.sh --avaliar [...]  # monta o que faltar e mede o eval_loss
# =============================================================================

set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1

TODOS=("d1" "d1a" "d1b" "d3" "d5" "d11")  # d1, d1a e d1b calibram a ROPE

AVALIAR=0
PROTOCOLOS=()
for A in "$@"; do
  if [ "$A" = "--avaliar" ]; then AVALIAR=1
  elif [[ " ${TODOS[*]} " == *" $A "* ]]; then PROTOCOLOS+=("$A")
  else echo "ERRO: '$A' não é um dos protocolos deste script: ${TODOS[*]}"; exit 1; fi
done
[ ${#PROTOCOLOS[@]} -gt 0 ] || PROTOCOLOS=("${TODOS[@]}")

python retreino_monta_pasta.py montar "${PROTOCOLOS[@]}" || exit 1
if [ $AVALIAR -eq 1 ]; then
  python retreino_monta_pasta.py avaliar "${PROTOCOLOS[@]}" || exit 1
fi
