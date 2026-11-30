#!/bin/bash
# =============================================================================
# PUIL-MINI · treino no cluster (Slurm): testes puil_full e puil_lora
# Detalhes de cada teste no cabeçalho do respectivo 04_treinar_puil_*.yaml.
# Uso: sbatch job_treinar_puil.sh — caminhos, env conda e e-mail são do cluster
#      da PUCPR; ajuste-os antes de usar. Para rodar localmente, use treinar.sh.
# =============================================================================
# PARÂMETROS DO JOB (linhas #SBATCH são lidas pelo Slurm; demais são comentários)
# =============================================================================

# Nome do job
#SBATCH --job-name=treinar_puil_full

# Partição de execução:
#SBATCH --partition=gpu

# Recurso de GPU:
#SBATCH --gres=gpu:1

# CPUs disponíveis para o processo Python
#SBATCH --cpus-per-task=16

# RAM do sistema (CPU)
#SBATCH --mem=64G

# Tempo máximo de execução (HH:MM:SS)
#SBATCH --time=48:00:00

# Arquivo de saída padrão: <job-name>_<job-id>.out
#SBATCH --output=/students/luiz.abatitucci/llms/experimentos/puil-mini-experimento/jobs_logs/%x_%j.out

# Arquivo de saída de erros: <job-name>_<job-id>.err
#SBATCH --error=/students/luiz.abatitucci/llms/experimentos/puil-mini-experimento/jobs_logs/%x_%j.err

# Notificações por e-mail: END = ao terminar, FAIL = se falhar
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=luizanisio@gmail.com

# =============================================================================

# pasta do próprio script (funciona independente de onde o sbatch for chamado)
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
cd "$SCRIPT_DIR"

source /opt/conda/etc/profile.d/conda.sh
conda activate luizbat02

echo "Configurando variáveis de ambiente..."
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH

#export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Iniciando job: $(date) ==="
echo "Host     : $(hostname)"
echo "Pasta    : $SCRIPT_DIR"
echo "Python   : $(which python)"
# Falha cedo se o lb-ds não estiver instalado neste ambiente
python -c "import lbds" || { echo "ERRO: lb-ds não instalado em $(which python)"; exit 1; }
echo "lb-ds    : $(python -c 'import lbds; print(lbds.versao_completa())')"
echo "GPU info :"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || echo "nvidia-smi indisponível"
echo "==============================="

python -m lbds treinar --treinar /students/luiz.abatitucci/llms/experimentos/puil-mini-experimento/04_treinar_puil_full.yaml --reset

python -m lbds treinar --treinar /students/luiz.abatitucci/llms/experimentos/puil-mini-experimento/04_treinar_puil_lora.yaml --reset

echo "=== Job finalizado: $(date) ==="
