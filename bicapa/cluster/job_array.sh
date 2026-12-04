#!/bin/bash
# Un triplete (g, Nv, By) por tarea del array: corre barrido_q (G(q) y stiffness) y plot_campos para cfg["tareas"][SLURM_ARRAY_TASK_ID].
# Se lanza con ./lanzar.sh, no directamente.
#SBATCH --job-name=D_gNvBy
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:20:00
#SBATCH --output=logs/tarea_%a_%A.out

module purge
ml cuda/13.1.1-uu5rymx
export CUDA_PATH=$HOME/cuda-12.8
source ~/venvs/gl/bin/activate
set -e

cd "$SLURM_SUBMIT_DIR"
echo "nodo $(hostname), GPU $(nvidia-smi --query-gpu=name --format=csv,noheader), $(date)"
if [ "$1" = "--pozos" ]; then                  # pozos del Nv numero SLURM_ARRAY_TASK_ID
    python -u run_By.py --pozos "$SLURM_ARRAY_TASK_ID"
else
    python -u run_By.py "$SLURM_ARRAY_TASK_ID"
    python plot_D.py || echo "plot_D.py fallo (no afecta los datos)"     # actualiza todos los graficos
fi
echo "fin $(date)"
