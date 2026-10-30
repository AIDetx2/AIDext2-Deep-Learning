#!/bin/bash
#SBATCH --job-name=bert_binary
#SBATCH --output="results-bert-%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=gpu
#SBATCH --nodelist=gpu-srv-03
#SBATCH --gres=gpu:nvidia-rtx-a6000
#SBATCH --mem=64G
#SBATCH --account=tier2

source ~/virtual-venv/bin/activate

export HF_HOME=/data/home/miguel.belchior/model_cache
export TRANSFORMERS_CACHE=/data/home/miguel.belchior/model_cache
mkdir -p $HF_HOME

echo "Job started: $(date)"
echo "Node: $(hostname)"
nvidia-smi
echo "=========================================="

#python generate_text_blocks.py
#python estimate.py
#python block_evaluation_binary.py
python block_evaluation_multiclass.py

EXIT_CODE=$?

echo "=========================================="
echo "Job finished: $(date)"
echo "Exit code: $EXIT_CODE"

deactivate
exit $EXIT_CODE