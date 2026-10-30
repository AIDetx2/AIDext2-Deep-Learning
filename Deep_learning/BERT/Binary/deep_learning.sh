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

source ~/new-virtual-venv/bin/activate

export HF_HOME=/data/home/miguel.belchior/model_cache
export TRANSFORMERS_CACHE=/data/home/miguel.belchior/model_cache
mkdir -p $HF_HOME

echo "Job started: $(date)"
echo "Node: $(hostname)"
nvidia-smi
echo "=========================================="

#python dl_auc_seed.py
#python bert_binary_multiseed.py
#python bert_headttailv1.py
python evaluate_binary.py \
    --model_dir bert_models_headtail/saved_model_binary_final \
    --test_file bert_models_headtail/features_binary_final_with_text.csv

EXIT_CODE=$?

echo "=========================================="
echo "Job finished: $(date)"
echo "Exit code: $EXIT_CODE"

deactivate
exit $EXIT_CODE