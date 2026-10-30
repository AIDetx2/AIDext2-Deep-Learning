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

#python train_multiclass.py
#python multiseed_multiclass.py
python evaluate_multiclass.py \
    --model_dir bert_models_multiclass/saved_model \
    --test_file bert_models_multiclass/features_multiclass_final_with_text.csv \
    --out_dir   bert_models_multiclass/evaluation
EXIT_CODE=$?

echo "=========================================="
echo "Job finished: $(date)"
echo "Exit code: $EXIT_CODE"

deactivate
exit $EXIT_CODE