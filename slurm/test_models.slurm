#!/bin/bash
#SBATCH --job-name=ekg_test_models
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# performance of all models on the test fold (table 4)
source ~/.bashrc
conda activate ${CONDA_ENV:-att_ekgs}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export ECG_DATA_ROOT=${ECG_DATA_ROOT:?set this to the folder that contains ptbxl/}

python -u test_flat_seq.py
python -u test_hierarchical_seq.py
