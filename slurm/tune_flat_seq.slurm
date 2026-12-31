#!/bin/bash
#SBATCH --job-name=ekg_tune_flat
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# search the hyperparameters of the 9 flat models
SCHEMES=(diagnostic diagnostic diagnostic rhythm rhythm rhythm form form form)
VARIANTS=(noenc conv bilstm noenc conv bilstm noenc conv bilstm)
export ECG_LABEL_SCHEME=${SCHEMES[$SLURM_ARRAY_TASK_ID]}
export ECG_MODEL_VARIANT=${VARIANTS[$SLURM_ARRAY_TASK_ID]}

source ~/.bashrc
conda activate ${CONDA_ENV:-att_ekgs}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export ECG_DATA_ROOT=${ECG_DATA_ROOT:?set this to the folder that contains ptbxl/}
export ECG_NUM_WORKERS=4
# saves the search, so it can continue if the job stops
mkdir -p tune_results
export ECG_TUNE_STORAGE=sqlite:///tune_results/flat_${ECG_LABEL_SCHEME}_${ECG_MODEL_VARIANT}.db

echo "tune flat: ${ECG_LABEL_SCHEME} / ${ECG_MODEL_VARIANT}"
python -u tune_flat_seq.py
