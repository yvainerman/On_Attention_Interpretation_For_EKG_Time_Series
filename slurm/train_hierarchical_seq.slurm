#!/bin/bash
#SBATCH --job-name=ekg_train_hier
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# train the 12 hierarchical models, five seeds each
# uniform attention (for P3): sbatch --export=ALL,ECG_UNIFORM_ATTENTION=1 slurm/train_hierarchical_seq.slurm
SCHEMES=(diagnostic diagnostic diagnostic diagnostic \
         rhythm     rhythm     rhythm     rhythm     \
         form       form       form       form)
VARIANTS=(noenc conv bilstm_cnn bilstm_full \
          noenc conv bilstm_cnn bilstm_full \
          noenc conv bilstm_cnn bilstm_full)
export ECG_LABEL_SCHEME=${SCHEMES[$SLURM_ARRAY_TASK_ID]}
export ECG_MODEL_VARIANT=${VARIANTS[$SLURM_ARRAY_TASK_ID]}

source ~/.bashrc
conda activate ${CONDA_ENV:-att_ekgs}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export ECG_DATA_ROOT=${ECG_DATA_ROOT:?set this to the folder that contains ptbxl/}
export ECG_NUM_WORKERS=4

echo "train hierarchical: ${ECG_LABEL_SCHEME} / ${ECG_MODEL_VARIANT}  uniform=${ECG_UNIFORM_ATTENTION:-0}"
python -u train_hierarchical_seq.py
