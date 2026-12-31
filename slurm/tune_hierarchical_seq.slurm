#!/bin/bash
#SBATCH --job-name=ekg_tune_hier
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# search the hyperparameters of the 12 hierarchical models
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
# saves the search, so it can continue if the job stops
mkdir -p tune_results
export ECG_TUNE_STORAGE=sqlite:///tune_results/hier_${ECG_LABEL_SCHEME}_${ECG_MODEL_VARIANT}.db

echo "tune hierarchical: ${ECG_LABEL_SCHEME} / ${ECG_MODEL_VARIANT}"
python -u tune_hierarchical_seq.py
