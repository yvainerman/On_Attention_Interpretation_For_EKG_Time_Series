#!/bin/bash
#SBATCH --job-name=ekg_attn_test
#SBATCH --ntasks=1
#SBATCH --partition=gpu_requeue
#SBATCH --gres=gpu:1
# skip the v100 gpus, which this torch version cannot use
#SBATCH --exclude=g[021-028]
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-20
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# one attention test (ECG_TEST_SCRIPT, set by submit_tests.sh), one model per task
# task = scheme * 7 + model
# schemes: 0 diagnostic, 1 rhythm, 2 form
# models:  0-2 flat (noenc, conv, bilstm), 3-6 hierarchical (noenc, conv, bilstm_cnn, bilstm_full)
SCHEMES=(diagnostic rhythm form)
KINDS=(flat flat flat hier hier hier hier)
VARIANTS=(noenc conv bilstm noenc conv bilstm_cnn bilstm_full)
s=$((SLURM_ARRAY_TASK_ID / 7)); m=$((SLURM_ARRAY_TASK_ID % 7))
export ECG_TEST_SCHEMES=${SCHEMES[$s]}
if [ "${KINDS[$m]}" = "flat" ]; then
    export ECG_FLAT_VARIANTS=${VARIANTS[$m]} ECG_HIER_VARIANTS=none
else
    export ECG_FLAT_VARIANTS=none ECG_HIER_VARIANTS=${VARIANTS[$m]}
fi

source ~/.bashrc
conda activate ${CONDA_ENV:-att_ekgs}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export ECG_DATA_ROOT=${ECG_DATA_ROOT:?set this to the folder that contains ptbxl/}

echo "${ECG_TEST_SCRIPT}: ${ECG_TEST_SCHEMES} / ${KINDS[$m]} / ${VARIANTS[$m]}"
python -u "${ECG_TEST_SCRIPT}" --no-summary
