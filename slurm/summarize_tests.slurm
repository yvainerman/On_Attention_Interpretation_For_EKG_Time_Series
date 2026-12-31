#!/bin/bash
#SBATCH --job-name=ekg_summary
#SBATCH --ntasks=1
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# build one summary file per test (no gpu needed)
# seed variance goes last because it reads the adversarial results
source ~/.bashrc
conda activate ${CONDA_ENV:-att_ekgs}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export ECG_DATA_ROOT=${ECG_DATA_ROOT:?set this to the folder that contains ptbxl/}

for t in axg_attin ss_erasure jw_correlation wp_necessity jw_permutation jw_adversarial wp_seed_variance; do
    python -u "${t}_test.py" --summarize
done
