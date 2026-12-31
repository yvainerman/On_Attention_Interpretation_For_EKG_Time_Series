#!/bin/bash
# queue every test for all 21 models, then the summary job
# run from the main folder: bash slurm/submit_tests.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

ids=$(sbatch --parsable slurm/test_axg_attin.slurm)
for t in ss_erasure jw_correlation wp_necessity jw_permutation jw_adversarial wp_seed_variance; do
    id=$(sbatch --parsable --export="ALL,ECG_TEST_SCRIPT=${t}_test.py" --job-name="ekg_${t}" slurm/test_attention.slurm)
    ids="${ids}:${id}"
done

# starts when all the tests above have ended
sbatch --dependency="afterany:${ids}" slurm/summarize_tests.slurm

# performance (table 4)
sbatch slurm/test_models.slurm
