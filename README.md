# On Attention Interpretations for EKG Time Series

Code for the AAAI-27 AI4TS workshop paper by Yeva Vainerman and Mohamed Nafea.
We test whether attention maps in 12-lead EKG classifiers faithfully explain the model's decisions.

## Setup

```bash
pip install -r requirements.txt
```

Download [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) into a folder named `ptbxl`, then point to the folder that contains it:

```bash
export ECG_DATA_ROOT=/path/to/data     # contains ptbxl/
python config.py                       # checks that the data is found
```

## Model names

| Paper | Code | Trained by |
|---|---|---|
| f-pt, f-lc, f-gl | `noenc`, `conv`, `bilstm` | `train_flat_seq.py` |
| h-lc-pt, h-lc-lc, h-lc-gl, h-gl-gl | `noenc`, `conv`, `bilstm_cnn`, `bilstm_full` | `train_hierarchical_seq.py` |

## Run

**1. Prepare the data** (once)

```bash
python prepare_data.py
```

**2. Train.** Each command trains five seeds. The tuned settings are already in the training files.

```bash
for scheme in diagnostic rhythm form; do
  for uniform in 0 1; do               # 1 = retrained with uniform attention (needed for P3)
    export ECG_LABEL_SCHEME=$scheme ECG_UNIFORM_ATTENTION=$uniform
    for m in noenc conv bilstm; do
      ECG_MODEL_VARIANT=$m python train_flat_seq.py
    done
    for m in noenc conv bilstm_cnn bilstm_full; do
      ECG_MODEL_VARIANT=$m python train_hierarchical_seq.py
    done
  done
done
unset ECG_UNIFORM_ATTENTION
```

To redo the hyperparameter search, use `tune_flat_seq.py` and `tune_hierarchical_seq.py`.

**3. Test.** Run `jw_adversarial_test.py` before `wp_seed_variance_test.py`.

| Script | Test | In the paper |
|---|---|---|
| `test_flat_seq.py`, `test_hierarchical_seq.py` | performance | Table 4 |
| `axg_attin_test.py` | P1a, P1b, P1c and P2 for attention and the post-hoc scores | Tables 1, 5, 6, 7 |
| `ss_erasure_test.py` | P1a, including erasing only the top unit | Appendix C |
| `jw_correlation_test.py` | P2, including the largest change over all labels | Appendix C |
| `wp_necessity_test.py` | P3, uniform attention | Tables 2, 8 |
| `jw_permutation_test.py` | P4, shuffled attention | Tables 2, 9 |
| `jw_adversarial_test.py` | P4, adversarial attention | Tables 2, 10 |
| `wp_seed_variance_test.py` | P4, comparison with other seeds | Appendix C |

Results are saved in `attention_tests/` and `test_results/`.

The numbers behind Tables 1, 2 and 4-10 are in `results/` (five seeds): one summary file per test, and the performance files `*_test.json`.
The P1 and P2 results for each test recording are in `attention_tests/`, so Figures 2 and 3 can be drawn without training.

**On a SLURM cluster**, the same steps are in `slurm/`. Change the partition and GPU names to match your cluster, set `ECG_DATA_ROOT`, and run from the main folder:

```bash
mkdir -p logs
sbatch slurm/train_flat_seq.slurm
sbatch slurm/train_hierarchical_seq.slurm
sbatch --export=ALL,ECG_UNIFORM_ATTENTION=1 slurm/train_flat_seq.slurm            # needed for P3
sbatch --export=ALL,ECG_UNIFORM_ATTENTION=1 slurm/train_hierarchical_seq.slurm    # needed for P3
bash slurm/submit_tests.sh                                                        # after training
```

**4. Draw the figures**

```bash
python plot_axg_attin_boxes.py --test p1a     # Figure 2
python plot_axg_attin_boxes.py --test p1b     # Figure 3
```
