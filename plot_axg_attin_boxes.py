import argparse
import glob
import json
import os
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

DEFAULT_ROOT = "attention_tests"
TEST_DIR = "axg_attin"
MODE = "normal"
SCHEMES = ("diagnostic", "rhythm", "form")
COMBOS = [("flat", "noenc"), ("flat", "conv"), ("flat", "bilstm"),
          ("hier", "noenc"), ("hier", "conv"), ("hier", "bilstm_cnn"), ("hier", "bilstm_full")]
PRETTY = {("flat", "noenc"): "f-pt", ("flat", "conv"): "f-lc", ("flat", "bilstm"): "f-gl",
          ("hier", "noenc"): "h-lc-pt", ("hier", "conv"): "h-lc-lc",
          ("hier", "bilstm_cnn"): "h-lc-gl", ("hier", "bilstm_full"): "h-gl-gl"}

# name, legend label and color of each score
ORDERS = [("random", "Random",                      "#CAF0F8"),
          ("attn",   "Attention",                   "#90E0EF"),
          ("grad",   "Gradient",                    "#00B4D8"),
          ("axg",    "Attention$\\times$Gradient",  "#0077B6"),
          ("attin",  "AttIN",                       "#03045E")]

TEST_INFO = {"p1a": ("P1a_attention_layer", "units removed at the attention layer"),
             "p1b": ("P1b_input_level",     "units deleted from the input")}

AAAI_TEXT_WIDTH = 7.0

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "figure.titlesize": 9, "font.family": "serif",
    "axes.linewidth": 0.6, "lines.linewidth": 0.9,
})


# load the csv files of one model, one per seed
def load_frames(root, scheme, kind, variant, seeds=None):
    pat = os.path.join(root, scheme, TEST_DIR, f"{kind}_{variant}_{MODE}_seed*.csv")
    frames = {}
    for path in sorted(glob.glob(pat)):
        m = re.search(r"_seed(\d+)\.csv$", path)
        if not m:
            continue
        seed = int(m.group(1))
        if seeds is not None and seed not in seeds:
            continue
        df = pd.read_csv(path)
        if len(df):
            frames[seed] = df
    if frames:
        sizes = {s: len(f) for s, f in frames.items()}
        if len(set(sizes.values())) > 1:
            print(f"  [warn] {scheme} {PRETTY[(kind, variant)]}: seeds have different row counts {sizes}")
    return frames


# numbers needed to draw one panel
def cell_stats(frames, test, crit):
    out = {}
    for key, _, _ in ORDERS:
        col = f"{test}_k_{crit}_{key}"
        fracs, cov, med = [], [], []
        for f in frames.values():
            if col not in f.columns:
                raise KeyError(f"column {col!r} not found; columns are {list(f.columns)}")
            fr = f[col].astype(float).values / f["N"].astype(float).values
            fracs.append(fr[~np.isnan(fr)])
            cov.append(np.mean(~np.isnan(fr)))
            med.append(np.nanmedian(fr) if np.any(~np.isnan(fr)) else np.nan)
        pooled = np.concatenate(fracs) if fracs else np.array([])
        out[key] = {"box": pooled if len(pooled) else np.array([np.nan]),
                    "coverage": 100 * float(np.mean(cov)),
                    "median": float(np.nanmean(med))}
    return out


# check that the figure matches the summary file
def self_check(root, results, test, crit):
    path = os.path.join(root, f"axg_attin_summary_{MODE}.json")
    if not os.path.exists(path):
        print(f"  (no summary JSON at {path}; self-check skipped)")
        return
    jkey = TEST_INFO[test][0]
    summ = json.load(open(path))
    worst_cov, worst_med, n = 0.0, 0.0, 0
    for r in summ.get("results", []):
        cell = results.get((r["scheme"], r["model"]))
        if cell is None or jkey not in r or crit not in r[jkey]:
            continue
        for key, _, _ in ORDERS:
            js = r[jkey][crit].get(key)
            if not js:
                continue
            worst_cov = max(worst_cov, abs(100 * js["coverage"]["mean"] - cell["stats"][key]["coverage"]))
            if js.get("median_frac_flippers", {}).get("mean") is not None:
                worst_med = max(worst_med, abs(js["median_frac_flippers"]["mean"] - cell["stats"][key]["median"]))
            n += 1
    if n == 0:
        print("  (summary JSON has no matching entries; self-check skipped)")
        return
    ok = worst_cov < 0.5 and worst_med < 0.01
    print(f"  self-check vs summary JSON over {n} boxes: "
          f"max |coverage diff| = {worst_cov:.2f} pts, max |median diff| = {worst_med:.4f}  "
          f"-> {'OK' if ok else 'MISMATCH: check columns before using the figure'}")


# draw the figure
def plot(results, test, crit, out_dir, row_h=0.95):
    schemes = [s for s in SCHEMES if any(k[0] == s for k in results)]
    cols = COMBOS[:3] + [("gap", None)] + COMBOS[3:]
    wr = [0.25 if k == "gap" else 1.0 for k, _ in cols]
    fig, axes = plt.subplots(len(schemes), len(cols),
                             figsize=(AAAI_TEXT_WIDTH, row_h * len(schemes) + 0.6),
                             squeeze=False, sharey="row", gridspec_kw={"width_ratios": wr})
    colors = [c for _, _, c in ORDERS]
    for r, scheme in enumerate(schemes):
        first = True
        for c, (kind, v) in enumerate(cols):
            ax = axes[r][c]
            if kind == "gap":
                ax.set_visible(False)
                continue
            ax.grid(alpha=0.25, axis="y", linewidth=0.4)
            if first:
                ax.set_ylabel(f"{scheme}\nfrac removed", fontsize=7)
                first = False
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
            cell = results.get((scheme, PRETTY[(kind, v)]))
            if cell is None:
                ax.set_title(f"{PRETTY[(kind, v)]}\n(no data)", fontsize=6, color="#999999")
                continue
            st = cell["stats"]
            bp = ax.boxplot([st[k]["box"] for k, _, _ in ORDERS], patch_artist=True,
                            showfliers=False, widths=0.62,
                            medianprops=dict(color="black", linewidth=1.2),
                            whiskerprops=dict(color="#444444", linewidth=0.7),
                            capprops=dict(color="#444444", linewidth=0.7),
                            boxprops=dict(linewidth=0.5, edgecolor="#222222"))
            for patch, col in zip(bp["boxes"], colors):
                patch.set_facecolor(col)
            for j, (k, _, _) in enumerate(ORDERS):
                ax.text(j + 1, 1.09, f"{st[k]['coverage']:.0f}", ha="center", va="bottom", fontsize=4)
            ax.set_title(f"{PRETTY[(kind, v)]}\n$n$={cell['n']}", fontsize=6, pad=7)
            ax.set_ylim(-0.02, 1.08)
            ax.set_xticks([])
            ax.set_yticks([0, 0.5, 1.0])
    handles = [Patch(facecolor=c, edgecolor="#222222", label=l) for _, l, c in ORDERS]
    what = "label set" if crit == "set" else "top label"
    fig.legend(handles=handles, loc="lower center", ncol=len(ORDERS), fontsize=7, frameon=True,
               bbox_to_anchor=(0.5, 0.0),
               title=f"order of {TEST_INFO[test][1]} (box = recordings whose {what} flips; "
                     f"number above = % of ALL recordings that flip)", title_fontsize=6.5)
    fig.tight_layout(rect=[0, 0.5 / fig.get_figheight(), 1, 1], h_pad=0.6)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"box_{test}_{crit}_{MODE}")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
        print(f"  figure -> {stem}.{ext}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT, help="folder with the test results")
    ap.add_argument("--test", choices=("p1a", "p1b"), default="p1a",
                    help="p1a = erase at the attention layer; p1b = delete from the input")
    ap.add_argument("--crit", choices=("set", "top"), default="set",
                    help="set = predicted label set flips; top = top label flips")
    ap.add_argument("--seeds", default=None, help="comma list, e.g. 42,0,1,2,3 (default: all found)")
    ap.add_argument("--out", default=".", help="output folder for the PNG and PDF")
    ap.add_argument("--row-height", type=float, default=0.95,
                    help="inches per scheme row (default 0.95)")
    args = ap.parse_args()
    seeds = None if args.seeds is None else {int(s) for s in args.seeds.split(",")}

    results = {}
    for scheme in SCHEMES:
        for kind, v in COMBOS:
            frames = load_frames(args.root, scheme, kind, v, seeds)
            if not frames:
                print(f"  {scheme:10s} {PRETTY[(kind, v)]:8s} (no CSVs)")
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                st = cell_stats(frames, args.test, args.crit)
            n = len(next(iter(frames.values())))
            results[(scheme, PRETTY[(kind, v)])] = {"stats": st, "n": n}
            print(f"  {scheme:10s} {PRETTY[(kind, v)]:8s} seeds={sorted(frames)} n={n}  % flip: "
                  + "  ".join(f"{k}={st[k]['coverage']:.0f}" for k, _, _ in ORDERS))
    if not results:
        raise SystemExit(f"no CSVs found under {args.root}/<scheme>/{TEST_DIR}/")
    self_check(args.root, results, args.test, args.crit)
    plot(results, args.test, args.crit, args.out, args.row_height)


if __name__ == "__main__":
    main()
