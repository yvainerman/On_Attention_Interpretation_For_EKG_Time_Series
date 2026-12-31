import contextlib
import glob
import json
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DATA_PATHS
from models.flat_seq import FlatSeqAttention
from models.hierarchical_seq import HierarchicalSeqAttention, SeqBiLSTM

from train_hierarchical_seq import (
    ARCH as H_ARCH, FS as H_FS, PRE_SAMPLES, POST_SAMPLES, MIN_BEATS,
    SEEDS as TRAIN_SEEDS,
)
from train_flat_seq import ARCH as F_ARCH, FS as F_FS, FlatECGDataset
from data.sph_beats import load_sph_beats, HANBeatsDataset, ptbxl_beat_split_indices
from data.ptbxl import load_ptbxl_dataset, ptbxl_split_indices, PREP_TAG


DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# read a comma-separated setting ("none" means empty)
def env_list(name, default):
    v = os.environ.get(name)
    if v and v.strip().lower() == "none":
        return []
    return [x.strip() for x in v.split(",") if x.strip()] if v else list(default)


# read an on/off setting
def env_bool(name, default):
    v = os.environ.get(name)
    if v in (None, ""):
        return default
    return str(v).strip().lower() not in ("0", "false", "no")


# settings for the tests
SCHEMES         = ("diagnostic", "rhythm", "form")
SCHEMES_TO_TEST = tuple(env_list("ECG_TEST_SCHEMES", SCHEMES))
SEEDS_TO_TEST   = list(TRAIN_SEEDS)
DIAG_LEVEL      = os.environ.get("ECG_DIAG_LEVEL", "superclass")
USE_FILTERED    = env_bool("ECG_USE_FILTERED", True)
ATTENTION_MODE  = os.environ.get("ECG_ATTENTION_MODE", "normal")
FLAT_VARIANTS   = tuple(env_list("ECG_FLAT_VARIANTS", FlatSeqAttention.VARIANTS))
HIER_VARIANTS   = tuple(env_list("ECG_HIER_VARIANTS", HierarchicalSeqAttention.VARIANTS))
COMBOS          = [("flat", v) for v in FLAT_VARIANTS] + [("hier", v) for v in HIER_VARIANTS]
THRESH          = float(os.environ.get("ECG_THRESHOLD", "0.5"))
_NS             = os.environ.get("ECG_N_SAMPLES")
N_SAMPLES       = int(_NS) if _NS not in (None, "", "0") else None
N_BOOT          = int(os.environ.get("ECG_N_BOOT", "1000"))
OUT_ROOT        = "attention_tests"

if ATTENTION_MODE not in ("normal", "uniform"):
    raise ValueError(f"ECG_ATTENTION_MODE={ATTENTION_MODE!r} (use normal or uniform)")

# code names and paper names
PRETTY = {
    ("flat", "noenc"): "f-pt", ("flat", "conv"): "f-lc", ("flat", "bilstm"): "f-gl",
    ("hier", "noenc"): "h-lc-pt", ("hier", "conv"): "h-lc-lc",
    ("hier", "bilstm_cnn"): "h-lc-gl", ("hier", "bilstm_full"): "h-gl-gl",
}


# model name used in the paper
def pretty(kind, variant):
    return PRETTY.get((kind, variant), f"{kind}-{variant}")


# find the ptb-xl folder
def resolve_data_path():
    root = os.environ.get("ECG_DATA_ROOT")
    return DATA_PATHS["ptbxl"] if not root else os.path.join(root, "ptbxl")


# print the settings of this run
def print_settings(test_name, extra=""):
    print(f"{'=' * 72}\n  {test_name}\n{'=' * 72}")
    print(f"  schemes={list(SCHEMES_TO_TEST)}  seeds={SEEDS_TO_TEST}  mode={ATTENTION_MODE}")
    print(f"  flat={list(FLAT_VARIANTS)}  hier={list(HIER_VARIANTS)}")
    print(f"  threshold={THRESH}  n_samples={N_SAMPLES or 'FULL test fold'}  "
          f"preprocessing={PREP_TAG}  device={DEVICE}")
    print(f"  data={resolve_data_path()}")
    if extra:
        print(f"  {extra}")
    print("=" * 72, flush=True)


# use fewer test recordings if asked (always the same ones)
def subsample(test_idx, n=None):
    n = N_SAMPLES if n is None else n
    idxs = list(test_idx)
    if n is None or len(idxs) <= n:
        return idxs
    rng = np.random.RandomState(12345)
    return sorted(idxs[i] for i in rng.choice(len(idxs), size=n, replace=False))


# test data for the flat models
def load_flat(scheme, data_path=None):
    data_path = data_path or resolve_data_path()
    data_list, num_classes, label2idx = load_ptbxl_dataset(
        data_path, filtered=USE_FILTERED, fs=F_FS,
        label_scheme=scheme, diagnostic_level=DIAG_LEVEL)
    _, _, test_idx = ptbxl_split_indices(
        data_path, filtered=USE_FILTERED, fs=F_FS,
        label_scheme=scheme, diagnostic_level=DIAG_LEVEL)
    return {"kind": "flat", "scheme": scheme, "dataset": FlatECGDataset(data_list),
            "num_classes": num_classes, "label2idx": label2idx,
            "test_idx": subsample(test_idx)}


# test data for the hierarchical models
def load_hier(scheme, data_path=None):
    data_path = data_path or resolve_data_path()
    beats_list, num_classes, label2idx = load_sph_beats(
        data_path, filtered=USE_FILTERED, fs=H_FS,
        pre_samples=PRE_SAMPLES, post_samples=POST_SAMPLES,
        dataset="ptbxl", label_scheme=scheme, diagnostic_level=DIAG_LEVEL)
    dataset = HANBeatsDataset(beats_list, num_beats=None, min_beats=MIN_BEATS)
    _, _, test_idx = ptbxl_beat_split_indices(
        data_path, filtered=USE_FILTERED, fs=H_FS,
        label_scheme=scheme, diagnostic_level=DIAG_LEVEL, min_beats=MIN_BEATS,
        pre_samples=PRE_SAMPLES, post_samples=POST_SAMPLES)
    return {"kind": "hier", "scheme": scheme, "dataset": dataset,
            "num_classes": num_classes, "label2idx": label2idx,
            "test_idx": subsample(test_idx)}


# load the test data of one scheme
def load_scheme(scheme, kinds=("flat", "hier")):
    out = {}
    if "flat" in kinds and FLAT_VARIANTS:
        out["flat"] = load_flat(scheme)
    if "hier" in kinds and HIER_VARIANTS:
        out["hier"] = load_hier(scheme)
    for d in out.values():
        save_labels(scheme, d["label2idx"])
    return out


# map label numbers to names
def idx2label(data):
    return {v: k for k, v in data["label2idx"].items()}


# save the label names
def save_labels(scheme, label2idx):
    path = os.path.join(OUT_ROOT, scheme, "labels.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({str(v): k for k, v in label2idx.items()}, f, indent=1)


# read the label names
def load_labels(scheme):
    path = os.path.join(OUT_ROOT, scheme, "labels.json")
    if not os.path.exists(path):
        return {}
    return {int(k): v for k, v in json.load(open(path)).items()}


# create a model
def build(kind, variant, num_classes):
    if kind == "hier":
        m = HierarchicalSeqAttention(num_classes=num_classes, variant=variant, **H_ARCH[variant])
    else:
        m = FlatSeqAttention(num_classes=num_classes, variant=variant, **F_ARCH[variant])
    return m.to(DEVICE)


# start of the checkpoint file name
def ckpt_stem(kind, variant, scheme, uniform=False):
    if kind == "hier":
        sub = "seq_uniform" if uniform else "seq"
    else:
        sub = "flat_seq_uniform" if uniform else "flat_seq"
    suffix = "_filtered" if USE_FILTERED else ""
    return f"checkpoints/{sub}/best_{variant}_{scheme}{suffix}"


# checkpoint of one seed
def ckpt_path(kind, variant, scheme, seed, uniform=False):
    return f"{ckpt_stem(kind, variant, scheme, uniform)}_seed{seed}.pth"


# warn if the model was trained with different settings
def check_run_record(kind, variant, scheme, uniform=False):
    path = f"{ckpt_stem(kind, variant, scheme, uniform)}_meta.json"
    if not os.path.exists(path):
        return [f"no run record {path}"]
    meta = json.load(open(path))
    arch = H_ARCH if kind == "hier" else F_ARCH
    warn = []
    if meta.get("preprocessing") != PREP_TAG:
        warn.append(f"trained with preprocessing={meta.get('preprocessing')!r}, testing on {PREP_TAG!r}")
    if bool(meta.get("uniform_attention")) != bool(uniform):
        warn.append(f"run record says uniform_attention={meta.get('uniform_attention')}, expected {uniform}")
    if meta.get("arch") != arch.get(variant):
        warn.append(f"trained with arch={meta.get('arch')}, trainer now has {arch.get(variant)}")
    return warn


# attention that gives every unit the same weight, 1/n
def _uniform_forward_3d(features):
    B, T, _ = features.shape
    w = torch.full((B, T, 1), 1.0 / T, device=features.device, dtype=features.dtype)
    return torch.sum(w * features, dim=1), w


# freeze the final attention at uniform weights
def apply_uniform(kind, model):
    att = model.seq_attention if kind == "hier" else model.attention
    for p in att.parameters():
        p.requires_grad_(False)
    att.forward = _uniform_forward_3d
    return model


# load one trained model (uniform_at_test swaps in uniform weights without retraining)
def load_model(kind, variant, scheme, seed, num_classes, uniform_trained=None, uniform_at_test=False):
    if uniform_trained is None:
        uniform_trained = (ATTENTION_MODE == "uniform")
    path = ckpt_path(kind, variant, scheme, seed, uniform=uniform_trained)
    if not os.path.exists(path):
        return None, path
    model = build(kind, variant, num_classes)
    if uniform_trained or uniform_at_test:
        model = apply_uniform(kind, model)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, path


# does this model contain an lstm?
def rnn_in_path(kind, model):
    if kind == "flat":
        return isinstance(model.seq_encoder, SeqBiLSTM)
    return (not model._beat_is_cnn) or isinstance(model.seq_encoder, SeqBiLSTM)


# gpu lstms need this switched off to get gradients in eval mode
def _rnn_guard(kind, model):
    if rnn_in_path(kind, model) and DEVICE.type == "cuda":
        return torch.backends.cudnn.flags(enabled=False)
    return contextlib.nullcontext()


# run the model and keep the attention weights and the vectors they average
@torch.no_grad()
def decompose_batch(kind, model, x):
    if kind == "flat":
        feats = model.seq_encoder(model.encoder(x))
        _, w = model.attention(feats)
        logits = model.classifier((w * feats).sum(dim=1))
        return {"features": feats, "alphas": w.squeeze(-1), "logits": logits}
    B, S, T, C = x.shape
    flat = x.reshape(B * S, T, C)
    if model._beat_is_cnn:
        flat = flat.permute(0, 2, 1)
    beat_feats = model.beat_encoder(flat)
    beat_vecs, beat_alphas = model.beat_attention(beat_feats)
    beat_vecs = beat_vecs.view(B, S, -1)
    feats = model.seq_encoder(beat_vecs)
    _, w = model.seq_attention(feats)
    logits = model.classifier((w * feats).sum(dim=1))
    return {"features": feats, "alphas": w.squeeze(-1), "logits": logits,
            "beat_vectors": beat_vecs, "beat_alphas": beat_alphas.squeeze(-1).view(B, S, -1)}


# one test recording after it went through the model
class Instance:
    def __init__(self, idx, x, dec, label):
        self.idx = int(idx)
        self.x = x
        self.dec = dec
        self.features = dec["features"]
        self.alphas = dec["alphas"][0]
        self.logits = dec["logits"][0]
        self.p = torch.sigmoid(self.logits)
        self.y = np.asarray(label, dtype=int)
        self.top = int(self.p.argmax())
        self.N = int(self.alphas.shape[0])

    # columns that every csv file starts with
    def info(self):
        pred = (self.p >= THRESH).int().cpu().numpy()
        return {"idx": self.idx, "N": self.N, "top": self.top,
                "p_top": float(self.p[self.top]), "top_on": int(self.p[self.top] >= THRESH),
                "n_pred": int(pred.sum()), "max_attn": float(self.alphas.max()),
                "y": "".join(map(str, self.y)), "pred": "".join(map(str, pred))}


# go through the test recordings one by one
def iter_instances(data, model, batch_size=32):
    kind, ds, idxs = data["kind"], data["dataset"], data["test_idx"]
    if kind == "flat":
        groups = [idxs[i:i + batch_size] for i in range(0, len(idxs), batch_size)]
    else:
        by_len = {}
        for i in idxs:
            by_len.setdefault(ds.num_beats[i], []).append(i)
        groups = [g[j:j + batch_size] for g in by_len.values() for j in range(0, len(g), batch_size)]
    key = "beats" if kind == "hier" else "signal"
    for g in groups:
        items = [ds[i] for i in g]
        x = torch.stack([it[key] for it in items]).to(DEVICE)
        dec = decompose_batch(kind, model, x)
        for j, i in enumerate(g):
            yield Instance(i, x[j:j + 1], {k: v[j:j + 1] for k, v in dec.items()},
                           items[j]["label"].numpy())


# output of the model when we swap in new attention weights
@torch.no_grad()
def head_probs(model, features, alphas):
    ctx = (alphas.unsqueeze(-1) * features).sum(dim=1)
    return torch.sigmoid(model.classifier(ctx))


# jsd between two yes/no probabilities
def bernoulli_jsd(p, q, eps=1e-7):
    p = p.clamp(eps, 1 - eps); q = q.clamp(eps, 1 - eps)
    m = 0.5 * (p + q)
    kl = lambda a, b: a * torch.log(a / b) + (1 - a) * torch.log((1 - a) / (1 - b))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# compare the output before and after a change
def compare_outputs(p0, p1, top):
    p1 = p1.reshape(-1, p0.shape[0])
    d = (p1 - p0).abs()
    on0, on1 = p0 >= THRESH, p1 >= THRESH
    return {
        "tvd_top": d[:, top],
        "tvd_max": d.max(dim=1).values,
        "jsd_top": bernoulli_jsd(p1[:, top], p0[top].expand(p1.shape[0])),
        "jsd_max": bernoulli_jsd(p1, p0.expand_as(p1)).max(dim=1).values,
        "set_changed": (on1 != on0).any(dim=1),
        "top_flipped": on1[:, top] != on0[top],
    }


# confidence in the original decision on the top label
def decision_prob(p, top, top_on):
    pt = p[..., top]
    return pt if top_on else 1.0 - pt


# gradient of that confidence with respect to each attention weight
def attention_gradient(model, inst):
    top_on = bool(inst.p[inst.top] >= THRESH)
    a = inst.alphas.detach().clone().unsqueeze(0).requires_grad_(True)
    with torch.enable_grad():
        p = torch.sigmoid(model.classifier((a.unsqueeze(-1) * inst.features.detach()).sum(dim=1)))[0]
        dp = decision_prob(p, inst.top, top_on)
        (g,) = torch.autograd.grad(dp, a)
    return g[0].detach().cpu().numpy()


# run the model with its attention weights held fixed
def _forward_fixed_alpha(kind, model, x, dec):
    if kind == "flat":
        feats = model.seq_encoder(model.encoder(x))
        return model.classifier((dec["alphas"].detach().unsqueeze(-1) * feats).sum(dim=1))
    B, S, T, C = x.shape
    flat = x.reshape(B * S, T, C)
    if model._beat_is_cnn:
        flat = flat.permute(0, 2, 1)
    bf = model.beat_encoder(flat)
    bf = bf.view(B, S, *bf.shape[1:])
    beat_vecs = (dec["beat_alphas"].detach().unsqueeze(-1) * bf).sum(dim=2)
    feats = model.seq_encoder(beat_vecs)
    return model.classifier((dec["alphas"].detach().unsqueeze(-1) * feats).sum(dim=1))


# how strongly the raw samples of each unit affect the top label
def input_gradient_importance(kind, model, inst):
    x = inst.x.detach().clone().requires_grad_(True)
    with torch.enable_grad(), _rnn_guard(kind, model):
        p = torch.sigmoid(_forward_fixed_alpha(kind, model, x, inst.dec))[0, inst.top]
        (g,) = torch.autograd.grad(p, x)
    g, xv = g[0], x.detach()[0]
    if kind == "hier":
        return g.norm(dim=(1, 2)).cpu().numpy(), (g * xv).sum(dim=(1, 2)).abs().cpu().numpy()
    C, T = g.shape
    L = T // inst.N
    if L * inst.N != T:
        raise ValueError(f"signal length {T} is not N={inst.N} tokens x {L} samples")
    g, xv = g.view(C, inst.N, L), xv.view(C, inst.N, L)
    return g.norm(dim=(0, 2)).cpu().numpy(), (g * xv).sum(dim=(0, 2)).abs().cpu().numpy()


# last part of the hierarchical model, starting from the beat vectors
@torch.no_grad()
def _seq_head_probs(model, beat_vecs):
    feats = model.seq_encoder(beat_vecs)
    ctx, _ = model.seq_attention(feats)
    return torch.sigmoid(model.classifier(ctx))


# leave-one-out: delete each unit in turn and rerun the model
@torch.no_grad()
def loo_probs(kind, model, inst, chunk=None):
    if kind == "hier":
        bv = inst.dec["beat_vectors"][0]
        S = bv.shape[0]
        batch = torch.stack([torch.cat([bv[:s], bv[s + 1:]], dim=0) for s in range(S)])
        return _seq_head_probs(model, batch)

    x = inst.x[0]
    T = x.shape[1]
    N = inst.N
    L = T // N
    chunk = chunk or int(os.environ.get("ECG_LOO_CHUNK", "100"))
    out = []
    for start in range(0, N, chunk):
        ts = range(start, min(N, start + chunk))
        xb = torch.stack([torch.cat([x[:, :t * L], x[:, (t + 1) * L:]], dim=1) for t in ts])
        out.append(torch.sigmoid(model(xb)))
    return torch.cat(out, dim=0)


# jsd between two attention maps
def jsd_rows(p, q, eps=1e-12):
    p = p.clamp_min(eps); q = q.clamp_min(eps)
    m = 0.5 * (p + q)
    return 0.5 * (p * (p / m).log()).sum(-1) + 0.5 * (q * (q / m).log()).sum(-1)


# largest jsd that is possible for each attention map
def jsd_max(alphas):
    one_hot = torch.zeros_like(alphas)
    one_hot[torch.arange(alphas.shape[0]), alphas.argmin(dim=1)] = 1.0
    return jsd_rows(one_hot, alphas)


# folder for the results of one test
def test_dir(test, scheme):
    d = os.path.join(OUT_ROOT, scheme, test)
    os.makedirs(d, exist_ok=True)
    return d


# where the results of one model are saved
def csv_path(test, scheme, kind, variant, seed, mode=None):
    mode = mode or ATTENTION_MODE
    return os.path.join(test_dir(test, scheme), f"{kind}_{variant}_{mode}_seed{seed}.csv")


# find the csv file of every seed
def seed_csvs(test, scheme, kind, variant, mode=None):
    mode = mode or ATTENTION_MODE
    pat = os.path.join(OUT_ROOT, scheme, test, f"{kind}_{variant}_{mode}_seed*.csv")
    out = {}
    for p in sorted(glob.glob(pat)):
        try:
            out[int(p.rsplit("_seed", 1)[1][:-4])] = p
        except ValueError:
            pass
    return out


# load all seeds and keep the recordings they share
def load_seed_frames(test, scheme, kind, variant, mode=None):
    import pandas as pd
    frames = {s: pd.read_csv(p) for s, p in seed_csvs(test, scheme, kind, variant, mode).items()}
    frames = {s: f for s, f in frames.items() if len(f) and "idx" in f.columns}
    if not frames:
        return {}
    common = set.intersection(*[set(f["idx"]) for f in frames.values()])
    return {s: f[f["idx"].isin(common)].drop_duplicates("idx").sort_values("idx").reset_index(drop=True)
            for s, f in frames.items()}


# mean over seeds, standard deviation, and 95% bootstrap interval over recordings
def seed_stat(per_seed_arrays, stat=np.nanmean, n_boot=None, rng_seed=0):
    arrs = [np.asarray(a, dtype=float) for a in per_seed_arrays if len(a)]
    if not arrs:
        return {"mean": float("nan"), "sd_seeds": float("nan"), "ci95": [float("nan")] * 2,
                "per_seed": [], "n_seeds": 0}
    vals = [float(stat(a)) for a in arrs]
    n = len(arrs[0])
    n_boot = N_BOOT if n_boot is None else n_boot
    rng = np.random.default_rng(rng_seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        ii = rng.integers(0, n, n)
        boots[b] = np.nanmean([stat(a[ii]) for a in arrs])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if n_boot else (float("nan"),) * 2
    finite = [v for v in vals if np.isfinite(v)]
    return {"mean": float(np.mean(finite)) if finite else float("nan"),
            "sd_seeds": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
            "ci95": [float(lo), float(hi)], "per_seed": [round(v, 6) for v in vals],
            "n_seeds": len(finite)}


# write a result as text
def fmt(st, digits=3):
    if st is None or not np.isfinite(st.get("mean", np.nan)):
        return "n/a"
    f = f"{{:.{digits}f}}"
    s = f.format(st["mean"])
    if st.get("n_seeds", 0) > 1:
        s += " ± " + f.format(st["sd_seeds"])
    lo, hi = st.get("ci95", [np.nan, np.nan])
    if np.isfinite(lo):
        s += f" [{f.format(lo)}, {f.format(hi)}]"
    return s


# round all numbers
def round_stats(d, digits=4):
    if isinstance(d, dict):
        return {k: round_stats(v, digits) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [round_stats(v, digits) for v in d]
    if isinstance(d, (float, np.floating)):
        return None if not np.isfinite(d) else round(float(d), digits)
    if isinstance(d, np.integer):
        return int(d)
    return d


# save the summary as json
def write_summary(test, payload):
    os.makedirs(OUT_ROOT, exist_ok=True)
    path = os.path.join(OUT_ROOT, f"{test}_summary_{ATTENTION_MODE}.json")
    payload = round_stats(payload)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    tag = test.upper()
    print(f"\n<<<{tag}_SUMMARY_BEGIN>>>")
    print(json.dumps(payload, indent=2))
    print(f"<<<{tag}_SUMMARY_END>>>")
    print(f"  summary -> {path}", flush=True)
    return path


IEEE_COL_WIDTH  = 3.5
IEEE_FULL_WIDTH = 7.16
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "figure.titlesize": 9, "font.family": "serif",
    "axes.linewidth": 0.6, "lines.linewidth": 0.9,
})
BLUES = ["#c6dbef", "#6baed6", "#2171b5", "#0D4293"]


# empty figure: flat models on top, hierarchical below
def scheme_pair_grid(title):
    ncols = max(len(FLAT_VARIANTS), len(HIER_VARIANTS), 1)
    fig, axes = plt.subplots(2, ncols, figsize=(IEEE_FULL_WIDTH, 0.6 * IEEE_FULL_WIDTH),
                             squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    axd = {}
    for row, (kind, variants) in enumerate((("flat", FLAT_VARIANTS), ("hier", HIER_VARIANTS))):
        for col, v in enumerate(variants):
            ax = axes[row][col]
            ax.set_visible(True)
            ax.set_title(pretty(kind, v))
            axd[(kind, v)] = ax
    fig.suptitle(title)
    return fig, axes, axd


# empty figure: one row per scheme, one column per model
def wide_grid(schemes, ylabel):
    cols = [("flat", v) for v in FLAT_VARIANTS] + [("gap", None)] + [("hier", v) for v in HIER_VARIANTS]
    wr = [0.25 if k == "gap" else 1.0 for k, _ in cols]
    fig, axes = plt.subplots(len(schemes), len(cols),
                             figsize=(IEEE_FULL_WIDTH, 1.15 * len(schemes) + 0.7),
                             squeeze=False, sharey="row", gridspec_kw={"width_ratios": wr})
    axd = {}
    for r, scheme in enumerate(schemes):
        first = True
        for c, (kind, v) in enumerate(cols):
            ax = axes[r][c]
            if kind == "gap":
                ax.set_visible(False)
                continue
            axd[(scheme, kind, v)] = ax
            ax.grid(alpha=0.25, axis="y", linewidth=0.4)
            if first:
                ax.set_ylabel(f"{scheme}\n{ylabel}", fontsize=7)
                first = False
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
    return fig, axes, axd


# save a figure
def save_fig(fig, path, rect=(0, 0, 1, 0.96)):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout(rect=list(rect))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path}", flush=True)
    return path
