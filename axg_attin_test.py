import argparse
import os
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau

import faithfulness_common as fc
import ss_erasure_test as ss

TEST = "axg_attin"
# the four scores we compare
RANKINGS = ("attn", "grad", "axg", "attin")
ORDERS = RANKINGS + ("random",)
CRITS = (("set", "set_changed"), ("top", "top_flipped"))
GROUP = int(os.environ.get("ECG_AXG_GROUP", "64"))
CHUNK = int(os.environ.get("ECG_LOO_CHUNK", "100"))


# kendall's tau: how similarly two scores rank the units
def _tau(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, _ = kendalltau(a, b)
    return float(t)


# get one vector per unit, before the reach encoder
@torch.no_grad()
def units_of(kind, model, inst):
    if kind == "hier":
        return inst.dec["beat_vectors"][0]
    return model.encoder(inst.x)[0]


# run the rest of the model on the units that are left
@torch.no_grad()
def head(kind, model, units):
    out = []
    for s in range(0, units.shape[0], CHUNK):
        u = units[s:s + CHUNK]
        if kind == "hier":
            out.append(fc._seq_head_probs(model, u))
        else:
            feats = model.seq_encoder(u)
            _, w = model.attention(feats)
            out.append(torch.sigmoid(model.classifier((w * feats).sum(dim=1))))
    return torch.cat(out, dim=0)


# score every unit with attention, gradient, attention x gradient and attention x norm
def rankings(model, inst):
    alpha = inst.alphas.detach().cpu().numpy()
    grad = fc.attention_gradient(model, inst)
    vnorm = inst.features[0].norm(dim=-1).detach().cpu().numpy()
    return {"attn": alpha, "grad": grad, "axg": alpha * grad, "attin": alpha * vnorm}


# run p1a, p1b (first unit only), p1c and p2 on one recording
def instance_part(kind, model, inst, seed):
    row = inst.info()
    p0, top = inst.p, inst.top
    top_on = bool(p0[top] >= fc.THRESH)
    scores = rankings(model, inst)
    orders = {r: np.argsort(-scores[r], kind="stable") for r in RANKINGS}
    orders["random"] = np.random.default_rng([int(seed) % (2 ** 32), inst.idx]).permutation(inst.N)

    # p1a: erase units at the attention layer
    for o, order in orders.items():
        cmp = fc.compare_outputs(p0, ss.removal_outputs(model, inst, order), top)
        for crit, key in CRITS:
            k = ss.first_flip(cmp[key].cpu().numpy())
            row[f"p1a_k_{crit}_{o}"] = (k + 1) if k is not None else np.nan

    # leave-one-out and input gradient
    loo = fc.loo_probs(kind, model, inst)
    cmp = fc.compare_outputs(p0, loo, top)
    loo_top = cmp["tvd_top"].cpu().numpy()
    flips = {crit: cmp[key].cpu().numpy().astype(float) for crit, key in CRITS}
    dloo = (fc.decision_prob(p0, top, top_on) -
            fc.decision_prob(loo, top, top_on)).cpu().numpy()
    g_l2, _ = fc.input_gradient_importance(kind, model, inst)

    # p2: kendall's tau
    row["tau_ig_loo"] = _tau(g_l2, loo_top)
    for r, s in scores.items():
        row[f"tau_{r}_loo"] = _tau(np.abs(s), loo_top)
        row[f"tau_{r}_ig"] = _tau(np.abs(s), g_l2)

    # p1b: delete only the first unit
    for crit in flips:
        for r in RANKINGS:
            row[f"p1b_mi_{crit}_{r}"] = flips[crit][orders[r][0]]
        row[f"p1b_mi_{crit}_random"] = float(flips[crit].mean())

    for r, s in scores.items():
        # p1c: a violation is when the confidence moves against the sign of the score
        j = int(np.argmax(np.abs(s)))
        row[f"p1c_viol_{r}"] = float(np.sign(s[j]) * dloo[j] < 0)

    return row, units_of(kind, model, inst), orders


# p1b: delete units one by one and note when the decision changes
@torch.no_grad()
def flip_points(kind, model, U, P0, order):
    B, N, D = U.shape
    on0 = P0 >= fc.THRESH
    top = P0.argmax(dim=1, keepdim=True)
    k_set = np.full(B, np.nan)
    k_top = np.full(B, np.nan)
    for k in range(1, N):
        active = np.where(np.isnan(k_set) | np.isnan(k_top))[0]
        if len(active) == 0:
            break
        a = torch.as_tensor(active, device=U.device)
        kept = order[a, k:].sort(dim=1).values
        P = head(kind, model, U[a].gather(1, kept.unsqueeze(-1).expand(-1, -1, D)))
        on = P >= fc.THRESH
        ch_set = (on != on0[a]).any(dim=1).cpu().numpy()
        ch_top = (on.gather(1, top[a]) != on0[a].gather(1, top[a])).squeeze(1).cpu().numpy()
        for i, row in enumerate(active):
            if np.isnan(k_set[row]) and ch_set[i]:
                k_set[row] = k
            if np.isnan(k_top[row]) and ch_top[i]:
                k_top[row] = k
    return k_set, k_top


# run p1b on a group of recordings with the same number of units
def finish_group(kind, model, group):
    insts, rows, Us, ords = zip(*group)
    U = torch.stack(Us)
    P0 = torch.stack([i.p for i in insts])
    for o in ORDERS:
        order = torch.as_tensor(np.stack([od[o] for od in ords]), device=U.device, dtype=torch.long)
        k_set, k_top = flip_points(kind, model, U, P0, order)
        for row, ks, kt in zip(rows, k_set, k_top):
            row[f"p1b_k_set_{o}"], row[f"p1b_k_top_{o}"] = ks, kt
    return list(rows)


# run the test on one trained model and save one csv row per recording
def run_model(data, kind, variant, seed):
    scheme = data["scheme"]
    model, path = fc.load_model(kind, variant, scheme, seed, data["num_classes"])
    if model is None:
        print(f"  !! missing {path} -- skipped")
        return None
    for w in fc.check_run_record(kind, variant, scheme, fc.ATTENTION_MODE == "uniform"):
        print(f"  [warn] {fc.pretty(kind, variant)}: {w}")
    rows, group = [], []
    for inst in fc.iter_instances(data, model):
        if inst.N < 2:
            continue
        if group and (group[0][0].N != inst.N or len(group) >= GROUP):
            rows += finish_group(kind, model, group)
            group = []
        row, U, orders = instance_part(kind, model, inst, seed)
        group.append((inst, row, U, orders))
    if group:
        rows += finish_group(kind, model, group)
    df = pd.DataFrame(rows)
    out = fc.csv_path(TEST, scheme, kind, variant, seed)
    df.to_csv(out, index=False)
    if len(df):
        print(f"  {fc.pretty(kind, variant):8s} seed {seed}: n={len(df)}  "
              f"tau(.,LOO) attn {df.tau_attn_loo.mean():+.3f} axg {df.tau_axg_loo.mean():+.3f} "
              f"attin {df.tau_attin_loo.mean():+.3f}  first-unit flips attn/axg/attin "
              f"{df.p1b_mi_set_attn.mean():.2f}/{df.p1b_mi_set_axg.mean():.2f}/{df.p1b_mi_set_attin.mean():.2f}"
              f"  -> {out}", flush=True)
    return out


# run the test for every scheme, model and seed
def compute():
    for scheme in fc.SCHEMES_TO_TEST:
        loaded = fc.load_scheme(scheme)
        for kind, variant in fc.COMBOS:
            for seed in fc.SEEDS_TO_TEST:
                run_model(loaded[kind], kind, variant, seed)
        del loaded


# 1 if a flips sooner than b, 0.5 for a tie, 0 if later (never flipping counts as last)
def _win(a, b):
    a = np.where(np.isnan(a), np.inf, a)
    b = np.where(np.isnan(b), np.inf, b)
    return np.where(a < b, 1.0, np.where(a == b, 0.5, 0.0))


# summarize one removal test (p1a or p1b)
def _removal(fs, prefix):
    st = fc.seed_stat
    out = {}
    for crit, _ in CRITS:
        k = {o: [f[f"{prefix}_k_{crit}_{o}"].values.astype(float) for f in fs] for o in ORDERS}
        frac = {o: [kk / f["N"].values for kk, f in zip(k[o], fs)] for o in ORDERS}
        c = {o: {"coverage": st([np.isfinite(x).astype(float) for x in k[o]]),
                 "median_frac_flippers": st(frac[o], stat=np.nanmedian, n_boot=0),
                 "mean_frac_never_counts_1": st([np.where(np.isfinite(x), x, 1.0) for x in frac[o]])}
             for o in ORDERS}
        c["wins"] = {f"{r}_vs_attn": st([_win(a, b) for a, b in zip(k[r], k["attn"])])
                     for r in ("grad", "axg", "attin")}
        c["wins"]["attn_vs_random"] = st([_win(a, b) for a, b in zip(k["attn"], k["random"])])
        out[crit] = c
    return out


# average the results over seeds
def model_summary(frames):
    fs = list(frames.values())
    st = fc.seed_stat
    col = lambda c: [f[c].values for f in fs]
    out = {"n": len(fs[0]), "n_seeds": len(fs), "mean_units": float(fs[0]["N"].mean())}
    out["P1a_attention_layer"] = _removal(fs, "p1a")
    out["P1b_input_level"] = _removal(fs, "p1b")
    out["P1b_input_level"]["first_unit_flip"] = {crit: {o: st(col(f"p1b_mi_{crit}_{o}")) for o in ORDERS}
                                                 for crit, _ in CRITS}
    out["P1c_sign_test"] = {"violation_rate": {r: st(col(f"p1c_viol_{r}")) for r in RANKINGS}}
    out["P2_kendall_tau"] = {
        "with_loo": {r: st(col(f"tau_{r}_loo")) for r in RANKINGS},
        "with_input_gradient": {r: st(col(f"tau_{r}_ig")) for r in RANKINGS},
        "input_gradient_with_loo": st(col("tau_ig_loo")),
        "gap_input_gradient_minus_r": {r: st([(f["tau_ig_loo"] - f[f"tau_{r}_loo"]).values for f in fs])
                                       for r in RANKINGS},
        "gain_over_attn": {r: st([(f[f"tau_{r}_loo"] - f["tau_attn_loo"]).values for f in fs])
                           for r in ("grad", "axg", "attin")},
    }
    return out


# read all csv files and write the summary
def summarize():
    payload = {"test": "Post-hoc explanations of the unchanged models: attention, attention gradient, "
                       "attention x gradient, attention x value norm",
               "mode": fc.ATTENTION_MODE, "threshold": fc.THRESH,
               "rankings": {"attn": "alpha", "grad": "dP/dalpha, values fixed (S&S 2019)",
                            "axg": "alpha * dP/dalpha (S&S 'product'; Liu et al. 2022 AttGrad)",
                            "attin": "alpha * ||v|| (Kobayashi et al. 2020; Liu et al. 2022 AttIN)",
                            "random": "random order"},
               "tests": {"P1a_attention_layer": "Serrano & Smith erasure at the final attention layer: "
                                                "units removed until the decision flips",
                         "P1b_input_level": "Chrysostomou & Aletras 2021: delete units from the input; "
                                            "first_unit_flip (higher = more faithful) and fraction "
                                            "removed until a flip (lower = more faithful)",
                         "P1c_sign_test": "Liu et al. 2022 violation test, deletion (lower = more faithful)",
                         "P2_kendall_tau": "Jain & Wallace: Kendall tau of |score| with LOO "
                                           "and with the input gradient (higher = more faithful)"},
               "wins": "share of recordings where the first order flips with fewer removals (0.5 = tie; "
                       "never flipping = later than any flip)",
               "not_applicable": "P3, P4: the model never uses these rankings",
               "stat_format": "mean over seeds, sd_seeds, 95% bootstrap CI over test instances",
               "results": []}
    for scheme in fc.SCHEMES_TO_TEST:
        print(f"\n=== {scheme}")
        for kind, variant in fc.COMBOS:
            name = fc.pretty(kind, variant)
            frames = fc.load_seed_frames(TEST, scheme, kind, variant)
            if not frames:
                print(f"  {name:8s} (no CSVs)")
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                s = model_summary(frames)
            a, b = s["P1a_attention_layer"]["set"], s["P1b_input_level"]
            v, t = s["P1c_sign_test"]["violation_rate"], s["P2_kendall_tau"]
            line = lambda d, keys, nd=2: "  ".join(f"{k} {d[k]['mean']:.{nd}f}" for k in keys)
            print(f"  {name:8s} n={s['n']} seeds={s['n_seeds']}")
            print(f"    P1a flip coverage (set)   {line({o: a[o]['coverage'] for o in ORDERS}, ORDERS)}")
            print(f"    P1b first-unit flip (set) {line(b['first_unit_flip']['set'], ORDERS)}")
            print(f"    P1b flip coverage (set)   {line({o: b['set'][o]['coverage'] for o in ORDERS}, ORDERS)}")
            print(f"    P1c violation rate        {line(v, RANKINGS)}")
            print(f"    P2 tau with LOO           {line(t['with_loo'], RANKINGS, 3)}  "
                  f"(input gradient {t['input_gradient_with_loo']['mean']:.3f})")
            print(f"    P2 tau with input grad    {line(t['with_input_gradient'], RANKINGS, 3)}")
            payload["results"].append({"scheme": scheme, "model": name, "kind": kind, "variant": variant, **s})
    fc.write_summary(TEST, payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--no-summary", action="store_true")
    args = ap.parse_args()
    fc.print_settings("axg_attin_test.py  (post-hoc explanations of the unchanged models; P1 and P2)",
                      "rankings attn / grad / axg / attin / random")
    if not args.summarize:
        compute()
    if not args.no_summary:
        summarize()


if __name__ == "__main__":
    main()
