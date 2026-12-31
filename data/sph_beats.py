import os
import pickle
import random
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from data.utils.r_peak_processing import extract_beats_multi_lead
from data.ptbxl import PREP_TAG as PTBXL_PREP_TAG, CACHE_VERSION as SIGNAL_CACHE_VERSION, _scheme_name


BEAT_CACHE_VERSION = 1


# save to a temporary file first, so a half-written file is never read
def _atomic_dump(obj, path):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


# settings saved with the cache, to check it is up to date
def _beat_settings(fs, filtered, pre_samples, post_samples):
    return {"version": BEAT_CACHE_VERSION, "signal_version": SIGNAL_CACHE_VERSION,
            "preprocessing": PTBXL_PREP_TAG, "fs": fs, "filtered": bool(filtered),
            "pre_samples": pre_samples, "post_samples": post_samples}


# where the beats are saved
def _beat_cache_path(DATA_PATH, label_scheme, diagnostic_level, filtered):
    name = _scheme_name(label_scheme, diagnostic_level, filtered)
    return os.path.join(DATA_PATH, f"ptbxl_{name}_beats.pkl")


# small file with beat counts and folds, quick to load
def _meta_from(beats_list, beat_folds, settings):
    return {"num_beats": [item[0].shape[0] for item in beats_list],
            "folds": beat_folds, "settings": settings}


# cut every recording into beats and save them
def load_sph_beats(DATA_PATH, filtered=True, fs=500, pre_samples=99,
                   post_samples=201, force_reload=False, dataset="ptbxl",
                   label_scheme="rhythm", diagnostic_level="superclass"):
    if dataset != "ptbxl":
        raise ValueError(f"only dataset='ptbxl' is supported, got {dataset!r}")

    cache_path = _beat_cache_path(DATA_PATH, label_scheme, diagnostic_level, filtered)
    meta_path  = cache_path + ".meta"
    settings   = _beat_settings(fs, filtered, pre_samples, post_samples)
    tag = f"ptbxl:{label_scheme}"

    if os.path.exists(cache_path) and not force_reload:
        with open(cache_path, "rb") as f:
            obj = pickle.load(f)
        if obj.get("settings") != settings:
            print(f"[beats:{tag}] {cache_path}: built with {obj.get('settings')}, "
                  f"need {settings}; rebuilding")
        elif not obj.get("beats_list"):
            print(f"[beats:{tag}] {cache_path} is EMPTY; rebuilding")
        else:
            print(f"[beats:{tag}] Loaded {cache_path}: {len(obj['beats_list'])} ECGs, "
                  f"{obj['num_classes']} classes, preprocessing={PTBXL_PREP_TAG}")
            meta_ok = False
            if os.path.exists(meta_path):
                with open(meta_path, "rb") as f:
                    meta_ok = pickle.load(f).get("settings") == settings
            if not meta_ok:
                _atomic_dump(_meta_from(obj["beats_list"], obj["folds"], settings), meta_path)
            return obj["beats_list"], obj["num_classes"], obj["label2idx"]

    from data.ptbxl import load_ptbxl_dataset, load_ptbxl_strat_folds
    data_list, num_classes, label2idx = load_ptbxl_dataset(
        DATA_PATH, filtered=filtered, fs=fs,
        label_scheme=label_scheme, diagnostic_level=diagnostic_level)
    folds_aligned = load_ptbxl_strat_folds(
        DATA_PATH, filtered=filtered, fs=fs,
        label_scheme=label_scheme, diagnostic_level=diagnostic_level)
    if len(folds_aligned) != len(data_list):
        raise RuntimeError(f"[beats:{tag}] folds ({len(folds_aligned)}) and data_list "
                           f"({len(data_list)}) misaligned -- cache mismatch?")

    print(f"[beats:{tag}] Building {cache_path} from {len(data_list)} ECGs "
          f"(fs={fs}, pre={pre_samples}, post={post_samples})...")
    beats_list, beat_folds, skipped = [], [], 0
    for i, (ecg, label, patient_id) in enumerate(data_list):
        if (i + 1) % 2000 == 0:
            print(f"[beats:{tag}]   {i+1}/{len(data_list)}")
        beats, rr = extract_beats_multi_lead(
            ecg, fs=fs, pre_samples=pre_samples, post_samples=post_samples)
        if beats is None:
            skipped += 1
            continue
        beats_list.append((beats, label, patient_id, rr))
        beat_folds.append(folds_aligned[i])

    print(f"[beats:{tag}] Kept {len(beats_list)} ECGs, skipped {skipped} (too few valid beats).")
    if not beats_list:
        raise RuntimeError(f"[beats:{tag}] no beats extracted from any record; cache NOT saved")

    obj = {"beats_list": beats_list, "num_classes": num_classes,
           "label2idx": label2idx, "label_scheme": label_scheme,
           "folds": beat_folds, "settings": settings}
    _atomic_dump(obj, cache_path)
    _atomic_dump(_meta_from(beats_list, beat_folds, settings), meta_path)
    print(f"[beats:{tag}] Saved {cache_path}")
    return beats_list, num_classes, label2idx


# folds 1-8 for training, 9 for validation, 10 for testing
def ptbxl_beat_split_indices(DATA_PATH, filtered=True, fs=500,
                             label_scheme="rhythm", diagnostic_level="superclass",
                             min_beats=2,
                             train_folds=(1, 2, 3, 4, 5, 6, 7, 8),
                             val_folds=(9,), test_folds=(10,),
                             pre_samples=99, post_samples=201):
    cache_path = _beat_cache_path(DATA_PATH, label_scheme, diagnostic_level, filtered)
    meta_path  = cache_path + ".meta"
    settings   = _beat_settings(fs, filtered, pre_samples, post_samples)

    meta = None
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
    if meta is None or meta.get("settings") != settings:
        load_sph_beats(DATA_PATH, filtered=filtered, fs=fs, pre_samples=pre_samples,
                       post_samples=post_samples, dataset="ptbxl",
                       label_scheme=label_scheme, diagnostic_level=diagnostic_level)
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
    num_beats, folds = meta["num_beats"], meta["folds"]
    if folds is None or len(folds) != len(num_beats):
        raise RuntimeError(f"{meta_path} has no aligned folds; delete the beat cache "
                           f"(+ .meta) so it is rebuilt.")

    kept_folds = [f for n, f in zip(num_beats, folds) if n >= min_beats]

    train = [k for k, f in enumerate(kept_folds) if f in train_folds]
    val   = [k for k, f in enumerate(kept_folds) if f in val_folds]
    test  = [k for k, f in enumerate(kept_folds) if f in test_folds]
    print(f"[beats:ptbxl:{label_scheme}] split (dataset idx, min_beats={min_beats}): "
          f"train={len(train)} val={len(val)} test={len(test)}")
    return train, val, test


# recordings as lists of beats (at least min_beats each)
class HANBeatsDataset(Dataset):
    def __init__(self, beats_list, num_beats=None, min_beats=2):
        if num_beats is not None:
            raise ValueError("fixed num_beats mode is not supported; pass num_beats=None")
        self.data = [item for item in beats_list if item[0].shape[0] >= min_beats]
        self.num_beats = [item[0].shape[0] for item in self.data]

        kept, total = len(self.data), len(beats_list)
        if kept < total:
            print(f"[HANBeatsDataset] kept {kept}/{total} ECGs (min_beats={min_beats})")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        beats, label, _patient_id, rr = self.data[idx]
        return {"beats": torch.from_numpy(np.asarray(beats, dtype=np.float32)),
                "rr":    torch.from_numpy(np.asarray(rr, dtype=np.float32)),
                "label": torch.as_tensor(np.asarray(label, dtype=np.float32))}


# stack recordings into one batch
def han_collate(batch):
    return {"beats": torch.stack([item["beats"] for item in batch], dim=0),
            "rr":    torch.stack([item["rr"]    for item in batch], dim=0),
            "label": torch.stack([item["label"] for item in batch], dim=0)}


# put recordings with the same number of beats together, so no padding is needed
class LengthBucketBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, drop_last=False, shuffle=True, seed=None):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self._rng = random.Random(seed) if seed is not None else random
        self.buckets = defaultdict(list)
        for idx, length in enumerate(self.lengths):
            self.buckets[length].append(idx)

    def __iter__(self):
        all_batches = []
        for length, indices in self.buckets.items():
            local = list(indices)
            if self.shuffle:
                self._rng.shuffle(local)
            for i in range(0, len(local), self.batch_size):
                batch = local[i:i + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                all_batches.append(batch)
        if self.shuffle:
            self._rng.shuffle(all_batches)
        for batch in all_batches:
            yield batch

    def __len__(self):
        total = 0
        for indices in self.buckets.values():
            n = len(indices)
            total += n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size
        return total
