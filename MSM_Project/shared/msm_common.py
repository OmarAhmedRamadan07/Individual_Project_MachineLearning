"""
Shared helpers for the MSM project (used by every notebook after the windows step).

What it gives you
    load_windows()          windows table + condition group of every run
    get_fold()              train / val / test tables of one fold (complete runs only)
    FoldPreprocessor        median imputer + standard scaler, FITTED ON TRAIN ONLY
    check_no_run_overlap()  proves that no run is in two partitions
    auc_score()             rank-based ROC-AUC (no extra package needed)

Folder layout: see msm_paths.py. Every task folder holds its notebooks and its own outputs/ folder, for example
    02_split_and_windows/outputs/windows_imi_vm20i.csv
    03_audio/outputs/audio_features_imi_vm20i.csv
find_out_dir() / "file.csv" gives the right path from any notebook (set MSM_PROJECT_DIR to override the project root).
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from msm_paths import routed, project_root

CONTROLLER_FEATURES = [f"{ch}_{st}" for ch in ("speed", "load")
                       for st in ("mean", "std", "min", "max", "last", "delta")]
# Main student: load only. Speed identifies the experimental setup (see MSM_Speed_Leakage_Check.ipynb),
# so speed features are used only in the separate ablation CONTROLLER_FEATURES.
LOAD_FEATURES = [f"load_{st}" for st in ("mean", "std", "min", "max", "last", "delta")]
SPEED_FEATURES = [f"speed_{st}" for st in ("mean", "std", "min", "max", "last", "delta")]
FEATURE_SETS = {"load_only": LOAD_FEATURES, "load_and_speed": CONTROLLER_FEATURES}
AUDIO_MICS = ("s0", "s2")
AUDIO_STATS = ["rms", "crest", "zcr", "centroid_hz", "rolloff85_hz", "band_0_500", "band_500_1000", "band_1000_2000",
               "band_2000_4000", "band_4000_8000", "band_8000_16000", "band_16000_24000"]
AUDIO_FEATURES = [f"{m}_{k}" for m in AUDIO_MICS for k in AUDIO_STATS]
SEED = 20240      # one seed for every model, set at the start of each experiment
QUALITY_COLUMNS = ["n_updates", "age_at_end"]      # never model inputs
ID_COLUMNS = ["machine", "run", "run_no", "seg_idx", "t0", "t1", "label"]


def find_out_dir():
    """The project root wrapped by msm_paths.routed(): `find_out_dir() / "file.csv"` gives <task folder>/outputs/file.csv.
    The project root is the folder that contains shared/ (the notebook's folder or the one above it).
    Set MSM_PROJECT_DIR to point somewhere else."""
    if os.environ.get("MSM_PROJECT_DIR"):
        return routed(Path(os.environ["MSM_PROJECT_DIR"]))
    return routed(project_root())


def load_windows(machine="imi_vm20i", out_dir=None):
    """Windows table with an extra `condition` column (machine | tool | workpiece) from the frozen manifest."""
    out_dir = routed(out_dir) if out_dir else find_out_dir()
    w = pd.read_csv(out_dir / f"windows_{machine}.csv")
    man = pd.read_csv(out_dir / f"split_manifest_{machine}.csv")
    cond = man.drop_duplicates("run").set_index("run")["condition"]
    w["condition"] = w["run"].map(cond)
    if w["condition"].isna().any():
        raise ValueError("some runs of the windows file are not in the split manifest")
    return w


def load_teacher_windows(machine="imi_vm20i", out_dir=None):
    """Windows that have sound features (the only windows the teacher can use), with the verified flag.
    Columns: all window columns + condition + AUDIO_FEATURES + audio_usable_verified."""
    out_dir = routed(out_dir) if out_dir else find_out_dir()
    w = load_windows(machine, out_dir)
    a = pd.read_csv(out_dir / f"audio_features_{machine}.csv")
    status = pd.read_csv(out_dir / f"windows_audio_status_{machine}.csv")
    if len(a) != int(status.audio_usable.sum()):
        raise ValueError("audio_features is stale: re-run MSM_Audio_Alignment_Labels and MSM_Audio_Features")
    t = w.merge(a, on=["run", "seg_idx", "t0", "t1"], how="inner")
    missing = [c for c in AUDIO_FEATURES if c not in t.columns]
    if missing:
        raise ValueError(f"missing audio columns: {missing}")
    return t


def get_fold(windows, fold, labels=(0, 1)):
    """Return {'train','val','test'} DataFrames for fold (1 or 2). Roles come from the frozen manifest."""
    col = f"role_fold_{fold}"
    w = windows[windows["label"].isin(labels)]
    parts = {r: w[w[col] == r].reset_index(drop=True) for r in ("train", "val", "test")}
    check_no_run_overlap(parts)
    return parts


def check_no_run_overlap(parts):
    runs = {k: set(v["run"]) for k, v in parts.items()}
    conds = {k: set(v["condition"]) for k, v in parts.items() if "condition" in v}
    for a in runs:
        for b in runs:
            if a < b:
                assert not (runs[a] & runs[b]), f"runs shared between {a} and {b}: {runs[a] & runs[b]}"
                if conds:
                    assert not (conds[a] & conds[b]), f"conditions shared between {a} and {b}"


def xy(df, feature_cols=CONTROLLER_FEATURES):
    """X (float array), y (0/1 array, label 1 = abnormal), groups (run names)."""
    return df[feature_cols].to_numpy(float), (df["label"] == 1).astype(int).to_numpy(), df["run"].to_numpy()


class FoldPreprocessor:
    """Median imputation + standardisation. Call fit() on TRAIN only, then transform() on train/val/test.
    Constant columns get scale 1 (they stay 0 after centring) instead of dividing by 0."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.median_ = np.nanmedian(X, axis=0)
        Xf = np.where(np.isnan(X), self.median_, X)
        self.mean_ = Xf.mean(axis=0)
        sd = Xf.std(axis=0)
        self.scale_ = np.where(sd < 1e-12, 1.0, sd)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        X = np.where(np.isnan(X), self.median_, X)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def auc_score(y, score):
    """ROC-AUC with average ranks for ties. Returns nan if one class is missing."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, float)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
