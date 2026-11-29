"""
Audio helpers for the alignment step (used by MSM_Audio_Alignment_Labels.ipynb).

Same functions and the same lag convention as MSM_Audio_Controller_Alignment.ipynb:
    best_lag(a, b): lag L means a[t + L] matches b[t]; a positive L means `a` is LATER than `b`.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

ENV_SEC = 0.1


def run_number(name):
    return int(re.findall(r"\d+", name)[0])


def find_one(folder, pattern):
    hits = sorted(Path(folder).glob(pattern))
    return hits[0] if hits else None


def run_dirs(data_dir, machine):
    return sorted([p for p in (Path(data_dir) / machine).iterdir() if p.is_dir()], key=lambda p: run_number(p.name))


def audio_envelope(path, step_sec=ENV_SEC):
    """Loudness (std of every 0.1 s chunk). Reads the wav in blocks (memory-mapped)."""
    rate, data = wavfile.read(path, mmap=True)
    if data.ndim == 2:
        data = data[:, 0]
    step = int(round(rate * step_sec))
    n_steps = len(data) // step
    env = np.empty(n_steps)
    block = 600
    for b0 in range(0, n_steps, block):
        b1 = min(b0 + block, n_steps)
        x = np.asarray(data[b0 * step: b1 * step], dtype=np.float64)
        if data.dtype.kind == "i":
            x = x / np.iinfo(data.dtype).max
        env[b0:b1] = x.reshape(b1 - b0, step).std(axis=1)
    return env, rate, len(data) / rate


def controller_on_grid(run_dir, col, n_steps, step_sec=ENV_SEC):
    """Controller channel at the END of each chunk, last known value (causal), clipped at 0."""
    mtc = pd.read_csv(find_one(run_dir, "*_mtc.csv"), usecols=["time", col], low_memory=False)
    t = pd.to_numeric(mtc["time"], errors="coerce").to_numpy()
    v = pd.to_numeric(mtc[col], errors="coerce").to_numpy()
    keep = ~np.isnan(t)
    t, v = t[keep], v[keep]
    order = np.argsort(t, kind="stable")
    t, v = t[order], np.clip(np.nan_to_num(v[order]), 0, None)
    grid = step_sec * np.arange(1, n_steps + 1)
    idx = np.searchsorted(t, grid, side="right") - 1
    out = np.where(idx >= 0, v[np.clip(idx, 0, None)], 0.0)
    return out, float(t[-1])


def label_indicator(run_dir, n_steps, step_sec=ENV_SEC):
    """1 while the expert label.csv has a segment (ANY label value), else 0, at the end of each chunk.
    Only the TIMING of the segments is used, never whether the label is 0, 1 or 2."""
    lab = pd.read_csv(Path(run_dir) / "label.csv")
    grid = step_sec * np.arange(1, n_steps + 1)
    ind = np.zeros(n_steps)
    for s, e in zip(lab["start"].to_numpy(float), lab["end"].to_numpy(float)):
        ind[(grid > s) & (grid <= e)] = 1.0
    return ind


def log_env(env):
    return np.log10(env + 1e-4)


def best_lag(a, b, max_lag_steps, step_sec=ENV_SEC):
    """Lag L means a[t + L] matches b[t]: positive L = `a` is later than `b`.
    Returns (lag in seconds, correlation at that lag, correlation minus the median correlation)."""
    n = min(len(a), len(b))
    a, b = np.asarray(a[:n], float), np.asarray(b[:n], float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return np.nan, np.nan, np.nan
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    lags = np.arange(-max_lag_steps, max_lag_steps + 1)
    corrs = np.empty(len(lags))
    for i, L in enumerate(lags):
        if L >= 0:
            x, y = a[L:], b[:n - L]
        else:
            x, y = a[:n + L], b[-L:]
        corrs[i] = np.mean(x * y) if len(x) > 10 else np.nan
    j = int(np.nanargmax(corrs))
    return float(lags[j] * step_sec), float(corrs[j]), float(corrs[j] - np.nanmedian(corrs))
