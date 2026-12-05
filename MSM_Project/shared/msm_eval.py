"""
Evaluation helpers shared by every baseline (student, teacher, distillation).

Rules (fixed before any model is trained)
  * The decision threshold is NEVER tuned on the test partition. For "recall at a fixed false-positive rate"
    the threshold is the (1 - FPR) quantile of the scores of the NORMAL (label 0) windows of the VALIDATION
    partition; the same threshold is then applied to the test partition.
  * Windows of one run overlap and are not independent, so every metric is also reported per run and the
    confidence interval is a bootstrap over RUNS, not over windows.
  * PR-AUC of a random scorer equals the share of label 1; it is always printed next to the result.
  * Calibration: Brier score, expected calibration error (equal-width bins) and the reliability table.
"""

import numpy as np
import pandas as pd

from msm_common import auc_score

FPR_POINTS = (0.05, 0.10)


def set_seed(seed):
    """Fix the python and numpy generators (call before every model fit; pass random_state=seed to sklearn)."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def pr_auc(y, score):
    """Average precision (step-wise area under the precision-recall curve). nan if one class is missing."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, float)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    y_s, s_s = y[order], score[order]
    tp = np.cumsum(y_s)
    fp = np.cumsum(1 - y_s)
    last = np.r_[np.diff(s_s) != 0, True]          # one point per distinct score (ties are not split)
    tp, fp = tp[last], fp[last]
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def threshold_at_fpr(y_val, s_val, fpr):
    """Score threshold such that about `fpr` of the validation NORMAL windows score above it."""
    s0 = np.asarray(s_val, float)[np.asarray(y_val).astype(int) == 0]
    if len(s0) == 0:
        raise ValueError("validation partition has no normal windows")
    return float(np.quantile(s0, 1.0 - fpr, method="higher"))


def recall_fpr_at(y, score, thr):
    """(recall, false-positive rate) of the rule `score > thr`."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(score, float) > thr
    pos, neg = (y == 1), (y == 0)
    rec = float(pred[pos].mean()) if pos.any() else float("nan")
    fpr = float(pred[neg].mean()) if neg.any() else float("nan")
    return rec, fpr


def calibration(y, prob, n_bins=10):
    """Brier score, ECE and the reliability table. `prob` must be a probability in [0, 1]."""
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(prob, float), 0, 1)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            conf, acc = float(p[m].mean()), float(y[m].mean())
            ece += m.mean() * abs(conf - acc)
            rows.append({"bin": b, "n": int(m.sum()), "mean_prob": conf, "share_label1": acc})
    return {"brier": brier, "ece": float(ece)}, pd.DataFrame(rows)


def evaluate(y_val, s_val, y_test, s_test, prob_test=None, fpr_points=FPR_POINTS):
    """One row of metrics for one model on one fold. Scores must be higher = more abnormal."""
    y_test = np.asarray(y_test).astype(int)
    out = {"n_test": len(y_test), "share_label1_test": float(y_test.mean()),
           "roc_auc": auc_score(y_test, s_test), "pr_auc": pr_auc(y_test, s_test),
           "pr_auc_random": float(y_test.mean())}
    for f in fpr_points:
        thr = threshold_at_fpr(y_val, s_val, f)
        rec, real_fpr = recall_fpr_at(y_test, s_test, thr)
        out[f"recall_at_val_fpr{int(f * 100):02d}"] = rec
        out[f"test_fpr_at_val_fpr{int(f * 100):02d}"] = real_fpr
    if prob_test is not None:
        cal, _ = calibration(y_test, prob_test)
        out.update(cal)
    return out


def by_group(df, group_col, y_col="y", s_col="score"):
    """Metrics per run or per condition. df needs columns y, score and the group column."""
    rows = []
    for g, d in df.groupby(group_col):
        rows.append({group_col: g, "n": len(d), "n_label1": int(d[y_col].sum()),
                     "roc_auc": auc_score(d[y_col], d[s_col]), "pr_auc": pr_auc(d[y_col], d[s_col]),
                     "pr_auc_random": float(d[y_col].mean())})
    return pd.DataFrame(rows)


def bootstrap_over_runs(df, metric_fn, n_boot=500, seed=0, run_col="run", y_col="y", s_col="score"):
    """95% interval of metric_fn(y, score) when whole RUNS are resampled. Returns (low, high, n_valid)."""
    rng = np.random.default_rng(seed)
    runs = df[run_col].unique()
    groups = {r: d for r, d in df.groupby(run_col)}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(runs, size=len(runs), replace=True)
        d = pd.concat([groups[r] for r in pick])
        v = metric_fn(d[y_col].to_numpy(), d[s_col].to_numpy())
        if not np.isnan(v):
            vals.append(v)
    if len(vals) < 10:
        return float("nan"), float("nan"), len(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(vals)
