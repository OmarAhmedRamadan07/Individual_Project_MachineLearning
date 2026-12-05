"""
Model code shared by the notebooks 12 (LUPI, cost, harm) and 13 (selective transfer).

Every function here works on arrays that were already scaled with training statistics only.
All students are logistic regressions on the load features, so the deployed model needs the controller only.

    fit_lr                     plain logistic regression (balanced classes)
    fit_soft                   logistic regression trained on per-window soft labels q (generalises distillation)
    crossfit_teacher_logit     teacher logit of every TRAIN window, predicted by teachers that did not see its run
    split_runs_in_two          splits the training runs into two groups A and B (whole runs, balanced abnormal windows)
    recoverability / diagnostic_benefit / transfer_weights    the two quantities of the specification
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from msm_common import SEED


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_lr(X, y, C=1.0):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED).fit(X, y)


def fit_soft(X, y, q):
    """Logistic regression with soft targets q in [0, 1].
    Each window counts once as class 1 (weight q) and once as class 0 (weight 1 - q).
    Class balance is computed from the TRUE labels y, so q = y gives exactly the plain balanced student."""
    q = np.clip(np.asarray(q, float), 0.0, 1.0)
    cw = len(y) / (2.0 * np.bincount(y.astype(int), minlength=2))
    wb = cw[y.astype(int)]
    X2 = np.vstack([X, X])
    y2 = np.r_[np.ones(len(y)), np.zeros(len(y))]
    w2 = np.r_[q * wb, (1 - q) * wb] + 1e-9
    return LogisticRegression(C=1.0, class_weight=None, max_iter=2000, random_state=SEED).fit(X2, y2, sample_weight=w2)


def crossfit_teacher_logit(Xt, y, groups, n_splits=5):
    """Teacher logits for TRAIN windows from teachers fitted on other runs only (no window sees its own run)."""
    z = np.zeros(len(y))
    for a, b in GroupKFold(n_splits=min(n_splits, len(set(groups)))).split(Xt, y, groups):
        if y[a].sum() == 0 or y[a].sum() == len(a):
            p = float(np.clip(y[a].mean(), 1e-3, 1 - 1e-3))
            z[b] = np.log(p / (1 - p))
        else:
            z[b] = fit_lr(Xt[a], y[a]).decision_function(Xt[b])
    return z


def split_runs_in_two(y, groups, seed=SEED):
    """Assign whole runs to group A or B so that BOTH groups contain both classes and a similar number of
    abnormal and of normal windows. Runs with abnormal windows are placed first (balancing abnormal windows),
    then the normal-only runs (balancing normal windows). Returns a boolean array: True = group A."""
    runs = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(runs)
    n_ab = {r: int(y[groups == r].sum()) for r in runs}
    n_no = {r: int((y[groups == r] == 0).sum()) for r in runs}
    ab_runs = sorted([r for r in runs if n_ab[r] > 0], key=lambda r: -n_ab[r])
    no_runs = sorted([r for r in runs if n_ab[r] == 0], key=lambda r: -n_no[r])
    ab_tot = {"A": 0, "B": 0}
    no_tot = {"A": 0, "B": 0}
    where = {}
    for r in ab_runs:
        g = "A" if ab_tot["A"] <= ab_tot["B"] else "B"
        where[r] = g
        ab_tot[g] += n_ab[r]
        no_tot[g] += n_no[r]
    for r in no_runs:
        g = "A" if no_tot["A"] <= no_tot["B"] else "B"
        where[r] = g
        no_tot[g] += n_no[r]
    if min(ab_tot.values()) == 0 or min(no_tot.values()) == 0:
        raise ValueError(f"cannot give both run groups both classes: abnormal {ab_tot}, normal {no_tot}")
    return np.array([where[r] == "A" for r in groups])


def make_recoverer():
    """g: controller features -> sound features. A small random forest (non-linear, light)."""
    return RandomForestRegressor(n_estimators=60, max_depth=6, min_samples_leaf=10, n_jobs=-1, random_state=SEED)


def recoverability(Xc_fit, Xs_fit, Xc_eval, Xs_eval):
    """r_i = 1 - err_i / V on the evaluation windows.
    err_i = mean over sound features of the squared error of g(c_i) (features are standardised, so V = 1 per feature
    when computed with the evaluation-group variance). r near 1: the controller recovers the sound content."""
    g = make_recoverer().fit(Xc_fit, Xs_fit)
    pred = g.predict(Xc_eval)
    var = Xs_eval.var(axis=0)
    var = np.where(var < 1e-12, 1.0, var)
    err = ((Xs_eval - pred) ** 2 / var).mean(axis=1)
    return 1.0 - err


def _logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def diagnostic_benefit(Xc_fit, Xcs_fit, y_fit, Xc_eval, Xcs_eval, y_eval):
    """d_i = loss(controller-only) - loss(controller+sound) on the evaluation windows. Positive: sound helps."""
    hc = fit_lr(Xc_fit, y_fit)
    hcs = fit_lr(Xcs_fit, y_fit)
    return _logloss(y_eval, hc.predict_proba(Xc_eval)[:, 1]) - _logloss(y_eval, hcs.predict_proba(Xcs_eval)[:, 1])


def crossfit_r_and_d(Xc, Xs, y, groups, seed=SEED):
    """r_i and d_i for every TRAIN window: the training runs are split in two groups (whole runs), each quantity of
    group B comes from models fitted on group A and the other way round. Returns (r, d)."""
    is_a = split_runs_in_two(y, groups, seed)
    Xcs = np.hstack([Xc, Xs])
    r = np.zeros(len(y))
    d = np.zeros(len(y))
    for fit_m, ev_m in ((is_a, ~is_a), (~is_a, is_a)):
        if len(set(y[fit_m])) < 2:
            raise ValueError("a run group has only one class: cannot fit the diagnostic classifiers")
        r[ev_m] = recoverability(Xc[fit_m], Xs[fit_m], Xc[ev_m], Xs[ev_m])
        d[ev_m] = diagnostic_benefit(Xc[fit_m], Xcs[fit_m], y[fit_m], Xc[ev_m], Xcs[ev_m], y[ev_m])
    return r, d


def transfer_weights(r, d, mode="both"):
    """Mean-normalised weights (mean = 1) so that the total transfer matches uniform distillation.
    both:  max(d,0) * (1 - clip(r,0,1))     only_r: 1 - clip(r,0,1)     only_d: max(d,0)     uniform: 1"""
    if mode == "uniform":
        w = np.ones(len(r))
    elif mode == "both":
        w = np.maximum(d, 0) * (1 - np.clip(r, 0, 1))
    elif mode == "only_r":
        w = 1 - np.clip(r, 0, 1)
    elif mode == "only_d":
        w = np.maximum(d, 0)
    else:
        raise ValueError(mode)
    m = w.mean()
    return np.ones(len(r)) if m < 1e-12 else w / m


def paired_bootstrap_diff(df, col_a, col_b, metric_fn, n_boot=500, seed=0, run_col="run", y_col="y"):
    """95% interval of metric(col_a) - metric(col_b) when whole RUNS are resampled (same runs for both models).
    Returns (mean_diff, low, high, share_of_resamples_with_a_better_than_b)."""
    rng = np.random.default_rng(seed)
    groups = {r: d for r, d in df.groupby(run_col)}
    runs = np.array(list(groups))
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(runs, size=len(runs), replace=True)
        cat = [groups[r] for r in pick]
        y = np.concatenate([c[y_col].to_numpy() for c in cat])
        a = metric_fn(y, np.concatenate([c[col_a].to_numpy() for c in cat]))
        b = metric_fn(y, np.concatenate([c[col_b].to_numpy() for c in cat]))
        if not (np.isnan(a) or np.isnan(b)):
            diffs.append(a - b)
    if len(diffs) < 10:
        return float("nan"), float("nan"), float("nan"), float("nan")
    diffs = np.array(diffs)
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float((diffs > 0).mean())
