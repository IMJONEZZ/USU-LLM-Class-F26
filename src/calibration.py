import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from src.config import DATASET_PATH, N_FOLDS
from src.train import time_folds

AUC_FLAT = 0.05  # a change in AUC smaller than this counts as flat
RATE_GAP = 0.10  # |mean predicted P(Yes) - observed Yes rate| above this is a gap


def auc(y, z):
    """Chance that a random Yes scores above a random No (ties count half)."""
    y = np.asarray(y, bool)
    n_yes, n_no = y.sum(), (~y).sum()
    ranks = rankdata(z)
    return (ranks[y].sum() - n_yes * (n_yes + 1) / 2) / (n_yes * n_no)


def log_loss(y, p):
    y, p = np.asarray(y, float), np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_fit(y, z):
    """Logistic regression of y on score z: returns (intercept, slope).

    Slope below 1 means overconfident scores. A perfectly separable sample would
    give an infinite slope, so both values are capped at +-20.
    """
    z = np.asarray(z, float)

    def loss(w):
        return log_loss(y, 1 / (1 + np.exp(-(w[0] + w[1] * z))))

    fit = minimize(loss, [0.0, 1.0], bounds=[(-20, 20)] * 2, method="L-BFGS-B")
    return fit.x


def summarize(y, z, const, n_boot=500):
    """The calibration checks for one set of out-of-fold scores."""
    y, z = np.asarray(y, bool), np.asarray(z, float)
    p = 1 / (1 + np.exp(-z))
    _, slope = calibration_fit(y, z)
    rng = np.random.default_rng(0)
    slopes = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):  # both classes needed to fit
            slopes.append(calibration_fit(y[i], z[i])[1])
    return {
        "auc": auc(y, z),
        "acc": float(((z > 0) == y).mean()),
        "slope": slope,
        "slope_ci": tuple(np.percentile(slopes, [2.5, 97.5])),
        "mean_p": float(p.mean()),
        "rate": float(y.mean()),
        "ll_model": log_loss(y, p),
        "ll_const": log_loss(y, const),
    }


def report(runs):
    """Print the four overfitting and calibration checks for each update count.

    runs: metrics dicts from train_on_gpu with fold, seed, max_steps and scores.
    Constant predictor: each fold's training Yes rate, known before validating.
    """
    folds = time_folds(DATASET_PATH, N_FOLDS)
    train_rate = [
        np.mean([c.strip() == "Yes" for c in tr["completion"]]) for tr, _ in folds
    ]
    summaries = {}
    for u in sorted({r["cfg"]["max_steps"] for r in runs}):
        rs = [r for r in runs if r["cfg"]["max_steps"] == u]
        zs, per_seed = [], []
        for seed in sorted({r["cfg"]["seed"] for r in rs}):
            got = {
                r["cfg"]["fold"]: r["scores"] for r in rs if r["cfg"]["seed"] == seed
            }
            if len(got) < N_FOLDS:  # a failed fold run: skip this seed
                continue
            y = np.concatenate([got[f]["true_yes"] for f in range(N_FOLDS)])
            z = np.concatenate(
                [
                    np.subtract(got[f]["yes_logit"], got[f]["no_logit"])
                    for f in range(N_FOLDS)
                ]
            )
            const = np.concatenate(
                [
                    np.full(len(got[f]["true_yes"]), train_rate[f])
                    for f in range(N_FOLDS)
                ]
            )
            zs.append(z)
            per_seed.append((auc(y, z), ((z > 0) == y).mean()))
        s = summarize(y, np.mean(zs, axis=0), const)  # average the seeds' scores
        s["train_loss"] = np.mean([r["train_loss_last"] for r in rs])
        s["val_loss"] = np.mean([r["eval_loss_end"] for r in rs])
        s["auc_seeds"] = np.array(per_seed)[:, 0]
        s["n_seeds"] = len(zs)
        summaries[u] = s
        print(
            f"U={u:2d} seeds={len(zs)} train_loss {s['train_loss']:.3f} val_loss {s['val_loss']:.3f} "
            f"AUC {s['auc_seeds'].mean():.3f}+-{s['auc_seeds'].std():.3f} acc {s['acc']:.2f} "
            f"slope {s['slope']:.2f} CI[{s['slope_ci'][0]:.2f},{s['slope_ci'][1]:.2f}] "
            f"mean_p {s['mean_p']:.2f} vs rate {s['rate']:.2f} "
            f"logloss {s['ll_model']:.3f} vs const {s['ll_const']:.3f}"
        )

    us = sorted(summaries)
    train = [summaries[u]["train_loss"] for u in us]
    val = [summaries[u]["val_loss"] for u in us]
    aucs = [summaries[u]["auc"] for u in us]
    print("\nCHECK 1 train loss falls, val loss rises, AUC flat:")
    print(
        f"  train loss falls with updates: {train[-1] < train[0]}  ({train[0]:.3f} -> {train[-1]:.3f})"
    )
    print(
        f"  val loss rises after its minimum (U={us[int(np.argmin(val))]}): {val[-1] > min(val)}"
    )
    print(f"  AUC range across U: {max(aucs) - min(aucs):.3f} (flat if < {AUC_FLAT})")
    for u in us:
        s = summaries[u]
        print(f"U={u}")
        print(f"  CHECK 2 slope clearly below 1 (CI upper < 1): {s['slope_ci'][1] < 1}")
        print(
            f"  CHECK 3 gap in mean p vs rate > {RATE_GAP}: {abs(s['mean_p'] - s['rate']) > RATE_GAP}"
        )
        print(
            f"  CHECK 4 worse than constant on log loss with AUC > 0.5: {s['ll_model'] > s['ll_const'] and s['auc'] > 0.5}"
        )
