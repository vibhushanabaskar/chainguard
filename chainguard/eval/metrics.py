"""Detection metrics per hop (CLAUDE.md: AUC, balanced accuracy, TPR on fakes, FPR on real photos at a threshold
fixed beforehand, forwarding half-life, bootstrap 95% CI). Labels: 1 = fake, 0 = real. Scores: higher = fake."""
from __future__ import annotations

import numpy as np
import pandas as pd


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC by the rank-sum (Mann-Whitney) formula, ties given their average rank."""
    y, s = np.asarray(y), np.asarray(s, float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - (cnt - 1) / 2.0           # average 1-based rank of each distinct value
    r1 = avg[inv][y == 1].sum()
    return float((r1 - n1 * (n1 + 1) / 2) / (n1 * n0))


def at_threshold(y, s, thr: float) -> dict:
    y, s = np.asarray(y), np.asarray(s, float)
    pred = s > thr
    tpr = float(pred[y == 1].mean()) if (y == 1).any() else np.nan
    fpr = float(pred[y == 0].mean()) if (y == 0).any() else np.nan
    return {"tpr": tpr, "fpr": fpr, "bacc": (tpr + 1 - fpr) / 2}


def summarize(y, s, thr: float, n_boot: int = 1000, seed: int = 0) -> dict:
    """Point values plus percentile-bootstrap 95% CIs (resampling images within each class)."""
    y, s = np.asarray(y), np.asarray(s, float)
    out = {"n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()), "auc": auc(y, s), **at_threshold(y, s, thr)}
    if n_boot:
        rng = np.random.default_rng(seed)
        ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
        bs = {"auc": [], "bacc": [], "tpr": [], "fpr": []}
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])
            bs["auc"].append(auc(y[idx], s[idx]))
            for k, v in at_threshold(y[idx], s[idx], thr).items():
                bs[k].append(v)
        for k, v in bs.items():
            out[f"{k}_lo"], out[f"{k}_hi"] = np.nanpercentile(v, [2.5, 97.5])
    return out


def half_life(per_hop: pd.DataFrame, col: str = "auc", level: float = 0.75) -> float:
    """Forwarding half-life: first hop whose AUC falls below `level` (NaN if it never does; 0 if already at hop 0)."""
    below = per_hop.sort_values("hop")
    below = below[below[col] < level]
    return float(below["hop"].iloc[0]) if len(below) else np.nan
