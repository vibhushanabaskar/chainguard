"""Hop-conditioned threshold: recovers TPR when scores drift down with the hop, using real calibration scores only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.hop_threshold import apply, fit_cells  # noqa: E402


def test_hct_tracks_score_drift():
    rng = np.random.default_rng(0)
    n = 3000
    hop = rng.integers(0, 11, n)
    cal = pd.DataFrame({"score": rng.normal(-0.5 * hop, 1.0), "hop_pred": hop + rng.normal(0, 0.3, n),
                        "shot_prob": rng.random(n)})
    cells = fit_cells(cal, fpr=0.05, min_n=40)
    t = [cells[(h, 0)]["thr"] for h in range(11)]
    assert t[0] > t[5] > t[10]                                   # threshold follows the drift
    assert all(c["n"] >= 40 for c in cells.values())
    # test: fakes drift the same way, +4 above reals
    hop_t = rng.integers(0, 11, 2000)
    fake = pd.DataFrame({"score": rng.normal(4 - 0.5 * hop_t, 1.0), "hop_pred": hop_t.astype(float), "shot_prob": 0.0})
    real = pd.DataFrame({"score": rng.normal(-0.5 * hop_t, 1.0), "hop_pred": hop_t.astype(float), "shot_prob": 0.0})
    fixed = float(np.quantile(cal[cal["hop_pred"] < 0.5]["score"], 0.95))
    deep = hop_t >= 8
    tpr_fixed = (fake["score"].values[deep] > fixed).mean()
    tpr_hct = (fake["score"].values[deep] > apply(fake, cells)[deep]).mean()
    fpr_hct = (real["score"].values > apply(real, cells)).mean()
    assert tpr_hct > tpr_fixed + 0.3
    assert fpr_hct < 0.08


def test_sparse_cells_borrow_neighbours():
    cal = pd.DataFrame({"score": np.r_[np.zeros(50), np.ones(5)], "hop_pred": np.r_[np.zeros(50), np.full(5, 10.0)],
                        "shot_prob": 0.0})
    cells = fit_cells(cal, fpr=0.05, min_n=40)
    assert cells[(10, 0)]["n"] >= 40 and cells[(10, 0)]["radius"] > 0
