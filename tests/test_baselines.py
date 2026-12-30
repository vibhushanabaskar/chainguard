"""Baseline detector wrappers and detection metrics (no pretrained weights needed)."""
import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from chainguard.eval.metrics import at_threshold, auc, half_life, summarize  # noqa: E402
from chainguard.models.baselines import NPR, TrueFakeR50, _ScoresLayer, center_crop  # noqa: E402


def test_auc_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300); s = rng.normal(size=300) + y * 0.8
    s[:20] = np.round(s[:20])                                   # some ties
    assert abs(auc(y, s) - sk.roc_auc_score(y, s)) < 1e-9


def test_threshold_metrics_and_ci():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1]); s = np.array([-2, -1, 0.5, -3, 2, 1, -0.5, 3])
    m = at_threshold(y, s, 0.0)
    assert m["tpr"] == 0.75 and m["fpr"] == 0.25 and m["bacc"] == 0.75
    r = summarize(y, s, 0.0, n_boot=200)
    assert r["auc_lo"] <= r["auc"] <= r["auc_hi"]


def test_half_life():
    import pandas as pd
    d = pd.DataFrame({"hop": [0, 1, 2, 3], "auc": [0.95, 0.8, 0.7, 0.6]})
    assert half_life(d) == 2
    assert np.isnan(half_life(d.assign(auc=0.9)))


def test_center_crop_matches_torchvision():
    tvf = pytest.importorskip("torchvision.transforms.functional")
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (301, 457, 3), dtype=np.uint8))
    for h, w in [(224, 224), (300, 456), (400, 500)]:
        assert np.array_equal(np.asarray(center_crop(im, h, w)), np.asarray(tvf.center_crop(im, [h, w])))


def _reference_scores(layer, x):
    """The TrueFake repo's ScoresLayer.forward, verbatim in structure ([B, C, 1, 1] layout)."""
    b = x.size(0)
    out = x.view(b, layer.input_dim, 1, 1)
    centers = layer.centers[None, :, :, None, None]
    diff = out.unsqueeze(1) - centers
    sign = torch.sign(torch.sum(diff, dim=2))
    sq = torch.sum(diff ** 2, dim=2)
    ls = torch.nn.functional.relu(layer.logsigmas)
    part1 = (sign * sq) / (2 * torch.exp(2 * ls)).view(1, -1, 1, 1)
    part2 = (layer.input_dim * ls).view(1, -1, 1, 1)
    return (part1 + part2).sum(dim=(1, 2, 3))


def test_scores_layer_equals_reference():
    torch.manual_seed(0)
    L = _ScoresLayer(128, 3)
    with torch.no_grad():
        L.centers.normal_(); L.logsigmas.uniform_(-1, 1)
    x = torch.randn(5, 128)
    assert torch.allclose(L(x), _reference_scores(L, x), atol=1e-4)


def test_npr_and_truefake_shapes_and_weight_roundtrip(tmp_path):
    im = Image.fromarray(np.random.default_rng(1).integers(0, 255, (97, 131, 3), dtype=np.uint8))
    for cls, key in [(NPR, "weights"), (TrueFakeR50, "weights")]:
        m = cls().eval()
        x = cls.preprocess(im)[None]
        if cls is NPR:
            assert x.shape[-2] % 2 == 0 and x.shape[-1] % 2 == 0
        with torch.no_grad():
            y = m(x)
        assert y.shape == (1,)
        p = tmp_path / f"{cls.__name__}.pt"; torch.save(m.state_dict(), p)
        m2 = cls(**{key: str(p)}).eval()
        with torch.no_grad():
            assert torch.allclose(m2(x), y)
