"""ChainGuard model, CTT branch and losses (tiny random CLIP, no download)."""
import io

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from chainguard.models.chainguard import (ChainGuard, ChainGuardConfig, CompressionTraceTokens,  # noqa: E402
                                          coral_probs, dct_basis)
from chainguard.models.losses import bernoulli_kl, chainguard_loss, coral_loss, consistency_loss  # noqa: E402


def tiny_vision():
    from transformers import CLIPVisionConfig, CLIPVisionModel
    torch.manual_seed(0)
    return CLIPVisionModel(CLIPVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                            num_attention_heads=2, image_size=224, patch_size=16))


def textured(seed=0, size=224):
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 256, (14, 14, 3), dtype=np.uint8)).resize((size, size), Image.BICUBIC)
    a = np.asarray(small, float) + rng.normal(0, 25, (size, size, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def to01(img):
    return torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1)[None]


def test_dct_basis_orthonormal():
    B = dct_basis().reshape(64, 64)
    assert torch.allclose(B @ B.T, torch.eye(64), atol=1e-5)


def test_ctt_histogram_shows_jpeg_quantization_comb():
    """After one JPEG save at a known table, a mid-frequency coefficient of the decoded image clusters at
    multiples of its quantization step: the cue CTT is built on."""
    step = 6
    q = [step] * 64                                             # flat table: every frequency quantized by 6
    buf = io.BytesIO(); textured().convert("L").convert("RGB").save(buf, "JPEG", qtables=[q, q], subsampling=0)
    jpg = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    ctt = CompressionTraceTokens()
    hj, hr = ctt.histograms(to01(jpg))[0], ctt.histograms(to01(textured()))[0]
    R = ctt.R
    on_grid = [R + 1 + v for v in range(-R, R + 1) if v % step == 0]   # bin index of value v is v + R + 1
    f = 9                                                        # (u, v) = (1, 1)
    frac_j = hj[f, on_grid].sum() / hj[f, 1:-1].sum()
    frac_r = hr[f, on_grid].sum() / hr[f, 1:-1].sum()
    assert frac_j > 0.6 and frac_r < 0.3 and frac_j > 2.5 * frac_r   # mass sits on the comb after JPEG, not before
    assert torch.allclose(hj.sum(1), torch.ones(64), atol=1e-4)


def test_coral_probs_valid():
    z = torch.randn(5, 10)
    p = coral_probs(z)
    assert p.shape == (5, 11) and torch.allclose(p.sum(1), torch.ones(5)) and (p >= 0).all()


def test_forward_shapes_trainable_params_and_film_identity():
    m = ChainGuard(ChainGuardConfig(), vision_model=tiny_vision())
    x = torch.rand(3, 3, 224, 224)
    out = m(x)
    assert out["logit"].shape == (3,) and out["hop_logits"].shape == (3, 10) and out["hop_probs"].shape == (3, 11)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert any("lora_" in n for n in names)
    assert not any(n.startswith("vision.") and "lora_" not in n for n in names)   # backbone frozen
    pc = m.param_counts()
    assert 0 < pc["ctt"] < 400_000
    # FiLM starts as identity: same logit as a model without FiLM sharing the classifier weights
    m.eval()
    with torch.no_grad():
        a = m(x)["logit"]
        m.use_film = False
        b = m(x)["logit"]
    assert torch.allclose(a, b, atol=1e-6)


def test_ablation_configs_run():
    for cfg in [ChainGuardConfig(use_ctt=False), ChainGuardConfig(ctt_to_film=False),
                ChainGuardConfig(use_film=False), ChainGuardConfig(use_hop_head=False, use_film=False)]:
        out = ChainGuard(cfg, vision_model=tiny_vision())(torch.rand(2, 3, 224, 224))
        assert out["logit"].shape == (2,)


def test_losses_and_backward():
    m = ChainGuard(ChainGuardConfig(), vision_model=tiny_vision())
    x = torch.rand(6, 3, 224, 224)
    y = torch.tensor([0, 0, 0, 1, 1, 1]); hop = torch.tensor([0, 2, 5, 0, 1, 7]); shot = torch.tensor([0, 0, 1, 0, 0, 1])
    traj = torch.tensor([0, 0, 0, 1, 1, 1])
    loss, parts = chainguard_loss(m(x), y, hop, shot, traj)
    loss.backward()
    assert set(parts) == {"cls", "hop", "cons"} and np.isfinite(loss.item())
    lora_grads = [p.grad for n, p in m.named_parameters() if "lora_B" in n]
    assert lora_grads and all(g is not None for g in lora_grads)


def test_consistency_teacher_is_less_degraded_and_detached():
    f = torch.randn(4, 8, requires_grad=True); logit = torch.randn(4, requires_grad=True)
    out = {"feat": f, "logit": logit}
    l = consistency_loss(out, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 3, 2, 5]))
    l.backward()
    assert f.grad[0].abs().sum() == 0 and f.grad[2].abs().sum() == 0     # teachers (lower hop) get no gradient
    assert f.grad[1].abs().sum() > 0 and f.grad[3].abs().sum() > 0
    same = consistency_loss({"feat": torch.ones(2, 8), "logit": torch.zeros(2)}, torch.tensor([0, 0]), torch.tensor([0, 1]))
    assert same.abs() < 1e-5


def test_coral_loss_and_kl():
    z = torch.tensor([[10., 10., -10.] + [-10.] * 7])            # predicts k = 2
    assert coral_loss(z, torch.tensor([2])) < 1e-3
    assert coral_loss(z, torch.tensor([8])) > 1.0
    assert bernoulli_kl(torch.tensor([0.3]), torch.logit(torch.tensor([0.3]))).abs() < 1e-5


def test_forward_and_backward_under_autocast():
    """Regression: under AMP the DCT conv returned half precision and the histogram scatter failed (notebook 07)."""
    m = ChainGuard(ChainGuardConfig(), vision_model=tiny_vision())
    x = torch.rand(2, 3, 224, 224)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(x)
    h = m.ctt.histograms(x)
    assert h.dtype == torch.float32 and torch.allclose(h.sum(-1), torch.ones(2, 64), atol=1e-4)
    out["logit"].float().sum().backward()


def test_train_ablation_yaml_configs_build_and_predict(tmp_path):
    """Every training config under configs/train builds a model; the eval wrapper returns hop extras when present."""
    from pathlib import Path
    from chainguard.models.baselines import TrainedChainGuard
    from chainguard.utils.config import load_config
    root = Path(__file__).resolve().parents[1] / "configs/train"
    ids = set()
    for name in ["chainguard_full", "ablation_noctt", "ablation_beta0", "ablation_nohop", "baseline_calib_cls"]:
        C = load_config(root / f"{name}.yaml")
        ids.add(C["run_id"])
        cfg = ChainGuardConfig(**{**C["model"], "backbone": "tiny-random"})
        m = ChainGuard(cfg, vision_model=tiny_vision())
        ck = tmp_path / f"{name}.pt"
        torch.save({"model": m.state_dict(), "config": {"model": {**C["model"], "backbone": "tiny-random"}}}, ck)
        w = TrainedChainGuard(str(ck), name)
        logit, ex = w.predict(torch.rand(2, 3, 224, 224))
        assert logit.shape == (2,)
        assert (set(ex) == {"hop_pred", "shot_prob"}) == cfg.use_hop_head
        if ex:
            assert ((ex["hop_pred"] >= 0) & (ex["hop_pred"] <= 10)).all()
    assert len(ids) == 5                                  # distinct run ids, no run overwrites another
