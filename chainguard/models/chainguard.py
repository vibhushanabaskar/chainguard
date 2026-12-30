"""ChainGuard: hop-aware AI-image detector (CLAUDE.md Method; decisions D12, D18).

  x (224x224 crop, aligned to the stored image's 8x8 JPEG grid)
    -> CLIP ViT-B/16 (frozen) + LoRA r8 on q/v           -> f (pooled image feature, 768)
    -> Compression-Trace Tokens (CTT): fixed 8x8 block DCT of the luminance -> per-frequency coefficient
       histograms -> small MLP -> T tokens (T x d_tok)                       (~0.27M parameters)
  hop head   [f, CTT] -> MLP -> CORAL cumulative logits z_j = P(k >= j), j = 1..K  + screenshot logit
  FiLM       [p(k), p(screenshot), CTT] -> (gamma, beta); h = LN(f) * (1 + gamma) + beta   (zero-init: identity)
  real/fake  h -> MLP -> logit (higher = fake)

The DCT and the histogram have no weights. Binning uses linear interpolation between neighbouring integer bins
(scatter-add), so the cost is O(blocks x 64), not O(blocks x 64 x bins); no gradient flows into the pixels
(none is needed: the branch is only trained above the histogram).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711])


def dct_basis(n: int = 8) -> torch.Tensor:
    """Orthonormal 2-D DCT-II basis as conv filters [n*n, 1, n, n] (the transform JPEG quantizes)."""
    k = torch.arange(n, dtype=torch.float64)
    c = torch.cos(math.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))       # [u, x]
    c[0] *= 1 / math.sqrt(2)
    c *= math.sqrt(2 / n)
    basis = torch.einsum("ux,vy->uvxy", c, c).reshape(n * n, 1, n, n)
    return basis.float()


class CompressionTraceTokens(nn.Module):
    """Block-DCT coefficient histograms -> T tokens. Input: raw RGB in [0, 1], [B, 3, H, W], H and W multiples of 8."""

    def __init__(self, n_tokens: int = 2, d_tok: int = 192, value_range: int = 32, d_bin: int = 16, d_hidden: int = 192):
        super().__init__()
        self.register_buffer("basis", dct_basis(8), persistent=False)
        self.R = value_range
        self.nb = 2 * value_range + 1 + 2                    # integer bins -R..R plus two overflow bins
        self.n_tokens, self.d_tok = n_tokens, d_tok
        self.bin_proj = nn.Linear(self.nb, d_bin)             # shared across the 64 frequencies
        self.freq_emb = nn.Parameter(torch.zeros(64, d_bin))
        self.mlp = nn.Sequential(nn.Linear(64 * d_bin, d_hidden), nn.GELU(), nn.Linear(d_hidden, n_tokens * d_tok))
        self.norm = nn.LayerNorm(d_tok)

    @torch.no_grad()
    def histograms(self, rgb01: torch.Tensor) -> torch.Tensor:
        """[B, 64, nb] normalised histograms of the orthonormal DCT coefficients of (Y - 128), Y in 0..255."""
        rgb01 = rgb01.float()
        y = (0.299 * rgb01[:, 0] + 0.587 * rgb01[:, 1] + 0.114 * rgb01[:, 2]) * 255.0 - 128.0
        with torch.autocast(device_type=y.device.type, enabled=False):           # exact float32 DCT under AMP
            coef = F.conv2d(y[:, None], self.basis.float(), stride=8)            # [B, 64, H/8, W/8]
        B = coef.shape[0]
        v = coef.flatten(2)                                                       # [B, 64, N]
        n_blocks = v.shape[-1]
        lo = v.floor().clamp(-self.R - 1, self.R)                                 # left integer neighbour
        w_hi = (v - lo).clamp(0, 1)
        idx_lo = (lo + self.R + 1).long()                                         # -R-1 -> 0 (underflow bin)
        idx_lo = torch.where(v < -self.R, torch.zeros_like(idx_lo), idx_lo)
        idx_hi = torch.where(v > self.R, torch.full_like(idx_lo, self.nb - 1), (idx_lo + 1).clamp(max=self.nb - 1))
        idx_lo = torch.where(v > self.R, torch.full_like(idx_lo, self.nb - 1), idx_lo)
        w_hi = torch.where((v < -self.R) | (v > self.R), torch.zeros_like(w_hi), w_hi)
        h = torch.zeros(B, 64, self.nb, device=v.device, dtype=v.dtype)
        h.scatter_add_(2, idx_lo, 1 - w_hi)
        h.scatter_add_(2, idx_hi, w_hi)
        return h / n_blocks

    def forward(self, rgb01: torch.Tensor) -> torch.Tensor:
        h = self.histograms(rgb01)
        h = torch.sqrt(h + 1e-8)                               # variance-stabilised (Hellinger) histogram
        z = F.gelu(self.bin_proj(h)) + self.freq_emb           # [B, 64, d_bin]
        t = self.mlp(z.flatten(1)).view(-1, self.n_tokens, self.d_tok)
        return self.norm(t)                                    # [B, T, d_tok]


def coral_probs(z: torch.Tensor) -> torch.Tensor:
    """CORAL cumulative logits [B, K] (z_j for P(k >= j), j = 1..K) -> distribution over k = 0..K, [B, K+1]."""
    c = torch.sigmoid(z)
    ones, zeros = torch.ones_like(c[:, :1]), torch.zeros_like(c[:, :1])
    cum = torch.cat([ones, c, zeros], 1)                       # P(k >= 0) = 1, ..., P(k >= K+1) = 0
    p = (cum[:, :-1] - cum[:, 1:]).clamp_min(0)
    return p / p.sum(1, keepdim=True).clamp_min(1e-8)


@dataclass
class ChainGuardConfig:
    backbone: str = "openai/clip-vit-base-patch16"
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = ("q_proj", "v_proj")
    max_hops: int = 10
    use_ctt: bool = True
    ctt_tokens: int = 2
    ctt_dim: int = 192
    ctt_to_film: bool = True          # ablation: CTT feeds the hop head only
    use_film: bool = True             # ablation: plain classifier on f
    use_hop_head: bool = True         # ablation (baseline 8): classification loss only, no hop head
    d_head: int = 256
    dropout: float = 0.1


class ChainGuard(nn.Module):
    def __init__(self, cfg: ChainGuardConfig = ChainGuardConfig(), vision_model: nn.Module | None = None):
        """vision_model: a transformers CLIPVisionModel (tests pass a tiny random one); otherwise cfg.backbone is loaded."""
        super().__init__()
        self.cfg = cfg
        if vision_model is None:
            from transformers import CLIPVisionConfig, CLIPVisionModel
            if cfg.backbone == "tiny-random":            # laptop smoke tests only
                vision_model = CLIPVisionModel(CLIPVisionConfig(hidden_size=64, intermediate_size=128,
                                               num_hidden_layers=2, num_attention_heads=2, image_size=224, patch_size=16))
            else:
                vision_model = CLIPVisionModel.from_pretrained(cfg.backbone)
        for p in vision_model.parameters():
            p.requires_grad_(False)
        if cfg.lora_r:
            from peft import LoraConfig, get_peft_model
            vision_model = get_peft_model(vision_model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                          lora_dropout=cfg.lora_dropout, target_modules=list(cfg.lora_targets)))
        self.vision = vision_model
        d = self.vision.config.hidden_size
        self.d = d
        self.register_buffer("mean", CLIP_MEAN.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", CLIP_STD.view(1, 3, 1, 1), persistent=False)

        d_ctt = cfg.ctt_tokens * cfg.ctt_dim if cfg.use_ctt else 0
        self.ctt = CompressionTraceTokens(cfg.ctt_tokens, cfg.ctt_dim) if cfg.use_ctt else None
        K = cfg.max_hops
        if cfg.use_hop_head:
            self.hop_trunk = nn.Sequential(nn.Linear(d + d_ctt, cfg.d_head), nn.GELU(), nn.Dropout(cfg.dropout))
            self.coral_w = nn.Linear(cfg.d_head, 1, bias=False)
            self.coral_b = nn.Parameter(torch.linspace(1.0, -1.0, K))   # ordered start (rank-consistent)
            self.shot = nn.Linear(cfg.d_head, 1)
        self.use_film = cfg.use_film and cfg.use_hop_head
        if self.use_film:
            d_in = (K + 1) + 1 + (d_ctt if cfg.ctt_to_film else 0)
            self.film = nn.Sequential(nn.Linear(d_in, cfg.d_head), nn.GELU(), nn.Linear(cfg.d_head, 2 * d))
            nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)
        self.norm = nn.LayerNorm(d)
        self.cls = nn.Sequential(nn.Linear(d, cfg.d_head), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.d_head, 1))

    def forward(self, rgb01: torch.Tensor) -> dict:
        """rgb01: [B, 3, 224, 224] in [0, 1] (CLIP normalisation is applied here, CTT reads raw pixels)."""
        x = (rgb01 - self.mean) / self.std
        f = self.vision(pixel_values=x).pooler_output                   # [B, d]
        out = {"feat": f}
        parts = [f]
        t = None
        if self.ctt is not None:
            t = self.ctt(rgb01).flatten(1)
            parts.append(t)
        h = self.norm(f)
        if self.cfg.use_hop_head:
            g = self.hop_trunk(torch.cat(parts, 1))
            z = self.coral_w(g) + self.coral_b                           # [B, K]
            s = self.shot(g).squeeze(1)
            p = coral_probs(z)
            out.update(hop_logits=z, shot_logit=s, hop_probs=p)
            if self.use_film:
                film_in = [p, torch.sigmoid(s)[:, None]] + ([t] if (t is not None and self.cfg.ctt_to_film) else [])
                gamma, beta = self.film(torch.cat(film_in, 1)).chunk(2, dim=1)
                h = h * (1 + gamma) + beta
        out["logit"] = self.cls(h).squeeze(1)
        return out

    @staticmethod
    def expected_hop(hop_probs: torch.Tensor) -> torch.Tensor:
        return (hop_probs * torch.arange(hop_probs.shape[1], device=hop_probs.device)).sum(1)

    def param_counts(self) -> dict:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        ctt = sum(p.numel() for p in self.ctt.parameters()) if self.ctt is not None else 0
        return {"total": total, "trainable": trainable, "ctt": ctt}
