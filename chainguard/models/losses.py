"""ChainGuard loss (CLAUDE.md Method, D12).

  L = L_cls + alpha * L_hop + beta * L_cons
  L_cls  = BCE(logit, y)                                                  y = 1 fake
  L_hop  = mean_j BCE(z_j, [k >= j])  (CORAL, Cao et al. 2020)  + BCE(shot_logit, screenshot_so_far)
  L_cons = over ordered pairs (a, b) of copies of the same trajectory with k_a < k_b:
           (1 - cos(f_b, sg(f_a))) + KL( sg(q_a) || q_b ),  q = Bernoulli(sigmoid(logit))
           the less-degraded copy is the teacher; sg = stop-gradient.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def coral_loss(z: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    K = z.shape[1]
    target = (k[:, None] >= torch.arange(1, K + 1, device=z.device)[None]).float()
    return F.binary_cross_entropy_with_logits(z, target)


def bernoulli_kl(p_teacher: torch.Tensor, logit_student: torch.Tensor) -> torch.Tensor:
    """KL(Bern(p) || Bern(sigmoid(l))), p given (no gradient), elementwise."""
    p = p_teacher.clamp(1e-6, 1 - 1e-6)
    logq1, logq0 = F.logsigmoid(logit_student), F.logsigmoid(-logit_student)
    return p * (torch.log(p) - logq1) + (1 - p) * (torch.log(1 - p) - logq0)


def consistency_loss(out: dict, traj: torch.Tensor, hop: torch.Tensor) -> torch.Tensor:
    """All ordered pairs within each trajectory id (copies sorted by hop; ties skipped)."""
    f, logit = out["feat"], out["logit"]
    same = traj[:, None] == traj[None, :]
    lower = hop[:, None] < hop[None, :]                        # [a, b]: a is the teacher (fewer hops)
    a, b = torch.where(same & lower)
    if a.numel() == 0:
        return f.sum() * 0.0
    cos = 1 - F.cosine_similarity(f[b], f[a].detach(), dim=1)
    kl = bernoulli_kl(torch.sigmoid(logit[a]).detach(), logit[b])
    return (cos + kl).mean()


def chainguard_loss(out: dict, y: torch.Tensor, hop: torch.Tensor, shot: torch.Tensor, traj: torch.Tensor,
                    alpha: float = 0.5, beta: float = 0.5) -> tuple[torch.Tensor, dict]:
    l_cls = F.binary_cross_entropy_with_logits(out["logit"], y.float())
    parts = {"cls": l_cls}
    loss = l_cls
    if "hop_logits" in out and alpha:
        l_hop = coral_loss(out["hop_logits"], hop) + F.binary_cross_entropy_with_logits(out["shot_logit"], shot.float())
        loss = loss + alpha * l_hop; parts["hop"] = l_hop
    if beta:
        l_c = consistency_loss(out, traj, hop)
        loss = loss + beta * l_c; parts["cons"] = l_c
    return loss, {k: float(v.detach()) for k, v in parts.items()}
