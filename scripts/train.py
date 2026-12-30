"""Train ChainGuard or a trained baseline on TrueFake trajectories (notebook 07).

Usage: python scripts/train.py --config configs/train/chainguard_dev.yaml [--seed 0] [--set key=value ...]
Output: <out_root>/<run_id>/ with run_meta.json, metrics.jsonl, last.pt (resume point), final.pt (end of training,
used for testing: D22) and best.pt (best mean validation AUC; kept for reference only).
Resumable: re-running the same command continues from last.pt (model, optimiser, scheduler, step, epoch).
Only trainable weights (LoRA, CTT, heads) are saved; the frozen CLIP backbone is re-loaded from its source.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chainguard.datasets.torch_data import EpochSampler, FixedValDataset, TrajectoryDataset, collate  # noqa: E402
from chainguard.datasets.trajectories import TrajConfig  # noqa: E402
from chainguard.datasets.truefake import TRAIN_CATEGORIES, forwardchain_members, load_items  # noqa: E402
from chainguard.eval.metrics import auc  # noqa: E402
from chainguard.models.chainguard import ChainGuard, ChainGuardConfig  # noqa: E402
from chainguard.models.losses import chainguard_loss  # noqa: E402
from chainguard.simulator.profiles import DEFAULT_DEVICES, MEASURED_DEVICES, SimulatorConfig, load_platforms  # noqa: E402
from chainguard.utils.config import load_config  # noqa: E402
from chainguard.utils.runlog import RunLog  # noqa: E402
from chainguard.utils.seed import set_seed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def parse_set(pairs):
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        d = out
        *path, last = k.split(".")
        for q in path:
            d = d.setdefault(q, {})
        d[last] = yaml.safe_load(v)
    return out


def trainable_state(model) -> dict:
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v for k, v in model.state_dict().items() if k in keep or not k.startswith("vision.")}


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype) -> dict:
    model.eval()
    S, Y, H, Hp, Sh, Shp = [], [], [], [], [], []
    for b in loader:
        x = b["pixels"].to(device, non_blocking=True).float() / 255.0
        with torch.autocast("cuda", dtype=amp_dtype, enabled=device.startswith("cuda")):
            o = model(x)
        S.append(o["logit"].float().cpu()); Y.append(b["label"]); H.append(b["hop"]); Sh.append(b["shot"])
        if "hop_probs" in o:
            Hp.append(ChainGuard.expected_hop(o["hop_probs"].float()).cpu())
            Shp.append(torch.sigmoid(o["shot_logit"].float()).cpu())
    s, y, h = torch.cat(S).numpy(), torch.cat(Y).numpy(), torch.cat(H).numpy()
    res = {}
    for k in np.unique(h):
        m = h == k
        res[f"auc_h{k}"] = auc(y[m], s[m])
        res[f"tpr_h{k}"] = float((s[m][y[m] == 1] > 0).mean())
        res[f"fpr_h{k}"] = float((s[m][y[m] == 0] > 0).mean())
    res["auc_mean"] = float(np.mean([res[f"auc_h{k}"] for k in np.unique(h)]))
    if Hp:
        hp = torch.cat(Hp).numpy(); res["hop_mae"] = float(np.abs(hp - h).mean())
        sh, shp = torch.cat(Sh).numpy(), torch.cat(Shp).numpy(); res["shot_acc"] = float(((shp > 0.5) == sh).mean())
    model.train()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    over = parse_set(a.set)
    if a.seed is not None:
        over["seed"] = a.seed
    C = load_config(a.config, over)
    seed = int(C.get("seed", 0))
    run_id = C["run_id"].format(seed=seed)
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    want = C.get("amp", "auto")                     # bf16 on A100/L4; fp16 + loss scaling on T4 (no fast bf16)
    if want == "auto":
        want = "bf16" if (device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)) else "fp16"
    amp_dtype = torch.bfloat16 if want == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and amp_dtype == torch.float16))
    print("mixed precision:", want if device == "cuda" else "off (cpu)", flush=True)

    # ---- data
    D = C["data"]
    excl = forwardchain_members(D["forwardchain_manifest"]) if D.get("forwardchain_manifest") else set()
    cats = D.get("categories", TRAIN_CATEGORIES)
    tr_items = load_items(D["truefake"], cats, "train", D.get("val_fraction", 0.1), excl, D.get("max_per_category"))
    va_items = load_items(D["truefake"], cats, "val", D.get("val_fraction", 0.1), excl, D.get("max_val_per_category"))
    sim = SimulatorConfig(platforms=load_platforms(ROOT / "configs/platforms"),
                          devices=list(MEASURED_DEVICES) + list(DEFAULT_DEVICES),
                          ios_save_prob=C.get("sim", {}).get("ios_save_prob", 0.25))
    tc = TrajConfig(**C.get("traj", {}))
    print(f"train items {len(tr_items)}, val items {len(va_items)}, excluded ForwardChain sources {len(excl)}", flush=True)

    O = C["optim"]
    epochs, bt = int(O["epochs"]), int(O["batch_trajs"])
    steps_per_epoch = len(tr_items) // bt
    total = epochs * steps_per_epoch

    # ---- model
    mcfg = ChainGuardConfig(**C.get("model", {}))
    model = ChainGuard(mcfg).to(device)
    pc = model.param_counts()
    print("params:", pc, flush=True)
    lora = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("vision.")]
    heads = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("vision.")]
    opt = torch.optim.AdamW([{"params": lora, "lr": O["lr_lora"]}, {"params": heads, "lr": O["lr_head"]}],
                            weight_decay=O.get("weight_decay", 0.01))
    warm = int(O.get("warmup_frac", 0.05) * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))

    out_root = Path(C["out_root"])
    rd = out_root / run_id
    start_step, best = 0, -1.0
    if (rd / "last.pt").exists():
        ck = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_step, best = ck["step"], ck.get("best", -1.0)
        print(f"resumed from step {start_step}", flush=True)
    log = RunLog(run_id, out_root, {**C, "seed": seed, "params": pc}) if start_step == 0 else None
    def log_metrics(m, step):
        with open(rd / "metrics.jsonl", "a", encoding="utf-8") as f:
            import json; f.write(json.dumps({"step": step, **m}) + "\n")

    nw = int(C.get("workers", 8))
    start_epoch = start_step // max(1, steps_per_epoch)
    ds = TrajectoryDataset(D["truefake"], tr_items, tc, sim, seed)
    skip = start_step - start_epoch * steps_per_epoch           # batches of the current epoch already done
    sampler = EpochSampler(len(tr_items), seed, start_epoch=start_epoch, epochs=epochs - start_epoch, skip=skip * bt)
    dl = torch.utils.data.DataLoader(ds, batch_size=bt, sampler=sampler, num_workers=nw, collate_fn=collate,
                                     pin_memory=True, drop_last=True, persistent_workers=nw > 0, prefetch_factor=4 if nw else None)
    vl = torch.utils.data.DataLoader(FixedValDataset(D["truefake"], va_items, tc, sim), batch_size=max(1, bt // 2),
                                     num_workers=nw, collate_fn=collate, pin_memory=True)
    L = C.get("loss", {})
    step, t0 = start_step, time.time()
    model.train()
    for b in dl:
        if step >= total:
            break
        x = b["pixels"].to(device, non_blocking=True).float() / 255.0
        with torch.autocast("cuda", dtype=amp_dtype, enabled=device.startswith("cuda")):
            o = model(x)
        o = {k: v.float() for k, v in o.items()}
        loss, parts = chainguard_loss(o, b["label"].to(device), b["hop"].to(device), b["shot"].to(device),
                                      b["traj"].to(device), alpha=L.get("alpha", 0.5) if mcfg.use_hop_head else 0.0,
                                      beta=L.get("beta", 0.5))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(lora + heads, 1.0)
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        if step % int(C.get("log_every", 50)) == 0:
            rate = (step - start_step) * bt / (time.time() - t0)
            print(f"step {step}/{total} loss {loss.item():.4f} {parts} lr {sched.get_last_lr()[0]:.2e} {rate:.1f} traj/s", flush=True)
            log_metrics({"train_loss": loss.item(), **{f"train_{k}": v for k, v in parts.items()}}, step)
        if step % int(C.get("eval_every", steps_per_epoch)) == 0 or step == total:
            res = evaluate(model, vl, device, amp_dtype)
            print(f"[val step {step}] " + " ".join(f"{k}={v:.3f}" for k, v in res.items()), flush=True)
            log_metrics({f"val_{k}": v for k, v in res.items()}, step)
            if res["auc_mean"] > best:
                best = res["auc_mean"]
                torch.save({"model": trainable_state(model), "config": C, "step": step, "val": res}, rd / "best.pt")
        if step % int(C.get("ckpt_every", 500)) == 0 or step == total:
            torch.save({"model": trainable_state(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "best": best, "config": C}, rd / "last.pt")
    if step >= total:                                     # the checkpoint every method is tested with (D22)
        torch.save({"model": trainable_state(model), "config": C, "step": step}, rd / "final.pt")
    print(f"done: step {step}, best val auc_mean {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
