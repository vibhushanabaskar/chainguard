# Experiment registry

One row per run. Run id format: `<model>_<trainset>_<variant>_s<seed>`.
Full outputs (checkpoints, per-image scores) live in `MyDrive/chainguard/results/<run_id>/`;
small metric CSVs and figures used in the paper are copied to `results/` in this repo.

| Run id | Date | Config | Seed | Commit | Hardware | Headline result | Notes |
|--------|------|--------|------|--------|----------|-----------------|-------|
| dev_chainguard_s0 | 2026-12-30 | configs/train/chainguard_dev.yaml | 0 | 082f9d1 | Colab T4 | TrueFake val mean AUC 0.999 (saturated); 20 FC test images, AUC 0.81-1.00 | smoke test only, 64 imgs/category |
| chainguard_truefake_beta0.5_s0 | 2026-12-30 | configs/train/chainguard_full.yaml | 0 | cd2afca | Colab A100 80GB | ForwardChain AUC ≥ 0.99 real hops 0-5, ≥ 0.97 simulated to hop 10; half-life never reached; FPR 0.06-0.15 | Drive results/main/chainguard_truefake_beta0.5_s0; test generators include training generators: split in analyze_subsets.py |
| chainguard_truefake_beta0.5_s1 | 2026-12-31 | configs/train/chainguard_full.yaml | 1 | 7d3a8e6 | Colab L4 | ForwardChain AUC ≥ 0.977 all chains to hop 10; fixed-threshold TPR collapses on screenshot chains | Drive results/main/chainguard_truefake_beta0.5_s1 |
| chainguard_truefake_noctt_s0 | 2026-12-31 | configs/train/ablation_noctt.yaml | 0 | 7d3a8e6 | Colab L4 | AUC equal to s0 within 0.01; screenshot TPR lower (real hop 5: 0.39 vs 0.65) | Drive results/main/chainguard_truefake_noctt_s0 |
| chainguard_truefake_beta0_s0 | 2026-12-31 | configs/train/ablation_beta0.yaml | 0 | 69599d6 | Colab L4 | AUC equal to s0 within 0.01; fixed-threshold TPR high on screenshot chains (sim hop 10: 0.89) | Drive results/main/chainguard_truefake_beta0_s0 |
| chainguard_truefake_nohop_s0 | 2026-12-31 | configs/train/ablation_nohop.yaml | 0 | 69599d6 | Colab L4 | AUC ≥ 0.969 to hop 10; sim screenshot hop 10 TPR 0.59 | Drive results/main/chainguard_truefake_nohop_s0 |
| calibcls_truefake_full_s0 | 2026-12-31 | configs/train/baseline_calib_cls.yaml | 0 | 87150bb | Colab A100 40GB | AUC same as ChainGuard (≥ 0.972 to hop 10); fixed-threshold TPR stable (sim screenshot hop 10: 0.93) | Drive results/main/calibcls_truefake_full_s0 |
| chainguard_truefake_beta0.5_s2 | 2026-12-31 | configs/train/chainguard_full.yaml | 2 | 87150bb | Colab A100 40GB | AUC ≥ 0.972 to hop 10; fixed TPR drift on screenshot (0.07 at sim hop 10), HCT 0.56 | Drive results/main/chainguard_truefake_beta0.5_s2 |
