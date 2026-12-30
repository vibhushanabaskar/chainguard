# Experiment registry

One row per run. Run id format: `<model>_<trainset>_<variant>_s<seed>`.
Full outputs (checkpoints, per-image scores) live in `MyDrive/chainguard/results/<run_id>/`;
small metric CSVs and figures used in the paper are copied to `results/` in this repo.

| Run id | Date | Config | Seed | Commit | Hardware | Headline result | Notes |
|--------|------|--------|------|--------|----------|-----------------|-------|
| dev_chainguard_s0 | 2026-12-30 | configs/train/chainguard_dev.yaml | 0 | 082f9d1 | Colab T4 | TrueFake val mean AUC 0.999 (saturated); 20 FC test images, AUC 0.81-1.00 | smoke test only, 64 imgs/category |
