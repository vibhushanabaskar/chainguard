# ChainGuard: Hop-Aware Detection of AI-Generated Images under Sharing Chains

Research paper project (deep learning). Target: workshop / IEEE or Springer conference / IEEE Access. Timeline: 4 weeks.
Planning, proposal docs and paper writing happen in a separate claude.ai chat; this repo holds the code, experiments and the research log.

## Problem
AI-image detectors fail on images that were forwarded, re-uploaded and screenshotted many times
(WhatsApp, Instagram, Telegram). Each hop resizes and re-compresses the image and erases detection traces.
Goal: a detector that stays accurate, with few false alarms on real photos, as the number of hops grows.

## Method (ChainGuard)
1. **Calibrated chain simulator**: turns an image into a trajectory x0 -> x1 -> ... -> xK (K = 0..10).
   Each hop = one op applied to the previous copy:
   - platform re-encode (WhatsApp / Instagram / Telegram): resize to max side, JPEG with measured
     quantization tables + chroma subsampling, strip metadata. Parameters measured from our real chains.
   - screenshot: render at phone display scale, add/crop status + nav bars, save PNG.
   - light random crop.
   Starting op mix: 70% platform, 20% screenshot, 10% crop. Every copy is labelled with hop count k
   and a screenshot-so-far flag.
2. **Hop-aware detector**: CLIP ViT-B/16 image encoder (frozen) + LoRA rank 8 on attention.
   Input: 224x224 crop, no resizing.
   - Hop head: MLP -> ordinal hop count (0-10) + screenshot flag.
   - Real/fake head: MLP on features modulated by FiLM from the predicted hop distribution.
3. **Loss**: L = L_cls(x_k) + alpha * L_hop(x_k)
   + beta * sum_k [ (1 - cos(f_k, sg(f_{k-1}))) + KL(sg(p_{k-1}) || p_k) ]
   sg = stop-gradient (less-degraded hop is the teacher). Sample 2-3 hops per trajectory per batch.
   Start: alpha = 0.5, beta in {0.1, 0.5, 1.0}, 5-10 epochs.

## Data (download links checked 6 Dec 2026)
- GenImage (official repo: https://github.com/GenImage-Dataset/GenImage)
  - Download: Google Drive https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS
    or Baidu https://pan.baidu.com/s/1i0OFqYN5i6oFAxeK6bIwRQ (code ztf1). No form. Non-commercial research licence.
  - Layout: one folder per generator (SD V1.4, SD V1.5, Midjourney, ADM, GLIDE, Wukong, VQDM, BigGAN),
    each with train/ and val/, each with ai/ and nature/. Shipped as compressed parts.
  - Use: train on SD V1.4 (`dev` config: ~20k subset; `full` config: all of it); val/ of the other generators for cross-generator tests.
- RRDataset (Zenodo, open, CC BY 4.0): https://zenodo.org/records/14963880
  - RRDataset_original_train_val.tar.gz (2.2 GB) + RRDataset_test.tar.gz (20.1 GB).
  - Layout: original/, transfer/, redigital/, each with real_images/ and ai_images/.
  - Use: transfer/ = external test on real multi-share images. No per-cycle or per-platform labels,
    so it gives one aggregate number, not per-hop curves.
  - Code: https://github.com/ChunXiaostudy/RRDataset
- TrueFake (Google Drive, CC BY 4.0, no form): https://github.com/MMLab-unitn/TrueFake-IJCNN25
  - Published as 13 single Drive files (IDs in notebooks/00_setup_drive.ipynb): 10 partitions (FLUX.1, SD 1.5/2/3/XL,
    StyleGAN 1/2/3, real FFHQ, real FORLAB) + 3 shared sets (Facebook, Telegram, Twitter). Downloaded in full.
  - Authors' pretrained detector weights (`best.pt`) are public too (README) -> usable as an extra baseline.
- ForwardChain (ours): 300 images (150 real / 150 fake) forwarded between our own phones; every hop saved.
  100 images calibrate the simulator, 200 test only (never used for training). Chains: WhatsApp-only (5 hops), mixed platforms, with screenshots.

## Pretrained detectors for baselines
- UnivFD: https://github.com/WisconsinAIVision/UniversalFakeDetect (MIT; weights at pretrained_weights/fc_weights.pth).
- NPR: https://github.com/chuangchuangtan/NPR-DeepfakeDetection (check weights + licence on the repo page).
- CLIP ViT-B/16 backbone: via open_clip or Hugging Face transformers.

## Baselines (same backbone, data, budget)
1. UnivFD-style (frozen CLIP + linear) 2. NPR (as released) 3. JPEG + blur augmentation
4. Generic chains (NTIRE 2026-style, 1-5 random distortions) 5. DCPT-style clean-degraded consistency
6. QAR-MoE-style hand-crafted quality features + FiLM 7. LITE-style 3-class condition router
8. Calibrated chains, classification loss only 9. ChainGuard

## Metrics
AUC, balanced accuracy, TPR on fakes, FPR on real photos at each hop 0-10 (threshold fixed on clean val).
Forwarding half-life = first hop where AUC < 0.75. Hop-estimation MAE. 3 seeds, bootstrap 95% CI.
Analysis: azimuthally averaged power spectrum per hop; Grad-CAM at hop 0 vs hop 8.

## Known risk
Re-compressing at the same JPEG settings may change little after hop 1 (WhatsApp-only chains may plateau).
Report it either way.

## Infrastructure
- GitHub: https://github.com/vibhushanabaskar/chainguard.git (remote `origin`, branch `main`).
- Laptop (Windows, MX350 2 GB, little disk): write code, unit tests, simulator on small samples only.
  Keeps only a 1-2 GB dev sample under `local_data/` (git-ignored).
- Google Drive (2 TB): holds ALL datasets, under `MyDrive/chainguard/`:
  - `raw/` downloaded archives, `shards/` tar shards ready for training,
  - `checkpoints/`, `results/`, `forwardchain/` (our phone images).
  Never read loose images from mounted Drive during training (slow): copy tar shards to Colab local disk, extract, then train.
- Colab Pro with A100: all training and large evaluation. Notebooks: clone repo -> mount Drive -> copy shards ->
  run -> save checkpoints/results to Drive. Every run must be resumable from its last checkpoint.
- Two configs per experiment: `dev` (tiny, minutes, to test code) and `full` (real run on A100). Test with `dev` first to save compute units.

## Repo layout
```
chainguard/        # python package
  simulator/       # platform profiles, ops (re-encode, screenshot, crop), chain sampler
  datasets/        # loaders for GenImage, RRDataset, TrueFake, ForwardChain
  models/          # backbone + LoRA, hop head, FiLM classifier, baselines
  eval/            # metrics, per-hop evaluation, spectra
  utils/           # config, seeding, run logging
scripts/           # CLI entry points (train.py, eval.py, measure_platform.py, ...)
configs/           # yaml per experiment (dev / full)
notebooks/         # Colab runners
tests/             # unit tests (run on laptop)
results/           # small metrics CSVs + figures that go in the paper (big artefacts stay in Drive)
docs/              # research log, decisions, experiments registry (source for the paper)
```

## Documentation rules (important: the paper is written from these)
- `docs/research_log.md`: dated entry for every step: what was done, why, exact settings, outcome, which paper section it feeds.
- `docs/decisions.md`: every design choice with alternatives considered and the reason (feeds Method / Experimental setup).
- `docs/experiments.md`: one row per run: run id, config, seed, commit, where results live, headline numbers.
- Run ids: `<model>_<trainset>_<variant>_s<seed>` e.g. `chainguard_sd14_beta0.5_s0`.
- Update docs in the same commit as the code they describe.

## Working conventions
- Python 3.10+ (laptop has 3.12; Colab version may differ: keep deps compatible), PyTorch, open_clip or HF transformers,
  peft for LoRA, Pillow / OpenCV for the simulator.
- Paths always come from config/env (`CHAINGUARD_DATA`, `CHAINGUARD_OUT`), never hard-coded.
- Fix random seeds; log every run's config with its metrics.
- No data, checkpoints or weights in git.
- Build in this order: simulator -> data loaders -> baseline eval per hop -> ChainGuard training -> ablations.
