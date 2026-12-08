# Research log

Chronological record of everything done in the project. Each entry: **what**, **why**, **settings**,
**outcome**, and **paper section** it feeds. Newest entries at the bottom.

---

## 2026-12-09: Project set-up (Phase 0)

**What.** Created the code repository and its structure, the documentation system, and the data/compute
infrastructure plan.

**Why.** The project is a 4-week paper, so every result must be traceable to the exact code, config
and data that produced it.

**Settings / infrastructure.**
- Code: GitHub `vibhushanabaskar/chainguard` (Python package `chainguard/`, YAML configs, pytest tests).
- Data: all datasets stored in Google Drive (`MyDrive/chainguard/`), downloaded server-side from Colab,
  kept as tar shards and copied to Colab local disk before training. Laptop holds only a small dev sample.
- Compute: Google Colab Pro, NVIDIA A100. Laptop (MX350, 2 GB) only for development and tests.
- Reproducibility: every run stores its config, git commit, library versions and GPU (`chainguard/utils/runlog.py`);
  all RNGs seeded (`chainguard/utils/seed.py`); each setting run with 3 seeds.
- Two configs per experiment: `dev` (tiny, checks the code) and `full` (the reported run).

**Outcome.** Repository initialised; see decisions D1-D4.

**Paper section.** Experimental setup → Implementation details (hardware, reproducibility, seeds).
Reproducibility statement / code availability.

## 2026-12-09: Data acquisition pipeline

**What.** Wrote `notebooks/00_setup_drive.ipynb` (runs in Colab): creates `MyDrive/chainguard/`, downloads
RRDataset from Zenodo with MD5 verification, copies GenImage and TrueFake from their shared Google Drive folders
(via shortcuts) into our own Drive, and writes a file inventory (`results/data_inventory.json`).

**Why.** Datasets total tens to hundreds of GB; the laptop can't hold them. Copying (not just linking) the shared
folders protects against the source folders being moved before the paper is finished.

**Checks.** RRDataset Zenodo record verified: open access, CC BY 4.0, two files (2.16 GB + 20.12 GB) with MD5s
recorded in `docs/data.md`.

**Outcome.** Pending: the notebook has to be run in Colab, plus a one-time manual step (adding the Drive shortcuts).

**Paper section.** Datasets (sources, licences, sizes).

## 2026-12-09: TrueFake access checked; download notebook revised

**What.** Read TrueFake's official README. The dataset is 13 single-file Drive downloads (10 per-generator/real
partitions + Facebook/Telegram/Twitter shared sets), not folders, so the notebook now downloads them automatically
with `gdown` (with a fallback via Drive shortcut if Google's download quota blocks a file). GenImage remains the only
manual step (a Drive shortcut).

**Finding.** TrueFake's authors publish their pretrained detector (`best.pt`), so it can be an additional baseline
evaluated per hop.

**Paper section.** Datasets; Baselines.
