# Datasets

Status of every dataset: source, licence, what we use, where it lives, size, and checks done.
Feeds the paper's Datasets section.

| Dataset | Role | Source | Licence | Location (Drive) | Status |
|---------|------|--------|---------|------------------|--------|
| GenImage | Training (SD V1.4) + cross-generator test | github.com/GenImage-Dataset/GenImage (Google Drive) | Non-commercial research | `chainguard/raw/genimage` | not downloaded |
| RRDataset | External test: real multi-share (`transfer/`) | zenodo.org/records/14963880 | CC BY 4.0 | `chainguard/raw/rrdataset` | not downloaded |
| TrueFake | External test: single share per platform | github.com/MMLab-unitn/TrueFake-IJCNN25 (Google Drive) | CC BY 4.0 | `chainguard/raw/truefake` | not downloaded |
| ForwardChain (ours) | Simulator calibration (100) + test (200) | Our phones | Ours | `chainguard/forwardchain` | not collected |

## Download notes
(Filled in as each dataset is downloaded: exact files, sizes, checksums, image counts per split.)

### RRDataset
- Zenodo record 14963880, *"Bridging the Gap Between Ideal and Real-world Evaluation: Benchmarking AI-Generated
  Image Detection in Challenging Scenarios"* (ICCV 2025). Access: open. Licence: CC BY 4.0 (verified via Zenodo API, 2026-12-09).
- `RRDataset_original_train_val.tar.gz`: 2,163,176,547 bytes, md5 `2f4498c3690d8f4c7a30d2e41dd34500`
- `RRDataset_test.tar.gz`: 20,117,869,400 bytes, md5 `13c3ff3d61986170cc0c8cf76a35cd4b`
- Download method: `notebooks/00_setup_drive.ipynb`, MD5 verified before copying to Drive.

### TrueFake
- Official README (checked 2026-12-09): 13 single-file Google Drive downloads, not folders.
  - Partitions: FLUX.1, StableDiffusion 1.5 / 2 / 3 / XL, StyleGAN / 2 / 3, FFHQ (real), FORLAB (real).
  - Shared: Facebook, Telegram, Twitter.
- Authors' pretrained detector weights (`best.pt`) are also public. This corrects the earlier planning note that said they weren't.
- Download method: `gdown` by file ID inside the notebook; size and MD5 of each file recorded in `raw/truefake/_downloaded.json`.

### GenImage
- Shared Drive folder; added as a shortcut in `MyDrive/chainguard/raw/`, then copied with `rsync` into `raw/genimage`.
