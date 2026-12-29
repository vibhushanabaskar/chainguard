# Datasets

Status of every dataset: source, licence, what we use, where it lives, size, and checks done.
Feeds the paper's Datasets section.

| Dataset | Role | Source | Licence | Location (Drive) | Status |
|---------|------|--------|---------|------------------|--------|
| GenImage | Training (SD V1.4) + cross-generator test | github.com/GenImage-Dataset/GenImage (Google Drive) | Non-commercial research | `chainguard/raw/genimage` | in progress: 30 / 208 files copied (2026-12-10); rest blocked by Drive daily copy limit |
| RRDataset | External test: real multi-share (`transfer/`) | zenodo.org/records/14963880 | CC BY 4.0 | `chainguard/raw/rrdataset` | done 2026-12-10, 2 files, 22.28 GB, MD5 OK |
| TrueFake | External test: single share per platform | github.com/MMLab-unitn/TrueFake-IJCNN25 (Google Drive) | CC BY 4.0 | `chainguard/raw/truefake` | done 2026-12-10, 14 files, 694.45 GB, MD5 OK |
| ForwardChain (ours) | Simulator calibration (100) + test (200) | Our phones | Ours | `chainguard/forwardchain` | selection v2 in progress (D14); not forwarded yet |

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

- Files in Drive (2026-12-10):

  | Partition | File | Size (GB) |
  |-----------|------|-----------|
  | Shared: Facebook | Facebook.tar.gz | 4.21 |
  | Shared: Telegram | Telegram.tar.gz | 6.52 |
  | Shared: Twitter | Twitter.tar.gz | 15.24 |
  | Fake: FLUX.1 | PreSocial_Fake_FLUX.1.tar.gz | 53.06 |
  | Fake: SD 1.5 | PreSocial_Fake_StableDiffusion1.5.tar.gz | 17.97 |
  | Fake: SD 2 | PreSocial_Fake_StableDiffusion2.tar.gz | 40.46 |
  | Fake: SD 3 | PreSocial_Fake_StableDiffusion3.tar.gz | 64.19 |
  | Fake: SDXL | PreSocial_Fake_StableDiffusionXL.tar.gz | 59.49 |
  | Fake: StyleGAN | PreSocial_Fake_StyleGAN.tar.gz | 64.09 |
  | Fake: StyleGAN2 | PreSocial_Fake_StyleGAN2.tar.gz | 53.08 |
  | Fake: StyleGAN3 | PreSocial_Fake_StyleGAN3.tar.gz | 55.92 |
  | Real: FFHQ | PreSocial_Real_FFHQ.tar.gz | 95.72 |
  | Real: FORLAB | PreSocial_Real_FORLAB.tar.gz | 164.50 |
  | Authors' detector | best.pt | 0.10 |
- Method per file (gdown or server-side API copy) and MD5s: `raw/truefake/_downloaded.json`.
- The 3 shared sets are small (26 GB in total) compared with the pre-social partitions (668 GB).
- **Used subset (D13):** the 3 shared sets + the 60k pre-share originals they came from, extracted by
  `notebooks/02_truefake_paired_subset.ipynb` to `shards/truefake_paired/`. Status: **done** (2026-12-11/14). All 60,000 originals paired, each on all 3 platforms (180,000 shared images):

  | Category | Originals kept | Facebook | Telegram | Twitter | GB |
  |----------|---------------:|---------:|---------:|--------:|---:|
  | Fake FLUX.1 | 5,000 | 5,000 | 5,000 | 5,000 | 6.63 |
  | Fake SD 1.5 | 5,000 | 5,000 | 5,000 | 5,000 | 2.24 |
  | Fake SD 2 | 5,000 | 5,000 | 5,000 | 5,000 | 5.07 |
  | Fake SD 3 | 5,000 | 5,000 | 5,000 | 5,000 | 8.02 |
  | Fake SDXL | 5,000 | 5,000 | 5,000 | 5,000 | 7.43 |
  | Fake StyleGAN | 5,000 | 5,000 | 5,000 | 5,000 | 8.02 |
  | Fake StyleGAN2 | 5,000 | 5,000 | 5,000 | 5,000 | 6.66 |
  | Fake StyleGAN3 | 5,000 | 5,000 | 5,000 | 5,000 | 6.98 |
  | Real FFHQ | 10,000 | 10,000 | 10,000 | 10,000 | 13.66 |
  | Real FORLAB | 10,000 | 10,000 | 10,000 | 10,000 | 30.50 |
  | **Total** | **60,000** | 60,000 | 60,000 | 60,000 | **95.2** |

  Subset on Drive: 95.2 GB originals + 26.0 GB shared archives = 121.2 GB (vs 694 GB full). Matches the paper's
  numbers exactly (20k real + 25k DM + 15k GAN shared). Summary: `shards/truefake_paired/summary.json`.
  Prompt subjects (paper Sec. III): DM images are split equally into animals / faces / landscapes / general; GAN images are faces only.
- **Exclusion rule (D14):** the TrueFake originals used in ForwardChain (`source_member` in its manifest) and their
  shared copies are removed from training and validation.

### GenImage
- Official shared Drive folder: 8 generators, each one multi-part split zip (`.zip` + `.z01..`) holding both train/ and val/,
  so whole generators have to be copied even if only val/ is used. 208 files, 656.4 GB at source.
- First attempt (shortcut + rsync) copied nothing: in Colab the shortcut and our folder had the same name, and the
  shortcut won. Replaced with a recursive server-side Drive API copy (MD5 checked) in the notebook.

- 2026-12-10 server-side copy run: 30 / 208 files in Drive, 177 refused with `403 userRateLimitExceeded`.
  Together with the ~610 GB of TrueFake copied in the previous ~24 h, this matches Google Drive's per-user daily
  upload/copy limit (~750 GB/day). The remaining ~550 GB needs about one more day. The cell now backs off on
  short-term limits and stops cleanly after 3 consecutive limit errors instead of trying every file.
- Account storage reported by the Drive API: 5.50 TB limit, 0.86 TB used at the start of the run.


ForwardChain duplicates: fc_0260 and fc_0262 are byte-identical copies of fc_0259 and fc_0261 (own photos added twice). They are kept on disk but counted once in every result, giving 298 distinct images (148 real, of which 48 own; 150 fake).
