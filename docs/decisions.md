# Design decisions

Each decision: context, options considered, choice, reason. These feed the Method and
Experimental-setup sections, and answer "why didn't you do X?" reviewer questions.

| ID | Date | Decision | Paper section |
|----|------|----------|---------------|
| D1 | 2026-12-09 | Data in Google Drive, training on Colab A100 | Implementation details |
| D2 | 2026-12-09 | Tar shards copied to local disk, not reading from mounted Drive | (internal) |
| D3 | 2026-12-09 | `dev` and `full` config for every experiment | (internal) |
| D4 | 2026-12-09 | Code as an installable package with tests | Code availability |
| D5 | 2026-12-09 | Match received files to originals by content, not by name | Datasets (ForwardChain construction) |
| D6 | 2026-12-09 | ForwardChain composition and four chain types | Datasets (ForwardChain) |
| D7 | 2026-12-09 | Platform quality measured by fitting IJG quantization tables | Method (calibrated simulator) |
| D8 | 2026-12-10 | Proceed without waiting for the full GenImage copy | Experimental setup (training data) |
| D9 | 2026-12-10 | Chain simulator design | Method (simulator) |
| D10 | 2026-12-10 | Picture-region detection for screenshots (largest non-flat block) | Datasets / Method |
| D11 | 2026-12-10 | ForwardChain sources and archive sampling | Datasets (ForwardChain) |
| D12 | 2026-12-10 | Method details: KL on real/fake, CORAL hop head, predicted hop distribution into FiLM | Method |
| D13 | 2026-12-10 | Paired TrueFake subset instead of all 694 GB | Datasets |
| D14 | 2026-12-11 | ForwardChain selection v2: content-matched subjects, no identifiable people | Datasets (ForwardChain) |
| D15 | 2026-12-30 | Simulator calibration: platform profiles from Android-received hops, iOS re-encode as an add-on | Method (simulator) |
| D16 | 2026-12-30 | Settings fitted hop by hop: WhatsApp rounds sizes down, Instagram-from-Android quality q45, originals read in sRGB | Method (simulator), Experimental setup |
| D17 | 2026-12-30 | Training data: TrueFake pre-social partitions; unseen generators held out | Experimental setup (training data) |
| D18 | 2026-12-30 | Compression-Trace Tokens (CTT): block-DCT histogram tokens + JPEG-grid-aligned crops feeding the hop head (proposed) | Method |
| D19 | 2026-12-30 | Baselines run as released: thresholds native and fixed on calibration real originals (5% FPR) | Experimental setup (baselines) |
| D20 | 2026-12-30 | Format equalisation of training originals (resize + JPEG with label-independent probability) | Experimental setup (training data) |
| D21 | 2026-12-30 | Training protocol: on-the-fly calibrated trajectories, 3 views per original, grid-aligned crops | Experimental setup (training) |
| D22 | 2026-12-30 | Test every method with its final checkpoint (fixed budget); validation only monitors | Experimental setup |
| D23 | 2026-12-30 | Seeds and ablation set: 3 seeds of ChainGuard; no CTT, beta 0, no hop head, calibrated cls-only | Experiments (ablations) |
| D24 | 2026-12-31 | Hop-conditioned decision threshold (HCT) fitted on calibration real photos and their chains | Method (decision rule), Results |

---

### D1: Data storage and compute
- **Context.** The laptop has ~41 GB free disk and a 2 GB GPU; the datasets are tens to hundreds of GB.
- **Options.** (a) Local disk + external drive; (b) Google Drive + Colab; (c) university server.
- **Choice.** (b): Google Drive (2 TB) holds all data; Colab Pro A100 runs training/eval.
- **Reason.** Enough storage for the full datasets; downloads go server-to-server (never through the laptop);
  A100 allows full-size training, all baselines and 3 seeds within the timeline.

### D2: Data loading on Colab
- **Context.** Reading many small files through a mounted Google Drive is slow and rate-limited.
- **Choice.** Store each dataset in Drive as tar shards; at session start copy shards to the Colab local SSD and extract.
- **Reason.** Full-speed data loading; costs only a few minutes per session.

### D3: dev / full configs
- **Choice.** Every experiment has a `dev` config (small subset, ~minutes) and a `full` config.
- **Reason.** Catch bugs before spending A100 compute units; only `full` runs are reported in the paper.

### D4: Code organisation
- **Choice.** Python package `chainguard/` + `scripts/` entry points + `configs/` + `tests/`; notebooks only orchestrate.
- **Reason.** The same code runs on the laptop and on Colab; it's testable and releasable with the paper.

### D5: Matching received files to originals
- **Context.** Apps rename received files (e.g. `IMG-20261210-WA0001.jpg`) and can reorder a batch; tracking names by hand for 300 images x 5 hops is error-prone.
- **Choice.** Content matching: trim flat borders (rows, then columns, repeated, so screenshot bars are removed),
  32x32 normalised grayscale thumbnail + 4x4 colour layout, cosine similarity, one-to-one Hungarian assignment.
  A match is flagged for manual checking if its score is < 0.85 or its margin over the runner-up is < 0.05.
- **Validation.** Synthetic test (30 shuffled, renamed, resized, JPEG-70 images, with and without screenshot-style bars): 100% correct, none flagged.
- **Reason.** Removes the manual bookkeeping and the risk of label errors in the test set.

### D6: ForwardChain design
- **Composition.** 300 originals: 150 real (100 from public datasets, 50 own photos with no personal content) and 150 fake
  (75 older generators from GenImage, 75 newer from TrueFake). 100 for calibration, 200 test-only, stratified.
- **Chains.** `wa_resend` (5 WhatsApp hops, all 300), `wa_forward` (forward button, 60), `mixed` (WA, IG, TG, WA, TG; 100),
  `screenshot` (WA, screenshot, WA, screenshot, WA; 60).
- **Reason.** `wa_resend` gives the main per-hop curve and tests the plateau risk; `wa_forward` checks whether the
  forward button re-encodes at all (if it passes the same file on, real "forwards" don't add degradation,
  which matters for how we define a hop); `mixed` and `screenshot` cover the two novelty claims.
- **Controls.** WhatsApp "Standard" upload quality; Telegram as photo; no Google Photos (it can re-compress);
  phone models and app versions recorded per chain.

### D7: Measuring platform processing
- **Choice.** Per file: dimensions, scale vs previous hop, JPEG quantization tables, quality estimated by best fit of the
  IJG table scaled to q = 1..100 (mean absolute table error reported), chroma subsampling, EXIF kept, MD5 equal to previous hop.
- **Reason.** Quantization tables are what the platform encoder actually used. If a platform uses non-IJG tables
  (fit error > 0), the simulator reuses the measured tables directly instead of a quality number.
- **Validation.** Unit tests recover q in {50, 75, 85, 95} exactly (fit error 0) and the subsampling (4:4:4 / 4:2:0);
  a fake 2-hop chain (resize to 1280 px, q70, 4:2:0) was recovered exactly.

### D8: Proceeding without the full GenImage copy
- **Context.** Drive's daily copy limit stopped the GenImage copy at 30/208 files; finishing needs 1-2 more days.
  Simulator, ForwardChain selection and baseline per-hop evaluation don't need GenImage.
- **Choice.** (1) Main training set stays GenImage SD V1.4, the standard protocol, which keeps our numbers comparable with the literature.
  It is read directly through the Drive shortcut into Colab local disk; reads aren't limited by the daily copy limit.
  Only our much smaller training shards are written to our Drive. The full copy keeps running in the background over the next days.
  (2) Fallback if reads of the authors' files get blocked: train on TrueFake pre-social sets (as TrueFake's own paper does)
  and test on held-out generators, the TrueFake shared sets and RRDataset.
- **Reason.** No schedule slip; the fallback is a recognised protocol.

### D9: Chain simulator design
- **Ops.** (1) Platform re-encode: resize so the longest side is at most `max_side` (never upscale), JPEG with the platform's
  quality (+- measured jitter) or its measured quantization tables, chroma subsampling as measured, metadata stripped.
  (2) Screenshot: the image is fitted into a phone screen's content area (bilinear or bicubic, random), centred on the
  viewer's black background, with status and navigation bars (flat colour + small icons); saved as PNG (lossless), so the
  damage is rescaling + framing. Three device profiles: 1080x2400, 720x1600, 1170x2532. (3) Light crop: keep 80-98% of each side, no re-encode.
- **Sampling.** Hop count k ~ U{0..10}; first hop is always a platform upload (an image enters a chain by being sent);
  later hops: platform 0.7 (platform uniform), screenshot 0.2, crop 0.1. Labels per copy: k and screenshot-so-far.
- **Profiles.** `configs/platforms/*.yaml`, flagged `source: placeholder` until replaced by ForwardChain measurements
  (`source: measured`). Every run records the profile sources. Placeholder values must not be reported in the paper.
- **Checks (tests).** Resize/quality/subsampling reproduced exactly; measured-table profiles reproduce the tables
  exactly; screenshot geometry; crop bounds; label sequence; determinism given a seed; sampled op frequencies within 3% of config.

### D10: Finding the picture inside a screenshot
- **Problem.** Status bars contain icons, so they aren't uniformly flat; the first rule (trim edge rows with low std)
  left bars in, which also weakens matching of real screenshot hops.
- **Choice.** A row/column is flat if >= 85% of its pixels lie within +-4 grey levels of its median. The picture is the
  largest block of non-flat rows (blocks separated by gaps <= 1% are merged), then the same for columns, alternating 3 times.
- **Validation.** Exact picture box (0 px error) for 3 aspect ratios x 3 devices; 20/20 simulator screenshots matched with
  none flagged. tol = 2 was too strict (failed a test); 3 and 4 both pass; 4 leaves margin for JPEG noise in the black bars
  after a screenshot is forwarded again.

### D11: ForwardChain image sources and how they are sampled
- **Sources changed from the plan (D6).** Older-generator fakes come from TrueFake SD 1.5 / SD 2 / StyleGAN2 instead of
  GenImage, because GenImage ships as multi-part split zips that can't be read partially (and its copy was incomplete, D8).
  FFHQ real images are excluded: they are photos of real people's faces, which we would be passing through messaging apps
  and later publishing. Real dataset photos: TrueFake FORLAB + RRDataset original real.
- **Sampling.** `.tar.gz` archives can only be read sequentially, so each source is reservoir-sampled uniformly from its
  first 20 x n images (seed 0) instead of the whole archive. Bias: only the beginning of each archive is represented.
  Acceptable for ForwardChain (it needs varied, valid images, not a census); stated in the paper.
- **Quality control.** Pool = 2 x quota; contact sheets are checked by eye and unsuitable images (text, watermarks,
  personal content) are excluded via `rejects.txt` before the final random pick.
- **Byte-exact originals.** Hop 0 files are byte copies of the archive members (format kept: real photos are mostly JPEG,
  generated images often PNG). After hop 1 every image is a platform JPEG, so the known real-JPEG / fake-PNG format bias
  only affects hop 0, and we report hop-0 numbers with that caveat.

## D12 (2026-12-10): Method details fixed while writing the Methodology section
- **Consistency KL is on the real/fake distribution.** The plan wrote KL(sg(p_{k-1}) || p_k) without defining p. If p
  were the *hop* distribution, the KL would pull hop k's hop prediction towards hop k-1's and fight the hop loss. So
  p = q_k, the real/fake predictive distribution. Paired copies are the 2-3 sampled hops ordered k1 < k2 < k3 (not
  necessarily adjacent hops). Alternative (KL on hop distribution) rejected for the conflict above.
- **Ordinal hop head = CORAL-style cumulative logits** (10 logits, P(k >= j) = sigmoid(z_j)); hop distribution
  p(k=j) = P(k>=j) - P(k>=j+1) feeds FiLM together with the screenshot probability. Alternatives: 11-way softmax
  (ignores order), regression (no distribution for FiLM). Ref: Cao et al., Pattern Recognit. Lett. 2020.
- FiLM input uses the *predicted* hop distribution in training and test (no teacher forcing), so train and test match.
  Can be revisited if training is unstable (then: ground truth for the first epoch).

## D13 (2026-12-10): Use a paired TrueFake subset (~120 GB) instead of all 694 GB
- **Choice.** Keep the 3 shared archives as they are (26 GB, 180k images) and extract only the 60k pre-share originals
  they were made from (~95 GB) into `shards/truefake_paired/`. Full archives stay in `raw/truefake/` untouched.
- **Why.** TrueFake shared 60k of its pre-share images (5,000 per generator) once on each platform (paper Sec. III-D).
  Pairs give the same image at hop 0 and hop 1 on three real platforms, which fits the per-hop analysis directly, and
  they keep the authors' category balance. A smaller footprint also cuts read/processing time for every later run.
- **Rejected.** Cutting every archive to the same share of its size: sizes reflect resolution (FORLAB is 164 GB
  of large photos), so equal shares by size give unequal image counts per category, and random images would lose the pairing.
  Deleting the full archives: saves nothing we need (Drive has room) and can't be undone.
- **Pairing rule.** Same file name (without extension) and every folder of the shared path below the platform folder
  must match the end of the pre-share path, so the generator folder must agree; otherwise no pair (never a guess).
  Unit tests include same names under different generators. Code: `scripts/truefake_paired_subset.py`,
  runner: `notebooks/02_truefake_paired_subset.ipynb`.

## D14 (2026-12-11): ForwardChain selection v2 (replaces the v1 pool of D11)
- **Problem found in v1 (contact sheets of notebook 01).** Reading only the start of each archive gave AI images from
  the first subject folder only: all 150 fakes were *animals*, while the real images were street scenes, events and
  people. A detector could separate the classes by subject, so the ForwardChain test would be confounded. Many
  RRDataset real images (and some FORLAB) showed identifiable people: children in close-up, public figures, war scenes,
  which contradicts the reason FFHQ was excluded (D11). One SD 1.5 image was blank (black), a few had fake watermark text.
- **Choice.** (1) AI images sampled from the TrueFake paired subset (D13), which covers every subject folder, spread
  evenly over the **landscapes** and **general** prompt subjects. Faces excluded (privacy symmetry with the real side);
  animals excluded so the subject mix matches real photos (scenes, places, objects). (2) StyleGAN dropped: TrueFake's
  GAN images are faces only. Older generators = SD 1.5 (38) + SD 2 (37); newer = FLUX.1, SDXL, SD 3 (25 each).
  (3) RRDataset real sampled from the whole train/val real folder (2 GB, full read), FORLAB from the paired subset.
  (4) Pools larger than the quota (fakes 60-80, FORLAB 150, RRDataset 200) and a rejects list
  (`configs/forwardchain_rejects.txt`) built from the contact sheets: identifiable people, children, public figures,
  war or violence, visible text or logos, broken images. Own photos and the chain plan are unchanged.
- **Training overlap.** ForwardChain's TrueFake originals now come from the paired subset, which is also the training
  source. The ~175 source members listed in ForwardChain's `manifest.csv` (`source_member`) **must be excluded from
  training and validation** by the data loaders (and their shared copies too).
- **v1 outputs** were moved to `forwardchain/_v1_discarded/` on Drive (not deleted). Nothing had been forwarded yet.
- Runner: `notebooks/03_forwardchain_selection_v2.ipynb`; sampler: `sample_from_paired` in `scripts/sample_from_tars.py`.


## D15 (2026-12-30): Simulator calibration from the ForwardChain measurements

**What.** The platform profiles in configs/platforms are now generated by scripts/build_platform_profiles.py from the per-image measurements of the four real chains (results/platform). They are no longer hand-set placeholders.

**Rules.**
- Encoder settings (quantization tables, subsampling) are taken only from copies received on the vivo, because Android stores a received file byte for byte.
- Every copy received on the iPhone carries the same iOS re-encode, whatever app delivered it. It is applied when the image is saved to Photos or shared out of it: a non-IJG table closest to q93, EXIF added, no resize, 919/920 copies.
- wa_forward showed that the iPhone's WhatsApp still held the q75 file and forwarded it unchanged. So this re-encode belongs to iOS, not to the apps, and it becomes its own profile, ios_export.
- ios_export is used only inside a hop ("whatsapp+ios_export"), never as a hop of its own, with probability ios_save_prob (default 0).
- Resize limits are read from images that were actually shrunk. iOS does not resize, so sizes count on both phones.

**Resulting profiles.**

profile           size limit                    encoder                          source
whatsapp          longest side 1280             IJG q75 tables, 4:2:0             measured (iPhone to vivo, most common table)
whatsapp_android  longest side 1600             assumed equal to whatsapp         partly measured (size from 60 tall screenshots)
telegram          longest side 1280 (assumed)   IJG q72 tables, 4:2:0             partly measured (no input above 1280 px)
instagram         width 1080                    IJG q75 tables, 4:2:0             measured (20 DM copies iPhone to vivo; width also from 20 shrunk images)
instagram_android width 1080                    4:4:4, IJG q45 (fitted)           partly measured (mixed chain); quality fitted, see D16
ios_export        none                          measured non-IJG table (~q93)     measured (919/920 iPhone-received copies)

Screen profiles: vivo 1080x2408 saves screenshots as JPEG q100; iPhone 12 Pro Max 1284x2778 saves them as PNG (MEASURED_DEVICES).

**Alternatives considered.**
1. Use all hops, iPhone-received ones included. Rejected: their tables are iOS's, not the app's.
2. Fit a single "quality" number per platform. Rejected: the measured tables are used directly, which is exact for IJG and non-IJG tables alike.
3. Drop the iOS re-encode. Rejected: it is real behaviour for anyone who saves and re-sends from an iPhone.

**Open points.**
- WhatsApp from Android for images under 1600 px: not tested.
- Single snapshot: two phones, app versions of December 2026.

## D16 (2026-12-30): Settings fitted hop by hop against the real copies

**What.** Each simulator step was applied to the real copy of the previous hop and compared with the real copy of that hop (scripts/diagnose_hops.py, scripts/fit_hops.py; notebooks 05b and 05c; calibration images only). Three settings changed.

1. **Size rounding.** WhatsApp, sent from either phone, rounds the resized short side down. That held in 147/147 shrunk images where rounding down and rounding to nearest give different sizes. Instagram rounds to nearest (5/5). New profile field size_rounding (floor for whatsapp and whatsapp_android, round otherwise).
2. **Instagram sent from the vivo.** Its tables cannot be read, because the iPhone re-encodes what it receives. The assumed q75 gave a median PSNR of 35.7 dB to the real copies and kept nearly all fine detail, while the real copies lose about half of it.
   - A grid search covered IJG quality 40-95, alone or after a Gaussian blur (sigma 0.25-1.0) or a downscale-and-back step (0.67-0.95). Every candidate was followed by the iOS export.
   - The best fit is q45 with no smoothing: 36.6 dB, luminance 40.1 dB, high-frequency share 0.60 vs 0.54 real. A blur of 0.25-0.35 before q45 was no better (36.5-36.6 dB), so the simpler setting was kept.
   - Even the best setting stays near 36.6 dB. The Android Instagram encoder is therefore only approximated, and this is reported as a limitation.
3. **Colour.** Originals with an embedded colour profile (Display P3, Adobe RGB) are converted to sRGB before the first hop. That is what the apps send, and it was the better choice on those files (perceptual intent, 32.6 vs 31.5 dB median over the hop-1 exceptions).

**Checked and kept.**
- Bilinear resize for WhatsApp: best for most hop-1 cases, with bicubic close.
- WhatsApp hop 1 is pixel-identical to the real copy for about half of the calibration originals (all unresized PNG originals).
- Unresized JPEG originals match at 41-57 dB (they are decoded by a different JPEG decoder on the phone).
- Large photos resized to 1280 px match at 20-37 dB pixel-wise. The phone's resampler is not pixel-aligned with Pillow's, and the iPhone's own photos also go through iOS colour and tone handling. Their fine-detail statistics still match (high-frequency share 0.949 real vs 0.949 simulated at hop 1 of wa_resend, notebook 05), and those statistics are what matters for detection.

**Alternatives considered.**
- Keep the assumed q75 for Instagram from Android. Rejected: it clearly under-states the damage.
- Add a smoothing op. Rejected: no gain over q45 alone.
- Fit the resampler kernel pixel by pixel. Not done: there is little to gain for the detector, the statistics already match, and the calibration set is small.

## D17 (2026-12-30): Training data is TrueFake

**Choice.** ChainGuard and the trained baselines are trained on the TrueFake pre-social partitions (paired subset, D13).
- Real: FORLAB and FFHQ.
- Fake: a subset of the generators, while the others are held out for cross-generator tests. Planned: train on SD 1.5, SD 2 and SDXL; hold out FLUX.1 and SD 3 (newer diffusion) and StyleGAN 1-3 (GANs). The final split is recorded with the data loader.
- The ForwardChain source images (source_member, D14) are excluded from training and validation.

**Why.**
- TrueFake has several diffusion and GAN generators, so held-out generators can be tested within one dataset.
- Every original has its Facebook, Telegram and Twitter copies, which gives an external real-sharing test with exact pairs.
- It is the same data family as the ForwardChain fakes, so hop effects are not confounded with a dataset change.
- TrueFake's own paper trains on these partitions.

**Alternative.** GenImage SD V1.4, the common protocol. It is kept for cross-generator testing where its validation folders are available.

## D18 (2026-12-30): Compression-Trace Tokens (proposed component)

**Problem.** A CLIP image encoder captures semantic and mid-level traces well. It is not built to read the compression history (how many re-encodes, at which quantization), which the hop head needs and which drives FiLM.

**Component.** A fixed 8x8 block DCT (orthonormal, no weights) on the luminance of the input crop.
- For each of the 64 frequencies, a differentiable soft histogram of the coefficient values (e.g. 33 bins over [-16, 16]).
- A 2-layer MLP turns the 64 x 33 histogram into a few tokens (planned: 2 tokens of width 768).
- The tokens join the CLIP features at the hop head and the FiLM generator. Re-quantization leaves periodic combs and gaps in these histograms (the classic double-JPEG cue), so the hop estimate gets grounded in compression physics.
- Training crops are aligned to the 8x8 JPEG grid of the stored image (offsets in multiples of 8). The usual random crop shifts the grid, which mixes blocks and blurs the cue at no gain.

**Cost.** About 0.2M parameters, under 0.5% of the trainable and frozen model together. The DCT and the histogram are a fixed convolution and binning, negligible next to ViT-B/16.

**Planned ablations.** Without CTT; with random (non-aligned) crops; CTT feeding the hop head only vs the hop head and FiLM.

**Related work.** DCT-histogram features for double-JPEG detection are established. One example: Barni, Bondi, Bonettini et al., "Aligned and non-aligned double JPEG detection using convolutional neural networks", Journal of Visual Communication and Image Representation, 2017. Our use as tokens conditioning a CLIP detector across multi-hop chains is, to our knowledge, new; a literature check is pending before the paper claims it.

## D19 (2026-12-30): How the published detectors are evaluated

- UnivFD (CLIP ViT-L/14 + linear, CVPR 2023), NPR (CVPR 2024) and the TrueFake authors' R50-E2P (IJCNN 2025) are run with their released weights and their own test-time preprocessing (chainguard/models/baselines.py).
- NPR and R50-E2P see the native resolution, centre-cropped to at most 1024 px per side for memory.
- Two thresholds are used:
  - native: logit 0;
  - clean: set so that 5% of the calibration-split real originals are flagged.
  The test images never set a threshold.
- R50-E2P was trained on TrueFake FORLAB and SDXL, which are also ForwardChain sources. Its results are also reported without those sources ("unseen" subset).
- NPR's repository has no licence file. It is used for evaluation only and not redistributed.

## D20 (2026-12-30): Format equalisation of the training originals

**Problem.** In TrueFake the real photos (FORLAB) are camera JPEGs at 3000-6000 px. The generated images are PNG at 512-1024 px (FFHQ reals are PNG too). File format, JPEG history and size would separate the classes without any AI trace being learnt. The CTT branch, which reads JPEG history, would be the first to exploit it. The baselines show the same confound at test time: NPR scores AUC 1.00 on ForwardChain originals, where fakes are PNG and most reals are JPEG, and chance after one share.

**Choice.** Before the sharing chain, every training original is prepared the same way whatever its label:
- it is downscaled (never upscaled) so its longest side is at most a target drawn from U[768, 1600]. Resampling also removes the camera's 8x8 JPEG grid;
- with probability 0.5, independent of the label, it is then saved as JPEG at q ~ U[90, 100] with random chroma subsampling.
The result is hop 0. Validation uses the same preparation with fixed seeds.

**Alternatives.**
- Train as stored. Rejected: the shortcut.
- JPEG-compress everything at hop 0. Rejected: then test-time PNG originals would be out of distribution.
- Remove FORLAB. Rejected: the real-photo class would then be faces only (FFHQ).

## D21 (2026-12-30): Training protocol

- Items: TrueFake pre-social train split (hash split, 10% validation), categories of D17, ForwardChain sources excluded.
- Per item and per epoch, a fresh trajectory (seeded by seed, epoch, item):
  - hop count K ~ U{0..10};
  - 3 distinct hops drawn from {0..K}, ordered;
  - the chain is simulated only up to the largest drawn hop.
- Simulator: measured platform profiles (D15, D16) with the op mix 70/20/10. iOS export is added to a platform hop with probability 0.25. Screens: the two measured phones plus three generic ones.
- Each copy gets a 224 crop with offsets in multiples of 8 (D18); smaller copies are padded bottom/right.
- Loss as D12 (alpha 0.5, beta 0.5 for the main run). AdamW, learning rates 2e-4 (LoRA) and 1e-3 (CTT and heads), weight decay 0.01, 5% warmup then cosine. bf16 autocast, gradient clip 1.0. 32 trajectories (96 crops) per step, 5 epochs.
- Validation: 300 items per category. Each gets one fixed full chain to hop 10, with grid-aligned centre crops at hops 0, 1, 2, 3, 5, 7 and 10. Model selection is by the mean AUC over these hops. Hop MAE and screenshot accuracy are logged too.
- Resumable: last.pt every 250 steps (model, optimiser, scheduler, step). The sampler skips straight to the resume point, so a resumed run sees the same samples as an uninterrupted one (unit test).
- Baselines 3, 4 and 8 use the same pipeline with mode jpegblur, generic, or calibrated without the hop head, so data, budget and backbone are the same.

## D22 (2026-12-30): Which checkpoint is tested

**Observation.** In the dev run (64 images per category, 40 steps), the in-distribution TrueFake validation reached a mean AUC of 0.999 over hops 0-10 after 20 steps. With the full data it will saturate too, so it cannot rank checkpoints.

**Choice.** Every method (ChainGuard, its ablations and the trained baselines) is tested with its final checkpoint after the same budget (5 epochs). Validation metrics (AUC per hop, hop MAE, screenshot accuracy) are logged to monitor training. best.pt is kept but not used for any reported number.

**Alternatives.**
- Select on TrueFake validation. Rejected: saturated, so selection would be noise.
- Select on ForwardChain calibration images. Rejected: only 100 images, already used to fit the simulator, and too close to the test set's distribution, which would invite selection bias.

## D23 (2026-12-30): Seeds and ablation runs

**Choice.** All runs use the same data, simulator, budget (5 epochs, batch 32 trajectories × 3 views) and test protocol (D22). Only the named part changes:

| run | change from ChainGuard |
|---|---|
| chainguard s0, s1, s2 | none (seed only) |
| noctt | Compression-Trace Tokens removed (hop head and FiLM read CLIP features only) |
| beta0 | consistency loss removed (beta = 0) |
| nohop | hop head and FiLM removed. CTT then has no path to the classifier, so it is off too |
| calibcls (baseline 8) | classification loss only: no CTT, hop head, FiLM or consistency loss |

**Why this set.**
- Each ablation removes one claimed contribution, so its effect is read directly against ChainGuard s0-s2.
- calibcls isolates what the calibrated trajectories alone give, against everything ChainGuard adds on top.
- Ablations run with one seed (s0). Their gap is compared with the seed spread of ChainGuard (3 seeds), and differences smaller than that spread are not claimed.

**Not yet run.** CTT feeding only the hop head (ctt_to_film false), other beta values, and the baselines with generic chains or JPEG+blur. These come after this set, if time allows.

**Also changed.** For trained checkpoints, the test now saves the expected hop and screenshot probability with every score. These are used to study a hop-aware decision threshold without retraining.

## D24 (2026-12-31): Hop-conditioned decision threshold (HCT)

**Observation (notebook 09).** AUC stays at 0.97-1.00 to hop 10 for seed 0, seed 1 and noctt. The TPR at the fixed clean threshold collapses on screenshot chains, and how much depends on the seed:
- seed 0: simulated screenshot hop 10 at 0.17;
- seed 1 (clean threshold 4.27 vs 2.86): 0.00 from hop 7, and the real screenshot chain at 0.04 at hop 4.

Real and fake scores both drift down with the hop, so the ranking holds but one threshold cannot serve every hop.

**Choice.** The threshold becomes a function of the sharing state the model itself predicts: t(round(ĥ), ŝ > 0.5).
- ĥ is the expected hop from the CORAL head and ŝ the screenshot probability.
- Each cell is the 95th percentile of real-photo scores (target FPR 5%).
- It is fitted only on the ForwardChain calibration real photos, with their real chains and simulated chains to hop 10. No fakes and no test images are used.
- Sparse cells borrow the nearest hop bins until 40 scores are reached.
- It needs no retraining, so it applies to every run that has a hop head.

**Alternatives.**
- One fixed threshold. Rejected: shown to fail on deep screenshot chains.
- A threshold per true hop. Rejected: the true hop is unknown at test time.
- Score recalibration trained on fakes, e.g. Platt scaling per hop. Rejected: needs fake calibration data from the test domain.
- Fitting on TrueFake validation. Rejected: that is a different real-photo domain (only FORLAB/FFHQ).

**Reported.** Per-hop TPR, FPR and balanced accuracy under the fixed threshold and under HCT. AUC is unchanged by any threshold. Runs without a hop head (nohop, calibcls) can only use the fixed threshold, which is part of the argument for the hop head.
