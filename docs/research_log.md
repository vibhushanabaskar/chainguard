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

## 2026-12-09: ForwardChain toolkit (Phase 2 start)

**What.**
- `docs/forwardchain_protocol.md`: how the real sharing-chain dataset is collected (image composition, 4 chain types,
  app settings, safe transfer to Drive, `chain.yaml` metadata per chain).
- `chainguard/datasets/forwardchain.py` + `scripts/match_received.py`: match renamed received files to their originals by content (D5).
- `chainguard/simulator/measure.py` + `scripts/measure_platform.py`: measure what each hop did (size, JPEG quality,
  quantization tables, subsampling, unchanged-file detection) (D7).

**Why.** ForwardChain is the dataset that makes the paper unique, and its measurements calibrate the simulator.

**Tests.** 13 unit tests pass (quality estimation q = 50/75/85/95 exact; subsampling; matching 30/30 with and without
screenshot bars). End-to-end smoke test on a fake 2-hop chain recovered the exact settings (1280 px, q70, 4:2:0).
Bug found and fixed during testing: border trimming has to alternate rows and columns, or screenshot side bars survive.

**Paper section.** Datasets (ForwardChain construction); Method (simulator calibration).

## 2026-12-09: TrueFake download hit Google's per-file quota

**What happened.** The `gdown` download of the TrueFake SD3 partition failed with Google Drive's
"too many users have downloaded this file recently" quota, and the error stopped the cell (bug: the code expected
`gdown` to return None rather than raise).

**Fix.** The TrueFake cell now (1) copies each file server-side with the Drive API (`files.copy`, MD5 compared with the
source), (2) falls back to `gdown`, and (3) records failures and continues, so the cell can be re-run until all 14 files are in.
Each file's download method is recorded in `raw/truefake/_downloaded.json`.

**Paper section.** None (infrastructure); worth a line in the data-availability note: TrueFake partitions may be
temporarily rate-limited by Google Drive.

## 2026-12-10: External datasets: RRDataset and TrueFake complete, GenImage copy redone

**Outcome of `00_setup_drive.ipynb` run (Colab, CPU runtime).**
- RRDataset: 2 files, 22.28 GB, MD5 verified.
- TrueFake: all 14 files (13 partitions + authors' `best.pt`), 694.45 GB. Six came through `gdown`; the other eight
  (including SD3, which had hit the quota) through server-side Drive API copy, with no failures.
- GenImage: 0 files copied. The shortcut and our destination folder had the same name in Colab's Drive mount, so
  `rsync` copied the empty folder onto the shortcut. No data lost. Fix: recursive server-side API copy from the
  official folder ID (208 files, 656.4 GB), MD5-checked and resumable; the stale shortcut is moved to the bin afterwards.

**Storage.** ~716 GB used by datasets now; ~1.37 TB once GenImage is copied, leaving ~600 GB of 2 TB for shards/checkpoints.

**Paper section.** Datasets (sizes, partitions).

## 2026-12-10: GenImage copy: Drive daily limit

**Outcome.** The server-side copy got 30 of 208 GenImage files in; 177 were refused with `userRateLimitExceeded`.
This is most likely Drive's ~750 GB/day per-user upload/copy limit, already mostly used by the TrueFake copies.
**Action.** Added exponential backoff and a clean stop after 3 consecutive limit errors; re-run after ~24 h.
Storage is not a constraint (5.5 TB account, 0.86 TB used).
**Paper section.** None (infrastructure).

## 2026-12-10: Chain simulator built (Phase 2)

**What.** `chainguard/simulator/{profiles,ops,chain}.py`: platform re-encode, screenshot and crop ops; random chains for
training (`sample_chain`) and fixed named chains for evaluation (`apply_chain`); placeholder platform profiles in
`configs/platforms/`. `scripts/demo_chain.py`: runs 10-hop chains and reports PSNR per hop + example strips.
Design in D9; screenshot picture-region detection in D10 (also used by the ForwardChain matcher).

**Tests.** 23 unit tests pass (9 new for the simulator, 1 new matching test with simulator screenshots).

**First indication (synthetic images, PLACEHOLDER profiles; not paper results).** PSNR vs original, measured at the
original resolution:

| hop | WhatsApp-only | mixed WA/IG/TG | WA + screenshot alternating |
|-----|---------------|----------------|-----------------------------|
| 1   | 28.27 | 28.27 | 28.27 |
| 5   | 28.20 | 28.08 | 25.19 |
| 10  | 28.18 | 27.99 | 23.87 |

Re-encoding at the same settings barely changes the image after hop 1 (the plateau risk), while screenshot hops keep
removing information (each one shrinks the picture inside a new screen). If the real measurements confirm this, it supports
the paper's framing: per-hop decay is driven by resizing and screenshots, not by repeated JPEG alone.

**Bugs found and fixed while building.** (1) Drift metric compared hops at different resolutions, so smaller images
looked *better*; it now compares every hop at the original's resolution. (2) Screenshot bars with icons were not trimmed (D10).

**Paper section.** Method (simulator); Analysis (plateau vs screenshot decay), once confirmed on real data.

## 2026-12-10: Sampling from the archives and ForwardChain selection

**What.** `scripts/sample_from_tars.py` (streaming reservoir sampler for `.tar.gz`, plus a `--peek` structure check),
`scripts/select_forwardchain.py` + `configs/forwardchain.yaml` (final 300 originals, split, chain membership, phone
folders, `chain.yaml` templates), and `notebooks/01_sample_data.ipynb` (peek, candidate pool + contact sheets,
selection, ~1 GB dev sample for the laptop, first drift check on real images). Source changes and sampling bias: D11.

**Tests.** 25 pass (2 new: reservoir sampling with filter and seed reproducibility; full selection: 300 ids, 150/150,
100/200 split stratified, chain sizes 300/100/60/60 each half real, byte-identical originals).

**Paper section.** Datasets (ForwardChain composition and sampling).

## 2026-12-10: Drive daily upload limit also blocks normal uploads

**What happened.** Uploading our own photos to Drive failed. Most likely cause: Drive's ~750 GB/day per-account limit
(uploads + copies) was used up by the dataset copies, so all writes to Drive fail until it resets (~24 h).
**Change.** `notebooks/01_sample_data.ipynb` now writes to Colab local disk (`/content/cg_out`) and copies to Drive only in
its last cell (re-runnable). Own photos can be uploaded straight into the Colab session, and the phone folders are
offered as a `to_phone.zip` download, so ForwardChain collection isn't blocked.
**Lesson for the schedule.** Large Drive copies should be scheduled so they don't eat the upload budget on days
when results need to be saved.

## 2026-12-10: Literature survey: top-20 list

**What.** Selected 20 papers for the guide update, restricted to Scopus-indexed / renowned venues (venues verified by
search; REM via Crossref). List, relevance notes and excluded preprints in `docs/literature.md`.
**Finding.** REM/RealChain (ECCV 2026) and GlobalForge (preprint) already study generic degradation chains, so our
novelty wording must shift to real, measured sharing chains + calibrated simulator + screenshots + hop head.
**Paper section.** Related Work; Introduction (positioning).

## 2026-12-10: Literature survey written (feeds Related Work / Introduction)
- What: thematic survey of the 20 papers -> `docs/literature_survey.md` (4 themes, gap table G1-G7, positioning statement,
  claims to avoid, IEEE-style references). Checked `docs/literature_summaries.md` against the ranked list: consistent.
- Checked in the PDF text: RealChain (REM) already includes screenshots and real app propagation, but reports one
  aggregate score. HiDA-Net has an auxiliary JPEG-QF head. SID-Set images are not platform-shared. RRDataset uses 2-6
  cycles with real/AI labels only.
- Outcome: our novelty is the combination of real controlled per-hop chains (ForwardChain), calibration on measured
  platform settings, hop-count conditioning via FiLM from a single image, and ordered hop-to-hop consistency.
  Corrected three relevance notes in `docs/literature.md`.

## 2026-12-10: Paper draft on Overleaf (Abstract, Introduction, Literature Survey, Methodology)
- What: `paper/chainguard.tex` (IEEE Photonics Journal template `IEEEphot`, the student's Overleaf project). Filled
  abstract, keywords, introduction with 5 contributions, literature survey (4 themes + gap table G1-G7), methodology
  (formulation, ForwardChain, calibrated simulator, hop-aware detector, loss, experimental setup). Results and
  conclusion are placeholders. All values that depend on experiments are red `\tbd{}` placeholders (abstract numbers,
  measured platform table, phone models, chain lengths, matching accuracy, optimizer, selected beta).
- References: embedded `thebibliography` (the template's `thesis.bib` does not exist): 20 survey papers + 5 method
  papers (CLIP, ViT, LoRA, CORAL, FiLM). Author lists checked against PDFs; DOIs checked via doi.org API.
  Links in `docs/paper_references.docx` (same [n] order as the paper).
- Compiled on Overleaf: 0 errors, 0 warnings (6 box notices). Method details pinned down in D12.

## 2026-12-10: TrueFake paired subset (feeds Experimental setup / Datasets)
- What: decided to use only the 180k shared TrueFake images + their 60k pre-share originals (~120 GB) instead of all
  694 GB (D13). Built `scripts/truefake_paired_subset.py`: streams each archive once (pigz), pairs by file name and
  folders, writes 2 GB tar shards + `manifest_<category>.csv`, and can resume (one `_done_<category>.json` per category).
  Notebook 02 runs it in Colab with a peek and a dry run before the full extraction.
- Tests: 3 new tests (28 pass). The first version of the matcher paired unshared FLUX images with SDXL shared images of
  the same name (partial folder match), so the rule was made strict: the generator folder must agree.
- Pending: run notebook 02; check the dry-run pairing rate; record per-category counts in `docs/data.md`.
- Progress report 2 for the guide updated to describe the subset.

## 2026-12-11: Notebook 01 run, first real-image drift check, ForwardChain v1 rejected (D14)

**Notebook 02 (TrueFake paired subset), in progress.** Resumed after a Colab disconnect (finished categories are
skipped). Done so far: FLUX.1, SD 1.5 (2.24 GB), SD 2 (5.07 GB), SD 3 (8.02 GB): each 5,000 of 40,000 originals kept,
each paired on all three platforms (Facebook 5,000, Telegram 5,000, Twitter 5,000); the other 35,000 per archive were
never shared. The subset is smaller than the ~95 GB estimate.

**Notebook 01.** Archive structure confirmed (`PreSocial/Fake/<gen>/<subject>/NNNNN.png`,
`<Platform>/Fake/<gen>/<subject>/NNNNN.jpg`, RRDataset `train|val/real|ai`). Pool, 300-image selection (HEIC own photos
needed `pillow-heif`, fixed in f47c2b9), dev sample (0.44 GB) and pool were copied to Drive.

**First drift check on real pool images (32 images, PLACEHOLDER profiles; indicative, not a paper result).**
PSNR vs original (dB):

| hop | WhatsApp re-send | mixed | screenshot |
|-----|------------------|-------|------------|
| 1   | 31.68 | 31.68 | 31.68 |
| 5   | 30.89 | 29.85 | 24.82 |
| 10  | 30.40 | 29.07 | 22.94 |

Hop-to-hop PSNR for WhatsApp re-send is 48-51 dB after hop 1 (copies almost identical), so the plateau seen on
synthetic images holds on real photos; screenshot chains keep losing information.

**Problem found and fixed: ForwardChain v1 rejected.** Contact sheets showed all fakes were animals (first subject
folder of each archive) and many real images showed identifiable people. Redone as v2 (D14): content-matched
subjects (landscapes + general), StyleGAN dropped, larger pools + rejects list. New sampler `sample_from_paired`
(test: even split over subjects, byte-exact, reproducible); suite 29 passed.

**Paper section.** Datasets (ForwardChain composition; the subject-confound check is worth one sentence);
Analysis (plateau vs screenshot decay, once measured profiles replace the placeholders).

## 2026-12-14: TrueFake paired subset complete (D13)

All 10 categories done: 60,000 pre-share originals (95.2 GB), every one paired on Facebook, Telegram and Twitter
(60,000 each). Per category: 5,000 for each of the 8 generators, 10,000 each for FFHQ and FORLAB. This matches the
TrueFake paper (20k real, 25k DM, 15k GAN shared). Total footprint with the shared archives: 121.2 GB.
Counts table in `docs/data.md`. Feeds: Datasets (training source + real single-share test).

## 2026-12-16: ForwardChain v2 rejects list (D14)
- Reviewed the notebook 03 contact sheets of the v2 pool (FORLAB 150, RRDataset real 200, SD1.5 80, SD2 80, FLUX.1 / SDXL / SD3 60 each).
- Real side: removed images with identifiable people or children, public figures and political events, war or disaster scenes, visible text or logos, and near-black frames.
- Fake side: the "general" prompts often have a person as the main subject. Since the remaining real images contain no such scenes, these were removed too. That way people are not a cue that separates fake from real, and both sides cover landscapes, nature, food, objects and interiors.
- Kept after review: FORLAB 69, RRDataset 59, SD1.5 55, SD2 59, FLUX.1 42, SDXL 43, SD3 42. All are above the per-tag quotas in configs/forwardchain.yaml.
- List: configs/forwardchain_rejects.txt. Feeds: Data section (ForwardChain construction).

## 2026-12-29: ForwardChain forwarding started; per-hop check notebook
- wa_resend hop 1 done (phone A to phone B, WhatsApp, Standard quality), all 300 images uploaded to chains/wa_resend/hop1/.
- Matcher fixes before the first real check:
  - Own iPhone photos (.heic) are now readable when matching and measuring (pillow-heif).
  - Photos stored sideways with an EXIF orientation tag are rotated upright before fingerprinting. Apps apply the rotation when they send, so without this the matcher would compare a rotated copy with an unrotated original. A unit test covers it.
  - Each chain is matched only against the originals sent in that chain (manifest in_<chain> column). This matters for the 60- and 100-image chains.
- notebooks/04_check_chain.ipynb runs, for one chain:
  - a file count per hop, the matching and the measurement;
  - a plain verdict per hop: missing files, files that are not JPEG, or a WhatsApp max side over 2560 px (HD used by mistake);
  - side-by-side views of doubtful matches.
- Results are saved to Drive under results/platform/. Feeds: Data (ForwardChain), Method (simulator calibration).

## 2026-12-29: wa_resend hops 1-5 uploaded; matcher fix for plain-sky photos; two duplicate own photos
- All 5 hops of wa_resend were uploaded (300 files per hop).
- The first upload check flagged the same 5-7 images as missing in every hop, together with about 2 "repeated" and 3-5 "unclear" files. A pattern repeated identically across hops points to the checker rather than to upload mistakes. Two causes:
  1. Duplicate own photos. fc_0260 and fc_0262 are byte-identical to fc_0259 and fc_0261: the same photo was put in own_photos twice. Their WhatsApp copies are identical too.
     Decision: keep the files (re-forwarding two replacements through every chain is not worth it), but count each pair once in all per-hop results. ForwardChain therefore has 298 distinct images: 148 real (48 own) and 150 fake.
  2. Trimming on plain photos. The matcher trimmed "flat" borders before fingerprinting; this is meant to remove screenshot bars. On photos with large plain areas (plain sky: fc_0163, fc_0070; a flat wall: fc_0083) it cut into the picture, and the cut differed between the original and the compressed copy. Two flat-plain landscapes (fc_0136, fc_0167) were close to other images in the set and got mixed up as a result.
     Fix: originals are never trimmed, and received copies are trimmed only from the first screenshot hop onward (read from chain.yaml). The margin now ignores byte-identical originals.
- Check on the real originals: 270 of the 300 (the HEIC files can't be read on the laptop) were re-encoded 5 times (max side 1600, JPEG q72) and matched again. All were matched correctly, apart from the identical pair, whose swap is harmless. Lowest score 0.998, smallest margin 0.072, no manual checks needed.
- New unit test: plain-sky images after 5 re-encodes, plus an identical pair of originals.
- Notebook 04 step 1b now uses the same one-to-one matcher. It reports repeated uploads (identical copies beyond the number of identical originals), missing originals and unclear files for every hop.
- Real upload problem left: hop 5 has about 54 files uploaded twice (a run of consecutive WA numbers with "(1)") and about 53 images not uploaded. This is being fixed from the receiving phone.

## 2026-12-29: wa_resend complete and verified (first real platform measurements)
- Phones: A = iPhone 12 Pro Max, B = vivo (Android). Hops alternate A->B (1, 3, 5) and B->A (2, 4). WhatsApp Standard quality, save and re-send.
- Notebook 04 (commit d5d7bc8):
  - all 5 hops have 300 files;
  - nothing repeated and nothing missing;
  - every received file matched its original, with no manual checks needed.
- The checker briefly flagged 3 "unclear" files in hops 2 and 4. These were the iPhone copies of the two identical own photos (fc_0259/0260, fc_0261/0262), which, unlike on Android, are not byte-identical after saving on the iPhone. Step 1b now matches against every original, so these are no longer flagged.
- Measurements per hop (results/platform/wa_resend_per_hop.csv on Drive):

  hop  received on    max side (max)  JPEG quality  IJG table error  subsampling  EXIF kept  median bytes
  1    B vivo         1280            75            0.00             4:2:0        no         117.7 KB
  2    A iPhone       1280            93            1.11             4:2:0        yes        157.5 KB
  4    A iPhone       1280            93            1.11             4:2:0        yes        161.3 KB
  5    B vivo         1280            75            0.00             4:2:0        no         116.2 KB

- Readings:
  - WhatsApp Standard limits the longest side to 1280 px. It re-encodes at every hop (no file unchanged from the previous hop) and always uses 4:2:0.
  - Copies received on the iPhone are q93 with EXIF added. This looks like the iPhone re-saving the image when it goes into Photos, or when it is exported for upload. The upload method still has to be confirmed.
- Feeds: Method (simulator platform profile, WhatsApp), Results (per-hop table), and the "known risk" discussion (no plateau in re-encoding; whether the images themselves keep changing will be measured by PSNR between hops).

## 2026-12-29: mixed chain complete and verified
- Notebook 04 on mixed: 100 files in each of the 5 hops, ALL HOPS CLEAN, and every file matched its original with no manual checks needed.
- Measurements (results/platform/mixed_per_hop.csv on Drive):

  hop  app        received on  max side (max)  JPEG quality  IJG table error  subsampling  EXIF kept  median bytes
  1    WhatsApp   B vivo       1280            75            0.00             4:2:0        no         114.3 KB
  2    Instagram  A iPhone     1280            93            1.11             4:4:4        yes        163.4 KB
  3    Telegram   B vivo       1280            72            0.00             4:2:0        no         76.4 KB
  4    WhatsApp   A iPhone     1280            93            1.11             4:2:0        yes        107.1 KB
  5    Telegram   B vivo       1280            72            0.00             4:2:0        no         75.9 KB

- Readings:
  - Every hop re-encodes, and all three apps limit the longest side to 1280 px here.
  - On the vivo: WhatsApp is q75 and Telegram q72, both with standard IJG tables and 4:2:0.
  - Every copy received on the iPhone, whichever app sent it (WhatsApp in wa_resend hops 2 and 4, Instagram and WhatsApp here), has the same signature: q93, the same non-standard table (error 1.11) and EXIF added. So this comes from the iPhone's save or export step, not from the app.
  - Consequence: the platform profiles of the simulator are calibrated from the copies received on the Android phone. The iPhone save step is recorded as a separate, real-world step: "save to the iOS gallery" re-encodes at about q93. Instagram's 4:4:4 survived that step, so the iPhone re-encode keeps the incoming chroma subsampling.

## 2026-12-29: wa_forward chain complete and verified (forward button does not re-encode)
- Notebook 04 on wa_forward: 60 files in each of 3 hops, ALL HOPS CLEAN, and every file matched its original with no manual checks needed.
- Measurements (results/platform/wa_forward_per_hop.csv on Drive):

  hop  method                received on  max side (max)  quality  table error  subsampling  EXIF kept  median bytes
  1    send from gallery     B vivo       1280            75       0.00         4:2:0        no         117,119
  2    forward button        A iPhone     1280            93       1.11         4:2:0        yes        155,941
  3    forward button        B vivo       1280            75       0.00         4:2:0        no         117,119

- Readings:
  - Hops 1 and 3 have the same median size to the byte, so WhatsApp's forward button passes the stored file on without re-encoding. A forwarded image is therefore not an extra compression hop. It only becomes one when it is saved and sent again as new media.
  - This also locates the iPhone q93 re-encode. In hop 2 the iPhone's WhatsApp held the q75 file and forwarded it unchanged (hop 3 shows this). The file uploaded from the iPhone for hop 2 is nevertheless q93 with EXIF. So the re-encode happens on the iPhone when saving to Photos or exporting, outside WhatsApp.
  - To do: confirm per image that hop 3 is byte-identical to hop 1 (md5 in wa_forward_per_image.csv), and record the exact iPhone upload method.
- Feeds: Method (the simulator treats a forward as a no-op and gallery saving on iOS as its own re-encode), Discussion (what counts as a "hop" in real sharing).

## 2026-12-30: screenshot chain uploaded; matcher handles screenshots of plain and dark photos
- Screenshot chain (vivo screenshot at hop 2, iPhone screenshot at hop 4, WhatsApp between them): 60 files in each of the 5 hops, nothing repeated or missing.
- The checker flagged the same 8 images as unclear in hops 2-5 (fc_0018, 0049, 0055, 0070, 0107, 0143, 0212, 0269), always paired with the correct original but with a low score (0.04-0.95). A visual check showed every screenshot was the right picture.
  - Cause: trim_box removes flat rows and columns to find the picture inside the black screen. Along with the bars, it also removed plain sky (the wheat field, the sunset city, the river) and dark picture areas (the window frame, the night street, the dark room).
  - Fix: for hops after a screenshot, the matcher also compares fit_crops. These are the boxes where an original of a given aspect ratio sits when a gallery shows it full screen: fitted to the screen and centred, at scales 0.8-1.0 (a screenshot of a screenshot is a little smaller) and with shifts of up to 8% along the free axis. They are taken from a 320-px copy of the screenshot (about 1 s per file). The score is the higher of the trimmed and the fitted comparison. This does not depend on finding the picture's edges.
- Test on the 52 non-HEIC originals of the real screenshot chain, with the chain simulated: WhatsApp 1280/q75, vivo screenshot 1080x2408 JPEG q100, WhatsApp 1600/q93, iPhone screenshot 1284x2778 PNG, WhatsApp 1280/q75. All hops were matched correctly with no manual checks. The lowest score was 0.944 and the smallest margin 0.087.
- Notebook 04 step 1b now uses the matcher's own doubtful rule (score < 0.85 or margin < 0.05) instead of a fixed 0.95.
- Measured in the real chain (results/platform/screenshot_per_hop.csv):
  - vivo screenshot: JPEG q100, 1080x2408 (max side 2408), EXIF present.
  - WhatsApp on the iPhone side: max side 1600 for these tall images.
  - iPhone screenshot: PNG, max side 2778 (1284x2778).
  - WhatsApp to the vivo: 1280 px max side, q75.

## 2026-12-30: ForwardChain collection finished; iPhone upload path
- Screenshot chain re-checked with the fixed matcher (commit 9d86643): ALL HOPS CLEAN, and every hop matched with no manual checks needed. All four chains are now verified, and matched.csv plus the per-hop measurements are on Drive:
  - wa_resend: 300 images x 5 hops;
  - mixed: 100 x 5;
  - wa_forward: 60 x 3;
  - screenshot: 60 x 5.
- Upload path, the same on both phones: open the gallery app (vivo Gallery / iPhone Photos), select the received images, then the Share sheet, then Google Drive.
- Android shares the stored file as it is. The vivo copies carry WhatsApp's exact output (q75, standard IJG table, no EXIF), and Telegram's (q72).
- The iPhone does not. Every copy uploaded from it is q93 with the same non-standard table (error 1.11) and EXIF added, whichever app delivered the image. wa_forward showed that the iPhone's WhatsApp still held the q75 file and forwarded it unchanged, so the q93 re-encode happens in iOS, either when the image is saved into Photos or when Photos exports it to the share sheet. The data cannot yet tell these two apart.
- Consequences:
  1. The simulator's platform profiles are calibrated only from hops received on the vivo.
  2. Hops received on the iPhone include one extra light iOS re-encode (q93; the chroma subsampling of the incoming file is kept, e.g. 4:4:4 from Instagram). If it happens when saving to Photos, it is part of real sharing (a user who saves and re-sends from an iPhone gets it too), and it is modelled as its own "iOS gallery save" op. If it happens only on export, it affects only the stored copies, not the chain. Either way it is reported, and per-hop results are also shown for vivo-received hops only as a check.

## 2026-12-30: Simulator calibrated from the measurements (D15)
- Copied results/platform from Drive into the repo (12 small CSV/JSON files).
- scripts/build_platform_profiles.py generates configs/platforms/{whatsapp, whatsapp_android, telegram, instagram, ios_export}.yaml. Each file records its values and their provenance (see D15).
- Simulator changes:
  - a width limit (max_width; Instagram limits width to 1080 px);
  - composite ops inside one hop ("whatsapp+ios_export");
  - SimulatorConfig.ios_save_prob, with add-on profiles never sampled as hops of their own;
  - MEASURED_DEVICES (vivo 1080x2408 JPEG q100, iPhone 1284x2778 PNG).
- Tests: 33 pass, including new ones for the width limit, the iOS add-on and the sampler.
- Pending: Instagram encoder (ig_test), then notebook 05 (simulated vs real chains, per-hop drift).

## 2026-12-30: Instagram measured (ig_test)
- 20 photos (10 dataset images fc_0001-0010 and 10 own photos) were sent as an Instagram DM from the iPhone to the vivo and saved on the vivo. The files are kept locally in results/platform/ig_test (not in git).
- All 20 are IJG q75 (table error 0), 4:2:0, with EXIF written by the Instagram app on save. Sizes: images up to 1080 px wide keep their size; wider own photos come out 1080 px wide. This confirms the 1080 px width limit seen in the mixed chain.
- Like WhatsApp, Instagram depends on the sending phone. Sent from the vivo (mixed hop 2), the copies kept 4:4:4 chroma, whereas sent from the iPhone they are 4:2:0. There are now two profiles: instagram (iPhone sender; measured) and instagram_android (vivo sender; width and subsampling measured, quality assumed q75).

## 2026-12-30: Simulator validation pipeline (notebook 05)
- chainguard/eval/calibration.py re-creates each real chain with the calibrated simulator, on the same route:
  - which phone sent each hop and which received it;
  - "+ios_export" for copies stored on the iPhone;
  - a forward resends the app copy unchanged.
  The same chains are also run through a generic, un-calibrated simulator (JPEG q 60-95, a random size limit of 1024-2048, generic screens), the kind of augmentation used in prior work.
- Per copy, on the picture area only (for screenshots, the box where the picture sits, refined at full resolution):
  - PSNR vs the original at the copy's size;
  - PSNR vs the previous hop, at the smaller of the two sizes;
  - share of high-frequency luminance energy kept (above 0.25 cycles/px, relative to the original at the same size);
  - max side;
  - bytes;
  - PSNR between the simulated and the real copy of the same hop.
- scripts/validate_simulator.py writes per_image.csv, summary.csv, closeness.csv (mean absolute gap to the real curve, calibrated vs generic) and one figure per chain. It runs on the calibration split only (the test images stay untouched); fc_0260 and fc_0262 (duplicates) are skipped.
- Checked on the laptop with synthetic chains (made by the simulator with another seed): the calibrated copies matched the "real" ones, and the generic ones were clearly further away. 5 new unit tests; 38 tests pass.
- Small fix: a screen profile without a status bar (the measured full-screen viewers) no longer breaks the screenshot op.

## 2026-12-30: Simulator validation, first run (notebook 05) and hop-by-hop check (notebook 05b)
- Notebook 05 ran on the calibration split: 99 wa_resend, 35 mixed, 23 wa_forward and 14 screenshot images (duplicates skipped). Medians on the picture area, real vs calibrated vs generic.
- wa_forward: the calibrated simulator matches closely.
  - PSNR to the original 34.06 (real) vs 34.14 (calibrated) vs 35.14 (generic) at hop 1.
  - PSNR to the previous hop 49.0 vs 48.3 vs 39.0 at hop 2.
  - Mean absolute gap to the real curve, calibrated vs generic: 0.09 vs 1.00 dB (PSNR to original), 0.7 vs 8.0 dB (PSNR to previous hop).
  - Median PSNR of the simulated to the real copy: 50.7 vs 34.3 dB.
- wa_resend: the calibrated simulator is closer than the generic one on every measure.
  - Mean gaps: 0.68 vs 0.96 dB (PSNR to original), 2.5 vs 3.5 dB (previous hop), 0.014 vs 0.032 (high-frequency share).
  - Simulated-to-real PSNR: 40.7 vs 33.3 dB.
  - The real copies stay about 0.6-0.9 dB below the calibrated ones from hop 1 on.
- Mixed: the calibrated simulator is not closer than the generic one.
  - At hop 2 (Instagram sent from the vivo, saved on the iPhone), the real copies lose much more than simulated: high-frequency share 0.53 (real) vs 0.89, and PSNR to hop 1 35.0 vs 44.5 dB.
  - The later Telegram and WhatsApp hops match (previous-hop PSNR within 1.3 dB).
  - The Instagram-from-Android quality was assumed (q75) and not measured, because the iPhone re-encodes what it receives. It is the likely cause.
- Screenshot (14 images only): the shapes match, but real hop 1 is about 4 dB below simulated.
- A cause common to all chains: the originals were read without their colour profiles.
  - 18 of the JPEG originals and most iPhone HEIC photos embed Display P3 or Adobe RGB.
  - Converting those to sRGB changes them by 30-42 dB PSNR, the same size as the gaps.
  - The apps send sRGB, so the real copies would be compared with the wrong colours of the original.
  - Fix: chainguard.eval.calibration.load_rgb now converts embedded profiles to sRGB. A luminance-only PSNR to the original (psnry_orig) was added to separate colour from detail.
- scripts/diagnose_hops.py (notebook 05b) checks each platform hop on its own:
  - the simulator's op for hop k is applied to the real copy of hop k-1 and compared with the real copy of hop k, so errors do not accumulate;
  - it reads hop 1 with the original both raw and converted to sRGB;
  - it sweeps the Instagram-from-Android quality from 40 to 95 to fit it on the calibration images.
  The test images are not used.
- Next: fit the Instagram-from-Android quality from 05b, re-run notebook 05 with the colour fix, and report the final closeness numbers in the paper (Experimental setup: simulator calibration).

## 2026-12-30: Hop-by-hop check results (notebook 05b) and fitting run (notebook 05c)
- In notebook 05b, the simulator's step for each hop was applied to the real copy of the previous hop (calibration images). Median PSNR of the simulated to the real copy:
  - WhatsApp hop 1 from the original: identical pixels (99 dB) in all four chains for most images. The measured WhatsApp profile reproduces the app's output exactly.
  - The exceptions: 6% of images where the resized size differs by a pixel, and the 15 originals with a non-sRGB colour profile. For those 15 the result is 24.9 dB with sRGB conversion and 24.7 dB without, so the conversion alone does not explain them.
  - Steps received on the iPhone (vivo-sent WhatsApp + iOS export): 44-49 dB; Telegram: 47-49 dB.
  - Instagram sent from the vivo (mixed, hop 2): only 35.7 dB, with 0.68 of the fine detail kept (real) vs 0.99 (simulated).
  - Sweeping the IJG quality from 40 to 95 gave no setting above 36.6 dB. Qualities low enough to lose that much detail add blocking instead (high-frequency share above 1 at q50-70).
  - So the Android Instagram app smooths the picture before or while encoding, which a quality setting alone cannot reproduce.
- scripts/fit_hops.py (notebook 05c), calibration images only:
  - (A) For the WhatsApp hop-1 exceptions: colour handling (none, sRGB perceptual, sRGB relative colorimetric) by resize filter (bilinear, bicubic, lanczos, box), at the real copy's size.
  - (B) For Instagram from the vivo: a smoothing step (Gaussian blur with sigma 0.25-1.0, or downscale by 0.67-0.95 and back) by IJG quality 40-95, each followed by the iOS export.
  - Tested on synthetic chains: it recovers the true setting (no smoothing, q75, 99 dB).

## 2026-12-30: Fitting results (notebook 05c), profiles updated (D16)
- WhatsApp hop 1: 49 of 99 calibration originals are not reproduced pixel for pixel.
  - Unresized JPEG originals (500-1024 px) match at 41-57 dB. The phone decodes JPEG slightly differently.
  - Large photos resized to 1280 px match at 20-37 dB. The resampler is not pixel-aligned with Pillow's, and the iPhone HEIC photos also go through iOS colour handling.
  - Six images differed by one pixel in size. The measurements show WhatsApp always rounds the resized size down: 147/147 cases where floor and round differ, both phones. Instagram rounds to nearest (5/5).
  - Bilinear was the best resize filter for most images, with bicubic close.
  - For colour-profile originals, converting to sRGB with the perceptual intent was best.
- Instagram sent from the vivo, 35 images:
  - the best fit is IJG q45 with no extra smoothing, at 36.6 dB median PSNR to the real copy (35.7 dB at the earlier q75), luminance 40.1 dB, high-frequency share 0.60 (real 0.54);
  - blur or rescale steps before the JPEG did not help;
  - the remaining gap is reported as a limitation: the Android Instagram encoder is approximated, not reproduced.
- Changes:
  - PlatformProfile.size_rounding, set to floor for whatsapp and whatsapp_android;
  - instagram_android quality 45 (scripts/build_platform_profiles.py, IG_ANDROID_QUALITY);
  - profiles regenerated;
  - 40 tests pass.
- Next: re-run notebook 05 with the updated profiles and the sRGB loading, for the final validation numbers and figures.

## 2026-12-30: Final simulator validation (notebook 05, profiles of D16)
- Calibration split: 99 wa_resend, 35 mixed, 23 wa_forward and 14 screenshot images. Figures in results/calibration/fig_<chain>.png; per-image and summary CSVs on Drive (results/calibration/).
- Mean absolute gap to the real per-hop curve, calibrated vs generic (smaller = closer):

chain        PSNR to original   PSNR to previous hop   high-frequency share
wa_resend    0.61 vs 0.94 dB    2.45 vs 3.48 dB        0.014 vs 0.032
mixed        0.35 vs 1.83 dB    1.08 vs 2.27 dB        0.065 vs 0.225
wa_forward   0.09 vs 1.00 dB    0.71 vs 7.96 dB        0.001 vs 0.028
screenshot   1.27 vs 1.62 dB    2.74 vs 1.24 dB        0.076 vs 0.088

- Median PSNR of the simulated to the real copy of the same hop, calibrated vs generic: wa_resend 40.7 vs 33.4, mixed 34.7 vs 31.4, wa_forward 50.7 vs 34.3, screenshot 31.4 vs 30.3 dB.
- The calibrated simulator is closer than the generic one on 11 of the 12 measures. The exception is the previous-hop PSNR of the screenshot chain.
- Effect of the D16 fixes on the mixed chain: the high-frequency gap fell from 0.301 to 0.065, and the PSNR-to-original gap from 1.77 to 0.35 dB.
- The screenshot chain is the weakest. It has only 14 calibration images, mostly large phone photos; real hop 1 is 4 dB below simulated for them (resampler and colour handling, D16), and the screenshot-to-picture alignment adds error. I report it with that caveat.
- Plateau (CLAUDE.md, known risk), real copies:
  - wa_resend: PSNR to the original falls only from 33.65 dB at hop 1 to 33.04 dB at hop 5, and the high-frequency share stays at 0.91-0.95. After the first hop, each WhatsApp re-send changes the picture little.
  - mixed: almost all the loss happens at hops 1-2 (to 31.03 dB, high-frequency share 0.53), then it stays flat (30.73 dB at hop 5).
  - screenshot: still degrading at hop 5 (high-frequency share 0.31-0.36).
- Decision: real hops 6-10 are not collected.
  - Platform-only chains have already levelled off by hop 5, so further real hops would add little new information.
  - Hops 6-10 are produced by the validated simulator, and real-data evaluation stays at hops 0-5 on the 200 test images.
  - The plateau also means the hop count of a WhatsApp-only chain is hard to tell apart after hop 1-2. Hop-estimation MAE is reported per chain type with this in mind (Results, Discussion).

## 2026-12-30: Training data decided (D17), published detectors per hop (notebook 06), CTT proposed (D18)
- Training data: TrueFake pre-social partitions (D17), with the ForwardChain source images excluded. Planned held-out generators: FLUX.1, SD 3, StyleGAN 1-3.
- chainguard/models/baselines.py runs three published detectors with their released weights and their own test-time preprocessing, read from each repository's code (D19):
  - UnivFD (Ojha et al., CVPR 2023): OpenAI CLIP ViT-L/14 image embedding plus a linear layer (fc_weights.pth); centre crop 224, no resize, CLIP normalisation.
  - NPR (Tan et al., CVPR 2024): residual x - up(down(x)) (nearest, factor 0.5) into a ResNet-50 truncated after layer2 (NPR.pth); native resolution cropped to even size; ImageNet normalisation.
  - R50-E2P (TrueFake, IJCNN 2025): torchvision ResNet-50 with a stride-1 7x7 stem, a 2048-128 bottleneck and a prototype scoring layer (best.pt, bare state_dict); native resolution; ImageNet normalisation.
    - The score is a logit trained with BCEWithLogits, positive = fake, so the threshold is 0.
    - Its scoring layer is checked against the repository's formula in a unit test.
    - It was trained on TrueFake StyleGAN2, SDXL, FFHQ and FORLAB, so its results are also given without the FORLAB and SDXL ForwardChain sources.
- NPR and R50-E2P inputs are centre-cropped to at most 1024 px per side (memory).
- chainguard/eval/metrics.py:
  - rank-based AUC (equal to scikit-learn's in a test);
  - TPR, FPR and balanced accuracy at a threshold;
  - percentile bootstrap 95% CIs (1000 resamples within each class);
  - forwarding half-life.
- scripts/eval_baselines.py (notebook 06, T4 GPU), on the ForwardChain test split:
  - real copies, hops 0-5;
  - calibrated simulated copies to hop 10 on the wa_resend, mixed and screenshot routes (repeated cyclically) and on random chains with the training op mix.
  - Thresholds: native (0), and "clean", fixed at 5% FPR on the calibration-split real originals.
- Proposed component, Compression-Trace Tokens (D18): block-DCT coefficient histograms turned into a few tokens for the hop head and FiLM, plus JPEG-grid-aligned crops. About 0.2M parameters.
- ChainGuard model written (chainguard/models/chainguard.py, losses.py):
  - HF CLIP ViT-B/16, frozen, with peft LoRA r8 on q/v.
  - CTT branch: fixed orthonormal 8x8 block DCT of luminance; linear-interpolated integer-bin histograms over -32..32 plus 2 overflow bins, per frequency; square root; shared bin projection plus frequency embedding; MLP to 2 tokens of 192. 273k parameters, about 0.3% of the ViT-B/16 backbone.
  - CORAL hop head (10 cumulative logits) with a screenshot logit.
  - FiLM from [hop distribution, screenshot probability, CTT], zero-initialised (identity at start).
  - Ablation switches: use_ctt, ctt_to_film, use_film, use_hop_head.
  - Loss: BCE + alpha (CORAL + screenshot BCE) + beta, where beta weighs, over ordered pairs of the same trajectory, (1 - cos to the stop-gradient lower-hop feature) + KL(stop-gradient q_lower || q_higher) on real/fake.
- A unit test checks the physical cue CTT relies on. After a JPEG save with a flat step-6 table, 78% of the (1,1)-frequency histogram mass falls exactly on multiples of 6, against under 30% in the unsaved image.
- Training-data trap to handle in the loader (planned decision): TrueFake FORLAB reals are camera JPEGs, while the generated images are PNG. A model could learn "JPEG history = real". All training originals of both classes will be resized to a common size range and saved as high-quality JPEG before the chain, so format is not a cue.
- 54 tests pass.

## 2026-12-30: Published detectors per hop (notebook 06, A100), first results
- Run on the 200 ForwardChain test images: real copies to hop 5 (3 for wa_forward), simulated copies to hop 10.
- "clean" thresholds (5% FPR on calibration-split real originals): NPR -6.34, R50-E2P 0.19.
- UnivFD result invalid. open_clip's "ViT-L-14" config uses GELU, but the OpenAI weights need QuickGELU, so its features were wrong (open_clip warned, and the hop-0 AUC was 0.49). Fixed in baselines.py ("ViT-L-14-quickgelu"). It is re-run alone in notebook 06b and merged; the first run is backed up as results/baselines/_run1 on Drive.
- NPR collapses after one share:
  - AUC 0.997-1.000 at hop 0, then 0.52-0.56 at hop 1 on every real chain;
  - it stays at chance to hop 10 in simulation, with TPR 0 at the clean threshold;
  - the iPhone-screenshot hop (PNG, upscaled) flags almost every image as fake: FPR 0.96 on real photos at real screenshot hop 4.
  - The perfect hop-0 score partly reflects format (ForwardChain fakes are PNG, most reals camera JPEG). That is the shortcut our training removes (format equalisation).
- R50-E2P (TrueFake authors) degrades and does not recover:
  - AUC 0.95-0.97 at hop 0, 0.75-0.88 at hop 1, and 0.73-0.79 at real hop 5;
  - without its own training sources (FORLAB, SDXL): 0.92-0.96 at hop 0 and 0.70-0.86 at hop 1, so the half-life is 1 hop on wa_resend, mixed and wa_forward and 3 hops on screenshot;
  - in simulation to hop 10, WhatsApp-only levels off (AUC 0.77, TPR 0.61), while mixed, random and screenshot routes keep falling (AUC 0.69-0.71 at hop 10, TPR 0.15-0.30);
  - FPR on real photos rises from 0.04-0.06 at hop 0 to 0.10-0.15 at hop 1 on real chains.
- Simulated and real copies give similar detector curves for R50-E2P (e.g. wa_resend AUC 0.766-0.776 real vs 0.773-0.788 simulated at hops 1-5). This supports using the simulator for hops 6-10.
- Feeds: Introduction (motivation), Results (baselines per hop), Discussion (format shortcut, plateau).

## 2026-12-30: UnivFD re-run with the correct CLIP (notebook 06b)
- Re-run alone with "ViT-L-14-quickgelu" (exact OpenAI CLIP ViT-L/14) on the same test copies (the simulator is deterministic given the seed), then merged.
- NPR and R50-E2P rows are unchanged. Clean threshold for UnivFD: 5% FPR on calibration real originals.
- UnivFD does not transfer to these generators:
  - AUC at hop 0 is 0.24-0.35 (below chance: real camera photos score as more fake than the diffusion images);
  - after sharing it is 0.50-0.62;
  - TPR at the clean threshold is 0-4% at almost every hop.
- UnivFD was trained on ProGAN only, so this matches its reported weakness on later diffusion generators. Its preprocessing (centre crop 224, no resize, CLIP normalisation) and score convention (sigmoid of fc = P(fake)) follow its validate.py exactly. The below-chance AUC is the detector's own behaviour and is reported as is; it is not flipped.
- Baseline summary for the paper:
  - NPR collapses to chance at hop 1;
  - R50-E2P keeps an AUC of 0.70-0.79 but loses most of its TPR on mixed and screenshot routes;
  - UnivFD fails even before sharing.

## 2026-12-30: Training pipeline (notebook 07, dev)
- chainguard/datasets/truefake.py:
  - reads the paired TrueFake shards by byte offset (one cached index per shard);
  - deterministic hash split;
  - excludes ForwardChain sources.
- chainguard/datasets/trajectories.py and torch_data.py:
  - format equalisation (D20);
  - on-the-fly trajectories with 3 views (D21);
  - grid-aligned crops;
  - chain modes for the baselines (calibrated, generic, jpegblur, none);
  - fixed validation chains;
  - a resumable epoch sampler.
- scripts/train.py:
  - config-driven (configs/train/base.yaml, chainguard_dev.yaml, chainguard_full.yaml) with overrides;
  - saves only trainable weights;
  - per-hop validation, best.pt by mean validation AUC, last.pt for resuming.
- Laptop check with a tiny random backbone:
  - the loop runs, loss components are finite, validation and checkpoints work;
  - resume continues from the saved step;
  - about 5 trajectories/s in one CPU process, so roughly 40-50/s is expected with 10 Colab workers, about an hour for 5 epochs.
- eval_baselines.py --checkpoints scores a trained checkpoint on ForwardChain hop by hop, like the published detectors.
- 62 tests pass.
- Notebook 07, first dev run (T4, 2 CPUs):
  - data loading worked: 320 train and 80 validation items, 200 ForwardChain sources excluded;
  - CLIP ViT-B/16 loaded; the text-encoder keys reported as unexpected are expected, since only the vision tower is used;
  - 87.4M parameters in total, 1.56M trainable (LoRA, CTT and heads), CTT 273k.
- First step failed: under autocast the DCT convolution returned half precision and the histogram scatter_add needs matching dtypes.
- Fix:
  - the CTT histogram runs in float32 with autocast disabled (the DCT is exact);
  - precision is picked automatically: bf16 where the GPU supports it natively (A100), otherwise fp16 with GradScaler loss scaling (T4);
  - regression test added (forward and backward under CPU bf16 autocast).
- 63 tests pass.

## 2026-12-30: Dev training run OK (notebook 07, T4, 2 CPUs)
- Config dev: 64 items per category (320 train, 80 validation), 40 steps of 8 trajectories (24 crops), fp16 with loss scaling.
- About 4-6 trajectories/s with only 2 CPUs; data loading is the bottleneck.
- Classification loss fell from 0.40 to about 0.15, the hop loss from 0.72-1.16 to 0.46, and the consistency term stayed at 0.3-1.0.
- TrueFake validation: mean AUC over hops 0-10 of 0.999 already at step 20. Hop MAE 2.3-2.5 and screenshot accuracy 0.61-0.65 (still undertrained). The saturation leads to D22.
- Resume: the second call continued at step 40 and ran to step 80.
- Checkpoints: best.pt 6.3 MB (trainable weights only), last.pt 18.8 MB (with optimiser state).
- Scored on 20 ForwardChain test images with 3 simulated hops: AUC 0.81-1.00 (small sample, smoke test only). The trained-checkpoint path works.
- train.py now also writes final.pt at the end of training, the checkpoint used for testing (D22).
- Notebook 08: full ChainGuard run, seed 0, A100.
  - Shards of the training categories are copied to the local disk (about 59 GB).
  - 5 epochs with batch 32 trajectories (96 crops).
  - Then tested on ForwardChain (real hops 0-5, simulated to 10) and merged with the three published detectors.

## 2026-12-30: First full ChainGuard run (notebook 08, A100 80 GB, 12 CPUs)
- Run chainguard_truefake_beta0.5_s0 (configs/train/chainguard_full.yaml, seed 0, commit cd2afca).
  - 31,430 training and 1,500 validation originals; 200 ForwardChain sources excluded.
  - 4,910 steps (5 epochs, 32 trajectories × 3 views), bf16, about 33 trajectories/s.
  - Copying the 32 training shards (58.9 GB) took 813 s.
- Training curves:
  - loss 0.87 at step 50, about 0.35-0.5 at the end;
  - validation hop MAE 1.73 → 1.30, screenshot accuracy 0.88 → 0.94;
  - validation AUC 0.999-1.000 throughout (saturated, as expected: D22).
- Test on ForwardChain (199 test images; final.pt; threshold "clean" = 2.855, 5% FPR on calibration real originals).
  - ChainGuard AUC per hop:
    - real chains, hops 0-5: mixed 0.994-1.000, screenshot 0.991-1.000, wa_forward 1.000, wa_resend 0.994-0.997;
    - simulated chains to hop 10: wa_resend 0.993-0.997, mixed ≥ 0.983, screenshot ≥ 0.979, random ≥ 0.970.
  - Half-life (AUC < 0.75): never reached on any chain. For comparison: NPR 1 hop everywhere; R50-E2P 2-4 hops on mixed/screenshot/random and 1 hop on its unseen sources; UnivFD below chance from hop 0.
  - FPR on real photos at the clean threshold: 0.06-0.15 on real chains (wa_forward 0.10-0.15 on 20 reals), 0.00-0.07 on simulated chains.
  - TPR at the clean threshold:
    - stays 0.94-1.00 on real wa_resend, mixed and wa_forward;
    - real screenshot chain: 1.00 → 0.65 by hop 5;
    - simulated screenshot: 0.98 → 0.17 at hop 10; simulated random: 0.98 → 0.59.
- Reading:
  - On screenshot-heavy chains the ranking (AUC) holds, but scores shift downward with depth, so a single clean threshold loses fakes. A threshold or score correction conditioned on the predicted hop or screenshot state is the natural follow-up; the hop head already predicts both.
  - The three training generators (SD1.5, SD2, SDXL) and FORLAB reals are among the test sources. The headline must therefore be split into unseen generators (FLUX.1, SD3) and non-TrueFake reals (RRDataset, own camera): scripts/analyze_subsets.py.
- Results on Drive: results/main/chainguard_truefake_beta0.5_s0/ (scores.csv, per_hop.csv, half_life.csv, thresholds.json, figures, train_metrics.jsonl).

## 2026-12-30: Held-out-generator check of the first ChainGuard run (scripts/analyze_subsets.py)
- Test sources (199 images):
  - fakes: SD1.5 27, SD2 23, SDXL 17, FLUX.1 16, SD3 17;
  - reals: FORLAB 32, RRDataset 35, own camera 32.
- Subset unseen_gen: only FLUX.1 and SD3 fakes (no detector trained on them) vs all reals. ChainGuard AUC:
  - real chains, hops 0-5: 0.987-1.000;
  - simulated to hop 10: wa_resend ≥ 0.985, screenshot ≥ 0.980, mixed ≥ 0.965, random ≥ 0.956.
  - Comparison, same subset: R50-E2P 0.61-0.76 after hop 1; NPR 0.38-0.68 after hop 1; UnivFD 0.23-0.71.
- Subset strict: FLUX.1/SD3 fakes vs RRDataset and own-camera reals only (nothing from any training partition). ChainGuard AUC is still ≥ 0.98 on real chains and ≥ 0.94 on simulated chains to hop 10.
- The advantage is therefore not explained by seeing the test generators in training.
- False alarms of ChainGuard by real source (originals plus real chains, clean threshold):
  - own camera 0.000 (302 copies), FORLAB 0.007 (296), RRDataset reals 0.185 (336).
  - All 6 flagged originals are RRDataset reals.
  - The FPR is thus a domain effect of the RRDataset real images, not of sharing. To inspect: their content, size and earlier compression.
- The TPR drop on screenshot-heavy chains remains (unseen_gen, simulated screenshot: 0.94 → 0.12 at hop 10), while AUC stays at 0.98. It is a calibration shift, not a loss of ranking.
- Output: results/main/chainguard_truefake_beta0.5_s0/per_hop_subsets.csv.

## 2026-12-30: Seeds and ablation queue (notebook 09)
- New configs:
  - configs/train/ablation_noctt.yaml, ablation_beta0.yaml, ablation_nohop.yaml;
  - configs/train/baseline_calib_cls.yaml (baseline 8). Run set and reasons in D23.
- Test output: scripts/eval_baselines.py now writes hop_pred (expected hop from the CORAL head) and shot_prob into scores.csv for trained checkpoints. TrainedChainGuard.predict returns them.
- Notebook 09 is a resumable queue:
  - re-test seed 0 (to get hop_pred and shot_prob), then seed 1, noctt, beta0, nohop, calibcls, seed 2;
  - at most 2 training runs per session; finished runs are skipped;
  - results go to results/main/<run_id>/ on Drive.
- Test added: every training config builds, run ids are distinct, and the predict extras appear only when a hop head exists. Model and baseline tests pass.

## 2026-12-31: Notebook 09, session 1 (L4 GPU, 12 CPUs): seed 0 re-test, seed 1, noctt
- Machine: L4, bf16, about 28-32 trajectories/s, similar to the A100. Copying the shards took 1,044 s. Both trainings ran the full 4,910 steps.
- seed 0 re-test: identical to notebook 08 (AUC to 3 decimals; clean threshold 2.859 vs 2.855).
- seed 1 (clean threshold 4.273), AUC:
  - real chains: 0.995-1.000;
  - simulated to hop 10: wa_resend ≥ 0.996, mixed ≥ 0.987, screenshot ≥ 0.983, random ≥ 0.977.
  - FPR 0.00-0.05.
  - TPR at the clean threshold collapses on screenshot chains: real screenshot 1.00 → 0.04 at hop 4; simulated screenshot 0.00 from hop 7; random 0.14 at hop 10.
- noctt (clean threshold 3.385):
  - AUC is equal to seed 0 within 0.01 at every hop and chain (simulated random hop 10: 0.973 vs 0.974).
  - TPR on screenshot chains is lower than seed 0: real screenshot hop 5 at 0.39 vs 0.65; simulated screenshot hop 10 at 0.03 vs 0.17.
- Reading:
  - CTT does not change the ranking (AUC). Any CTT effect must be looked for in the threshold-dependent numbers and in hop estimation, against the seed spread.
  - The seed spread of the fixed-threshold TPR is large, which motivates D24 (hop-conditioned threshold).
- Added:
  - eval_baselines.py --cal-chains writes cal_scores.csv: calibration real photos with their real and simulated chains, with hop_pred and shot_prob;
  - scripts/hop_threshold.py (HCT, D24) writes per_hop_hct.csv and hct_cells.json; tests/test_hop_threshold.py;
  - notebook 09 now re-tests finished runs with calibration chains and applies HCT after every test.
- 66 tests pass.

## 2026-12-31: Notebook 09, session 2 (L4): re-tests with calibration chains, beta0, nohop
- Calibration chains: 2,396 scores from the 49 calibration real photos (originals, their real chains, 4 simulated routes to hop 10), about 2 min per model.
- Hop-conditioned threshold (HCT, D24). Means over hops 1-10 and all real and simulated chains, fixed clean threshold → HCT:

| run | balanced acc. | TPR | FPR | balanced acc., screenshot chains |
|---|---|---|---|---|
| chainguard s0 | 0.899 → 0.916 | 0.848 → 0.859 | 0.050 → 0.027 | 0.817 → 0.877 |
| chainguard s1 | 0.823 → 0.917 | 0.651 → 0.846 | 0.005 → 0.011 | 0.651 → 0.872 |
| noctt s0 | 0.870 → 0.927 | 0.778 → 0.880 | 0.038 → 0.026 | 0.743 → 0.889 |
| beta0 s0 | 0.944 → 0.909 | 0.943 → 0.850 | 0.055 → 0.033 | 0.947 → 0.888 |

- HCT reading:
  - For the three runs with strong score drift, HCT raises balanced accuracy, mostly on screenshot chains (s0 simulated screenshot hop 10: TPR 0.17 → 0.65), and evens out the seeds (s0 and s1 both about 0.917).
  - The test FPR under HCT (1-3%) is below the 5% target: the cells, fitted on 49 photos, are conservative. This costs some TPR on WhatsApp/mixed chains.
  - For beta0, which has little drift, HCT lowers balanced accuracy. It only pays off where drift exists.
- beta0 s0 (clean threshold 3.964):
  - AUC 0.992-1.000 on real chains and ≥ 0.975 simulated to hop 10, the same as ChainGuard.
  - Fixed-threshold TPR stays high on screenshot chains: real screenshot hop 5 at 0.913 (s0 0.652, s1 0.174); simulated screenshot hop 10 at 0.89 (s0 0.17, s1 0.00).
- nohop s0 (clean threshold 3.040):
  - AUC 0.986-1.000 on real chains and ≥ 0.969 simulated.
  - Fixed-threshold TPR on simulated screenshot hop 10 is 0.59.
- Reading so far (single-seed ablations, so it must be checked against the seed spread):
  - The AUC of every variant is within about 0.01 of ChainGuard at every hop: CTT, hop head/FiLM and the consistency loss do not change the ranking on ForwardChain.
  - The threshold-dependent behaviour differs strongly, and even between seeds of the same model (s0 vs s1). The score drift on screenshot chains is largest with the consistency loss on; the beta0 run hardly drifts.
  - What gives the large gain over the published detectors is still to be separated: the calibrated trajectories alone (calibcls, next session) against the added components.
  - ForwardChain may be too easy to separate the variants by AUC (≥ 0.97 for all). External tests are needed: TrueFake social-media shared sets, RRDataset transfer, and the strict held-out subset.
- Local copies of the notebook runs were renamed to 09_seeds_ablations_session1/2.ipynb (not in git).

## 2026-12-31: Notebook 09, session 3 (A100 40 GB): calibcls (baseline 8) and ChainGuard seed 2. Queue complete
- calibcls s0: LoRA-CLIP with classification loss only, on the same calibrated trajectories. 0.49M trainable parameters (ChainGuard 1.56M). Clean threshold 4.721.
  - AUC 0.994-1.000 on real chains; simulated to hop 10: wa_resend ≥ 0.993, mixed ≥ 0.984, screenshot ≥ 0.975, random ≥ 0.972. The same as ChainGuard.
  - Fixed-threshold TPR shows no collapse: real screenshot hop 5 at 0.87; simulated screenshot hop 10 at 0.93; random 0.85.
  - FPR 0.03-0.12, flat over hops.
- chainguard s2 (clean threshold 3.101):
  - AUC 0.986-1.000 on real chains and ≥ 0.972 simulated.
  - Fixed-threshold TPR drift as in s0 and s1: simulated screenshot hop 10 at 0.07, real screenshot hop 5 at 0.65.
  - HCT recovers it: simulated screenshot hop 10 at 0.56, random hop 10 at 0.43 → 0.79.
- Combined reading over all 7 runs (ForwardChain test):
  - Ranking (AUC): every variant is ≥ 0.97 at every hop to 10, within about 0.01 of each other, including calibcls. On this test, the gain over the published detectors comes from training on calibrated sharing trajectories. CTT, the hop head/FiLM and the consistency loss add no AUC.
  - Score drift on screenshot chains: present in all three ChainGuard seeds and in noctt (all with the hop head plus consistency); weaker in nohop; absent in beta0 and calibcls. The consistency loss (beta = 0.5) together with the hop head is the likely cause.
  - The hop head brings its own output: hop count within about 1.3 hops (validation MAE) and screenshot state at about 94% (validation), which a plain classifier cannot give. With HCT it also repairs its own drift.
- Open question, to be answered next: does *calibration* matter, or would any sharing augmentation do? Notebook 10 trains the same classification-only model with generic chains, with JPEG+blur, and with no sharing augmentation.
  - New configs configs/train/baseline_{generic,jpegblur,none}_cls.yaml.
  - Each was smoke-trained on the laptop (tiny backbone, 5 steps).
- External tests (TrueFake social-media shared sets, RRDataset transfer) come after notebook 10, with all runs.
