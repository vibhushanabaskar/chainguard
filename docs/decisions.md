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
