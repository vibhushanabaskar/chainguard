# Literature Survey: Detecting AI-Generated Images after Multi-Hop Sharing

Written 2026-12-10 from the 20 papers in `docs/literature.md` (ranked list) and `docs/literature_summaries.md`
(per-paper summaries). Numbers in [brackets] are the ranks in that list. Gap statements were checked against the PDFs
(see "Verification notes" at the end). Wording about ChainGuard describes what the method is designed and evaluated
to do; result claims must wait for our experiments.

---

## 1. Introduction

Modern text-to-image generators produce images that people cannot tell apart from photographs, and most of these images
reach their audience through messaging apps and social networks. Each time an image is forwarded, re-uploaded or
screenshotted, the platform resizes it, re-compresses it and strips its metadata, and these operations erase the
low-level traces that AI-image detectors rely on. This survey reviews four lines of work: (A) generalizable detectors,
(B) benchmarks built around real-world conditions, (C) methods that make detectors robust to compression and
degradation chains, and (D) forensics that reconstructs an image's sharing history. For each line we identify what is
still missing; Section 6 shows how ChainGuard is built to fill those gaps.

## 2. Generalizable AI-generated image detectors

**Foundation-model features.** Ojha et al. [19] (UnivFD) showed that classifiers trained end-to-end on GAN images
collapse on diffusion models, and that a linear probe on frozen CLIP ViT-L/14 features generalizes much better.
Cozzolino et al. [14] pushed this further: a linear SVM on CLIP features, trained on as few as a few dozen paired images,
reaches 90.0% mean AUC on clean images and 85.2% on post-processed ones. Forensic-MoE [17] adds generator-family
experts on a frozen CLIP backbone with an adaptive router (95.14% mean accuracy over 16 test sets).

**Low-level artefacts.** NPR [18] isolates the local pixel dependencies left by 2×2 up-sampling layers and reaches
93.3% mean accuracy over 28 generators with a 1.44M-parameter CNN. AIDE [16] mixes low-level patch experts (DCT-selected
patches, SRM filters) with semantic CLIP features.

**Training data and resolution.** B-Free [9] removes format and content shortcuts from the training set (self-conditioned
regeneration, inpainting augmentations, 504×504 unresized crops on DINOv2) and stays at about 92% bAcc on images that
went viral for 100 days. HiDA-Net [13] shows that resizing acts as a low-pass filter that destroys high-frequency
fingerprints. It therefore classifies full-coverage native-resolution tiles, and adds an auxiliary JPEG
quality-factor estimation (QFE) head so that compression cues are separated from generation cues.

**Gap A.** These detectors are trained on clean images, or on images with independent random augmentations, and
tested on single, isolated degradations. None of them models *how many times* an image has been shared, or lets that
information change the decision. HiDA-Net's QFE head estimates only the quality factor of the last JPEG save, and it is
used as a training aid, not to condition the classifier. NPR's 2×2 pixel statistics in particular are exactly what
repeated resize-and-JPEG cycles destroy: TrueFake [6] reports that NPR collapses on shared images.

## 3. Benchmarks for real-world conditions

**Clean, large-scale benchmarks.** GenImage [20] (2.68M images, 8 generators) set the standard cross-generator
protocol. It tests degradation only as single operations (low resolution, JPEG q = 65/30, blur), never as a sequence.
AIGIBench [12] retrains 11 detectors and shows that JPEG at QF 50 or added noise drives fake accuracy close to 0% for
most of them. It also shows that aggregate accuracy hides class-specific failures, which is why it reports real and
fake accuracy separately.

**In-the-wild collections.** Chameleon [16] contains AI images that fooled human annotators; 9 detectors fall to near
chance on it. ITW-SM [8] crawls 10k images natively from Facebook, Instagram, LinkedIn and X, and through more than
1,000 GPU-hours of ablations shows that the choice of backbone, training data, cropping and augmentation can raise
real-world AUC by 26.87 points. SID-Set [15] (300k images: real, fully synthetic and tampered) targets social-media-style
content with an explainable multimodal model. Its images are not actually passed through any platform; robustness is
tested with synthetic JPEG, resizing and noise.

**Benchmarks with real sharing.**
- TrueFake [6] uploads and re-downloads 180k images through the official Facebook, X and Telegram APIs, and profiles
  each platform's pipeline (e.g. Telegram QF 85 at 800 px, X QF 87 at 1200 px). Each image is shared exactly **once**.
- RRDataset [1] sends images through 2 to 6 transmission cycles across eight platforms (Telegram, WeChat, Facebook, QQ,
  WhatsApp, X, Instagram, Tinder) and adds physical re-digitization (print-scan, screen-photo). Its labels are only
  real/AI, so detectors get a single aggregate score per condition rather than accuracy as a function of the number
  of cycles.
- FOSID [7] follows four viral synthetic images online for 3 to 10 months (955 copies). Accuracy drops from the first
  to the last quarter of an image's online life (up to -15.2 AUC points), but the number and type of hops each copy went
  through are unknown.
- The NTIRE 2026 challenge [3] (42 generators, about 294k images) applies 1 to 5 sequential distortions drawn at
  random from 36 transforms. The winning teams combine large DINOv3 ensembles with heavy distortion augmentation
  (0.972 robust AUC).

**Gap B.** No benchmark gives *controlled, hop-by-hop* evidence on *real* sharing chains. Either there is a single hop
(TrueFake), a mix of cycle counts reported as one number (RRDataset), uncontrolled history (FOSID, ITW-SM, Chameleon),
or synthetic random distortions (NTIRE, GenImage, AIGIBench). Messaging apps, which are the main way images are
forwarded from person to person, are also under-represented: only RRDataset includes WhatsApp. As a result, the field
cannot answer a basic practical question: *after how many forwards does a detector stop being trustworthy?*

## 4. Robustness to compression and degradation chains

**Compression-specific methods.** CPTFormer [5] builds on the observation that JPEG quantization changes the magnitude
spectrum but keeps the phase of non-zero coefficients. It fuses phase tokens with CLIP RGB tokens, and adds a
difficulty-aware consistency loss on paired original/compressed images.

**Chain-level methods.** REM [2] is the closest prior work. It models degradation as a chain
x(k) = T_k ∘ … ∘ T_1(x) of real-world operators (app upload and download on PC or mobile, filters, stickers, cropping,
screenshots). It trains a real-only envelope model on a LoRA-tuned DINOv3 backbone, with a cross-domain consistency
term that aligns clean and chain-degraded embeddings, and introduces the RealChain benchmark (14k images). On
RealChain's chain-degraded split it reaches 84.2% balanced accuracy, 18.4 points above the next method.

**Quality-aware decisions.** QuAD [4] observes that the copies of a viral image differ in quality. It scores each
retrieved near-duplicate with a no-reference quality model, fits quality-dependent real and fake logit distributions,
and combines the copies as calibrated likelihood ratios. It also releases AncesTree, a set of synthetic
crop/resize/compress trees up to depth 5. FOSID's RASID [7] similarly averages scores from earlier copies of the same
image.

**Gap C.**
1. *Uncalibrated operators.* Chain operators are drawn from generic families with hand-picked parameter ranges
   (NTIRE, REM, AncesTree). None of them reproduces the measured settings of specific platforms: quantization tables,
   chroma subsampling, resize limits. TrueFake measures such settings but does not use them for training.
2. *Consistency without order.* Consistency losses compare a clean image with a degraded one (REM, CPTFormer). They do
   not use the order of a trajectory, i.e. that hop k-1 carries more evidence than hop k and should guide it.
3. *Quality conditioning needs several copies.* QuAD and RASID need several near-duplicates and a retrieval step at
   inference time. A user who receives a single forwarded image cannot use them.
4. *Aggregate evaluation.* REM reports one chain-degraded score; it does not show how accuracy decays with chain length
   or how many false alarms appear on real photos.

## 5. Reconstructing the sharing history

Phan et al. [11] first traced multiple sharing: a patch CNN on DCT histograms fused with JPEG header features
recognizes chains of up to three uploads across Facebook, Flickr and Twitter (39 classes). Accuracy falls from 99.9% for
one share to 36 to 50% for three. Verde et al. [10] break the combinatorial explosion of chain classes with a
backtracking cascade of classifiers that fuse DCT, compression-metadata and file-header clues, reaching 54.7% at
length 3 (81.1% with an informed cascade). They also show that some platforms (Twitter) wipe out earlier traces.

**Gap D.** Sharing-history forensics stops at three hops. It is studied only on real camera images, never combined with
AI-image detection, and relies heavily on file headers and metadata, which messaging apps rewrite and screenshots
remove completely. Nobody has tested whether *knowing* an image's history helps decide whether it is AI-generated.

## 6. Research gaps and how ChainGuard addresses them

| # | Research gap | Evidence in the literature | How ChainGuard addresses it |
|---|--------------|----------------------------|-----------------------------|
| G1 | No controlled per-hop evaluation on real sharing chains | single hop in TrueFake [6]; 2 to 6 cycles reported together in RRDataset [1]; unknown history in FOSID [7], ITW-SM [8], Chameleon [16]; one aggregate chain-degraded score in REM [2] | **ForwardChain**: 300 images (150 real, 150 fake) forwarded between real phones through WhatsApp, Instagram and Telegram, with every hop saved. We report AUC, TPR and FPR at each hop 0 to 10, plus a *forwarding half-life* (the first hop where AUC < 0.75) |
| G2 | Training degradations are generic, not calibrated to real platforms | random 1 to 5 distortions in NTIRE [3]; hand-picked operators in REM [2] and AncesTree [4]; single operations in GenImage [20] and AIGIBench [12]; TrueFake [6] profiles platforms but does not train on the profiles | A **calibrated chain simulator**: each platform op reuses quantization tables, chroma subsampling and resize limits measured from the ForwardChain calibration split (100 images, never used for testing) |
| G3 | Detectors are blind to sharing history | no history modelling in [9, 13, 14, 16–19]; HiDA-Net's QFE [13] estimates only the last JPEG quality, as a training aid; QuAD [4] and RASID [7] need several copies at inference; history forensics [10, 11] stops at 3 hops and depends on headers | A **hop head** predicts the hop count (0 to 10, ordinal) and whether a screenshot occurred, from the pixels of a *single* image, so it works without metadata. **FiLM** feeds the predicted hop distribution into the real/fake head, so the decision adapts to how degraded the image is |
| G4 | Consistency losses ignore the order of the chain | clean-vs-degraded alignment in REM [2] and CPTFormer [5] | A **hop-to-hop consistency loss**: the less-degraded copy (hop k-1) is a stop-gradient teacher for hop k, on both features (cosine) and hop distribution (KL). The model learns to keep evidence step by step along the trajectory |
| G5 | Screenshots are treated as noise or as one random op | REM [2] includes screenshots as a random post-processing op; FOSID [7] and ITW-SM [8] see them only as uncontrolled web content; [1, 3, 6] do not model them | The simulator has a **screenshot op** with real phone geometry: scaled to the display, status and navigation bars added, saved as PNG. ForwardChain has dedicated screenshot chains, and the model predicts a screenshot flag |
| G6 | False alarms on real photos after sharing are under-reported | miscalibration under shift in B-Free [9] and FOSID [7]; class-wise failures hidden by aggregate metrics in AIGIBench [12] | **FPR on real photos at every hop**, with the decision threshold fixed on clean validation data, 3 seeds and bootstrap 95% CIs |
| G7 | Messaging apps are under-studied | TrueFake [6]: Facebook, X and Telegram; [10, 11]: Facebook, Flickr and Twitter; only RRDataset [1] includes WhatsApp, and without per-hop labels | ForwardChain and the simulator focus on **WhatsApp, Instagram and Telegram**, where images are forwarded person to person |

**Positioning statement (for the paper).** Earlier work measures detector decay after sharing either on generic,
synthetic distortion chains [2, 3, 4] or on real shared images whose history is unknown or reported in aggregate
[1, 6, 7, 8]. ChainGuard is, to our knowledge, the first to (i) measure per-hop detector decay on **controlled real
forwarding chains**, (ii) train with a simulator **calibrated on measured platform settings**, including screenshot
hops, and (iii) make the detector **aware of the hop count**, predicting the sharing history from a single image and
conditioning the real/fake decision on it.

**Claims to avoid** (each is contradicted by a paper in this list):
- "first to study chain degradations": REM [2] and NTIRE [3] do.
- "first to include screenshots": REM's RealChain [2] does.
- "first auxiliary degradation-estimation head": HiDA-Net's QFE [13] is one.
- "first consistency loss for degraded images": REM [2] and CPTFormer [5] use one.

The novelty lies in the *combination*: real measured chains, calibration, hop-count conditioning and ordered
hop-to-hop consistency.

## 7. Datasets and baselines this survey leads to

- Training: GenImage SD V1.4 [20]. External tests: RRDataset transfer split [1] and TrueFake shared sets [6], plus our
  ForwardChain.
- Published baselines: UnivFD [19] and NPR [18]. CLIP linear probe in the style of [14]. Generic-chain augmentation in
  the style of NTIRE [3]. The full list of 9 baselines is in `CLAUDE.md`.
- The frequency analysis (power spectrum per hop) follows the low-pass argument of HiDA-Net [13] and the JPEG argument
  of CPTFormer [5].

## References

[1] C. Li et al., "Bridging the Gap Between Ideal and Real-world Evaluation: Benchmarking AI-Generated Image Detection in Challenging Scenarios," ICCV 2025.
[2] R. Liu et al., "Beyond Artifacts: Real-Centric Envelope Modeling for Reliable AI-Generated Image Detection," ECCV 2026, LNCS, doi:10.1007/978-3-032-37429-5_14.
[3] A. Gushchin et al., "NTIRE 2026 Challenge on Robust AI-Generated Image Detection in the Wild," CVPR Workshops 2026.
[4] F. Guillaro et al., "Quality-Aware Calibration for AI-Generated Image Detection in the Wild," CVPR Workshops 2026.
[5] K. Li et al., "Detecting Compressed AI-Generated Images via Phase Spectrum Robustness," CVPR 2026.
[6] S. Dell'Anna et al., "TrueFake: A Real World Case Dataset of Last Generation Fake Images also Shared on Social Networks," IJCNN 2025, doi:10.1109/IJCNN64981.2025.11228911.
[7] D. Karageorgiou et al., "Evolution of Detection Performance throughout the Online Lifespan of Synthetic Images," ECCV 2024 Workshops, LNCS, doi:10.1007/978-3-031-92648-8_24.
[8] D. Konstantinidou et al., "Navigating the Challenges of AI-Generated Image Detection in the Wild: What Truly Matters?," ACM MAD '26, doi:10.1145/3810988.3812665.
[9] F. Guillaro et al., "A Bias-Free Training Paradigm for More General AI-generated Image Detection," CVPR 2025.
[10] S. Verde et al., "Multi-Clue Reconstruction of Sharing Chains for Social Media Images," IEEE Trans. Multimedia, vol. 25, 2023, doi:10.1109/TMM.2023.3253389.
[11] Q.-T. Phan et al., "Tracking Multiple Image Sharing on Social Networks," ICASSP 2019, doi:10.1109/ICASSP.2019.8683144.
[12] Z. Li et al., "Is Artificial Intelligence Generated Image Detection a Solved Problem?," NeurIPS 2025 (Datasets and Benchmarks).
[13] L. Mu et al., "No Pixel Left Behind: A Detail-Preserving Architecture for Robust High-Resolution AI-Generated Image Detection," ICLR 2026.
[14] D. Cozzolino et al., "Raising the Bar of AI-generated Image Detection with CLIP," CVPR Workshops 2024.
[15] Z. Huang et al., "SIDA: Social Media Image Deepfake Detection, Localization and Explanation with Large Multimodal Model," CVPR 2025.
[16] S. Yan et al., "A Sanity Check for AI-generated Image Detection," ICLR 2025.
[17] M. Fang et al., "Forensic-MoE: Exploring Comprehensive Synthetic Image Detection Traces with Mixture of Experts," ICCV 2025.
[18] C. Tan et al., "Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection," CVPR 2024.
[19] U. Ojha, Y. Li, Y. J. Lee, "Towards Universal Fake Image Detectors that Generalize Across Generative Models," CVPR 2023.
[20] M. Zhu et al., "GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image," NeurIPS 2023 (Datasets and Benchmarks).

## Verification notes (2026-12-10)

- `literature_summaries.md` matches the ranked list in `literature.md`: same 20 papers, order, first authors and venues.
- These facts were checked in the PDF text because the gap claims depend on them:
  - RRDataset [1]: "each image underwent 2 to 6 transmission cycles", with labels Real vs. AI only.
  - REM [2]: its propagation ops include app upload/download on PC and mobile, and its post-processing includes "taking
    screenshots". Results are reported as one ND and one CD column.
  - NTIRE [3]: "1 to 5 randomly sampled consecutive distortions".
  - HiDA-Net [13]: it has a "JPEG Quality Factor Estimation (QFE)" module.
  - SIDA [15]: no platform upload or download of its images.
  - Only RRDataset [1] mentions WhatsApp.
- Typo in the source: FOSID [7] prints the first author's name as "Karageogiou". The correct spelling is Karageorgiou.
