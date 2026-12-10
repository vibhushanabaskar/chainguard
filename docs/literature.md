# Literature survey: top 20 (selected 2026-12-10)

Inclusion rule (set by the student): only papers published in Scopus-indexed venues or well-known publishers/conferences
(IEEE, CVF: CVPR/ICCV/ECCV and their workshops, Springer LNCS, ACM, NeurIPS, ICLR). arXiv-only and SSRN preprints excluded.
Ranking: closeness to ChainGuard (multi-hop sharing, robustness training, sharing-history estimation), then recency.
Venues verified by search on 2026-12-10 (REM's venue via Crossref DOI 10.1007/978-3-032-37429-5_14).
Note: ICLR proceedings are a top-tier (CORE A*) venue but historically not all are indexed in Scopus; kept as "renowned".

| # | Year | Paper | Venue | Relevance to ChainGuard |
|---|------|-------|-------|-------------------------|
| 01 | 2025 | Li et al., *Bridging the Gap Between Ideal and Real-world Evaluation: Benchmarking AI-Generated Image Detection in Challenging Scenarios* (RRDataset) | ICCV 2025 | Real multi-platform, multi-round sharing benchmark; our external test set |
| 02 | 2026 | Liu et al., *Beyond Artifacts: Real-Centric Envelope Modeling for Reliable AI-Generated Image Detection* (REM, RealChain) | ECCV 2026 (LNCS) | Chain-degradation benchmark (RealChain) with app upload/download, filters, crops and screenshots; clean-vs-degraded consistency; reports one aggregate CD score. Closest prior |
| 03 | 2026 | Gushchin et al., *NTIRE 2026 Challenge on Robust AI-Generated Image Detection in the Wild* | CVPRW 2026 | Training with chains of 1-5 random distortions; current state of practice |
| 04 | 2026 | Guillaro et al., *Quality-Aware Calibration for AI-Generated Image Detection in the Wild* (QuAD) | CVPRW 2026 | Reshared near-duplicates of the same image; synthetic crop/resize/compress chains (AncesTree) |
| 05 | 2026 | Li et al., *Detecting Compressed AI-Generated Images via Phase Spectrum Robustness* | CVPR 2026 | Difficulty-aware consistency loss for social-network-compressed images (close to our consistency term) |
| 06 | 2025 | Dell'Anna et al., *TrueFake: A Real World Case Dataset of Last Generation Fake Images also Shared on Social Networks* | IJCNN 2025 (IEEE) | Single share on Facebook/X/Telegram; our test data |
| 07 | 2024 | Karageorgiou et al., *Evolution of Detection Performance throughout the Online Lifespan of Synthetic Images* (FOSID) | ECCV 2024 Workshops (LNCS) | Detection decays with time online (uncontrolled hops) |
| 08 | 2026 | Konstantinidou et al., *Navigating the Challenges of AI-Generated Image Detection in the Wild: What Truly Matters?* (ITW-SM) | ACM MAD '26 | In-the-wild social media test set; what drives robustness |
| 09 | 2025 | Guillaro et al., *A Bias-Free Training Paradigm for More General AI-generated Image Detection* (B-Free) | CVPR 2025 | Robust training; evaluation on viral social-media images |
| 10 | 2023 | Verde et al., *Multi-Clue Reconstruction of Sharing Chains for Social Media Images* | IEEE Trans. Multimedia 25 | Recovers sharing history up to 3 steps: basis for our hop head |
| 11 | 2019 | Phan et al., *Tracking Multiple Image Sharing on Social Networks* | ICASSP 2019 (IEEE) | Up to 3 successive up/downloads traced: earliest multi-hop sharing forensics |
| 12 | 2025 | Li et al., *Is Artificial Intelligence Generated Image Detection a Solved Problem?* (AIGIBench) | NeurIPS 2025 (D&B) | Robustness to degradation across 11 detectors |
| 13 | 2026 | Mu et al., *No Pixel Left Behind: A Detail-Preserving Architecture for Robust High-Resolution AI-Generated Image Detection* (HiDA-Net) | ICLR 2026 | Resizing acts as a low-pass filter that erases traces; auxiliary JPEG quality-factor head (nearest prior to our hop head) |
| 14 | 2024 | Cozzolino et al., *Raising the Bar of AI-generated Image Detection with CLIP* | CVPRW 2024 | CLIP-based detection robust to laundered/impaired images (our backbone family) |
| 15 | 2025 | Huang et al., *SIDA: Social Media Image Deepfake Detection, Localization and Explanation with Large Multimodal Model* | CVPR 2025 | Social-media-style deepfake dataset (SID-Set); images are not actually shared through platforms |
| 16 | 2025 | Yan et al., *A Sanity Check for AI-generated Image Detection* (Chameleon, AIDE) | ICLR 2025 | In-the-wild hard cases; detectors fail |
| 17 | 2025 | Fang et al., *Forensic-MoE: Exploring Comprehensive Synthetic Image Detection Traces with Mixture of Experts* | ICCV 2025 | Expert routing for detection (related to condition-aware decisions) |
| 18 | 2024 | Tan et al., *Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection* (NPR) | CVPR 2024 | Baseline detector |
| 19 | 2023 | Ojha et al., *Towards Universal Fake Image Detectors that Generalize Across Generative Models* (UnivFD) | CVPR 2023 | Baseline; frozen CLIP + linear |
| 20 | 2023 | Zhu et al., *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image* | NeurIPS 2023 (D&B) | Training dataset |

## PDFs (downloaded 2026-12-10 to `literature/`, not in git)
- File names: `NN_Year_FirstAuthor_ShortTitle_Venue.pdf`, NN = rank above. First page of every file checked against the title.
- 18 are the published versions (CVF, NeurIPS, ICLR, IEEE Xplore and Springer via the college VPN).
- 02 (REM, ECCV 2026) and 08 (ACM MAD '26) are the authors' arXiv copies (`_author-copy`): the ECCV 2026 Springer volume
  isn't covered by the college subscription and isn't on ecva.net yet; ACM's site blocks scripted downloads.
  Cite the published versions (DOIs 10.1007/978-3-032-37429-5_14 and 10.1145/3810988.3812665).

## Excluded by the inclusion rule (preprints): cite only as related preprints if needed
- DCPT, *Degradation-Consistent Paired Training* (arXiv 2604.10102): clean/degraded consistency; closest method, unpublished.
- LITE, *Look at the Image and Trust the Expert* (arXiv 2611.41196): condition router (original / shared / recaptured).
- GlobalForge + RealDeg-Bench (arXiv 2607.14684): compound degradation chains k = 1..5.
- QAR-MoE (SSRN 7065071): quality prior + expert routing under social-media propagation, names screenshots.
- LoRA-based Pairwise Training (arXiv 2604.12307), SafeIMG (arXiv 2607.22745), So-Fake (arXiv 2505.18660).

## Impact on our novelty claims (to update the proposal)
- Per-hop / chain decay is no longer unexplored: REM (ECCV 2026) and the GlobalForge preprint evaluate generic degradation
  chains. Our distinct angle: **real** platform chains (ForwardChain) + a simulator **calibrated** on measured platform
  settings + **screenshot** hops + a learned **hop-count head**. Wording must say "first controlled study on real, measured
  sharing chains", not "first chain analysis".
- Checked 2026-12-10: screenshots alone are not new (REM's RealChain includes them), nor is an auxiliary degradation head
  (HiDA-Net's QFE). The novelty lies in the combination; see `docs/literature_survey.md` section 6.
