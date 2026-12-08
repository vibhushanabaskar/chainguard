# Design decisions

Each decision: context, options considered, choice, reason. These feed the Method and
Experimental-setup sections, and answer "why didn't you do X?" reviewer questions.

| ID | Date | Decision | Paper section |
|----|------|----------|---------------|
| D1 | 2026-12-09 | Data in Google Drive, training on Colab A100 | Implementation details |
| D2 | 2026-12-09 | Tar shards copied to local disk, not reading from mounted Drive | (internal) |
| D3 | 2026-12-09 | `dev` and `full` config for every experiment | (internal) |
| D4 | 2026-12-09 | Code as an installable package with tests | Code availability |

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
