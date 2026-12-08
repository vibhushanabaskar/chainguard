# ChainGuard

Hop-aware detection of AI-generated images under multi-hop, cross-platform sharing chains
(WhatsApp / Instagram / Telegram forwards and screenshots).

- Project brief, method, data and conventions: [CLAUDE.md](CLAUDE.md)
- Research log (what we did, why, results): [docs/research_log.md](docs/research_log.md)
- Design decisions: [docs/decisions.md](docs/decisions.md)
- Experiment registry: [docs/experiments.md](docs/experiments.md)
- Datasets: [docs/data.md](docs/data.md)

## Setup (laptop, for development)
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pytest
```

## Compute
Training and large evaluations run on Google Colab (A100), with all data in Google Drive.
Start with `notebooks/00_setup_drive.ipynb`.
