"""Per-run record keeping: every run writes its config, git commit, environment and metrics
next to its outputs, so any number in the paper can be traced back to the exact run."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    return env


class RunLog:
    def __init__(self, run_id: str, out_root: str | Path, config: dict):
        self.run_id = run_id
        self.dir = Path(out_root) / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "run_id": run_id,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "commit": git_commit(),
            "env": environment(),
            "config": config,
        }
        (self.dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        rec = {"step": step, **metrics}
        with open(self.dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
