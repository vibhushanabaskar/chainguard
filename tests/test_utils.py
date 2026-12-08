import json

from chainguard.utils.config import load_config
from chainguard.utils.runlog import RunLog
from chainguard.utils.seed import set_seed


def test_config_inherit_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAINGUARD_DATA", "/d")
    (tmp_path / "base.yaml").write_text("a: 1\nb: {x: 1, y: 2}\npath: ${CHAINGUARD_DATA}/img\n")
    (tmp_path / "child.yaml").write_text("inherit: base.yaml\nb: {y: 3}\n")
    cfg = load_config(tmp_path / "child.yaml", overrides={"a": 5})
    assert cfg == {"a": 5, "b": {"x": 1, "y": 3}, "path": "/d/img"}


def test_seed_reproducible():
    import random

    set_seed(0); a = random.random()
    set_seed(0); b = random.random()
    assert a == b


def test_runlog(tmp_path):
    log = RunLog("test_run_s0", tmp_path, {"lr": 1e-4})
    log.log_metrics({"auc": 0.9}, step=1)
    meta = json.loads((tmp_path / "test_run_s0" / "run_meta.json").read_text())
    assert meta["config"] == {"lr": 1e-4}
    assert (tmp_path / "test_run_s0" / "metrics.jsonl").read_text().strip()
