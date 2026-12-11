import filecmp
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sample_from_tars import sample, sample_from_paired, subject_of  # noqa: E402
from truefake_paired_subset import ShardWriter  # noqa: E402


def make_tar(path: Path, n_real=60, n_fake=60):
    work = path.parent / (path.name + "_src")
    for sub, n in (("real", n_real), ("fake", n_fake)):
        (work / sub).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            Image.fromarray(np.full((8, 8, 3), i % 255, np.uint8)).save(work / sub / f"{i:03d}.png")
    with tarfile.open(path, "w:gz") as tf:
        tf.add(work, arcname="data")
    return path


def test_sample_reservoir_and_filter(tmp_path):
    arc = make_tar(tmp_path / "a.tar.gz")
    rows = sample(str(arc), n=10, scan=40, out=tmp_path / "out", tag="t", seed=0, pattern=None)
    assert len(rows) == 10 and len({r["member"] for r in rows}) == 10
    df = pd.read_csv(tmp_path / "out" / "manifest.csv")
    assert len(df) == 10 and all((tmp_path / "out" / f).exists() for f in df["file"])
    assert not (tmp_path / "out" / "_tmp").exists()
    rows = sample(str(arc), n=5, scan=1000, out=tmp_path / "out2", tag="r", seed=1, pattern="/real/")
    assert all("/real/" in r["member"] for r in rows)
    # sample is reproducible given the seed
    again = sample(str(arc), n=5, scan=1000, out=tmp_path / "out3", tag="r", seed=1, pattern="/real/")
    assert [r["member"] for r in rows] == [r["member"] for r in again]


def test_select_forwardchain(tmp_path):
    pool = tmp_path / "pool"
    tags = {"truefake_forlab": 60, "rrdataset_real": 60, "truefake_sd15": 40, "truefake_sd2": 40, "truefake_flux1": 30, "truefake_sdxl": 30, "truefake_sd3": 30}
    rows = []
    for t, n in tags.items():
        (pool / t).mkdir(parents=True)
        for i in range(n):
            f = f"{t}_{i:04d}.png"
            Image.fromarray(np.random.default_rng(hash((t, i)) % 2**32).integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(pool / t / f)
            rows.append({"tag": t, "archive": f"{t}.tar.gz", "member": f"x/{f}", "file": f})
        pd.DataFrame([r for r in rows if r["tag"] == t]).to_csv(pool / t / "manifest.csv", index=False)
    own = tmp_path / "own"; own.mkdir()
    for i in range(52):
        Image.new("RGB", (40, 30), (i, 0, 0)).save(own / f"IMG_{i:04d}.jpg")
    out = tmp_path / "fc"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/select_forwardchain.py"), "--pool", str(pool), "--own", str(own),
                        "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out / "manifest.csv")
    assert len(df) == 300 and df["image_id"].is_unique
    assert (df["label"] == "real").sum() == 150
    assert (df["split"] == "calibration").sum() == 100
    assert df[df["source"] == "own_camera"]["image_id"].tolist() == [f"fc_{i:04d}" for i in range(251, 301)]
    for chain, n in {"wa_resend": 300, "mixed": 100, "wa_forward": 60, "screenshot": 60}.items():
        sub = df[df[f"in_{chain}"]]
        assert len(sub) == n and (sub["label"] == "real").sum() == n // 2
        assert len(list((out / "to_phone" / chain).iterdir())) == n
        assert (out / "chains" / chain / "chain.yaml").exists()
    # originals are byte-identical copies
    own_row = df[df["source"] == "own_camera"].iloc[0]
    assert filecmp.cmp(out / "originals" / own_row["orig_file"], own / own_row["source_member"], shallow=False)
    # per-group calibration share is ~1/3
    share = df.groupby("group")["split"].apply(lambda s: (s == "calibration").mean())
    assert share.between(0.3, 0.37).all(), share


def test_sample_from_paired_spreads_over_subjects(tmp_path):
    shards, rows = tmp_path / "shards", []
    w = ShardWriter(tmp_path / "local", shards, "presocial_Fake_X", max_bytes=4000)
    for subj in ("animals", "faces", "landscapes", "general"):
        for i in range(30):
            name = f"PreSocial/Fake/X/{subj}/{i:05d}.png"
            buf = __import__("io").BytesIO()
            Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(buf, "PNG")
            rows.append({"category": "Fake_X", "presocial_member": name, "shard": w.add(name, buf.getvalue())})
    w.close()
    assert len(list(shards.glob("*.tar"))) > 1
    man = tmp_path / "manifest_Fake_X.csv"
    pd.DataFrame(rows).to_csv(man, index=False)
    res = sample_from_paired(man, shards, 21, tmp_path / "pool", "x", seed=0, subjects="landscape|general")
    subj = pd.Series([r["subject"] for r in res]).value_counts().to_dict()
    assert subj == {"general": 11, "landscapes": 10}
    df = pd.read_csv(tmp_path / "pool" / "manifest.csv")
    assert len(df) == 21 and all((tmp_path / "pool" / f).exists() for f in df["file"])
    assert not list((tmp_path / "pool").glob("_tmp_*"))
    again = sample_from_paired(man, shards, 21, tmp_path / "pool2", "x", seed=0, subjects="landscape|general")
    assert [r["member"] for r in res] == [r["member"] for r in again]
    assert subject_of("PreSocial/Real/FORLAB/00026.jpg") == ""
