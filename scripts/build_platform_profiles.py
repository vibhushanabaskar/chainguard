"""Build the simulator's platform profiles from the ForwardChain measurements (calibration step).

Usage:
  python scripts/build_platform_profiles.py [--meas results/platform] [--out configs/platforms]
Inputs (written by scripts/measure_platform.py via notebook 04, copied from Drive):
  <chain>_per_image.csv, <chain>_tables.json for wa_resend, mixed, wa_forward, screenshot;
  optional <meas>/ig_test/*.jpg: Instagram DM copies received on the Android phone (measured directly).
Outputs: one YAML per profile (whatsapp, whatsapp_android, telegram, instagram, instagram_android, ios_export) with the values
and where each came from.

Rules used (see docs/decisions.md D15):
- Phones: A = iPhone 12 Pro Max, B = vivo (Android); which phone received each hop is listed in RECEIVED_ON.
- Android stores received files byte for byte, so encoder settings (tables, quality, subsampling) are read only
  from hops RECEIVED ON THE VIVO (odd hops). Copies received on the iPhone were re-encoded by iOS on save/export
  (q93, same table whatever the app): that re-encode becomes its own profile, ios_export.
- Resize limits are read from images that were actually shrunk (input larger than output); iOS does not resize,
  so sizes are valid on both phones.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chainguard.simulator.measure import estimate_quality, measure  # noqa: E402

CHAINS = ["wa_resend", "mixed", "wa_forward", "screenshot"]
# Phone that RECEIVED (or, for a screenshot hop, took) each hop's copy, as the chains were run (A = iPhone, B = vivo).
# Screenshot hops stay on the same phone, so the chains do not simply alternate by hop parity.
RECEIVED_ON = {
    "wa_resend":  {1: "vivo", 2: "iphone", 3: "vivo", 4: "iphone", 5: "vivo"},
    "mixed":      {1: "vivo", 2: "iphone", 3: "vivo", 4: "iphone", 5: "vivo"},
    "wa_forward": {1: "vivo", 2: "iphone", 3: "vivo"},
    "screenshot": {1: "vivo", 2: "vivo", 3: "iphone", 4: "iphone", 5: "vivo"},
}
OTHER = {"vivo": "iphone", "iphone": "vivo"}
IG_ANDROID_QUALITY = 45   # fitted in notebook 05c (scripts/fit_hops.py), calibration images only


def load(meas: Path) -> tuple[pd.DataFrame, dict]:
    d = pd.concat([pd.read_csv(meas / f"{c}_per_image.csv") for c in CHAINS if (meas / f"{c}_per_image.csv").exists()])
    d = d.sort_values(["chain", "image_id", "hop"]).reset_index(drop=True)
    g = d.groupby(["chain", "image_id"])
    d["prev_w"], d["prev_h"] = g["width"].shift(), g["height"].shift()
    d["prev_max"] = d[["prev_w", "prev_h"]].max(axis=1)
    d = d[d["hop"] > 0].copy()
    d["received_on"] = [RECEIVED_ON[c][int(h)] for c, h in zip(d["chain"], d["hop"])]
    d["sender"] = [r if op == "screenshot" else OTHER[r] for r, op in zip(d["received_on"], d["op"])]
    tables = {c: json.loads((meas / f"{c}_tables.json").read_text()) for c in CHAINS if (meas / f"{c}_tables.json").exists()}
    return d, tables


def common_table(tables: dict, hops: list[tuple[str, int]]) -> tuple[list, list, int, int]:
    """Most common (luma, chroma) table over the given (chain, hop) pairs; returns tables, its count, total."""
    cnt, total = Counter(), 0
    for c, h in hops:
        for t in tables.get(c, {}).get(str(h), []):
            cnt[json.dumps([t["luma"], t["chroma"]])] += t["count"]; total += t["count"]
    key, n = cnt.most_common(1)[0]
    luma, chroma = json.loads(key)
    return luma, chroma, n, total


def size_limit(rows: pd.DataFrame, col: str) -> tuple[int | None, int]:
    """Limit = the output value of images that were shrunk (input bigger than output on that side)."""
    shrunk = rows[(rows["prev_max"] > rows["max_side"]) | (rows["prev_w"] > rows["width"])]
    if shrunk.empty:
        return None, 0
    return int(shrunk[col].max()), len(shrunk)


def rounding_rule(rows: pd.DataFrame) -> tuple[str, int, int]:
    """How the shrunk image's short side is rounded: 'floor' or 'round', decided on the shrunk images where the two
    rules give different sizes. Returns (rule, cases where floor was right, cases where the rules differ)."""
    sh = rows[(rows["prev_max"] > rows["max_side"] + 1)]
    if sh.empty:
        return "round", 0, 0
    big = sh[["prev_w", "prev_h"]].max(axis=1); small = sh[["prev_w", "prev_h"]].min(axis=1)
    exact = small * sh["max_side"] / big
    out_small = sh[["width", "height"]].min(axis=1)
    differ = np.floor(exact) != np.round(exact)
    n_floor = int(((np.floor(exact) == out_small) & differ).sum())
    n = int(differ.sum())
    return ("floor" if n and n_floor > n / 2 else "round"), n_floor, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", default="results/platform")
    ap.add_argument("--out", default="configs/platforms")
    a = ap.parse_args()
    meas, out = Path(a.meas), Path(a.out)
    d, tables = load(meas)
    profiles = {}

    def hops_of(op, received_on=None, sender=None):
        r = d[d["op"] == op]
        if received_on: r = r[r["received_on"] == received_on]
        if sender: r = r[r["sender"] == sender]
        return r

    # WhatsApp sent from the iPhone (received byte-exact on the vivo).
    wa = hops_of("whatsapp", received_on="vivo")
    luma, chroma, n, tot = common_table(tables, sorted(set(zip(wa["chain"], wa["hop"]))))
    q, err = estimate_quality(luma)
    lim, n_shrunk = size_limit(wa, "max_side")
    wa_all = hops_of("whatsapp")
    rule, n_fl, n_df = rounding_rule(wa_all)
    profiles["whatsapp"] = dict(
        name="whatsapp", max_side=lim, quality=None, quality_jitter=0, subsampling="4:2:0", qtables=[luma, chroma],
        size_rounding=rule, source="measured",
        notes=(f"WhatsApp Standard quality, sent from iPhone 12 Pro Max, received on vivo (byte-exact). Table = IJG q{q} "
               f"(fit error {err:.2f}), the most common table among vivo-received WhatsApp copies. "
               f"Longest side {lim} px from {n_shrunk} shrunk images. "
               f"4:2:0 in all copies; metadata stripped. Short side rounded by '{rule}' ({n_fl}/{n_df} shrunk images "
               f"where floor and round differ, both phones). Bilinear resize and pixel-exact output for most "
               f"unresized originals checked hop by hop (notebooks 05b/05c)."))

    # WhatsApp sent from the vivo: only its size rule is measurable (copies received on the iPhone were re-encoded by iOS).
    wa_and = hops_of("whatsapp", sender="vivo")
    lim_a, n_a = size_limit(wa_and, "max_side")
    profiles["whatsapp_android"] = dict(
        profiles["whatsapp"], name="whatsapp_android", max_side=lim_a or profiles["whatsapp"]["max_side"],
        source="partly_measured",
        notes=(f"WhatsApp Standard sent from the vivo (Android). Longest side {lim_a} px measured from {n_a} shrunk images "
               "(tall screenshots); smaller images never exceeded 1280 px so the limit for them is not tested. "
               "Encoder tables could not be read (received on the iPhone, which re-encodes) and are assumed equal to the "
               "iPhone-sent WhatsApp tables."))

    # Telegram (sent from the iPhone, received on the vivo).
    tg = hops_of("telegram", received_on="vivo")
    luma, chroma, n, tot = common_table(tables, sorted(set(zip(tg["chain"], tg["hop"]))))
    q, err = estimate_quality(luma)
    lim_t, n_t = size_limit(tg, "max_side")
    profiles["telegram"] = dict(
        name="telegram", max_side=lim_t or 1280, quality=None, quality_jitter=0, subsampling="4:2:0",
        qtables=[luma, chroma], source="measured" if lim_t else "partly_measured",
        notes=(f"Telegram 'send as photo', iPhone to vivo. Table = IJG q{q} (fit error {err:.2f}), {n}/{tot} copies. "
               + (f"Longest side {lim_t} px from {n_t} shrunk images." if lim_t else
                  "No input was larger than 1280 px, so the size limit is not tested; 1280 px is assumed.")))

    # Instagram DM. Sizes (width limit) are kept by the iOS re-encode, so the mixed chain gives the width rule.
    # Encoder sent from the iPhone: ig_test (20 DM copies received on the vivo, byte-exact).
    # Encoder sent from the vivo: only its subsampling is visible (iOS keeps it), quality assumed equal.
    ig = hops_of("instagram")
    lim_w, n_w = size_limit(ig, "width")
    ig_rule, ig_fl, ig_df = rounding_rule(ig.assign(max_side=ig["width"], prev_max=ig["prev_w"]))
    ig_n = ig_df - ig_fl if ig_rule == "round" else ig_fl
    sub_and = ig[ig["sender"] == "vivo"]["subsampling"].value_counts().to_dict()
    igdir = meas / "ig_test"
    files = sorted(p for p in igdir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg"}) if igdir.exists() else []
    if files:
        ms = [measure(p) for p in files]
        tab = Counter(json.dumps([m.luma_table, m.chroma_table]) for m in ms).most_common(1)[0]
        luma, chroma = json.loads(tab[0])
        q, err = estimate_quality(luma)
        subs = Counter(m.subsampling for m in ms)
        widths = sorted({m.width for m in ms})
        profiles["instagram"] = dict(
            name="instagram", max_side=None, max_width=lim_w, quality=None, quality_jitter=0,
            subsampling=subs.most_common(1)[0][0], qtables=[luma, chroma], size_rounding=ig_rule, source="measured",
            notes=(f"Instagram DM photo sent from the iPhone, received on the vivo ({len(ms)} files, results/platform/ig_test). "
                   f"Table = IJG q{q} (fit error {err:.2f}) in {tab[1]}/{len(ms)} files; subsampling {dict(subs)}; "
                   f"largest width {max(widths)}. Width limit {lim_w} px also from {n_w} shrunk images in the mixed chain."))
        profiles["instagram_android"] = dict(
            profiles["instagram"], name="instagram_android",
            subsampling=max(sub_and, key=sub_and.get) if sub_and else profiles["instagram"]["subsampling"],
            qtables=None, quality=IG_ANDROID_QUALITY, source="partly_measured",
            notes=(f"Instagram DM photo sent from the vivo (Android). Width limit {lim_w} px from {n_w} shrunk images and "
                   f"subsampling {sub_and} measured in the mixed chain (received on the iPhone; iOS keeps size and "
                   f"subsampling). Its tables cannot be read (the iPhone re-encodes what it receives), so IJG quality "
                   f"{IG_ANDROID_QUALITY} was FITTED on the calibration images (notebook 05c: best median PSNR to the "
                   f"real copy, 36.6 dB vs 35.7 dB at the iPhone-sent q{q}; adding a blur or a rescale step did not "
                   f"help). Short side rounded by '{ig_rule}' ({ig_n}/{ig_df} cases)."))
    else:
        profiles["instagram"] = dict(
            name="instagram", max_side=None, max_width=lim_w, quality=80, quality_jitter=0, subsampling="4:4:4",
            qtables=None, source="partly_measured",
            notes=(f"Instagram DM photo. Width limit {lim_w} px from {n_w} shrunk images measured in the mixed chain. "
                   "Quality 80 is a PLACEHOLDER until the ig_test copies (received on Android) are measured."))

    # iOS save/export re-encode (every copy received on the iPhone, whatever the app).
    ios = d[(d["received_on"] == "iphone") & (d["format"] == "JPEG") & (d["op"] != "screenshot")]
    luma, chroma, n, tot = common_table(tables, sorted(set(zip(ios["chain"], ios["hop"]))))
    q, err = estimate_quality(luma)
    profiles["ios_export"] = dict(
        name="ios_export", max_side=None, quality=None, quality_jitter=0, subsampling="4:2:0", qtables=[luma, chroma],
        strip_metadata=False, source="measured",
        notes=(f"Re-encode by iOS (iPhone 12 Pro Max) when a received image is saved to Photos / shared out: "
               f"closest IJG q{q} (fit error {err:.2f}, not an IJG table), {n}/{tot} iPhone-received copies, EXIF added, "
               "no resize. Incoming chroma subsampling is kept (4:4:4 after Instagram); the simulator uses 4:2:0. "
               "Used as an add-on inside a hop ('<platform>+ios_export'), never as a hop on its own."))

    out.mkdir(parents=True, exist_ok=True)
    for name, p in profiles.items():
        p.setdefault("max_width", None); p.setdefault("size_rounding", "round"); p.setdefault("resample", "bilinear"); p.setdefault("strip_metadata", True)
        (out / f"{name}.yaml").write_text(
            "# Generated by scripts/build_platform_profiles.py from ForwardChain measurements. Do not edit by hand.\n"
            + yaml.safe_dump(p, sort_keys=False, width=200), encoding="utf-8")
        print(f"{name:17s} source={p['source']:16s} max_side={p['max_side']} max_width={p['max_width']} "
              f"sub={p['subsampling']} | {p['notes'][:110]}...")


if __name__ == "__main__":
    main()
