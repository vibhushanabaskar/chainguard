# ForwardChain collection protocol

ForwardChain is our own dataset: real images and AI-generated images passed through **real** sharing chains on
WhatsApp, Instagram and Telegram, with every hop saved. It is used to (1) calibrate the simulator
(100 images) and (2) test every detector per hop (200 images, never used for training).
Following this protocol exactly makes the dataset reproducible and publishable.
The paper's dataset section is written from this file and from the `chain.yaml` of each chain.

## 1. The 300 originals (hop 0)

| Group | Count | Source |
|-------|-------|--------|
| Real, dataset photos | 100 | TrueFake FORLAB (50), RRDataset original real (50) |
| Real, our own camera photos | 50 | Taken with our phones, full resolution |
| Fake, older generators | 75 | TrueFake: SD 1.5 (38), SD 2 (37) |
| Fake, newer generators | 75 | TrueFake: FLUX.1, SDXL, SD3 (25 each) |

(Composition in `configs/forwardchain.yaml`; reasons for the sources in decisions D11 and D14. Fakes come from the
landscape and general prompts of the paired TrueFake subset; StyleGAN was dropped because it only makes faces.)

- `notebooks/03_forwardchain_selection_v2.ipynb` samples a candidate pool (about 2-4x each quota) and makes contact
  sheets for a visual check; rejected images go in `configs/forwardchain_rejects.txt`.
- `scripts/select_forwardchain.py` then picks the final 250 dataset images + the 50 own photos, writes
  `originals/fc_0001… fc_0300` (byte copies, never re-encoded), `manifest.csv` (label, source, size, split, chain
  membership), `to_phone/<chain>/` (exactly the images to forward in each chain) and a `chain.yaml` per chain.
  Dataset images get shuffled ids fc_0001–fc_0250; own photos are fc_0251–fc_0300. Split: 100 calibration / 200 test,
  stratified by group. Each smaller chain is half real, half fake, stratified by group.
- **Our own photos must be publishable.** No people or faces, no documents, number plates, screens with personal
  info, or recognisable home locations. Scenes, objects, buildings, nature and food are fine. Copy them to `originals/`
  as `fc_0251.jpg … fc_0300.jpg`; the script adds them to the manifest.
- Put the 50 own photos in `MyDrive/chainguard/forwardchain/own_photos/` (Drive app upload, not Google Photos).
- Copy `to_phone/<chain>/` to phone A's gallery before starting each chain.

## 2. Before you start (once per phone)

Record these in each chain's `chain.yaml` (template below):
- phone model and OS version; app versions (WhatsApp, Instagram, Telegram).
- **WhatsApp:** Settings → Storage and data → Media upload quality → **Standard quality**. Do not tap "HD" when sending.
- **Telegram:** send as a **photo** (compressed), not as a file.
- **Instagram:** send through **Direct Messages** as a photo.
- Turn off anything that edits images automatically (auto-enhance, HDR re-save).

## 3. The chains

A "hop" is one share. Between two phones (A and B): hop 1 = A sends to B, hop 2 = B sends back to A, and so on.

| Chain id | Hops (platform/op per hop) | Images | Why |
|----------|---------------------------|--------|-----|
| `wa_resend` | WA, WA, WA, WA, WA | all 300 | Main per-hop curve; does WhatsApp keep degrading or plateau after hop 1? |
| `wa_forward` | WA, WA (forward button), WA (forward button) | 60 | Does the forward button re-encode, or pass the same file on? |
| `mixed` | WA, IG, TG, WA, TG | 100 | Cross-platform chains |
| `screenshot` | WA, screenshot, WA, screenshot, WA | 60 | Screenshot hops inside chains |

Which 60/100 images go into each smaller chain is listed in `manifest.csv` (the selection script assigns them, balanced
real/fake).

**How to do one hop:**
- **Re-send** (`wa_resend`, `mixed`, and the WA hops in `screenshot`): the receiver *saves* the images to the gallery,
  then sends them as new media from the gallery to the next person. Send in batches (WhatsApp allows many images per message).
- **Forward button** (`wa_forward`, hops 2-3): long-press the received images in the chat → Forward. Don't save and re-send.
- **Screenshot**: open the received image in the app's full-screen viewer, take a normal phone screenshot, and
  **don't crop or edit it**. The screenshot file is the output of this hop, and it gets sent in the next hop.

## 4. Getting the files into Drive (careful: this step can ruin the data)

- After each hop, copy the **received** files (exactly as the app saved them) into
  `MyDrive/chainguard/forwardchain/chains/<chain_id>/hop<k>/`. File names don't matter; the matcher finds which
  original each one is.
- **Never use Google Photos backup** to move them. It can re-compress images ("Storage saver"), which would add a
  fake extra hop. Use the Google Drive app's **Upload** button, or a USB cable to the laptop and then drive.google.com.
- Don't open and re-save images in any editor.
- Where WhatsApp stores received images:
  - Android: `Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Images/`
  - iPhone: they're saved to Photos; export them with **Share → Save to Files**, choosing original format.

## 5. After uploading a chain

In Colab (or on the laptop with a copy):
```bash
python scripts/match_received.py   --root <forwardchain> --chain wa_resend
python scripts/measure_platform.py --root <forwardchain> --chain wa_resend --out results/platform
```
- `match_received.py` writes `matched.csv`. Any row with `needs_check=True` gets a quick look by eye.
- `measure_platform.py` writes per-hop sizes, JPEG quality, quantization tables, subsampling, and whether the file was
  unchanged from the previous hop. These numbers become the simulator's platform profiles and a table in the paper.

## 6. `chain.yaml` template
Save as `chains/<chain_id>/chain.yaml`:
```yaml
chain_id: wa_resend
description: WhatsApp-only, save and re-send, 5 hops
n_images: 300
phones:
  A: {model: "<e.g. Pixel 7>", os: "<Android 15>", whatsapp: "<2.26.x>", instagram: "<ver>", telegram: "<ver>"}
  B: {model: "...", os: "...", whatsapp: "...", instagram: "...", telegram: "..."}
settings:
  whatsapp_upload_quality: standard
  telegram_send_as: photo
hops:
  - {hop: 1, op: whatsapp,   from: A, to: B, method: resend,  date: 2026-12-10}
  - {hop: 2, op: whatsapp,   from: B, to: A, method: resend,  date: 2026-12-10}
  - {hop: 3, op: whatsapp,   from: A, to: B, method: resend,  date: 2026-12-10}
  - {hop: 4, op: whatsapp,   from: B, to: A, method: resend,  date: 2026-12-10}
  - {hop: 5, op: whatsapp,   from: A, to: B, method: resend,  date: 2026-12-10}
notes: ""   # anything unusual: failed sends, app updates mid-chain, etc.
```
Allowed `op` values: `whatsapp`, `instagram`, `telegram`, `screenshot`. Allowed `method`: `resend`, `forward`, `screenshot`.
