"""Published, pretrained AI-image detectors, run exactly as released (inference only).

Each detector exposes:
  preprocess(PIL RGB) -> CHW float tensor   (the authors' test-time preprocessing)
  forward(batch) -> logit per image, higher = fake; P(fake) = sigmoid(logit); decision threshold 0 (= P 0.5)

UnivFD  Ojha et al., CVPR 2023 (github.com/WisconsinAIVision/UniversalFakeDetect, MIT).
        Frozen CLIP ViT-L/14 (OpenAI weights) image embedding (768-d) + linear layer (fc_weights.pth).
        Test time: centre crop 224, no resize, CLIP mean/std.
NPR     Tan et al., CVPR 2024 (github.com/chuangchuangtan/NPR-DeepfakeDetection, NPR.pth; no licence file).
        Neighbouring-pixel residual x - up(down(x)) into a truncated ResNet-50 (conv1, layer1-2, fc1).
        Test time here: native resolution cropped to even size (the authors' setting for mixed-size benchmarks),
        ImageNet mean/std. Images are centre-cropped to at most MAX_SIDE px per side to bound memory.
R50-E2P Dell'Anna et al., IJCNN 2025, TrueFake (github.com/MMLab-unitn/TrueFake-IJCNN25, CC BY 4.0, best.pt).
        ResNet-50 with a stride-1 stem, 128-d bottleneck and a one-prototype scoring layer; trained on TrueFake
        pre-social StyleGAN2, SDXL, FFHQ and FORLAB. Test time: native resolution (centre crop 1024 as the authors
        do for large FORLAB photos), ImageNet mean/std. The score is a logit (BCEWithLogits, positive = fake).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MAX_SIDE = 1024


def to_tensor(img: Image.Image, mean, std) -> torch.Tensor:
    import numpy as np
    x = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]


def center_crop(img: Image.Image, h: int, w: int) -> Image.Image:
    """torchvision-style centre crop; pads with black if the image is smaller (as CenterCrop does)."""
    W, H = img.size
    if W < w or H < h:
        canvas = Image.new("RGB", (max(W, w), max(H, h)))
        canvas.paste(img, ((max(W, w) - W) // 2, (max(H, h) - H) // 2))
        img, (W, H) = canvas, canvas.size
    x0, y0 = int(round((W - w) / 2.0)), int(round((H - h) / 2.0))
    return img.crop((x0, y0, x0 + w, y0 + h))


# ---------------------------------------------------------------- UnivFD
class UnivFD(nn.Module):
    name = "univfd"

    def __init__(self, fc_weights: str | None = None, pretrained: bool = True):
        super().__init__()
        import open_clip
        # OpenAI CLIP uses QuickGELU; the plain "ViT-L-14" config uses GELU and gives wrong features with these weights
        self.clip, _, _ = open_clip.create_model_and_transforms("ViT-L-14-quickgelu",
                                                                pretrained="openai" if pretrained else None)
        self.fc = nn.Linear(768, 1)
        if fc_weights:
            self.fc.load_state_dict(torch.load(fc_weights, map_location="cpu"))
        for p in self.clip.parameters():
            p.requires_grad_(False)

    @staticmethod
    def preprocess(img: Image.Image) -> torch.Tensor:
        return to_tensor(center_crop(img, 224, 224), CLIP_MEAN, CLIP_STD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.clip.encode_image(x).float()).squeeze(1)


# ---------------------------------------------------------------- NPR
class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False); self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False); self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False); self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True); self.downsample = downsample

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        return self.relu(self.bn3(self.conv3(out)) + idt)


class NPR(nn.Module):
    """Truncated ResNet-50 of the NPR repo (networks/resnet.py): conv1 (3x3, stride 2), layer1, layer2, fc1."""
    name = "npr"

    def __init__(self, weights: str | None = None):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 2, 1, bias=False); self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True); self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._layer(64, 3); self.layer2 = self._layer(128, 4, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1); self.fc1 = nn.Linear(512, 1)
        if weights:
            sd = torch.load(weights, map_location="cpu")
            sd = sd.get("model", sd) if isinstance(sd, dict) else sd
            self.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}, strict=True)

    def _layer(self, planes, blocks, stride=1):
        down = None
        if stride != 1 or self.inplanes != planes * 4:
            down = nn.Sequential(nn.Conv2d(self.inplanes, planes * 4, 1, stride, bias=False), nn.BatchNorm2d(planes * 4))
        layers = [_Bottleneck(self.inplanes, planes, stride, down)]
        self.inplanes = planes * 4
        layers += [_Bottleneck(self.inplanes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    @staticmethod
    def preprocess(img: Image.Image) -> torch.Tensor:
        w, h = img.size
        w, h = min(w, MAX_SIDE), min(h, MAX_SIDE)
        return to_tensor(center_crop(img, h - h % 2, w - w % 2), IMNET_MEAN, IMNET_STD)

    @staticmethod
    def _interp(x, factor):
        y = F.interpolate(x, scale_factor=factor, mode="nearest", recompute_scale_factor=True)
        return F.interpolate(y, scale_factor=1 / factor, mode="nearest", recompute_scale_factor=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        npr = x - self._interp(x, 0.5)
        x = self.maxpool(self.relu(self.bn1(self.conv1(npr * 2.0 / 3.0))))
        x = self.layer2(self.layer1(x))
        return self.fc1(torch.flatten(self.avgpool(x), 1)).squeeze(1)


# ---------------------------------------------------------------- TrueFake R50-E2P
class _ScoresLayer(nn.Module):
    """Prototype scoring layer of the TrueFake detector (networks.py), reproduced as released."""

    def __init__(self, input_dim, num_centers):
        super().__init__()
        self.input_dim = input_dim
        self.centers = nn.Parameter(torch.zeros(num_centers, input_dim))
        self.logsigmas = nn.Parameter(torch.zeros(num_centers))

    def forward(self, x):
        diff = x[:, None, :] - self.centers[None]                       # [B, K, C]
        sign = torch.sign(diff.sum(2))
        sq = (diff ** 2).sum(2)
        ls = F.relu(self.logsigmas)
        scores = sign * sq / (2 * torch.exp(2 * ls))[None] + (self.input_dim * ls)[None]
        return scores.sum(1)


class TrueFakeR50(nn.Module):
    name = "truefake_r50"

    def __init__(self, weights: str | None = None):
        super().__init__()
        from torchvision import models
        bb = models.resnet50(weights=None)
        bb.conv1 = nn.Conv2d(3, 64, 7, 1, 3, bias=False)                  # stride-1 stem ("nodown")
        bb.fc = nn.Sequential(nn.Linear(2048, 128), nn.Dropout(0.5))
        self.backbone = bb
        k = 1
        if weights:
            sd = torch.load(weights, map_location="cpu")
            k = sd["proto.centers"].shape[0]
        self.proto = _ScoresLayer(128, k)
        if weights:
            self.load_state_dict(sd, strict=True)

    @staticmethod
    def preprocess(img: Image.Image) -> torch.Tensor:
        w, h = img.size
        return to_tensor(center_crop(img, min(h, MAX_SIDE), min(w, MAX_SIDE)), IMNET_MEAN, IMNET_STD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proto(self.backbone(x))


DETECTORS = {"univfd": UnivFD, "npr": NPR, "truefake_r50": TrueFakeR50}


# ---------------------------------------------------------------- our trained models (ChainGuard and trained baselines)
class TrainedChainGuard(nn.Module):
    """A checkpoint written by scripts/train.py. Test time: one 224 crop at the centre, offsets rounded down to the
    8x8 grid (as in training and validation), pixels in [0, 1]; the model applies CLIP normalisation itself."""

    def __init__(self, checkpoint: str, name: str = "chainguard"):
        super().__init__()
        from chainguard.models.chainguard import ChainGuard, ChainGuardConfig
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = ChainGuard(ChainGuardConfig(**ck["config"].get("model", {})))
        missing, unexpected = self.model.load_state_dict(ck["model"], strict=False)
        bad = [k for k in missing if not k.startswith("vision.") or "lora_" in k]
        if bad or unexpected:
            raise RuntimeError(f"checkpoint does not match the model: missing {bad[:5]}, unexpected {unexpected[:5]}")
        self.name = name

    @staticmethod
    def preprocess(img: Image.Image) -> torch.Tensor:
        import numpy as np
        w, h = img.size
        if w < 224 or h < 224:
            c = Image.new("RGB", (max(w, 224), max(h, 224))); c.paste(img, (0, 0)); img = c; w, h = img.size
        x0, y0 = 8 * ((w - 224) // 16), 8 * ((h - 224) // 16)
        a = np.asarray(img.crop((x0, y0, x0 + 224, y0 + 224)), dtype=np.float32) / 255.0
        return torch.from_numpy(a).permute(2, 0, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)["logit"]

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Logit plus the hop-head outputs (expected hop, screenshot probability) when the model has a hop head."""
        o = self.model(x)
        extra = {}
        if "hop_probs" in o:
            extra = {"hop_pred": self.model.expected_hop(o["hop_probs"].float()), "shot_prob": torch.sigmoid(o["shot_logit"].float())}
        return o["logit"], extra
