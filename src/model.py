"""Hybrid ResNet50 + CBAM for 5-class diabetic retinopathy grading.

Components and why they are there
---------------------------------
ResNet50 backbone   Deep residual feature extractor (conv stem + 4 stages). Skip connections let a
                    50-layer network train stably; ImageNet pre-training gives good low-level filters
                    (edges, blobs) that transfer to fundus images.
CBAM (per stage)    Convolutional Block Attention Module = channel attention followed by spatial attention.
  - Channel attention: "WHAT is informative". Average- and max-pooled descriptors go through a shared
    bottleneck MLP; a sigmoid re-weights feature channels (e.g. up-weights channels that respond to
    microaneurysms / haemorrhages / exudates).
  - Spatial attention: "WHERE is it informative". Channel-wise mean and max maps are concatenated and
    passed through a 7x7 conv + sigmoid, highlighting lesion regions and suppressing background.
Global average pool Collapses the final 2048xHxW map into a 2048-d image descriptor.
Custom head         Dropout -> Linear(2048, 512) -> BatchNorm -> ReLU -> Dropout -> Linear(512, 5).
                    The hidden layer learns DR-specific combinations of backbone features; dropout and
                    BatchNorm regularise on a small dataset; the final layer outputs 5 grade logits.
"""
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x):
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return torch.sigmoid(avg + mx)  # (B, C, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))  # (B, 1, H, W)


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.channel(x)
        x = x * self.spatial(x)
        return x


def _resnet50_backbone(pretrained: bool) -> nn.Module:
    if pretrained:
        try:
            return models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        except Exception as e:  # offline / download failure
            warnings.warn(f"Could not load ImageNet weights ({e}). Using RANDOM initialisation instead.")
    return models.resnet50(weights=None)


class HybridResNet50CBAM(nn.Module):
    STAGE_CHANNELS = {1: 256, 2: 512, 3: 1024, 4: 2048}

    def __init__(self, num_classes: int = 5, pretrained: bool = True, cbam_stages=(1, 2, 3, 4),
                 cbam_reduction: int = 16, cbam_kernel: int = 7, head_hidden: int = 512, dropout: float = 0.4):
        super().__init__()
        bb = _resnet50_backbone(pretrained)
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = bb.layer1, bb.layer2, bb.layer3, bb.layer4

        def attn(stage):
            if stage in cbam_stages:
                return CBAM(self.STAGE_CHANNELS[stage], cbam_reduction, cbam_kernel)
            return nn.Identity()

        self.cbam1, self.cbam2, self.cbam3, self.cbam4 = (attn(s) for s in (1, 2, 3, 4))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(2048, head_hidden),
            nn.BatchNorm1d(head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(head_hidden, num_classes),
        )

    def forward_features(self, x):
        x = self.stem(x)
        x = self.cbam1(self.layer1(x))
        x = self.cbam2(self.layer2(x))
        x = self.cbam3(self.layer3(x))
        x = self.cbam4(self.layer4(x))
        return x  # (B, 2048, H/32, W/32)

    def forward(self, x):
        return self.head(self.pool(self.forward_features(x)))

    # ---- helpers used by training / Grad-CAM
    @property
    def gradcam_layer(self) -> nn.Module:
        """Last convolutional feature map (after the final CBAM) - the Grad-CAM target."""
        return self.cbam4

    def backbone_parameters(self):
        for m in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from m.parameters()

    def new_parameters(self):
        for m in (self.cbam1, self.cbam2, self.cbam3, self.cbam4, self.head):
            yield from m.parameters()

    def set_backbone_trainable(self, flag: bool) -> None:
        for p in self.backbone_parameters():
            p.requires_grad = flag


def build_model(cfg: dict, pretrained: bool | None = None) -> HybridResNet50CBAM:
    m = cfg["model"]
    return HybridResNet50CBAM(
        num_classes=len(cfg["classes"]["names"]),
        pretrained=m["pretrained"] if pretrained is None else pretrained,
        cbam_stages=tuple(m["cbam_stages"]),
        cbam_reduction=m["cbam_reduction"],
        cbam_kernel=m["cbam_kernel"],
        head_hidden=m["head_hidden"],
        dropout=m["dropout"],
    )
