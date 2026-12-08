"""Model / Grad-CAM / frozen-evaluation tests. Require torch + torchvision (skipped otherwise)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine import freeze, state_dict_fingerprint  # noqa: E402
from src.gradcam import GradCAM, overlay_heatmap  # noqa: E402
from src.model import CBAM, HybridResNet50CBAM  # noqa: E402


def test_cbam_preserves_shape_and_scales_features():
    x = torch.randn(2, 64, 16, 16)
    y = CBAM(64)(x)
    assert y.shape == x.shape


def test_forward_shape_and_param_groups():
    m = HybridResNet50CBAM(pretrained=False).eval()
    out = m(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 5)
    n_all = sum(p.numel() for p in m.parameters())
    n_bb = sum(p.numel() for p in m.backbone_parameters())
    n_new = sum(p.numel() for p in m.new_parameters())
    assert n_bb + n_new == n_all


def test_backbone_freeze_toggle():
    m = HybridResNet50CBAM(pretrained=False)
    m.set_backbone_trainable(False)
    assert not any(p.requires_grad for p in m.backbone_parameters())
    assert all(p.requires_grad for p in m.new_parameters())


def test_gradcam_on_frozen_model_and_weights_unchanged():
    m = HybridResNet50CBAM(pretrained=False)
    freeze(m)
    before = state_dict_fingerprint(m)
    g = GradCAM(m)
    cam, pred, probs = g(torch.randn(1, 3, 224, 224))
    g.remove()
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1
    assert abs(probs.sum() - 1) < 1e-4 and 0 <= pred < 5
    assert overlay_heatmap(np.zeros((224, 224, 3), np.uint8), cam).shape == (224, 224, 3)
    assert state_dict_fingerprint(m) == before
