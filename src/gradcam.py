"""Grad-CAM for the Hybrid ResNet50 + CBAM model.

Target layer: the output of the final CBAM block (last 2048-channel feature map). The CAM is the ReLU of the
gradient-weighted sum of that feature map for the chosen class, upsampled to the input size.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model
        self.layer = target_layer if target_layer is not None else model.gradcam_layer
        self.acts = None
        self.grads = None
        self._h = self.layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def remove(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """x: 1x3xHxW normalised tensor on the model's device.
        Returns (cam HxW float in [0,1], predicted_class, probs np.ndarray)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)  # guarantees a graph even if all weights are frozen
        with torch.enable_grad():
            logits = self.model(x)
            probs = torch.softmax(logits.detach(), dim=1)[0].cpu().numpy()
            pred = int(logits.argmax(1).item())
            target = pred if class_idx is None else int(class_idx)
            logits[0, target].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam, pred, probs


def overlay_heatmap(rgb_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb_uint8, 1 - alpha, heat, alpha, 0)
