"""Predict the DR grade of one fundus image and write a report with a Grad-CAM explanation.

    python -m src.predict --image path/to/fundus.png --checkpoint outputs/aptos/best_model.pt --out-dir reports/case1
"""
import argparse
from pathlib import Path

import cv2

from .data_utils import require_path
from .datasets import array_to_tensor
from .engine import freeze, get_device, load_checkpoint
from .gradcam import GradCAM, overlay_heatmap
from .preprocessing import load_fundus_from_cfg
from .report import build_report
from .utils import ensure_dir, save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", default="reports/latest")
    args = ap.parse_args()

    img_path = require_path(args.image, "Image")
    ck_path = require_path(args.checkpoint, "Checkpoint")
    device = get_device()
    model, ckpt = load_checkpoint(ck_path, device)
    freeze(model)
    cfg = ckpt["config"]  # preprocessing exactly as used in training
    names = cfg["classes"]["names"]

    rgb = load_fundus_from_cfg(img_path, cfg)
    x = array_to_tensor(rgb, cfg["preprocessing"]).to(device)
    cam_engine = GradCAM(model)
    cam, pred, probs = cam_engine(x)
    cam_engine.remove()
    overlay = overlay_heatmap(rgb, cam)

    out = ensure_dir(args.out_dir)
    cv2.imwrite(str(out / "preprocessed.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / "gradcam_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    md, page = build_report(img_path.name, pred, probs, names, rgb, overlay,
                            {"epoch": ckpt.get("epoch"), "val_qwk": ckpt.get("val_qwk", float("nan"))})
    (out / "report.md").write_text(md, encoding="utf-8")
    (out / "report.html").write_text(page, encoding="utf-8")
    save_json({"image": img_path.name, "pred": pred, "class": names[pred], "confidence": float(probs[pred]),
               "probabilities": {names[i]: float(p) for i, p in enumerate(probs)}}, out / "prediction.json")
    print(f"Predicted grade {pred} ({names[pred]}), confidence {probs[pred]:.1%}. Report: {out / 'report.html'}")


if __name__ == "__main__":
    main()
