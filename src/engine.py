"""Training / evaluation loops and checkpoint helpers."""
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score

from .datasets import make_loader
from .metrics import save_evaluation
from .model import build_model
from .utils import progress


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, use_amp=False, grad_clip=None, desc=""):
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    ys, ps = [], []
    with torch.set_grad_enabled(train):
        for x, y in progress(loader, desc=desc, leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if grad_clip:
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip:
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
            total += loss.item() * x.size(0)
            n += x.size(0)
            ys.append(y.cpu().numpy())
            ps.append(logits.argmax(1).cpu().numpy())
    ys, ps = np.concatenate(ys), np.concatenate(ps)
    qwk = cohen_kappa_score(ys, ps, weights="quadratic")
    return {"loss": total / n, "acc": float((ys == ps).mean()), "qwk": float(0.0 if np.isnan(qwk) else qwk)}


@torch.no_grad()
def predict_loader(model, loader, device):
    """Return (y_true, y_pred, probs) in loader order (loader must not shuffle)."""
    model.eval()
    ys, probs = [], []
    for x, y in progress(loader, desc="Predicting", leave=False):
        logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(y.numpy())
    probs = np.concatenate(probs)
    return np.concatenate(ys), probs.argmax(1), probs


def state_dict_fingerprint(model) -> str:
    """SHA-256 over all parameters and buffers; used to prove the model stayed frozen."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def freeze(model) -> None:
    model.eval()
    for p in model.parameters():
        p.requires_grad = False


def load_checkpoint(path, device):
    """Load a checkpoint saved by train.py. Returns (model, ckpt_dict). Model is built from the
    CONFIG STORED IN THE CHECKPOINT so preprocessing/architecture always match training."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device), ckpt


def evaluate_and_save(model, df, cfg, device, out_dir, title, extra=None):
    loader = make_loader(df, cfg, train=False)
    y_true, y_pred, probs = predict_loader(model, loader, device)
    return save_evaluation(
        out_dir, title, y_true, y_pred, probs, df["image_id"].tolist(),
        class_names=cfg["classes"]["names"],
        referable_threshold=cfg["evaluation"]["referable_threshold"],
        extra=extra,
    )
