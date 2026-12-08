"""Train the Hybrid ResNet50 + CBAM on APTOS 2019, then evaluate the best checkpoint on the
held-out APTOS test split.

    python -m src.train --set data.aptos.root=/path/to/aptos2019
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import add_common_args, load_config
from .data_utils import (class_counts, compute_class_weights, load_label_table, make_splits, save_splits,
                         validate_images)
from .datasets import make_loader
from .engine import evaluate_and_save, get_device, load_checkpoint, run_epoch
from .metrics import plot_training_curves
from .model import build_model
from .utils import ensure_dir, save_json, seed_everything, sha256_file


def prepare_aptos(cfg, out_dir):
    k = len(cfg["classes"]["names"])
    df, rep = load_label_table(cfg, "aptos", k)
    print(f"[data] APTOS label table: {rep}")
    p = cfg["preprocessing"]
    df, invalid = validate_images(df, p["min_image_side"], p["check_decode"], p["drop_exact_duplicates"])
    if len(invalid):
        invalid.to_csv(out_dir / "aptos_invalid_images.csv", index=False)
        print(f"[data] Removed {len(invalid)} invalid/duplicate images (see aptos_invalid_images.csv)")
    print(f"[data] Usable images: {len(df)}; class counts: {class_counts(df['label'], k).tolist()}")
    s = cfg["split"]
    train, val, test = make_splits(df, s["val_size"], s["test_size"], cfg["project"]["seed"])
    save_splits(train, val, test, out_dir / "splits")
    for n, d in (("train", train), ("val", val), ("test", test)):
        print(f"[data] {n}: {len(d)} images, class counts {class_counts(d['label'], k).tolist()}")
    return train, val, test


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg["project"]["seed"])
    device = get_device()
    use_amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    out_dir = ensure_dir(Path(cfg["project"]["output_dir"]) / "aptos")
    print(f"[env] device={device}, amp={use_amp}")

    train_df, val_df, test_df = prepare_aptos(cfg, out_dir)
    k = len(cfg["classes"]["names"])
    t = cfg["train"]

    imb = t["imbalance"]
    if imb not in ("none", "class_weights", "sampler", "both"):
        raise ValueError(f"train.imbalance must be none|class_weights|sampler|both, got {imb}")
    train_loader = make_loader(train_df, cfg, train=True, sampler_mode=imb in ("sampler", "both"))
    val_loader = make_loader(val_df, cfg, train=False)

    model = build_model(cfg).to(device)
    weights = None
    if imb in ("class_weights", "both"):
        weights = torch.tensor(compute_class_weights(train_df["label"], k, t["class_weight_power"]),
                               dtype=torch.float32, device=device)
        print(f"[train] class weights: {weights.cpu().numpy().round(3).tolist()}")
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=t["label_smoothing"])

    optimizer = torch.optim.AdamW(
        [{"params": list(model.backbone_parameters()), "lr": t["lr_backbone"]},
         {"params": list(model.new_parameters()), "lr": t["lr_new"]}],
        weight_decay=t["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["epochs"], eta_min=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history, best = [], {"qwk": -2.0, "loss": float("inf"), "epoch": 0}
    best_path, last_path = out_dir / "best_model.pt", out_dir / "last_model.pt"
    bad_epochs = 0

    def checkpoint(epoch, val_m):
        return {"model_state": model.state_dict(), "config": copy.deepcopy(cfg), "epoch": epoch,
                "val_qwk": val_m["qwk"], "val_loss": val_m["loss"], "val_acc": val_m["acc"],
                "class_names": cfg["classes"]["names"]}

    for epoch in range(1, t["epochs"] + 1):
        model.set_backbone_trainable(epoch > t["warmup_epochs"])
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scaler, use_amp, t["grad_clip"], f"train {epoch}")
        va = run_epoch(model, val_loader, criterion, device, desc=f"val {epoch}", use_amp=use_amp)
        scheduler.step()
        rec = {"epoch": epoch, **{f"train_{k_}": v for k_, v in tr.items()}, **{f"val_{k_}": v for k_, v in va.items()},
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        save_json(history, out_dir / "history.json")
        print(f"[epoch {epoch:02d}] train loss {tr['loss']:.4f} acc {tr['acc']:.4f} qwk {tr['qwk']:.4f} | "
              f"val loss {va['loss']:.4f} acc {va['acc']:.4f} qwk {va['qwk']:.4f}")

        improved = va["qwk"] > best["qwk"] + 1e-4 or (abs(va["qwk"] - best["qwk"]) <= 1e-4 and va["loss"] < best["loss"])
        if improved:
            best.update(qwk=va["qwk"], loss=va["loss"], epoch=epoch)
            torch.save(checkpoint(epoch, va), best_path)
            bad_epochs = 0
        else:
            bad_epochs += 1
        torch.save(checkpoint(epoch, va), last_path)
        if epoch > t["warmup_epochs"] and bad_epochs >= t["early_stop_patience"]:
            print(f"[train] Early stopping at epoch {epoch} (best epoch {best['epoch']}).")
            break

    plot_training_curves(history, out_dir)
    print(f"[train] Best epoch {best['epoch']} (val QWK {best['qwk']:.4f}). Checkpoint: {best_path}")

    # ---- internal test on the best checkpoint (never used for model selection)
    model, ckpt = load_checkpoint(best_path, device)
    meta = {"checkpoint": str(best_path), "checkpoint_sha256": sha256_file(best_path),
            "best_epoch": ckpt["epoch"], "selection_metric": "validation QWK (APTOS val split only)"}
    m = evaluate_and_save(model, test_df, cfg, device, Path(cfg["project"]["output_dir"]) / "aptos_internal_test",
                          "APTOS 2019 internal test", extra=meta)
    qwk = m["quadratic_weighted_kappa"]
    print(f"[test] APTOS internal test: acc={m['accuracy']:.4f}, QWK={'n/a' if qwk is None else f'{qwk:.4f}'}, "
          f"macro-F1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
