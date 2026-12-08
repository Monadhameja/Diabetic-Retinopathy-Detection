"""Zero-shot external validation of the frozen APTOS-trained checkpoint on IDRiD and/or MESSIDOR-2.

    python -m src.external_validation --dataset idrid     --checkpoint outputs/aptos/best_model.pt
    python -m src.external_validation --dataset messidor2 --checkpoint outputs/aptos/best_model.pt
    python -m src.external_validation --dataset all       --checkpoint outputs/aptos/best_model.pt

Guarantees enforced in code:
  * the checkpoint is loaded once, set to eval(), and every parameter has requires_grad=False;
  * preprocessing (size, cropping, Ben Graham flag, mean/std) comes from the CHECKPOINT's stored config,
    i.e. exactly what was used for APTOS training;
  * no optimiser, loss or training step exists in this script - external images are never used for
    training, fine-tuning or checkpoint selection;
  * a fingerprint of all weights is taken before and after evaluation and must match.
Dataset paths/columns are taken from the CURRENT config.yaml (they describe where the data is, not how
the model was trained).
"""
import argparse
import copy
from pathlib import Path

import torch

from .config import add_common_args, load_config
from .data_utils import class_counts, load_label_table, validate_images
from .engine import evaluate_and_save, freeze, get_device, load_checkpoint, state_dict_fingerprint
from .utils import ensure_dir, save_json, sha256_file

TITLES = {"idrid": "IDRiD external test", "messidor2": "MESSIDOR-2 external test"}


def run_one(name, model, ckpt, ckpt_path, cfg_now, device):
    # Train-time preprocessing/architecture settings, current data locations.
    cfg = copy.deepcopy(ckpt["config"])
    cfg["data"] = cfg_now["data"]
    cfg["train"]["num_workers"] = cfg_now["train"]["num_workers"]
    cfg["train"]["batch_size"] = cfg_now["train"]["batch_size"]
    cfg["project"]["output_dir"] = cfg_now["project"]["output_dir"]

    k = len(cfg["classes"]["names"])
    df, rep = load_label_table(cfg, name, k)
    print(f"[{name}] label table: {rep}")
    p = cfg["preprocessing"]
    df, invalid = validate_images(df, p["min_image_side"], p["check_decode"], drop_duplicates=False)
    out_dir = ensure_dir(Path(cfg["project"]["output_dir"]) / f"external_{name}")
    if len(invalid):
        invalid.to_csv(out_dir / "invalid_images.csv", index=False)
        print(f"[{name}] excluded {len(invalid)} unreadable/too-small images (see invalid_images.csv)")
    if len(df) == 0:
        raise RuntimeError(f"No usable images for {name}.")
    counts = class_counts(df["label"], k).tolist()
    print(f"[{name}] {len(df)} images; ground-truth class counts: {counts}")

    before = state_dict_fingerprint(model)
    meta = {
        "dataset": name,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_epoch": ckpt["epoch"],
        "weights_fingerprint": before,
        "label_table_report": rep,
        "note": "Zero-shot evaluation: no training, fine-tuning or checkpoint selection on this dataset.",
    }
    m = evaluate_and_save(model, df, cfg, device, out_dir, TITLES[name], extra=meta)
    after = state_dict_fingerprint(model)
    if before != after:
        raise RuntimeError("Model weights changed during external evaluation - this must never happen.")
    qwk = m["quadratic_weighted_kappa"]
    print(f"[{name}] acc={m['accuracy']:.4f} QWK={'n/a' if qwk is None else f'{qwk:.4f}'} macro-F1={m['macro_f1']:.4f}")
    save_json({"weights_unchanged": True}, out_dir / "frozen_check.json")


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    ap.add_argument("--dataset", choices=["idrid", "messidor2", "all"], required=True)
    ap.add_argument("--checkpoint", default=None, help="Path to best_model.pt (default: <output_dir>/aptos/best_model.pt)")
    args = ap.parse_args()
    cfg_now = load_config(args.config, args.overrides)
    ckpt_path = Path(args.checkpoint or Path(cfg_now["project"]["output_dir"]) / "aptos" / "best_model.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run `python -m src.train` first.")

    device = get_device()
    model, ckpt = load_checkpoint(ckpt_path, device)
    freeze(model)
    assert not any(p.requires_grad for p in model.parameters())
    names = ["idrid", "messidor2"] if args.dataset == "all" else [args.dataset]
    failures = []
    for n in names:
        try:
            run_one(n, model, ckpt, ckpt_path, cfg_now, device)
        except (FileNotFoundError, KeyError) as e:
            print(f"[{n}] SKIPPED: {e}")
            failures.append(n)
    if failures:
        raise SystemExit(f"External validation incomplete for: {failures}. Fix the dataset paths/columns in config.yaml.")


if __name__ == "__main__":
    main()
