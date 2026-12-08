"""Torch-free dataset handling: path checks, label tables, validation, splitting, class weights."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import ensure_dir, progress

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


# ------------------------------------------------------------------ paths
def resolve(root, rel) -> Path:
    p = Path(str(rel)).expanduser()
    return p if p.is_absolute() else Path(str(root)).expanduser() / p


def require_path(path, what: str) -> Path:
    if path is None or str(path).strip() == "":
        raise FileNotFoundError(
            f"{what} is not configured. Set it in config.yaml or pass --set <key>=<path>."
        )
    p = Path(str(path)).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"{what} does not exist: '{p}'. Check the path in config.yaml.")
    return p


def _build_image_index(image_dir: Path):
    by_name, by_stem = {}, {}
    for p in image_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            by_name[p.name.lower()] = p
            by_stem.setdefault(p.stem.lower(), p)
    return by_name, by_stem


def _find_col(df: pd.DataFrame, wanted: str) -> str:
    norm = {c.strip().lower(): c for c in df.columns}
    key = str(wanted).strip().lower()
    if key not in norm:
        raise KeyError(f"Column '{wanted}' not found. Available columns: {list(df.columns)}")
    return norm[key]


# ------------------------------------------------------------ label tables
def load_label_table(cfg: dict, dataset: str, num_classes: int = 5):
    """Return (df, report). df columns: image_id, path, label, dataset.

    Rows are dropped (and counted in `report`) when the image file is missing, the label is
    missing / outside 0..num_classes-1, or (optionally) the image is flagged ungradable.
    """
    dcfg = cfg["data"][dataset]
    root = require_path(dcfg.get("root"), f"{dataset} root")
    frames, report = [], {"dataset": dataset, "missing_image": 0, "bad_label": 0, "ungradable": 0, "csv_rows": 0}

    for i, src in enumerate(dcfg["sources"]):
        csv_path = require_path(resolve(root, src["labels_csv"]), f"{dataset} labels CSV")
        img_dir = require_path(resolve(root, src["image_dir"]), f"{dataset} image directory")
        df = pd.read_csv(csv_path, sep=None, engine="python")
        df.columns = [str(c).strip() for c in df.columns]
        report["csv_rows"] += len(df)

        id_col = _find_col(df, dcfg["id_col"])
        lab_col = _find_col(df, dcfg["label_col"])
        keep = pd.DataFrame({"image_id": df[id_col].astype(str).str.strip(), "label": df[lab_col]})

        gcol = dcfg.get("gradable_col")
        if gcol:
            try:
                keep["gradable"] = pd.to_numeric(df[_find_col(df, gcol)], errors="coerce")
            except KeyError:
                print(f"[warn] gradable column '{gcol}' not found in {csv_path.name}; not filtering.")
                keep["gradable"] = 1
        else:
            keep["gradable"] = 1

        by_name, by_stem = _build_image_index(img_dir)
        paths = []
        for iid in keep["image_id"]:
            p = by_name.get(iid.lower()) or by_stem.get(Path(iid).stem.lower())
            paths.append(str(p) if p else None)
        keep["path"] = paths

        n_missing = keep["path"].isna().sum()
        report["missing_image"] += int(n_missing)
        keep = keep.dropna(subset=["path"])

        keep["label"] = pd.to_numeric(keep["label"], errors="coerce")
        bad = keep["label"].isna() | (keep["label"] < 0) | (keep["label"] > num_classes - 1)
        report["bad_label"] += int(bad.sum())
        keep = keep[~bad]

        if dcfg.get("drop_ungradable", False):
            ung = keep["gradable"] != 1
            report["ungradable"] += int(ung.sum())
            keep = keep[~ung]

        keep["label"] = keep["label"].astype(int)
        frames.append(keep[["image_id", "path", "label"]])

    out = pd.concat(frames, ignore_index=True)
    dup = out.duplicated(subset=["path"], keep="first")
    report["duplicate_ids_dropped"] = int(dup.sum())
    out = out[~dup].reset_index(drop=True)
    out["dataset"] = dataset
    report["usable_rows"] = len(out)
    return out, report


# ---------------------------------------------------------------- validation
def validate_images(df: pd.DataFrame, min_side: int = 128, decode: bool = True, drop_duplicates: bool = True):
    """Check every image opens and is large enough; optionally drop byte-identical duplicates.

    Returns (clean_df, invalid_df). invalid_df has a `reason` column.
    """
    from PIL import Image

    bad_rows, seen_md5, keep_mask = [], {}, []
    for row in progress(list(df.itertuples(index=False)), desc="Validating images", leave=False):
        reason = None
        try:
            with Image.open(row.path) as im:
                w, h = im.size
                if min(w, h) < min_side:
                    reason = f"too small ({w}x{h})"
                elif decode:
                    im.load()
        except Exception as e:  # corrupt / unreadable
            reason = f"unreadable: {type(e).__name__}"
        if reason is None and drop_duplicates:
            with open(row.path, "rb") as f:
                md5 = hashlib.md5(f.read()).hexdigest()
            if md5 in seen_md5:
                reason = f"exact duplicate of {seen_md5[md5]}"
            else:
                seen_md5[md5] = row.image_id
        if reason:
            bad_rows.append({"image_id": row.image_id, "path": row.path, "reason": reason})
        keep_mask.append(reason is None)
    clean = df[np.array(keep_mask, dtype=bool)].reset_index(drop=True)
    return clean, pd.DataFrame(bad_rows, columns=["image_id", "path", "reason"])


# ------------------------------------------------------------------ splitting
def make_splits(df: pd.DataFrame, val_size: float, test_size: float, seed: int):
    """Stratified train/val/test split."""
    from sklearn.model_selection import train_test_split

    train_val, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val["label"], random_state=seed)
    return (d.reset_index(drop=True) for d in (train, val, test))


def save_splits(train, val, test, out_dir) -> None:
    out = ensure_dir(out_dir)
    for name, d in (("train", train), ("val", val), ("test", test)):
        d.to_csv(out / f"{name}.csv", index=False)


# -------------------------------------------------------------- class balance
def class_counts(labels, num_classes: int = 5) -> np.ndarray:
    return np.bincount(np.asarray(labels, dtype=int), minlength=num_classes)


def compute_class_weights(labels, num_classes: int = 5, power: float = 0.5) -> np.ndarray:
    """w_c = (N / (K * n_c)) ** power, so power=1 is inverse frequency and 0.5 is sqrt-inverse.

    Classes with no training samples get weight 0 (they cannot be learned anyway).
    """
    counts = class_counts(labels, num_classes).astype(float)
    n = counts.sum()
    w = np.zeros(num_classes)
    nz = counts > 0
    w[nz] = (n / (nz.sum() * counts[nz])) ** power
    return w
