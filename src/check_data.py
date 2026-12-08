"""Check dataset paths, labels and images WITHOUT training anything.

    python -m src.check_data --dataset aptos
    python -m src.check_data --dataset all
"""
import argparse

from .config import add_common_args, load_config
from .data_utils import class_counts, load_label_table, validate_images


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--dataset", choices=["aptos", "idrid", "messidor2", "all"], default="all")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    k = len(cfg["classes"]["names"])
    names = ["aptos", "idrid", "messidor2"] if args.dataset == "all" else [args.dataset]
    p = cfg["preprocessing"]
    for n in names:
        print(f"\n=== {n} ===")
        try:
            df, rep = load_label_table(cfg, n, k)
            print("label table:", rep)
            df, bad = validate_images(df, p["min_image_side"], p["check_decode"], p["drop_exact_duplicates"] and n == "aptos")
            if not bad.empty:
                print("Rejection reasons:")
                print(bad["reason"].value_counts())
            print(f"valid images: {len(df)} | rejected: {len(bad)}")
            print("class counts (grades 0..4):", class_counts(df["label"], k).tolist())
        except (FileNotFoundError, KeyError) as e:
            print(f"NOT READY: {e}")


if __name__ == "__main__":
    main()
