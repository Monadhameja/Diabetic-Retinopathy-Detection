"""Cross-dataset comparison: APTOS internal test vs IDRiD vs MESSIDOR-2.

    python -m src.compare

Reads the metrics.json files written by train.py and external_validation.py and writes tables and
figures to <output_dir>/comparison/. Torch-free. Datasets whose metrics.json is missing are skipped
with a warning (nothing is ever filled in).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import add_common_args, load_config
from .utils import ensure_dir, load_json

SOURCES = [
    ("APTOS 2019 (internal)", "aptos_internal_test"),
    ("IDRiD (external)", "external_idrid"),
    ("MESSIDOR-2 (external)", "external_messidor2"),
]
COLORS = ["#0072B2", "#E69F00", "#009E73"]  # colour-blind-safe (Okabe-Ito)

OVERALL = [
    ("accuracy", "Accuracy"),
    ("macro_precision", "Macro precision"),
    ("macro_recall", "Macro recall"),
    ("macro_f1", "Macro F1"),
    ("weighted_f1", "Weighted F1"),
    ("quadratic_weighted_kappa", "QWK"),
]


def _fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"


def load_all(out_root: Path):
    res = {}
    for label, folder in SOURCES:
        f = out_root / folder / "metrics.json"
        if f.exists():
            res[label] = load_json(f)
        else:
            print(f"[warn] {f} not found - '{label}' will be omitted.")
    return res


def overall_table(res) -> pd.DataFrame:
    rows = []
    for label, m in res.items():
        r = {"Dataset": label, "N": m["n_samples"]}
        for key, name in OVERALL:
            r[name] = m.get(key)
        ref = m.get("referable_dr", {})
        r["Referable sens."] = ref.get("sensitivity")
        r["Referable spec."] = ref.get("specificity")
        r["Referable AUC"] = ref.get("auc")
        rows.append(r)
    return pd.DataFrame(rows)


def per_class_long(res, class_names) -> pd.DataFrame:
    rows = []
    for label, m in res.items():
        for c, cname in enumerate(class_names):
            d = m["per_class"][str(c)]
            rows.append({"Dataset": label, "Grade": c, "Class": cname, **{k: d[k] for k in
                         ("precision", "recall", "f1", "support", "n_predicted")}})
    return pd.DataFrame(rows)


def delta_table(tbl: pd.DataFrame) -> pd.DataFrame:
    base = tbl.iloc[0]
    cols = [n for _, n in OVERALL]
    rows = []
    for _, r in tbl.iloc[1:].iterrows():
        d = {"Dataset": r["Dataset"], "vs": base["Dataset"]}
        for c in cols:
            a, b = r[c], base[c]
            d[f"Δ {c}"] = None if (pd.isna(a) or pd.isna(b)) else float(a - b)
        rows.append(d)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(str(v) if isinstance(v, (str, int, np.integer)) else _fmt(None if pd.isna(v) else float(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_overall(tbl, out):
    names = [n for _, n in OVERALL]
    x = np.arange(len(names))
    w = 0.8 / max(len(tbl), 1)
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (_, r) in enumerate(tbl.iterrows()):
        vals = [0 if pd.isna(r[n]) else r[n] for n in names]
        bars = ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=f"{r['Dataset']} (n={r['N']})", color=COLORS[i % 3])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Overall performance across datasets (same frozen APTOS-trained checkpoint)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_per_class(pc, metric, class_names, out):
    datasets = list(pc["Dataset"].unique())
    x = np.arange(len(class_names))
    w = 0.8 / max(len(datasets), 1)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, d in enumerate(datasets):
        sub = pc[pc["Dataset"] == d].sort_values("Grade")
        vals = sub[metric].astype(float).to_numpy()
        plotted = np.nan_to_num(vals, nan=0.0)
        bars = ax.bar(x + i * w - 0.4 + w / 2, plotted, w, label=d, color=COLORS[i % 3])
        for b, v, sup in zip(bars, vals, sub["support"]):
            label = "n/a" if np.isnan(v) else f"{v:.2f}"
            ax.text(b.get_x() + b.get_width() / 2, plotted[list(bars).index(b)] + 0.01, label, ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=15)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel(metric.capitalize() if metric != "f1" else "F1-score")
    ax.set_title(f"Per-class {metric if metric != 'f1' else 'F1-score'} (n/a = no ground-truth samples)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusions(res, class_names, out):
    n = len(res)
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 5.2), squeeze=False)
    for ax, (label, m) in zip(axes[0], res.items()):
        cm = np.array(m["confusion_matrix"])
        rs = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, rs, out=np.zeros(cm.shape, dtype=float), where=rs > 0)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(range(len(class_names)))
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted grade")
        ax.set_ylabel("True grade")
        ax.set_title(f"{label}\nn={m['n_samples']}")
    fig.suptitle("Confusion matrices (cell = count and row %)", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(res, class_names, out):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(class_names))
    w = 0.8 / max(len(res), 1)
    for i, (label, m) in enumerate(res.items()):
        d = np.array([m["class_distribution"][str(c)] for c in range(len(class_names))], dtype=float)
        ax.bar(x + i * w - 0.4 + w / 2, d / d.sum(), w, label=label, color=COLORS[i % 3])
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=15)
    ax.set_ylabel("Fraction of dataset")
    ax.set_title("Ground-truth grade distribution per dataset")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    class_names = cfg["classes"]["names"]
    root = Path(cfg["project"]["output_dir"])
    out = ensure_dir(root / "comparison")

    res = load_all(root)
    if not res:
        raise SystemExit("No metrics.json files found. Run train.py and external_validation.py first.")

    tbl = overall_table(res)
    tbl.to_csv(out / "overall_comparison.csv", index=False)
    pc = per_class_long(res, class_names)
    pc.to_csv(out / "per_class_comparison.csv", index=False)

    md = ["# Cross-dataset comparison\n", "## Overall metrics\n", to_markdown(tbl), "\n## Per-class metrics\n",
          to_markdown(pc)]
    if len(tbl) > 1:
        dt = delta_table(tbl)
        dt.to_csv(out / "performance_difference_vs_internal.csv", index=False)
        md += ["\n## Performance difference vs. APTOS internal test (external minus internal)\n", to_markdown(dt)]
    md.append("\n*Metrics are computed from actual model predictions. Macro averages cover only grades that appear "
              "in the dataset's ground truth; per-class values marked n/a have no ground-truth samples.*")
    (out / "comparison.md").write_text("\n".join(md), encoding="utf-8")

    plot_overall(tbl, out / "overall_metrics.png")
    for metric in ("f1", "recall", "precision"):
        plot_per_class(pc, metric, class_names, out / f"per_class_{metric}.png")
    plot_confusions(res, class_names, out / "confusion_matrices.png")
    plot_class_distribution(res, class_names, out / "class_distribution.png")
    print(f"[compare] Wrote tables and figures to {out}")
    print(tbl.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
