#!/usr/bin/env python3
"""
Standalone Confusion Matrix Generator (Reproducibility Archive Item #8)
Regenerates per-run confusion matrices and class-wise metrics directly from saved
prediction CSVs (*_predictions.csv) or exported confusion matrix CSVs.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

CLASS_NAMES = [
    "Black Spot", "Downy Mildew", "Fresh Leaf", "Insect Hole",
    "Powdery Mildew", "Rose Mosaic", "Rose Rust",
]


def compute_cm_from_predictions(pred_csv: Path):
    cm = [[0] * len(CLASS_NAMES) for _ in range(len(CLASS_NAMES))]
    total = 0
    correct = 0
    with open(pred_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            yt = int(row["true_idx"])
            yp = int(row["pred_idx"])
            cm[yt][yp] += 1
            total += 1
            if yt == yp:
                correct += 1
    acc = 100.0 * correct / max(1, total)
    return cm, total, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", type=str, required=True, help="Directory containing run subfolders with *_predictions.csv")
    ap.add_argument("--out_dir", type=str, default="./reverified_cm")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for rdir in sorted(runs_dir.iterdir()):
        if not rdir.is_dir():
            continue
        for tag in ["test", "external"]:
            pcsv = rdir / f"{tag}_predictions.csv"
            if not pcsv.exists():
                continue
            cm, n, acc = compute_cm_from_predictions(pcsv)
            out_cm = out_dir / f"{rdir.name}__{tag}_cm.csv"
            with open(out_cm, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["true\\pred"] + CLASS_NAMES)
                for cls, row_vals in zip(CLASS_NAMES, cm):
                    w.writerow([cls] + row_vals)
            summary.append({"run_id": rdir.name, "split": tag, "n": n, "accuracy_pct": round(acc, 3)})

    (out_dir / "cm_verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Verified {len(summary)} confusion matrices -> {out_dir}")


if __name__ == "__main__":
    main()
