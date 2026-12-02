#!/usr/bin/env python3
"""
Standalone Statistical Verification Script (Reproducibility Archive Item #9)
Pure-Python + standard library implementation verifying:
  - Cochran's Q omnibus test across all 7 architectures
  - Exact two-sided McNemar binomial p-values across all 21 model pairs
  - Holm-Bonferroni family-wise error correction
  - Cohen's g effect sizes and Wilson 95% confidence intervals
Reads directly from saved *_predictions.csv files (zero GPU required).
"""
import argparse
import csv
import json
import math
from itertools import combinations
from pathlib import Path

BACKBONES = [
    "efficientnet_b3", "resnet50", "densenet121", "mobilenet_v3_large",
    "convnext_tiny", "swin_t", "vit_b_16",
]


def exact_binomial_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test at p=0.5 using log-factorials (zero external deps)."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    log_n = math.lgamma(n + 1)
    p_one = 0.0
    for i in range(0, m + 1):
        log_c = log_n - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        p_one += math.exp(log_c - n * math.log(2.0))
    return min(1.0, 2.0 * p_one)


def wilson_ci(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return round(max(0.0, cen - rad) * 100.0, 2), round(min(1.0, cen + rad) * 100.0, 2)


def holm_bonferroni(pvals):
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running = 0.0
    for rank, (orig_i, pv) in enumerate(indexed):
        running = max(running, min(1.0, pv * (m - rank)))
        adj[orig_i] = running
    return adj


def cochrans_q(correct_cols):
    k = len(correct_cols)
    n = len(correct_cols[0])
    t_j = [sum(col) for col in correct_cols]
    l_i = [sum(correct_cols[j][i] for j in range(k)) for i in range(n)]
    num = (k - 1) * (k * sum(t * t for t in t_j) - (sum(t_j) ** 2))
    den = k * sum(l_i) - sum(l * l for l in l_i)
    return round(num / den, 4) if den > 0 else 0.0


def load_correct_vec(pred_csv: Path):
    vec = []
    with open(pred_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vec.append(int(row["correct"]))
    return vec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", type=str, default="test", choices=["test", "external"])
    ap.add_argument("--out_dir", type=str, default="./reverified_stats")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vecs = {}
    for bb in BACKBONES:
        p = runs_dir / f"{bb}__pad_reflect__seed{args.seed}" / f"{args.split}_predictions.csv"
        vecs[bb] = load_correct_vec(p)

    n = len(vecs[BACKBONES[0]])
    q_stat = cochrans_q([vecs[bb] for bb in BACKBONES])

    wilson_rows = []
    for bb in BACKBONES:
        k = sum(vecs[bb])
        lo, hi = wilson_ci(k, n)
        wilson_rows.append({"backbone": bb, "n": n, "correct": k, "acc_pct": round(100.0 * k / n, 2), "wilson_lo": lo, "wilson_hi": hi})

    pairs = []
    for b1, b2 in combinations(BACKBONES, 2):
        c1, c2 = vecs[b1], vecs[b2]
        n10 = sum(1 for a, b in zip(c1, c2) if a == 1 and b == 0)
        n01 = sum(1 for a, b in zip(c1, c2) if a == 0 and b == 1)
        nd = n10 + n01
        p_raw = exact_binomial_two_sided(min(n10, n01), nd)
        cohen_g = round(abs(n10 / nd - 0.5), 4) if nd > 0 else 0.0
        pairs.append({
            "model_A": b1, "model_B": b2,
            "delta_pp": round(100.0 * (sum(c1) - sum(c2)) / n, 3),
            "n10": n10, "n01": n01, "cohen_g": cohen_g, "mcnemar_p_raw": p_raw,
        })

    p_holm = holm_bonferroni([r["mcnemar_p_raw"] for r in pairs])
    for r, ph in zip(pairs, p_holm):
        r["mcnemar_p_holm"] = ph
        r["sig_holm_005"] = ph < 0.05

    report = {"split": args.split, "seed": args.seed, "n": n, "cochrans_Q": q_stat, "df": len(BACKBONES) - 1, "wilson_95ci": wilson_rows, "pairwise_mcnemar_holm": pairs}
    out_p = out_dir / f"stats_{args.split}_seed{args.seed}.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Cochran's Q ({args.split}, df={len(BACKBONES)-1}) = {q_stat:.4f} | Verified 21 Holm-corrected pairs -> {out_p}")


if __name__ == "__main__":
    main()
