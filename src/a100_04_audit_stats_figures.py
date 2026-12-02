# ==============================================================================
# NOTEBOOK 4: FORENSIC LEAKAGE AUDIT, STATISTICAL RIGOR & PUBLICATION FIGURES
# DIU CSE FYDP — Multi-Architecture Rose Leaf Benchmark Suite
#
# Runs:
#   1. Exact 12,349 x 12,349 pHash threshold sweep (dH in {0, 2, 4, 6, 8, 10})
#   2. Secondary similarity checks: 64-bit dHash + ResNet-50 deep embedding cosine audit
#   3. 105 canonical mixed-label clusters forensic inspection + test sensitivity check
#   4. Complete Q1 stats: Cochran's Q, all 21 pairwise Exact McNemar + Holm-Bonferroni,
#      Cohen's g, Wilson 95% CIs, Bootstrap 95% CIs, Balanced Accuracy & Per-Class tables
#   5. Publication 300-DPI figures & lightweight download zip bundle
# ==============================================================================

# %% [CELL 1] SETUP, DRIVE MOUNT & LOAD CANONICAL MANIFESTS
import os
import sys
import json
import math
import time
import zipfile
import warnings
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor

import subprocess
try:
    import imagehash
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ImageHash"])
    import imagehash
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.color": "#cccccc",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#dddddd",
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from scipy import stats
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

OUT_ROOT = Path("/content/drive/MyDrive/Rose_Research_MajorRevision_A100") if IN_COLAB else Path("./Rose_Research_MajorRevision_A100")
AUDIT_OUT = OUT_ROOT / "forensic_and_stats"
for sub in ["tables", "figures"]:
    (AUDIT_OUT / sub).mkdir(parents=True, exist_ok=True)

LOCAL_CACHE_384 = Path("/content/local_a100_cache_384") if IN_COLAB else Path("./local_a100_cache_384")
LOCAL_C2_CACHE = Path("/content/local_c2_whitebg_384") if IN_COLAB else Path("./local_c2_whitebg_384")

CLASS_NAMES = [
    "Black Spot", "Downy Mildew", "Fresh Leaf", "Insect Hole",
    "Powdery Mildew", "Rose Mosaic", "Rose Rust",
]
BACKBONES = [
    "efficientnet_b3", "resnet50", "densenet121", "mobilenet_v3_large",
    "convnext_tiny", "swin_t", "vit_b_16",
]
SHORT_NAMES = {
    "efficientnet_b3": "EffNet-B3", "resnet50": "ResNet-50", "densenet121": "DenseNet-121",
    "mobilenet_v3_large": "MobNetV3-L", "convnext_tiny": "ConvNeXt-T", "swin_t": "Swin-T", "vit_b_16": "ViT-B/16",
}
SEEDS = [42, 102, 202]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _hydrate(local_dir: Path, zp: Path):
    if local_dir.exists() and any(local_dir.rglob("*.jpg")):
        return
    assert zp.exists(), f"Missing {zp}. Run Notebook 1 completely first!"
    print(f"Auto-hydrating {local_dir.name} from {zp.name} ...")
    local_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as zf:
        zf.extractall(local_dir)

_hydrate(LOCAL_CACHE_384, OUT_ROOT / "ssd_cache_zips" / "primary_and_ext284_384px.zip")
_hydrate(LOCAL_C2_CACHE, OUT_ROOT / "ssd_cache_zips" / "c2_3141_whitebg_384px.zip")

df_train = pd.read_csv(OUT_ROOT / "audit" / "dedup_train.csv")
df_valid = pd.read_csv(OUT_ROOT / "audit" / "dedup_valid.csv")
df_test = pd.read_csv(OUT_ROOT / "audit" / "dedup_test.csv")
df_ext284 = pd.read_csv(OUT_ROOT / "audit" / "external_manifest.csv")
df_c2 = pd.read_csv(OUT_ROOT / "audit" / "c2hvz3t6t9_group_splits.csv")

for _df in (df_train, df_valid, df_test):
    _df["path"] = [str(LOCAL_CACHE_384 / "primary" / lbl / (Path(fn).stem + ".jpg")) for lbl, fn in zip(_df["label"], _df["filename"])]
df_ext284["path"] = [str(LOCAL_CACHE_384 / "ext284" / lbl / (Path(fn).stem + ".jpg")) for lbl, fn in zip(df_ext284["label"], df_ext284["filename"])]
df_c2["path"] = [str(LOCAL_C2_CACHE / lbl / Path(p).name) for lbl, p in zip(df_c2["label"], df_c2["path"])]

df_canon = pd.concat([df_train.assign(split="train"), df_valid.assign(split="valid"), df_test.assign(split="test")], ignore_index=True)
assert len(df_canon) == 12349
print(f"Loaded canonical primary ({len(df_canon):,}), Ext-284 ({len(df_ext284):,}), Ext-C2 ({len(df_c2):,})")


# %% [CELL 2] EXACT 12,349 x 12,349 pHash THRESHOLD SENSITIVITY SWEEP (dH in {0, 2, 4, 6, 8, 10})
print("\n=== 1. EXACT pHash THRESHOLD SENSITIVITY SWEEP (dH = 0, 2, 4, 6, 8, 10) ===")
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def hex_to_bytes(hex_list):
    return np.frombuffer(b"".join(bytes.fromhex(h) for h in hex_list), dtype=np.uint8).reshape(-1, 8)

class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return
        if self.rank[ra] < self.rank[rb]: ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]: self.rank[ra] += 1

ph_bytes = hex_to_bytes(df_canon["phash_hex"].tolist())
n_all = len(df_canon)
labels_arr = df_canon["label_idx"].values

# Compute all sparse edges with dH <= 10 in one fast vectorized pass!
edges_by_max_d = defaultdict(list)
for s in tqdm(range(0, n_all, 256), desc="pHash pairwise scan (dH<=10)"):
    e = min(s + 256, n_all)
    d = POPCOUNT_LUT[ph_bytes[s:e, None, :] ^ ph_bytes[None, :, :]].sum(axis=-1)
    ii, jj = np.where(d <= 10)
    for r_loc, c_glob in zip(ii, jj):
        a = s + int(r_loc)
        b = int(c_glob)
        if a < b:
            dist = int(d[r_loc, c_glob])
            edges_by_max_d[dist].append((a, b))

thresholds = [0, 2, 4, 6, 8, 10]
sweep_rows = []
uf = UnionFind(n_all)
prev_t = -1
for thr in thresholds:
    for dist in range(prev_t + 1, thr + 1):
        for a, b in edges_by_max_d[dist]:
            uf.union(a, b)
    prev_t = thr
    roots = [uf.find(i) for i in range(n_all)]
    cl_members = defaultdict(list)
    for idx_i, r in enumerate(roots):
        cl_members[r].append(idx_i)
    sizes = [len(v) for v in cl_members.values()]
    n_cl = len(cl_members)
    n_single = sum(1 for sz in sizes if sz == 1)
    n_multi = sum(1 for sz in sizes if sz >= 2)
    n_imgs_multi = sum(sz for sz in sizes if sz >= 2)
    max_sz = max(sizes)
    n_mixed = sum(1 for v in cl_members.values() if len(set(labels_arr[v])) > 1)
    sweep_rows.append({
        "phash_dH_threshold": thr,
        "total_images": n_all,
        "total_clusters": n_cl,
        "singleton_clusters": n_single,
        "multi_image_clusters": n_multi,
        "images_in_multi_clusters": n_imgs_multi,
        "excess_images_merged": n_all - n_cl,
        "largest_cluster_size": max_sz,
        "mixed_label_clusters": n_mixed,
    })

df_sweep = pd.DataFrame(sweep_rows)
df_sweep.to_csv(AUDIT_OUT / "tables" / "Table_NB4_pHash_Threshold_Sweep.csv", index=False)
print(df_sweep.to_string(index=False))

# Plot pHash threshold sweep justification figure
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].plot(df_sweep["phash_dH_threshold"], df_sweep["largest_cluster_size"], "o-", color="#c0392b", lw=2.0)
axes[0].axvline(2, color="#2980b9", ls="--", lw=1.5, label="Selected threshold (dH <= 2)")
axes[0].set_yscale("log")
axes[0].set_xlabel("pHash Hamming Distance Threshold (dH)", fontweight="bold")
axes[0].set_ylabel("Largest Connected Component Size (log scale)", fontweight="bold")
axes[0].set_title("(a) Transitive Chaining Explosion Above dH = 2", fontweight="bold")
axes[0].grid(alpha=0.3); axes[0].legend()

axes[1].plot(df_sweep["phash_dH_threshold"], df_sweep["multi_image_clusters"], "s-", color="#2c3e50", lw=2.0, label="Multi-image clusters")
axes[1].plot(df_sweep["phash_dH_threshold"], df_sweep["mixed_label_clusters"], "^--", color="#e67e22", lw=2.0, label="Mixed-label clusters")
axes[1].axvline(2, color="#2980b9", ls="--", lw=1.5, label="Selected (dH <= 2)")
axes[1].set_xlabel("pHash Hamming Distance Threshold (dH)", fontweight="bold")
axes[1].set_ylabel("Cluster Count", fontweight="bold")
axes[1].set_title("(b) Multi-Image & Mixed-Label Clusters vs. Threshold", fontweight="bold")
axes[1].grid(alpha=0.3); axes[1].legend()
plt.tight_layout()
plt.savefig(AUDIT_OUT / "figures" / "Fig_NB4_pHash_Threshold_Sweep.png", dpi=300, bbox_inches="tight")
plt.close(fig)


# %% [CELL 3] SECONDARY SIMILARITY AUDIT: 64-BIT dHash + DEEP EMBEDDING COSINE SIMILARITY
print("\n=== 2. SECONDARY SIMILARITY AUDIT (64-BIT dHash + RESNET-50 DEEP EMBEDDINGS) ===")

# 2A. Compute 64-bit dHash for train, test, Ext-284, Ext-C2
def compute_dhash_bytes(paths):
    def _one(p):
        with Image.open(p) as im:
            return np.packbits(imagehash.dhash(im.convert("RGB"), hash_size=8).hash.flatten().astype(np.uint8))
    with ThreadPoolExecutor(max_workers=16) as ex:
        arr = list(tqdm(ex.map(_one, paths), total=len(paths), desc="dHash scan", leave=False))
    return np.stack(arr, axis=0)

dh_tr = compute_dhash_bytes(df_train["path"].tolist())
dh_va = compute_dhash_bytes(df_valid["path"].tolist())
dh_te = compute_dhash_bytes(df_test["path"].tolist())
dh_prim = np.concatenate([dh_tr, dh_va, dh_te], axis=0)
dh_ext284 = compute_dhash_bytes(df_ext284["path"].tolist())
dh_c2 = compute_dhash_bytes(df_c2["path"].tolist())

def min_hamming_stats(query_b, ref_b):
    mins = np.empty(len(query_b), dtype=np.int32)
    for s in range(0, len(query_b), 256):
        e = min(s + 256, len(query_b))
        d = POPCOUNT_LUT[query_b[s:e, None, :] ^ ref_b[None, :, :]].sum(axis=-1)
        mins[s:e] = d.min(axis=1)
    return {
        "min_dH": int(mins.min()), "p01_dH": float(np.percentile(mins, 1)),
        "median_dH": float(np.median(mins)), "pairs_dH_eq_0": int((mins == 0).sum()),
        "pairs_dH_le_2": int((mins <= 2).sum()), "pairs_dH_le_4": int((mins <= 4).sum()),
    }

# 2B. Pretrained ImageNet ResNet-50 2048-D L2-normalized Embeddings on GPU (takes ~15s on A100!)
emb_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
class ImgOnlyDS(Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return emb_tf(im.convert("RGB"))

@torch.no_grad()
def extract_embeddings(paths, model):
    loader = DataLoader(ImgOnlyDS(paths), batch_size=128, shuffle=False, num_workers=4, pin_memory=(DEVICE.type == "cuda"))
    embs = []
    for x in tqdm(loader, desc="ResNet-50 embeddings", leave=False):
        feat = model(x.to(DEVICE, non_blocking=True)).float()
        feat = F.normalize(feat, dim=1)
        embs.append(feat.cpu())
    return torch.cat(embs, dim=0)  # (N, 2048)

res_enc = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
res_enc.fc = nn.Identity()
res_enc = res_enc.to(DEVICE).eval()

E_tr = extract_embeddings(df_train["path"].tolist(), res_enc)
E_va = extract_embeddings(df_valid["path"].tolist(), res_enc)
E_te = extract_embeddings(df_test["path"].tolist(), res_enc)
E_prim = torch.cat([E_tr, E_va, E_te], dim=0)
E_ext284 = extract_embeddings(df_ext284["path"].tolist(), res_enc)
E_c2 = extract_embeddings(df_c2["path"].tolist(), res_enc)
del res_enc
if torch.cuda.is_available():
    torch.cuda.empty_cache()

def max_cosine_stats(E_q, E_ref):
    E_ref_g = E_ref.to(DEVICE)
    max_sims, arg_idx = [], []
    for s in range(0, len(E_q), 512):
        sim = E_q[s:s + 512].to(DEVICE) @ E_ref_g.T
        mv, mi = sim.max(dim=1)
        max_sims.append(mv.cpu().numpy())
        arg_idx.append(mi.cpu().numpy())
    ms = np.concatenate(max_sims)
    mi = np.concatenate(arg_idx)
    return {
        "max_cos": round(float(ms.max()), 4), "p99_cos": round(float(np.percentile(ms, 99)), 4),
        "p95_cos": round(float(np.percentile(ms, 95)), 4), "median_cos": round(float(np.median(ms)), 4),
        "n_cos_ge_095": int((ms >= 0.95).sum()), "n_cos_ge_098": int((ms >= 0.98).sum()),
        "n_query": int(len(ms)),
    }, ms, mi

sec_rows = []
for name, q_dh, r_dh, q_e, r_e in [
    ("Primary Test vs Train (1,853 vs 8,640)", dh_te, dh_tr, E_te, E_tr),
    ("Ext-284 vs Primary (284 vs 12,349)", dh_ext284, dh_prim, E_ext284, E_prim),
    ("Ext-C2 vs Primary (3,141 vs 12,349)", dh_c2, dh_prim, E_c2, E_prim),
]:
    dh_s = min_hamming_stats(q_dh, r_dh)
    cos_s, ms, mi = max_cosine_stats(q_e, r_e)
    sec_rows.append({"comparison": name, **{f"dhash_{k}": v for k, v in dh_s.items()}, **{f"emb_{k}": v for k, v in cos_s.items()}})
    if name.startswith("Primary Test"):
        top_te_idx = np.argsort(-ms)[:8]
        # Save visual contact sheet of top-8 closest train-test pairs by ResNet-50 embedding
        fig, axes = plt.subplots(4, 4, figsize=(11.0, 10.5))
        for k in range(8):
            r = k // 2; c0 = (k % 2) * 2
            ti = int(top_te_idx[k]); tri = int(mi[ti]); sv = float(ms[ti])
            axes[r, c0].imshow(Image.open(df_test.iloc[ti]["path"]).convert("RGB").resize((192, 192)))
            axes[r, c0].set_title(f"Test: {df_test.iloc[ti]['label']}\ncos={sv:.3f}", fontsize=8.5)
            axes[r, c0 + 1].imshow(Image.open(df_train.iloc[tri]["path"]).convert("RGB").resize((192, 192)))
            axes[r, c0 + 1].set_title(f"NN Train: {df_train.iloc[tri]['label']}", fontsize=8.5)
        for ax in axes.ravel(): ax.set_xticks([]); ax.set_yticks([])
        plt.suptitle("Top-8 Closest Cross-Split (Test vs Train) Pairs by Pretrained ResNet-50 Cosine Similarity", fontweight="bold", y=0.995)
        plt.tight_layout()
        plt.savefig(AUDIT_OUT / "figures" / "Fig_NB4_Closest_Embedding_Pairs.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

df_sec = pd.DataFrame(sec_rows)
df_sec.to_csv(AUDIT_OUT / "tables" / "Table_NB4_Secondary_Similarity_Audit.csv", index=False)
print(df_sec.to_string(index=False))


# %% [CELL 4] 105 CANONICAL MIXED-LABEL CLUSTERS FORENSIC & TEST-SENSITIVITY AUDIT
print("\n=== 3. 105 CANONICAL MIXED-LABEL CLUSTERS FORENSIC & SENSITIVITY AUDIT ===")
by_cid = defaultdict(list)
for idx_i, row in df_canon.iterrows():
    by_cid[int(row["cluster_id"])].append(idx_i)

mixed_rows = []
mixed_cids_test = set()
for cid, idxs in sorted(by_cid.items()):
    lbls = [df_canon.iloc[i]["label"] for i in idxs]
    if len(set(lbls)) > 1:
        sp = df_canon.iloc[idxs[0]]["split"]
        if sp == "test":
            mixed_cids_test.add(cid)
        # Compute mean & max pairwise ResNet-50 cosine similarity between DIFFERENT-LABEL members inside the cluster
        embs = E_prim[idxs]
        sim_mat = (embs @ embs.T).numpy()
        diff_sims = [float(sim_mat[a, b]) for a in range(len(idxs)) for b in range(a + 1, len(idxs)) if lbls[a] != lbls[b]]
        mixed_rows.append({
            "cluster_id": cid, "split": sp, "size": len(idxs),
            "classes": " | ".join(sorted(set(lbls))),
            "n_unique_labels": len(set(lbls)),
            "max_cross_label_cos": round(max(diff_sims), 4),
            "mean_cross_label_cos": round(float(np.mean(diff_sims)), 4),
            "likely_true_dup_conflict_cos_ge_090": int(max(diff_sims) >= 0.90),
            "filenames": "; ".join(df_canon.iloc[idxs]["filename"].tolist()),
        })

df_mixed = pd.DataFrame(mixed_rows)
df_mixed.to_csv(AUDIT_OUT / "tables" / "Table_NB4_105_MixedLabel_Clusters_Forensic.csv", index=False)
n_high_cos = int(df_mixed["likely_true_dup_conflict_cos_ge_090"].sum())
print(f"Canonical mixed-label clusters: {len(df_mixed)} ({int(df_mixed['size'].sum())} images)")
print(f"  High-similarity conflicts (cross-label cos >= 0.90): {n_high_cos}/{len(df_mixed)}")
print(f"  Lower-similarity white-bg pHash collisions (cos < 0.90): {len(df_mixed) - n_high_cos}/{len(df_mixed)}")
print(f"  Mixed-label clusters in Test split: {len(mixed_cids_test)} ({int(df_test['cluster_id'].isin(mixed_cids_test).sum())} images)")

# Visual contact sheet of 6 mixed-label clusters (3 highest cosine + 3 lowest cosine)
df_msort = df_mixed.sort_values("max_cross_label_cos", ascending=False)
pick_cids = df_msort.head(3)["cluster_id"].tolist() + df_msort.tail(3)["cluster_id"].tolist()
fig, axes = plt.subplots(6, 3, figsize=(9.5, 14.5))
for ri, cid in enumerate(pick_cids):
    idxs = by_cid[cid]
    # Pick 2-3 images covering different labels
    shown, seen_l = [], set()
    for i in idxs:
        if df_canon.iloc[i]["label"] not in seen_l:
            shown.append(i); seen_l.add(df_canon.iloc[i]["label"])
    for i in idxs:
        if i not in shown and len(shown) < 3:
            shown.append(i)
    cos_v = float(df_mixed[df_mixed["cluster_id"] == cid]["max_cross_label_cos"].iloc[0])
    tag = "High-sim conflict" if ri < 3 else "Low-sim bg collision"
    for ci in range(3):
        ax = axes[ri, ci]
        if ci < len(shown):
            r_i = df_canon.iloc[shown[ci]]
            ax.imshow(Image.open(r_i["path"]).convert("RGB").resize((192, 192)))
            ax.set_title(f"{r_i['label']}\n({r_i['filename'][:18]})", fontsize=8)
        else:
            ax.axis("off")
        ax.set_xticks([]); ax.set_yticks([])
    axes[ri, 0].set_ylabel(f"CID {cid}\n{tag}\ncos={cos_v:.2f}", fontsize=8, fontweight="bold")
plt.suptitle("Forensic Inspection of Canonical Mixed-Label pHash Clusters (Top-3 vs Bottom-3 by Deep Cosine Similarity)", fontweight="bold", y=0.995)
plt.tight_layout()
plt.savefig(AUDIT_OUT / "figures" / "Fig_NB4_MixedLabel_Clusters_Inspection.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Sensitivity check: Primary Test Accuracy WITH all 1,853 vs EXCLUDING 37 mixed-label test images (1,816 clean)
clean_test_mask = ~df_test["cluster_id"].isin(mixed_cids_test).values
sens_rows = []
for bb in BACKBONES:
    acc_all, acc_clean = [], []
    for sd in SEEDS:
        npz = np.load(OUT_ROOT / "runs" / f"{bb}__pad_reflect__seed{sd}" / "test_logits.npz")
        preds = npz["logits"].argmax(axis=1)
        yt = npz["targets"]
        acc_all.append(accuracy_score(yt, preds) * 100.0)
        acc_clean.append(accuracy_score(yt[clean_test_mask], preds[clean_test_mask]) * 100.0)
    sens_rows.append({
        "backbone": bb,
        "acc_all_1853_mean": round(float(np.mean(acc_all)), 2),
        "acc_clean_1816_mean": round(float(np.mean(acc_clean)), 2),
        "delta_clean_minus_all_pp": round(float(np.mean(acc_clean) - np.mean(acc_all)), 2),
    })
df_sens = pd.DataFrame(sens_rows)
df_sens.to_csv(AUDIT_OUT / "tables" / "Table_NB4_MixedLabel_Test_Sensitivity.csv", index=False)
print("\n=== PRIMARY TEST SENSITIVITY (ALL 1,853 vs CLEAN 1,816 EXCLUDING 37 MIXED-LABEL LEAVES) ===")
print(df_sens.to_string(index=False))


# %% [CELL 5] COMPLETE STATISTICAL RIGOR: COCHRAN'S Q, ALL-PAIRS MCNEMAR + HOLM-BONFERRONI, COHEN'S G, WILSON 95% CIs
print("\n=== 4. COCHRAN'S Q + ALL 21 PAIRWISE MCNEMAR + HOLM-BONFERRONI + COHEN'S g ===")

def wilson_ci(k: int, n: int, z: float = 1.959964):
    if n == 0: return 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return round(max(0.0, cen - rad) * 100.0, 2), round(min(1.0, cen + rad) * 100.0, 2)

def cochrans_q_test(correct_matrix: np.ndarray):
    """correct_matrix: shape (N_samples, K_models) binary {0, 1}."""
    n, k = correct_matrix.shape
    T_j = correct_matrix.sum(axis=0)  # per-model correct counts
    L_i = correct_matrix.sum(axis=1)  # per-sample correct counts
    T_bar = T_j.mean()
    num = (k - 1) * (k * np.sum(T_j ** 2) - (np.sum(T_j) ** 2))
    den = k * np.sum(L_i) - np.sum(L_i ** 2)
    Q = float(num / den) if den > 0 else 0.0
    p_val = float(1.0 - stats.chi2.cdf(Q, df=k - 1))
    return round(Q, 4), k - 1, p_val

def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for r, i in enumerate(order):
        rmax = max(rmax, min(1.0, pvals[i] * (m - r)))
        adj[i] = rmax
    return adj.tolist()

def run_cohort_stats(cohort_name: str, logits_by_bb: dict, targets: np.ndarray):
    corr_mat = np.column_stack([(logits_by_bb[bb].argmax(axis=1) == targets).astype(int) for bb in BACKBONES])
    Q, df_q, p_q = cochrans_q_test(corr_mat)
    print(f"  [{cohort_name}] Cochran's Q = {Q:.2f} (df={df_q}, p={p_q:.3e})")

    # Wilson 95% CIs per model
    wilson_rows = []
    for idx_b, bb in enumerate(BACKBONES):
        k_c = int(corr_mat[:, idx_b].sum())
        lo, hi = wilson_ci(k_c, len(targets))
        wilson_rows.append({"cohort": cohort_name, "backbone": bb, "n": len(targets), "correct": k_c,
                            "acc_pct": round(k_c / len(targets) * 100.0, 2), "wilson_lo": lo, "wilson_hi": hi})

    # All 21 pairwise exact McNemar + Cohen's g + bootstrap 95% CI
    rng = np.random.default_rng(42)
    b_idx = rng.integers(0, len(targets), size=(2000, len(targets)))
    pair_rows = []
    for b1, b2 in combinations(BACKBONES, 2):
        c1 = (logits_by_bb[b1].argmax(axis=1) == targets).astype(int)
        c2 = (logits_by_bb[b2].argmax(axis=1) == targets).astype(int)
        n10 = int(((c1 == 1) & (c2 == 0)).sum())
        n01 = int(((c1 == 0) & (c2 == 1)).sum())
        nd = n10 + n01
        p_raw = float(stats.binomtest(min(n10, n01), nd, 0.5, alternative="two-sided").pvalue) if nd > 0 else 1.0
        g_eff = round(abs(n10 / nd - 0.5), 4) if nd > 0 else 0.0
        diffs = (c1[b_idx].mean(axis=1) - c2[b_idx].mean(axis=1)) * 100.0
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        pair_rows.append({
            "cohort": cohort_name, "model_A": b1, "model_B": b2,
            "delta_A_minus_B_pp": round(float((c1.mean() - c2.mean()) * 100.0), 3),
            "ci95_lo_pp": round(float(lo), 3), "ci95_hi_pp": round(float(hi), 3),
            "n10": n10, "n01": n01, "cohen_g": g_eff, "mcnemar_p_raw": p_raw,
        })
    p_holm = holm_bonferroni([r["mcnemar_p_raw"] for r in pair_rows])
    for r, ph in zip(pair_rows, p_holm):
        r["mcnemar_p_holm"] = ph
        r["sig_holm_005"] = bool(ph < 0.05)

    return {"cohort": cohort_name, "cochrans_Q": Q, "df": df_q, "p_value": p_q}, wilson_rows, pair_rows

# Load seed-42 logits across all 4 cohorts (Primary Test 1,853; Ext-284; Ext-C2 0% 2,197; Ext-C2 20% 2,197)
cohorts_data = {}
for cname, loader_fn in [
    ("Primary_Test_1853", lambda bb: (np.load(OUT_ROOT / "runs" / f"{bb}__pad_reflect__seed42" / "test_logits.npz")["logits"],
                                       np.load(OUT_ROOT / "runs" / f"{bb}__pad_reflect__seed42" / "test_logits.npz")["targets"])),
    ("Ext284_Outdoor", lambda bb: (np.load(OUT_ROOT / "runs" / f"{bb}__pad_reflect__seed42" / "external_logits.npz")["logits"],
                                    np.load(OUT_ROOT / "runs" / f"{bb}__pad_reflect__seed42" / "external_logits.npz")["targets"])),
    ("ExtC2_0pct_2197", lambda bb: (lambda d: (d["logits"][d["test_mask"]], d["targets"][d["test_mask"]]))(
                                     np.load(OUT_ROOT / "external_eval" / f"zeroshot_c2_3141__{bb}__pad_reflect__seed42.npz"))),
    ("ExtC2_20pct_2197", lambda bb: (np.load(OUT_ROOT / "c2_adaptation_3seed" / "runs" / f"c2_adapt_{bb}__frac20pct__seed42" / "c2_test_logits.npz")["logits"],
                                      np.load(OUT_ROOT / "c2_adaptation_3seed" / "runs" / f"c2_adapt_{bb}__frac20pct__seed42" / "c2_test_logits.npz")["targets"])),
]:
    lg_map, yt_ref = {}, None
    for bb in BACKBONES:
        lg, yt = loader_fn(bb)
        lg_map[bb] = lg
        yt_ref = yt
    cohorts_data[cname] = (lg_map, yt_ref)

cochran_all, wilson_all, pairs_all = [], [], []
for cname, (lg_map, yt_ref) in cohorts_data.items():
    cq, wr, pr = run_cohort_stats(cname, lg_map, yt_ref)
    cochran_all.append(cq); wilson_all.extend(wr); pairs_all.extend(pr)

pd.DataFrame(cochran_all).to_csv(AUDIT_OUT / "tables" / "Table_NB4_Cochrans_Q_AllCohorts.csv", index=False)
pd.DataFrame(wilson_all).to_csv(AUDIT_OUT / "tables" / "Table_NB4_Wilson95CI_AllCohorts.csv", index=False)
pd.DataFrame(pairs_all).to_csv(AUDIT_OUT / "tables" / "Table_NB4_AllPairs_McNemar_HolmBonferroni.csv", index=False)

# Bonus: Zero-Extra-Training Calibrated Multi-Architecture Soft-Voting Ensemble Evaluation
ens_configs = {
    "Ensemble_Top3_Diverse (SwinT+ConvNeXtT+ResNet50)": ["swin_t", "convnext_tiny", "resnet50"],
    "Ensemble_All7_EqualWeight": BACKBONES,
    "Ensemble_EdgeModern (MobNetV3L+ConvNeXtT)": ["mobilenet_v3_large", "convnext_tiny"],
}
ens_rows = []
for cname, (lg_map, yt_ref) in cohorts_data.items():
    for ename, members in ens_configs.items():
        # Average softmax probabilities from seed-42 models (temperature-calibrated where T is stored)
        probs_list = []
        for bb in members:
            if cname == "Primary_Test_1853":
                t_val = float(np.load(OUT_ROOT / "runs" / f"{bb}__pad_reflect__seed42" / "test_logits.npz")["T_star"])
            elif cname == "Ext284_Outdoor":
                t_val = float(np.load(OUT_ROOT / "runs" / f"{bb}__pad_reflect__seed42" / "external_logits.npz")["T_star"])
            elif cname == "ExtC2_0pct_2197":
                t_val = float(np.load(OUT_ROOT / "external_eval" / f"zeroshot_c2_3141__{bb}__pad_reflect__seed42.npz")["T_star"])
            else:
                t_val = float(np.load(OUT_ROOT / "c2_adaptation_3seed" / "runs" / f"c2_adapt_{bb}__frac20pct__seed42" / "c2_test_logits.npz")["T_target"])
            pr = torch.softmax(torch.from_numpy(lg_map[bb].astype(np.float64) / t_val), dim=1).numpy()
            probs_list.append(pr)
        p_ens = np.mean(probs_list, axis=0)
        preds_e = p_ens.argmax(axis=1)
        acc_e = round(float(accuracy_score(yt_ref, preds_e) * 100.0), 2)
        bal_e = round(float(balanced_accuracy_score(yt_ref, preds_e) * 100.0), 2)
        dmg = (yt_ref != 2)
        fh_e = round(float(((preds_e == 2) & dmg).sum() / max(1, int(dmg.sum())) * 100.0), 2)
        lo_w, hi_w = wilson_ci(int((preds_e == yt_ref).sum()), len(yt_ref))
        ens_rows.append({"cohort": cname, "ensemble": ename, "acc_pct": acc_e, "bal_acc_pct": bal_e,
                         "fh_pct": fh_e, "wilson_lo": lo_w, "wilson_hi": hi_w})
df_ens = pd.DataFrame(ens_rows)
df_ens.to_csv(AUDIT_OUT / "tables" / "Table_NB4_Calibrated_Ensemble_Bonus.csv", index=False)
print("\n=== BONUS CALIBRATED MULTI-ARCHITECTURE ENSEMBLE SUMMARY ===")
print(df_ens.to_string(index=False))


# %% [CELL 6] PUBLICATION 300-DPI MASTER BENCHMARK & ADAPTATION FIGURES + DOWNLOAD ZIP
df_nb1 = pd.read_csv(OUT_ROOT / "tables" / "Table_NB1_7Architecture_3Seed_Summary.csv")
df_nb2 = pd.read_csv(OUT_ROOT / "c2_adaptation_3seed" / "tables" / "Table_NB2_ExtC2_3Seed_Aggregated.csv")

# Figure A: 7-Architecture 3-Seed Performance Across Primary, Ext-284, Ext-C2 (0% vs 20%)
fig, ax = plt.subplots(figsize=(11.5, 5.2))
x = np.arange(len(BACKBONES))
w = 0.20
p_m = [float(df_nb1[df_nb1["backbone"] == b]["int_acc_mean"].iloc[0]) for b in BACKBONES]
p_s = [float(df_nb1[df_nb1["backbone"] == b]["int_acc_sd"].iloc[0]) for b in BACKBONES]
e_m = [float(df_nb1[df_nb1["backbone"] == b]["ext284_acc_mean"].iloc[0]) for b in BACKBONES]
e_s = [float(df_nb1[df_nb1["backbone"] == b]["ext284_acc_sd"].iloc[0]) for b in BACKBONES]
c0_m = [float(df_nb2[(df_nb2["backbone"] == b) & (df_nb2["budget_pct"] == 0)]["acc_7cls_mean"].iloc[0]) for b in BACKBONES]
c0_s = [float(df_nb2[(df_nb2["backbone"] == b) & (df_nb2["budget_pct"] == 0)]["acc_7cls_sd"].iloc[0]) for b in BACKBONES]
c20_m = [float(df_nb2[(df_nb2["backbone"] == b) & (df_nb2["budget_pct"] == 20)]["acc_7cls_mean"].iloc[0]) for b in BACKBONES]
c20_s = [float(df_nb2[(df_nb2["backbone"] == b) & (df_nb2["budget_pct"] == 20)]["acc_7cls_sd"].iloc[0]) for b in BACKBONES]

ax.bar(x - 1.5 * w, p_m, w, yerr=p_s, capsize=3, label="Primary Test (1,853, 7-cls)")
ax.bar(x - 0.5 * w, e_m, w, yerr=e_s, capsize=3, label="Ext-284 Outdoor (284, 0-shot)")
ax.bar(x + 0.5 * w, c0_m, w, yerr=c0_s, capsize=3, label="Ext-C2 Unseen (2,197, 0-shot)")
ax.bar(x + 1.5 * w, c20_m, w, yerr=c20_s, capsize=3, label="Ext-C2 Unseen (2,197, 20% Adapted)")
ax.set_xticks(x)
ax.set_xticklabels([SHORT_NAMES[b] for b in BACKBONES], fontsize=9.5, fontweight="bold")
ax.set_ylabel("7-Class Accuracy (%) [Mean +/- SD, 3 Seeds]", fontweight="bold")
ax.set_ylim(40, 104)
ax.set_title("7-Architecture (CNN, ConvNeXt, Swin, ViT) Internal, Zero-Shot External & Adapted Accuracy", fontweight="bold")
ax.grid(axis="y", alpha=0.3); ax.legend(loc="lower right", ncol=2, fontsize=8.5)
plt.tight_layout()
plt.savefig(AUDIT_OUT / "figures" / "Fig_NB4_7Architecture_Master_Benchmark.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure B: Fair 3-Seed Ext-C2 Adaptation Learning Curves (All 7 Models, 0% -> 5% -> 10% -> 20%) + Primary Retention
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
budgets = [0, 5, 10, 20]
for bb in BACKBONES:
    sub = df_nb2[df_nb2["backbone"] == bb].sort_values("budget_pct")
    axes[0].errorbar(sub["budget_pct"], sub["acc_7cls_mean"], yerr=sub["acc_7cls_sd"], marker="o", lw=1.8, capsize=3, label=SHORT_NAMES[bb])
    axes[1].errorbar(sub["budget_pct"], sub["prim_acc_after_mean"], yerr=sub["prim_acc_after_sd"], marker="s", lw=1.8, capsize=3, label=SHORT_NAMES[bb])

axes[0].set_title("(a) Ext-C2 Unseen Test Accuracy (3-Seed Mean +/- SD)", fontweight="bold")
axes[0].set_xlabel("Labeled Target Budget (%)", fontweight="bold"); axes[0].set_ylabel("Ext-C2 7-Class Accuracy (%)", fontweight="bold")
axes[0].set_xticks(budgets); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8, ncol=2)

axes[1].set_title("(b) Primary 7-Class Retention Trade-Off (3-Seed Mean +/- SD)", fontweight="bold")
axes[1].set_xlabel("Labeled Target Budget (%)", fontweight="bold"); axes[1].set_ylabel("Primary Test 7-Class Accuracy (%)", fontweight="bold")
axes[1].set_xticks(budgets); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(AUDIT_OUT / "figures" / "Fig_NB4_ExtC2_3Seed_Adaptation_and_Retention.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure C: Top Primary Model (highest int_acc_mean, seed 42) — Zoomed OvR ROC-AUC + 7-Class Confusion Matrix
best_int_bb = df_nb1.sort_values("int_acc_mean", ascending=False).iloc[0]["backbone"]
best_int_npz = np.load(OUT_ROOT / "runs" / f"{best_int_bb}__pad_reflect__seed42" / "test_logits.npz")
p_best = torch.softmax(torch.from_numpy(best_int_npz["logits"].astype(np.float64) / float(best_int_npz["T_star"])), dim=1).numpy()
y_best = best_int_npz["targets"]
y_bin_b = label_binarize(y_best, classes=list(range(7)))

fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
pal7 = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#333333"]
for ci, cls in enumerate(CLASS_NAMES):
    fpr, tpr, _ = roc_curve(y_bin_b[:, ci], p_best[:, ci])
    axes[0].plot(fpr, tpr, color=pal7[ci], lw=2.0, label=f"{cls} (AUC={auc(fpr, tpr):.4f})")
axes[0].set_xlim(0.0, 0.12); axes[0].set_ylim(0.88, 1.005)
axes[0].set_xlabel("False Positive Rate", fontweight="bold"); axes[0].set_ylabel("True Positive Rate", fontweight="bold")
axes[0].set_title(f"(a) Zoomed One-vs-Rest ROC ({SHORT_NAMES[best_int_bb]}, Seed 42)", fontweight="bold")
axes[0].grid(alpha=0.35); axes[0].legend(loc="lower right", fontsize=8.2)

cm_best = confusion_matrix(y_best, p_best.argmax(axis=1), labels=list(range(7)))
im_cm = axes[1].imshow(cm_best, interpolation="nearest", cmap="Blues")
plt.colorbar(im_cm, ax=axes[1], fraction=0.046, pad=0.04)
axes[1].set_xticks(range(7)); axes[1].set_yticks(range(7))
axes[1].set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=8.5)
axes[1].set_yticklabels(CLASS_NAMES, fontsize=8.5)
thr_b = cm_best.max() / 2.0
for i in range(7):
    for j in range(7):
        axes[1].text(j, i, f"{cm_best[i, j]}", ha="center", va="center",
                     color="white" if cm_best[i, j] > thr_b else "black", fontsize=8.5, fontweight="bold" if i == j else "normal")
axes[1].set_xlabel("Predicted Label", fontweight="bold"); axes[1].set_ylabel("True Label", fontweight="bold")
axes[1].set_title(f"(b) Deduplicated Internal Test CM (Acc={accuracy_score(y_best, p_best.argmax(1))*100:.2f}%)", fontweight="bold")
plt.tight_layout()
plt.savefig(AUDIT_OUT / "figures" / "Fig_NB4_ROC_and_Internal_CM.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure D: Calibration Reliability Diagram + 8-Threshold Risk-Coverage & False-Healthy Curves (Top Adapted Model)
df_c2_20 = df_nb2[df_nb2["budget_pct"] == 20].sort_values("acc_7cls_mean", ascending=False)
best_c2_bb = df_c2_20.iloc[0]["backbone"]
df_abst8 = pd.read_csv(OUT_ROOT / "c2_adaptation_3seed" / "tables" / "Table_NB2_ExtC2_8Threshold_Abstention.csv")

def _rel_bins(logits, targets, T, n_bins=15):
    pr = torch.softmax(torch.from_numpy(logits.astype(np.float64) / float(T)), dim=1).numpy()
    cf = pr.max(axis=1); cr = (pr.argmax(axis=1) == targets).astype(np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    bx, by, ece = [], [], 0.0
    for i in range(n_bins):
        m = (cf >= edges[i]) & (cf <= edges[i + 1]) if i == 0 else (cf > edges[i]) & (cf <= edges[i + 1])
        if m.any():
            bc, ba = cf[m].mean(), cr[m].mean()
            bx.append(bc); by.append(ba); ece += (m.sum() / len(targets)) * abs(ba - bc)
    return bx, by, ece * 100.0

c2_0_npz = np.load(OUT_ROOT / "external_eval" / f"zeroshot_c2_3141__{best_c2_bb}__pad_reflect__seed42.npz")
c2_20_npz = np.load(OUT_ROOT / "c2_adaptation_3seed" / "runs" / f"c2_adapt_{best_c2_bb}__frac20pct__seed42" / "c2_test_logits.npz")
bx0, by0, ece0 = _rel_bins(c2_0_npz["logits"][c2_0_npz["test_mask"]], c2_0_npz["targets"][c2_0_npz["test_mask"]], float(c2_0_npz["T_star"]))
bx20_raw, by20_raw, ece20_raw = _rel_bins(c2_20_npz["logits"], c2_20_npz["targets"], 1.0)
bx20_cal, by20_cal, ece20_cal = _rel_bins(c2_20_npz["logits"], c2_20_npz["targets"], float(c2_20_npz["T_target"]))

fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
axes[0].plot([0, 1], [0, 1], "k--", lw=1.1, label="Perfect calibration")
axes[0].plot(bx0, by0, "o--", color="#D55E00", lw=1.8, label=f"0% Frozen (ECE={ece0:.2f}%)")
axes[0].plot(bx20_raw, by20_raw, "s:", color="#E69F00", lw=1.8, label=f"20% Adapted Uncal. (ECE={ece20_raw:.2f}%)")
axes[0].plot(bx20_cal, by20_cal, "^-", color="#0072B2", lw=2.2, label=f"20% Adapted Cal. (ECE={ece20_cal:.2f}%)")
axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1.02)
axes[0].set_xlabel("Mean Predicted Confidence", fontweight="bold"); axes[0].set_ylabel("Observed Accuracy", fontweight="bold")
axes[0].set_title(f"(a) Ext-C2 Reliability ({SHORT_NAMES[best_c2_bb]}, Seed 42)", fontweight="bold")
axes[0].grid(alpha=0.35); axes[0].legend(loc="lower right", fontsize=8.2)

sub_a0 = df_abst8[(df_abst8["backbone"] == best_c2_bb) & (df_abst8["budget_pct"] == 0)].sort_values("tau")
sub_a20 = df_abst8[(df_abst8["backbone"] == best_c2_bb) & (df_abst8["budget_pct"] == 20)].sort_values("tau")
axes[1].plot(sub_a0["coverage_mean"], sub_a0["sel_acc_mean"], "o--", color="#D55E00", lw=1.9, label="0% Frozen — Selective Acc (%)")
axes[1].plot(sub_a20["coverage_mean"], sub_a20["sel_acc_mean"], "s-", color="#0072B2", lw=2.2, label="20% Adapted — Selective Acc (%)")
ax2r = axes[1].twinx()
ax2r.spines["top"].set_visible(False)
ax2r.plot(sub_a0["coverage_mean"], sub_a0["sel_fh_mean"], "x:", color="#CC79A7", lw=1.6, label="0% Frozen — False-Healthy (%)")
ax2r.plot(sub_a20["coverage_mean"], sub_a20["sel_fh_mean"], "d-", color="#009E73", lw=1.8, label="20% Adapted — False-Healthy (%)")
axes[1].set_xlabel("Coverage (% Auto-Classified across 8 Thresholds: 0.00–0.98)", fontweight="bold")
axes[1].set_ylabel("Selective Accuracy (%)", fontweight="bold", color="#0072B2")
ax2r.set_ylabel("False-Healthy Rate (%)", fontweight="bold", color="#009E73")
axes[1].set_title(f"(b) 8-Threshold Selective Abstention ({SHORT_NAMES[best_c2_bb]}, 3-Seed Mean)", fontweight="bold")
axes[1].grid(alpha=0.35)
h1, l1 = axes[1].get_legend_handles_labels(); h2, l2 = ax2r.get_legend_handles_labels()
axes[1].legend(h1 + h2, l1 + l2, loc="center left", fontsize=7.8)
plt.tight_layout()
plt.savefig(AUDIT_OUT / "figures" / "Fig_NB4_Calibration_and_Abstention_8Pts.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure E: Side-by-Side Unseen Ext-C2 (2,197) Confusion Matrices — 0% Frozen vs 20% Adapted
fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
c2_y_true = c2_0_npz["targets"][c2_0_npz["test_mask"]]
c2_p0 = c2_0_npz["logits"][c2_0_npz["test_mask"]].argmax(axis=1)
c2_p20 = c2_20_npz["logits"].argmax(axis=1)
for ax, preds_c, title_c in [
    (axes[0], c2_p0, f"(a) 0% Frozen Zero-Shot ({SHORT_NAMES[best_c2_bb]}, Acc={accuracy_score(c2_y_true, c2_p0)*100:.2f}%)"),
    (axes[1], c2_p20, f"(b) 20% Target-Adapted ({SHORT_NAMES[best_c2_bb]}, Acc={accuracy_score(c2_y_true, c2_p20)*100:.2f}%)"),
]:
    cm_c = confusion_matrix(c2_y_true, preds_c, labels=[0, 2, 3, 1, 4, 5, 6])
    # Show 3 true present rows x 7 predicted columns (transparently exposes out-of-subset leakage!)
    cm_3x7 = cm_c[:3, :]
    col_lbls = ["Black Spot", "Fresh Leaf", "Insect Hole", "Downy M.", "Powdery M.", "Rose Mos.", "Rose Rust"]
    row_lbls = ["Black Spot\n(n=641)", "Fresh Leaf\n(n=958)", "Insect Hole\n(n=598)"]
    im_e = ax.imshow(cm_3x7, cmap="Blues", aspect="auto")
    ax.set_xticks(range(7)); ax.set_yticks(range(3))
    ax.set_xticklabels(col_lbls, rotation=32, ha="right", fontsize=8.5)
    ax.set_yticklabels(row_lbls, fontsize=8.8, fontweight="bold")
    th = cm_3x7.max() / 2.0
    for i in range(3):
        for j in range(7):
            ax.text(j, i, f"{cm_3x7[i, j]}", ha="center", va="center",
                    color="white" if cm_3x7[i, j] > th else "black", fontsize=9, fontweight="bold" if i == j else "normal")
    ax.set_xlabel("Predicted 7-Class Label", fontweight="bold"); ax.set_ylabel("True Ext-C2 Label", fontweight="bold")
    ax.set_title(title_c, fontweight="bold", fontsize=9.8)
plt.tight_layout()
plt.savefig(AUDIT_OUT / "figures" / "Fig_NB4_ExtC2_Confusion_0pct_vs_20pct.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Bundle ALL lightweight tables, JSON summaries, logs, histories, and 300-DPI figures into ONE easy download zip!
bundle_zip = OUT_ROOT / "MajorRevision_A100_Results_Bundle.zip"
include_exts = {".csv", ".json", ".png", ".txt"}
with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT_ROOT.rglob("*")):
        if not p.is_file():
            continue
        if p == bundle_zip:
            continue
        if p.suffix.lower() in include_exts:
            zf.write(p, arcname=str(p.relative_to(OUT_ROOT)))

print("\n" + "=" * 78)
print(f"ALL 4 NOTEBOOKS COMPLETE! DOWNLOAD THIS SINGLE BUNDLE TO YOUR PC:")
print(f"  {bundle_zip}  ({bundle_zip.stat().st_size / (1024**2):.2f} MB)")
print(f"AND FOR REALME 10 SMARTPHONE BENCHMARKING:")
print(f"  {OUT_ROOT / 'mobile_export' / 'Realme10_ONNX_Models.zip'}")
print("=" * 78)
