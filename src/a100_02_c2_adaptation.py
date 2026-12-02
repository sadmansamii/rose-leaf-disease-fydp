# ==============================================================================
# NOTEBOOK 2: FAIR 3-SEED CROSS-SITE DOMAIN ADAPTATION ON CANONICAL EXT-C2 (3,141)
# DIU CSE FYDP — Multi-Architecture Rose Leaf Benchmark Suite
#
# Runs ALL 7 architectures x {0% frozen, 5%, 10%, 20% target data} x 3 seeds (42, 102, 202)
#   = 21 frozen baselines + 63 adapted runs = 84 fully logged evaluations.
# Key experimental design controls:
#   - Method #8 (multi-seed adaptation >=3 seeds)
#   - Method #9 (5%, 10%, 20% across ALL models for fair comparison)
#   - Results #2 (canonical 3,141 Ext-C2 / 2,197 unseen test everywhere)
#   - Results #3 (exact primary 7-class retention drop reported honestly per model)
#   - Results #4 (per-model ECE pre/post never mixed across models)
#   - Results #6 (all 8 confidence thresholds 0.0..0.98 reported)
#   - Stats #1-#6 (mean +/- SD, 95% CIs, Holm-Bonferroni McNemar, Cohen's g,
#                  Balanced Accuracy, per-class P/R/F1/Specificity, FH% analysis)
# ==============================================================================

# %% [CELL 1] SETUP, DRIVE MOUNT & LOAD CANONICAL SPLITS + PRIMARY CHECKPOINTS
import os
import sys
import json
import math
import time
import shutil
import random
import hashlib
import warnings
import subprocess
import contextlib
import urllib.request
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

OUT_ROOT = Path("/content/drive/MyDrive/Rose_Research_MajorRevision_A100") if IN_COLAB else Path("./Rose_Research_MajorRevision_A100")
ADAPT_OUT = OUT_ROOT / "c2_adaptation_3seed"
for sub in ["runs", "tables", "figures"]:
    (ADAPT_OUT / sub).mkdir(parents=True, exist_ok=True)

LOCAL_CACHE_384 = Path("/content/local_a100_cache_384") if IN_COLAB else Path("./local_a100_cache_384")
LOCAL_C2_CACHE = Path("/content/local_c2_whitebg_384") if IN_COLAB else Path("./local_c2_whitebg_384")

CFG = {
    "CLASS_NAMES": [
        "Black Spot",
        "Downy Mildew",
        "Fresh Leaf",
        "Insect Hole",
        "Powdery Mildew",
        "Rose Mosaic",
        "Rose Rust",
    ],
    "BACKBONES": [
        "efficientnet_b3",
        "resnet50",
        "densenet121",
        "mobilenet_v3_large",
        "convnext_tiny",
        "swin_t",
        "vit_b_16",
    ],
    "SEEDS": [42, 102, 202],
    "BUDGET_FRACS": [0.05, 0.10, 0.20],
    "IMG_SIZE": 224,
    "BATCH_SIZE": 32,
    "EVAL_BATCH_SIZE": 64,
    "NUM_WORKERS": min(4, os.cpu_count() or 2),
    "MAX_EPOCHS": 10,
    "EARLY_STOP_PATIENCE": 3,
    "LOWER_LR": 3.0e-5,
    "UPPER_LR": 1.0e-4,
    "HEAD_LR": 2.0e-4,
    "WEIGHT_DECAY": 1e-4,
    "LABEL_SMOOTHING": 0.05,
    "REPLAY_PER_CLASS": 60,  # 420 primary replay images across all 7 classes
    "ECE_BINS": 15,
    "BOOTSTRAP_ITERS": 2000,
    "ABSTENTION_THRESHOLDS": [0.0, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98],
    "QUICK_SMOKE_TEST": False,
}

if CFG["QUICK_SMOKE_TEST"]:
    CFG["SEEDS"] = [42]
    CFG["MAX_EPOCHS"] = 2
    CFG["BOOTSTRAP_ITERS"] = 200

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = (DEVICE.type == "cuda") and (torch.cuda.get_device_capability()[0] >= 8)
USE_AMP = (DEVICE.type == "cuda")
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def amp_autocast():
    return torch.amp.autocast("cuda", dtype=AMP_DTYPE) if USE_AMP else contextlib.nullcontext()

def make_grad_scaler():
    return torch.amp.GradScaler("cuda") if (USE_AMP and not USE_BF16) else None

# Verify Notebook 1 checkpoints & cached datasets exist
df_prim_train = pd.read_csv(OUT_ROOT / "audit" / "dedup_train.csv")
df_prim_test = pd.read_csv(OUT_ROOT / "audit" / "dedup_test.csv")
df_c2 = pd.read_csv(OUT_ROOT / "audit" / "c2hvz3t6t9_group_splits.csv")
assert len(df_c2) == 3141, f"Expected canonical 3,141 Ext-C2 leaves, got {len(df_c2)}"

# Auto-hydrate fast local 384px SSD caches from Drive archive (~10s on any fresh Colab VM!)
import zipfile
def _hydrate_cache(local_dir: Path, zip_path: Path):
    if local_dir.exists() and any(local_dir.rglob("*.jpg")):
        return
    assert zip_path.exists(), f"Cache archive not found: {zip_path}. Run Notebook 1 completely first!"
    print(f"Auto-hydrating {local_dir.name} from {zip_path.name} ...")
    local_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(local_dir)

_hydrate_cache(LOCAL_CACHE_384, OUT_ROOT / "ssd_cache_zips" / "primary_and_ext284_384px.zip")
_hydrate_cache(LOCAL_C2_CACHE, OUT_ROOT / "ssd_cache_zips" / "c2_3141_whitebg_384px.zip")

df_prim_train["path"] = [str(LOCAL_CACHE_384 / "primary" / lbl / (Path(fn).stem + ".jpg")) for lbl, fn in zip(df_prim_train["label"], df_prim_train["filename"])]
df_prim_test["path"] = [str(LOCAL_CACHE_384 / "primary" / lbl / (Path(fn).stem + ".jpg")) for lbl, fn in zip(df_prim_test["label"], df_prim_test["filename"])]
df_c2["path"] = [str(LOCAL_C2_CACHE / lbl / Path(p).name) for lbl, p in zip(df_c2["label"], df_c2["path"])]

assert Path(df_prim_train.iloc[0]["path"]).exists(), "Failed to hydrate primary cache!"
assert Path(df_c2.iloc[0]["path"]).exists(), "Failed to hydrate canonical Ext-C2 cache!"

df_c2_test = df_c2[df_c2["split"] == "test"].reset_index(drop=True)
df_c2_val = df_c2[df_c2["split"] == "val"].reset_index(drop=True)
df_c2_adapt20 = df_c2[df_c2["split"] == "adapt"].reset_index(drop=True)

assert len(set(df_c2_test["cluster_id"]) & set(df_c2_adapt20["cluster_id"])) == 0
assert len(set(df_c2_test["cluster_id"]) & set(df_c2_val["cluster_id"])) == 0
print(f"Canonical Ext-C2 ready: test={len(df_c2_test):,} | val={len(df_c2_val):,} | adapt20={len(df_c2_adapt20):,} | primary_test={len(df_prim_test):,}")


# %% [CELL 2] UNIFIED 7-MODEL FACTORY, TRANSFORMS & EVALUATION UTILITIES
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(CFG["IMG_SIZE"], scale=(0.82, 1.00), ratio=(3.0 / 4.0, 4.0 / 3.0)),
    transforms.RandomHorizontalFlip(p=0.50),
    transforms.RandomVerticalFlip(p=0.20),
    transforms.RandomRotation(15.0, interpolation=InterpolationMode.BILINEAR, fill=255),
    transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.20, hue=0.04),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((CFG["IMG_SIZE"], CFG["IMG_SIZE"])),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

class RoseDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label_idx"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[idx]

class UnifiedRoseClassifier(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int = 7):
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == "efficientnet_b3":
            bb = models.efficientnet_b3(weights=None)
            feat_dim = bb.classifier[1].in_features
            bb.classifier = nn.Identity()
        elif backbone_name == "resnet50":
            bb = models.resnet50(weights=None)
            feat_dim = bb.fc.in_features
            bb.fc = nn.Identity()
        elif backbone_name == "densenet121":
            bb = models.densenet121(weights=None)
            feat_dim = bb.classifier.in_features
            bb.classifier = nn.Identity()
        elif backbone_name == "mobilenet_v3_large":
            bb = models.mobilenet_v3_large(weights=None)
            feat_dim = bb.classifier[0].in_features
            bb.classifier = nn.Identity()
        elif backbone_name == "convnext_tiny":
            bb = models.convnext_tiny(weights=None)
            feat_dim = bb.classifier[2].in_features
            bb.classifier[2] = nn.Identity()
        elif backbone_name == "swin_t":
            bb = models.swin_t(weights=None)
            feat_dim = bb.head.in_features
            bb.head = nn.Identity()
        elif backbone_name == "vit_b_16":
            bb = models.vit_b_16(weights=None)
            feat_dim = bb.heads.head.in_features
            bb.heads = nn.Identity()
        else:
            raise ValueError(backbone_name)

        self.backbone = bb
        self.head = nn.Sequential(
            nn.Dropout(p=0.30),
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=False),
            nn.Dropout(p=0.20),
            nn.Linear(512, num_classes),
        )

    def get_upper_modules(self):
        b = self.backbone_name
        if b == "efficientnet_b3":
            return [self.backbone.features[-2], self.backbone.features[-1]]
        if b == "resnet50":
            return [self.backbone.layer4]
        if b == "densenet121":
            return [self.backbone.features.denseblock4, self.backbone.features.norm5]
        if b == "mobilenet_v3_large":
            return list(self.backbone.features[-4:])
        if b == "convnext_tiny":
            return [self.backbone.features[-2], self.backbone.features[-1], self.backbone.classifier[0]]
        if b == "swin_t":
            return [self.backbone.features[-2], self.backbone.features[-1], self.backbone.norm]
        if b == "vit_b_16":
            return list(self.backbone.encoder.layers[-3:]) + [self.backbone.encoder.ln]
        raise ValueError(b)

    def get_diff_param_groups(self):
        upper_ids = {id(p) for m in self.get_upper_modules() for p in m.parameters()}
        lower = [p for p in self.backbone.parameters() if id(p) not in upper_ids]
        upper = [p for p in self.backbone.parameters() if id(p) in upper_ids]
        head = list(self.head.parameters())
        for p in self.parameters():
            p.requires_grad = True
        return [
            {"params": lower, "lr": CFG["LOWER_LR"]},
            {"params": upper, "lr": CFG["UPPER_LR"]},
            {"params": head, "lr": CFG["HEAD_LR"]},
        ]

    def forward(self, x):
        return self.head(self.backbone(x))

@torch.no_grad()
def collect_logits_fp32(model, loader):
    model.eval()
    lg, yt = [], []
    for imgs, targets in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)
        out = model(imgs)
        lg.append(np.nan_to_num(out.float().cpu().numpy(), nan=0.0, posinf=50.0, neginf=-50.0))
        yt.append(targets.numpy())
    return np.concatenate(lg, axis=0), np.concatenate(yt, axis=0)

def fit_temperature_brent(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    lt = torch.tensor(val_logits, dtype=torch.float64)
    yt = torch.tensor(val_targets, dtype=torch.long)
    crit = nn.CrossEntropyLoss()
    res = minimize_scalar(lambda t: float(crit(lt / float(t), yt).item()), bounds=(0.15, 10.0), method="bounded")
    return float(res.x) if np.isfinite(res.x) and res.x > 0 else 1.0

def eval_c2_full(logits: np.ndarray, targets: np.ndarray, T: float):
    class_names = CFG["CLASS_NAMES"]
    present = sorted(set(targets.tolist()))
    fresh_idx = class_names.index("Fresh Leaf")

    def _cal(t_val: float):
        sc = torch.from_numpy(logits.astype(np.float64) / float(t_val))
        yt = torch.from_numpy(targets).long()
        probs = torch.softmax(sc, dim=1).numpy()
        nll = float(F.cross_entropy(sc, yt).item())
        oh = np.eye(len(class_names))[targets]
        brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
        confs = probs.max(axis=1)
        preds = probs.argmax(axis=1)
        corr = (preds == targets).astype(np.float64)
        edges = np.linspace(0.0, 1.0, CFG["ECE_BINS"] + 1)
        ece = 0.0
        for i in range(CFG["ECE_BINS"]):
            m = (confs >= edges[i]) & (confs <= edges[i + 1]) if i == 0 else (confs > edges[i]) & (confs <= edges[i + 1])
            if m.any():
                ece += (m.sum() / len(targets)) * abs(corr[m].mean() - confs[m].mean())
        order = np.argsort(-confs)
        err_s = (preds[order] != targets[order]).astype(np.float64)
        cov = np.arange(1, len(targets) + 1) / float(len(targets))
        risk = np.cumsum(err_s) / np.arange(1, len(targets) + 1)
        aurc = float(np.trapezoid(risk, cov)) if hasattr(np, "trapezoid") else float(np.trapz(risk, cov))
        return probs, preds, confs, ece * 100.0, nll, brier, aurc

    _, _, _, ece0, nll0, bs0, _ = _cal(1.0)
    probs, preds, confs, ece1, nll1, bs1, aurc1 = _cal(T)

    acc7 = float(accuracy_score(targets, preds) * 100.0)
    bal_acc = float(balanced_accuracy_score(targets, preds) * 100.0)
    _, _, f1_7, _ = precision_recall_fscore_support(targets, preds, labels=present, average="macro", zero_division=0)
    dmg = (targets != fresh_idx)
    fh7 = float(((preds == fresh_idx) & dmg).sum() / max(1, int(dmg.sum())) * 100.0)
    cm7 = confusion_matrix(targets, preds, labels=list(range(7)))

    sub_probs = torch.softmax(torch.from_numpy(logits[:, present].astype(np.float64) / float(T)), dim=1).numpy()
    sub_preds = np.array([present[i] for i in sub_probs.argmax(axis=1)], dtype=np.int64)
    acc_sub = float(accuracy_score(targets, sub_preds) * 100.0)
    bal_sub = float(balanced_accuracy_score(targets, sub_preds) * 100.0)
    _, _, f1_sub, _ = precision_recall_fscore_support(targets, sub_preds, labels=present, average="macro", zero_division=0)

    y_bin = label_binarize(targets, classes=list(range(7)))
    macro_auc = float(np.mean([auc(*roc_curve(y_bin[:, c], probs[:, c])[:2]) for c in present]))

    pc_p, pc_r, pc_f1, pc_s = precision_recall_fscore_support(targets, preds, labels=present, average=None, zero_division=0)
    per_class = {}
    for i, c in enumerate(present):
        tp = int(cm7[c, c]); fn = int(cm7[c, :].sum() - tp); fp = int(cm7[:, c].sum() - tp)
        tn = int(cm7.sum() - tp - fn - fp)
        per_class[class_names[c]] = {
            "precision": round(float(pc_p[i]), 4), "recall": round(float(pc_r[i]), 4),
            "f1": round(float(pc_f1[i]), 4), "specificity": round(float(tn / max(1, tn + fp)), 4),
            "support": int(pc_s[i]),
        }

    abst = []
    for tau in CFG["ABSTENTION_THRESHOLDS"]:
        keep = confs >= tau
        cov = float(keep.mean() * 100.0)
        if keep.sum() > 0:
            s_acc = float((preds[keep] == targets[keep]).mean() * 100.0)
            s_dmg = (targets[keep] != fresh_idx)
            s_fh = float(((preds[keep] == fresh_idx) & s_dmg).sum() / max(1, int(s_dmg.sum())) * 100.0)
        else:
            s_acc, s_fh = None, None
        abst.append({"tau": tau, "n_kept": int(keep.sum()), "coverage_pct": round(cov, 2),
                     "selective_acc_pct": round(s_acc, 2) if s_acc is not None else None,
                     "selective_fh_pct": round(s_fh, 2) if s_fh is not None else None})

    return {
        "n": int(len(targets)), "T_used": round(float(T), 6),
        "acc_7cls_pct": round(acc7, 3), "balanced_acc_7cls_pct": round(bal_acc, 3),
        "f1_7cls": round(float(f1_7), 4),
        "acc_subset_pct": round(acc_sub, 3), "balanced_acc_subset_pct": round(bal_sub, 3),
        "f1_subset": round(float(f1_sub), 4), "macro_auc": round(macro_auc, 5),
        "fh_pct": round(fh7, 3),
        "ece_before_pct": round(ece0, 4), "ece_after_pct": round(ece1, 4),
        "nll_before": round(nll0, 5), "nll_after": round(nll1, 5),
        "brier_before": round(bs0, 5), "brier_after": round(bs1, 5),
        "aurc": round(aurc1, 5),
        "per_class": per_class, "abstention_8pts": abst, "cm_7cls": cm7.tolist(),
    }

def paired_mcnemar_cohen_g(y, pa, pb):
    ca, cb = (pa == y).astype(int), (pb == y).astype(int)
    n10 = int(((ca == 1) & (cb == 0)).sum())
    n01 = int(((ca == 0) & (cb == 1)).sum())
    nd = n10 + n01
    pval = float(stats.binomtest(min(n10, n01), nd, 0.5, alternative="two-sided").pvalue) if nd > 0 else 1.0
    cohen_g = float(abs(n10 / nd - 0.5)) if nd > 0 else 0.0
    rng_b = np.random.default_rng(42)
    idx = rng_b.integers(0, len(y), size=(CFG["BOOTSTRAP_ITERS"], len(y)))
    diffs = (ca[idx].mean(axis=1) - cb[idx].mean(axis=1)) * 100.0
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "delta_pp": round(float((ca.mean() - cb.mean()) * 100.0), 3),
        "ci95_lo_pp": round(float(lo), 3), "ci95_hi_pp": round(float(hi), 3),
        "n10": n10, "n01": n01, "cohen_g": round(cohen_g, 4), "mcnemar_p_raw": pval,
    }

def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


# %% [CELL 3] RESUME-SAFE 63-RUN ADAPTATION LOOP (7 MODELS x {5%, 10%, 20%} x 3 SEEDS)
c2_test_loader = DataLoader(RoseDataset(df_c2_test, eval_tf), batch_size=CFG["EVAL_BATCH_SIZE"], shuffle=False, num_workers=CFG["NUM_WORKERS"], pin_memory=(DEVICE.type == "cuda"))
c2_val_loader = DataLoader(RoseDataset(df_c2_val, eval_tf), batch_size=CFG["EVAL_BATCH_SIZE"], shuffle=False, num_workers=CFG["NUM_WORKERS"], pin_memory=(DEVICE.type == "cuda"))
prim_test_loader = DataLoader(RoseDataset(df_prim_test, eval_tf), batch_size=CFG["EVAL_BATCH_SIZE"], shuffle=False, num_workers=CFG["NUM_WORKERS"], pin_memory=(DEVICE.type == "cuda"))

def get_adapt_subset(frac: float):
    if frac >= 0.199:
        return df_c2_adapt20.copy().reset_index(drop=True)
    return df_c2_adapt20[df_c2_adapt20["adapt_cum_frac"] <= frac + 1e-9].copy().reset_index(drop=True)

def load_zeroshot_baseline(bb: str, sd: int):
    run_id = f"{bb}__pad_reflect__seed{sd}"
    zs_npz = np.load(OUT_ROOT / "external_eval" / f"zeroshot_c2_3141__{run_id}.npz")
    zs_js = json.loads((OUT_ROOT / "external_eval" / f"zeroshot_c2_3141__{run_id}.json").read_text())
    prim_js = json.loads((OUT_ROOT / "runs" / run_id / "run_summary.json").read_text())
    mask = zs_npz["test_mask"]
    return {
        "logits": zs_npz["logits"][mask],
        "targets": zs_npz["targets"][mask],
        "T_prim": float(zs_npz["T_star"]),
        "metrics": zs_js["c2_unseen_2197"],
        "prim_acc_before": float(prim_js["internal_test"]["acc_7cls_pct"]),
        "prim_bal_before": float(prim_js["internal_test"]["balanced_acc_7cls_pct"]),
    }

def run_adapt_job(bb: str, frac: float, sd: int):
    pct = int(round(frac * 100))
    run_id = f"c2_adapt_{bb}__frac{pct:02d}pct__seed{sd}"
    run_dir = ADAPT_OUT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    sum_json = run_dir / "summary.json"
    if sum_json.exists() and (run_dir / "c2_test_logits.npz").exists():
        print(f"[SKIP - COMPLETED] {run_id}")
        return json.loads(sum_json.read_text())

    seed_everything(sd)
    t0 = time.time()
    zs = load_zeroshot_baseline(bb, sd)
    df_sub = get_adapt_subset(frac)
    assert len(set(df_sub["cluster_id"]) & set(df_c2_test["cluster_id"])) == 0

    # Seed-specific 7-class replay buffer (60/class = 420 primary images)
    replay_parts = [
        df_prim_train[df_prim_train["label"] == c].sample(
            n=min(CFG["REPLAY_PER_CLASS"], int((df_prim_train["label"] == c).sum())), random_state=sd
        )
        for c in CFG["CLASS_NAMES"]
    ]
    df_rep = pd.concat(replay_parts, ignore_index=True)
    rep_k = max(1, int(round(len(df_rep) / max(1, len(df_sub)))))
    df_tr = pd.concat([df_rep] + [df_sub] * rep_k, ignore_index=True)

    g = torch.Generator()
    g.manual_seed(sd)
    tr_loader = DataLoader(RoseDataset(df_tr, train_tf), batch_size=CFG["BATCH_SIZE"], shuffle=True,
                           num_workers=CFG["NUM_WORKERS"], pin_memory=(DEVICE.type == "cuda"), generator=g)

    prim_ckpt = OUT_ROOT / "runs" / f"{bb}__pad_reflect__seed{sd}" / "best_model.pth"
    model = UnifiedRoseClassifier(bb, 7).to(DEVICE)
    model.load_state_dict(torch.load(prim_ckpt, map_location=DEVICE))

    opt = torch.optim.AdamW(model.get_diff_param_groups(), weight_decay=CFG["WEIGHT_DECAY"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2, min_lr=1e-6)
    crit_tr = nn.CrossEntropyLoss(label_smoothing=CFG["LABEL_SMOOTHING"])
    crit_va = nn.CrossEntropyLoss()
    scaler = make_grad_scaler()

    best_vl = float("inf")
    best_ckpt = run_dir / "best_adapted.pth"
    no_imp = 0
    hist = []
    for ep in range(1, CFG["MAX_EPOCHS"] + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for imgs, targets in tr_loader:
            imgs, targets = imgs.to(DEVICE, non_blocking=True), targets.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with amp_autocast():
                logits = model(imgs)
                loss = crit_tr(logits, targets)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            bs = targets.size(0)
            tl += float(loss.item()) * bs
            tc += int((logits.argmax(1) == targets).sum().item())
            tn += bs

        model.eval()
        vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for imgs, targets in c2_val_loader:
                imgs, targets = imgs.to(DEVICE, non_blocking=True), targets.to(DEVICE, non_blocking=True)
                out = model(imgs)
                loss = crit_va(out, targets)
                bs = targets.size(0)
                vl += float(loss.item()) * bs
                vc += int((out.argmax(1) == targets).sum().item())
                vn += bs
        va_loss, va_acc = vl / max(1, vn), vc / max(1, vn)
        sched.step(va_loss)
        hist.append({"epoch": ep, "train_loss": tl / max(1, tn), "train_acc": tc / max(1, tn), "val_loss": va_loss, "val_acc": va_acc})
        if va_loss < best_vl:
            best_vl = va_loss
            no_imp = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            no_imp += 1
            if no_imp >= CFG["EARLY_STOP_PATIENCE"]:
                break

    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE))

    # Calibrate strictly on Ext-C2 val (315) & score on unseen Ext-C2 test (2,197) + primary 7-class test (1,853)
    val_lg, val_yt = collect_logits_fp32(model, c2_val_loader)
    T_tgt = fit_temperature_brent(val_lg, val_yt)
    test_lg, test_yt = collect_logits_fp32(model, c2_test_loader)
    prim_lg, prim_yt = collect_logits_fp32(model, prim_test_loader)

    np.savez_compressed(run_dir / "c2_val_logits.npz", logits=val_lg, targets=val_yt, T_target=T_tgt)
    np.savez_compressed(run_dir / "c2_test_logits.npz", logits=test_lg, targets=test_yt, T_target=T_tgt)
    np.savez_compressed(run_dir / "prim_test_logits.npz", logits=prim_lg, targets=prim_yt)

    m_adapt = eval_c2_full(test_lg, test_yt, T=T_tgt)
    prim_preds = prim_lg.argmax(axis=1)
    prim_acc_after = float(accuracy_score(prim_yt, prim_preds) * 100.0)
    prim_bal_after = float(balanced_accuracy_score(prim_yt, prim_preds) * 100.0)
    sig_vs_0 = paired_mcnemar_cohen_g(test_yt, test_lg.argmax(axis=1), zs["logits"].argmax(axis=1))

    summary = {
        "run_id": run_id,
        "backbone": bb,
        "seed": sd,
        "budget_pct": pct,
        "n_target_train": int(len(df_sub)),
        "n_replay": int(len(df_rep)),
        "n_unseen_test": int(len(df_c2_test)),
        "T_target": round(T_tgt, 6),
        "best_val_loss": round(best_vl, 5),
        "epochs_run": len(hist),
        "elapsed_sec": round(time.time() - t0, 1),
        "metrics_c2_unseen_test": m_adapt,
        "vs_zeroshot_mcnemar": sig_vs_0,
        "primary_7cls_acc_before": round(zs["prim_acc_before"], 3),
        "primary_7cls_acc_after": round(prim_acc_after, 3),
        "primary_7cls_delta_pp": round(prim_acc_after - zs["prim_acc_before"], 3),
        "primary_7cls_bal_after": round(prim_bal_after, 3),
    }
    sum_json.write_text(json.dumps(summary, indent=2))
    print(
        f"  DONE {run_id:42s} ({summary['elapsed_sec']:4.0f}s) | "
        f"C2 Acc={m_adapt['acc_7cls_pct']:5.2f}% (Bal={m_adapt['balanced_acc_7cls_pct']:5.2f}%) "
        f"FH={m_adapt['fh_pct']:4.2f}% ECE={m_adapt['ece_before_pct']:4.2f}%->{m_adapt['ece_after_pct']:4.2f}% | "
        f"Prim={prim_acc_after:5.2f}% ({summary['primary_7cls_delta_pp']:+.2f}pp)"
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary

ALL_ADAPT = []
for bb in CFG["BACKBONES"]:
    for frac in CFG["BUDGET_FRACS"]:
        for sd in CFG["SEEDS"]:
            ALL_ADAPT.append(run_adapt_job(bb, frac, sd))

# %% [CELL 4] AGGREGATE 3-SEED ADAPTATION TABLES WITH HOLM-BONFERRONI & 8-POINT ABSTENTION
per_run_rows = []
for bb in CFG["BACKBONES"]:
    for sd in CFG["SEEDS"]:
        zs = load_zeroshot_baseline(bb, sd)
        m0 = zs["metrics"]
        per_run_rows.append({
            "backbone": bb, "budget_pct": 0, "seed": sd, "n_target_train": 0,
            "acc_7cls": m0["acc_7cls_pct"], "bal_acc": m0["balanced_acc_7cls_pct"],
            "f1_7cls": m0["macro_f1_present"], "acc_sub3": m0["acc_subset_pct"],
            "macro_auc": m0["macro_roc_auc"], "fh_pct": m0["false_healthy_pct"],
            "ece_before": m0["ece_before_pct"], "ece_after": m0["ece_after_pct"],
            "nll_after": m0["nll_after"], "brier_after": m0["brier_after"],
            "prim_acc_before": zs["prim_acc_before"], "prim_acc_after": zs["prim_acc_before"],
            "prim_delta_pp": 0.0, "delta_vs_0_pp": 0.0, "cohen_g": 0.0, "mcnemar_p_raw": 1.0,
        })

for r in ALL_ADAPT:
    m = r["metrics_c2_unseen_test"]
    s = r["vs_zeroshot_mcnemar"]
    per_run_rows.append({
        "backbone": r["backbone"], "budget_pct": r["budget_pct"], "seed": r["seed"],
        "n_target_train": r["n_target_train"],
        "acc_7cls": m["acc_7cls_pct"], "bal_acc": m["balanced_acc_7cls_pct"],
        "f1_7cls": m["f1_7cls"], "acc_sub3": m["acc_subset_pct"],
        "macro_auc": m["macro_auc"], "fh_pct": m["fh_pct"],
        "ece_before": m["ece_before_pct"], "ece_after": m["ece_after_pct"],
        "nll_after": m["nll_after"], "brier_after": m["brier_after"],
        "prim_acc_before": r["primary_7cls_acc_before"], "prim_acc_after": r["primary_7cls_acc_after"],
        "prim_delta_pp": r["primary_7cls_delta_pp"],
        "delta_vs_0_pp": s["delta_pp"], "cohen_g": s["cohen_g"], "mcnemar_p_raw": s["mcnemar_p_raw"],
    })

df_runs = pd.DataFrame(per_run_rows)
# Apply Holm-Bonferroni correction across all 63 non-zero adaptation vs 0% comparisons
mask_nz = df_runs["budget_pct"] > 0
df_runs["mcnemar_p_holm"] = 1.0
df_runs.loc[mask_nz, "mcnemar_p_holm"] = holm_bonferroni(df_runs.loc[mask_nz, "mcnemar_p_raw"].tolist())
df_runs.to_csv(ADAPT_OUT / "tables" / "Table_NB2_ExtC2_All84_Runs.csv", index=False)

# 3-Seed Mean +/- SD summary per (backbone, budget_pct)
def _ms(vals, dec=2):
    arr = np.asarray(vals, dtype=float)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return round(m, dec), round(sd, dec)

agg_rows = []
for bb in CFG["BACKBONES"]:
    for pct in [0, 5, 10, 20]:
        sub = df_runs[(df_runs["backbone"] == bb) & (df_runs["budget_pct"] == pct)]
        acc_m, acc_sd = _ms(sub["acc_7cls"])
        bal_m, bal_sd = _ms(sub["bal_acc"])
        f1_m, f1_sd = _ms(sub["f1_7cls"], 4)
        sub3_m, sub3_sd = _ms(sub["acc_sub3"])
        fh_m, fh_sd = _ms(sub["fh_pct"])
        ece0_m, _ = _ms(sub["ece_before"])
        ece1_m, ece1_sd = _ms(sub["ece_after"])
        pr_m, pr_sd = _ms(sub["prim_acc_after"])
        pd_m, pd_sd = _ms(sub["prim_delta_pp"])
        agg_rows.append({
            "backbone": bb, "budget_pct": pct, "n_target": int(sub["n_target_train"].iloc[0]),
            "acc_7cls_mean": acc_m, "acc_7cls_sd": acc_sd,
            "bal_acc_mean": bal_m, "bal_acc_sd": bal_sd,
            "f1_mean": f1_m, "f1_sd": f1_sd,
            "acc_sub3_mean": sub3_m, "acc_sub3_sd": sub3_sd,
            "fh_mean": fh_m, "fh_sd": fh_sd,
            "ece_before_mean": ece0_m, "ece_after_mean": ece1_m, "ece_after_sd": ece1_sd,
            "prim_acc_after_mean": pr_m, "prim_acc_after_sd": pr_sd,
            "prim_delta_mean_pp": pd_m, "prim_delta_sd_pp": pd_sd,
            "cohen_g_mean": round(float(sub["cohen_g"].mean()), 4),
            "max_p_holm": float(sub["mcnemar_p_holm"].max()),
        })

df_agg = pd.DataFrame(agg_rows)
df_agg.to_csv(ADAPT_OUT / "tables" / "Table_NB2_ExtC2_3Seed_Aggregated.csv", index=False)

# Save full 8-point abstention table (0% vs 20% adapted, 3-seed averaged across all 7 models)
abst_rows = []
for bb in CFG["BACKBONES"]:
    for pct in [0, 20]:
        by_tau = {t: {"cov": [], "acc": [], "fh": []} for t in CFG["ABSTENTION_THRESHOLDS"]}
        for sd in CFG["SEEDS"]:
            if pct == 0:
                pts = load_zeroshot_baseline(bb, sd)["metrics"]["abstention_8pts"]
            else:
                pts = json.loads((ADAPT_OUT / "runs" / f"c2_adapt_{bb}__frac20pct__seed{sd}" / "summary.json").read_text())["metrics_c2_unseen_test"]["abstention_8pts"]
            for p in pts:
                by_tau[p["tau"]]["cov"].append(p["coverage_pct"])
                if p["selective_acc_pct"] is not None:
                    by_tau[p["tau"]]["acc"].append(p["selective_acc_pct"])
                if p["selective_fh_pct"] is not None:
                    by_tau[p["tau"]]["fh"].append(p["selective_fh_pct"])
        for t in CFG["ABSTENTION_THRESHOLDS"]:
            abst_rows.append({
                "backbone": bb, "budget_pct": pct, "tau": t,
                "coverage_mean": round(float(np.mean(by_tau[t]["cov"])), 2),
                "sel_acc_mean": round(float(np.mean(by_tau[t]["acc"])), 2) if by_tau[t]["acc"] else np.nan,
                "sel_fh_mean": round(float(np.mean(by_tau[t]["fh"])), 2) if by_tau[t]["fh"] else np.nan,
            })
pd.DataFrame(abst_rows).to_csv(ADAPT_OUT / "tables" / "Table_NB2_ExtC2_8Threshold_Abstention.csv", index=False)

print("\n=== FAIR 7-MODEL x 3-SEED EXT-C2 ADAPTATION SUMMARY (UNSEEN 2,197 TEST) ===")
print(df_agg[["backbone", "budget_pct", "acc_7cls_mean", "acc_7cls_sd", "bal_acc_mean", "fh_mean", "ece_after_mean", "prim_delta_mean_pp"]].to_string(index=False))
print("\nNOTEBOOK 2 COMPLETE! Proceed directly to Notebook 3 (Multi-Model XAI + Causal Padding Test).")
