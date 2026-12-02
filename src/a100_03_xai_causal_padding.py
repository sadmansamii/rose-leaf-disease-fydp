# ==============================================================================
# NOTEBOOK 3: MULTI-MODEL x MULTI-METHOD QUANTITATIVE XAI + CAUSAL PADDING TEST
# DIU CSE FYDP — Multi-Architecture Rose Leaf Benchmark Suite
#
# Multi-method quantitative XAI & causal Conv2d padding verification:
#   1. Multi-model quantitative XAI across ALL 7 architectures (CNNs + ConvNeXt + Swin + ViT)
#   2. Multi-method comparison: Grad-CAM vs Grad-CAM++ vs Eigen-CAM
#   3. Controlled CAUSAL internal Conv2d padding experiment (zeros vs reflect conv,
#      zero-shot + fine-tuned, on real test leaves + synthetic uniform canvas probes!)
#   4. 3-seed Zero-Fill vs Reflection-Pad rotation ablation with Wilcoxon + Holm-Bonferroni
#   5. Quantitative Deletion AUC, Insertion AUC, Border Energy, (0,0) Corner Energy, Cross-Model IoU
#   6. Honest reporting of both positive and negative faithfulness trade-offs
# ==============================================================================

# %% [CELL 1] SETUP, DRIVE MOUNT & UNIFIED 7-MODEL FACTORY
import os
import sys
import copy
import json
import math
import time
import random
import warnings
import contextlib
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from scipy import stats
from sklearn.metrics import accuracy_score
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

OUT_ROOT = Path("/content/drive/MyDrive/Rose_Research_MajorRevision_A100") if IN_COLAB else Path("./Rose_Research_MajorRevision_A100")
XAI_OUT = OUT_ROOT / "xai_multimodel_causal"
for sub in ["tables", "figures", "maps"]:
    (XAI_OUT / sub).mkdir(parents=True, exist_ok=True)

LOCAL_CACHE_384 = Path("/content/local_a100_cache_384") if IN_COLAB else Path("./local_a100_cache_384")

CFG = {
    "CLASS_NAMES": [
        "Black Spot", "Downy Mildew", "Fresh Leaf", "Insect Hole",
        "Powdery Mildew", "Rose Mosaic", "Rose Rust",
    ],
    "BACKBONES": [
        "efficientnet_b3", "resnet50", "densenet121", "mobilenet_v3_large",
        "convnext_tiny", "swin_t", "vit_b_16",
    ],
    "SEEDS": [42, 102, 202],
    "IMG_SIZE": 224,
    "XAI_N_SAMPLES": 200,      # Stratified test leaves (~28-29 per class)
    "PERTURB_STEPS": 20,       # 21 operating points (0%..100% in 5% increments)
    "CAUSAL_FT_EPOCHS": 3,     # Fine-tuning epochs for reflect-conv causal test
    "QUICK_SMOKE_TEST": False,
}

if CFG["QUICK_SMOKE_TEST"]:
    CFG["XAI_N_SAMPLES"] = 21
    CFG["PERTURB_STEPS"] = 10
    CFG["SEEDS"] = [42]
    CFG["CAUSAL_FT_EPOCHS"] = 1

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = (DEVICE.type == "cuda") and (torch.cuda.get_device_capability()[0] >= 8)
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MEAN_T = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
STD_T = torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)

eval_tf = transforms.Compose([
    transforms.Resize((CFG["IMG_SIZE"], CFG["IMG_SIZE"])),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

import zipfile
if not (LOCAL_CACHE_384.exists() and any(LOCAL_CACHE_384.rglob("*.jpg"))):
    _zp = OUT_ROOT / "ssd_cache_zips" / "primary_and_ext284_384px.zip"
    assert _zp.exists(), f"Missing {_zp}. Run Notebook 1 completely first!"
    print(f"Auto-hydrating {LOCAL_CACHE_384.name} from {_zp.name} ...")
    LOCAL_CACHE_384.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(_zp) as zf:
        zf.extractall(LOCAL_CACHE_384)

df_train = pd.read_csv(OUT_ROOT / "audit" / "dedup_train.csv")
df_test = pd.read_csv(OUT_ROOT / "audit" / "dedup_test.csv")
for _df in (df_train, df_test):
    _df["path"] = [str(LOCAL_CACHE_384 / "primary" / lbl / (Path(fn).stem + ".jpg")) for lbl, fn in zip(_df["label"], _df["filename"])]
assert Path(df_test.iloc[0]["path"]).exists(), "Failed to hydrate primary cache!"

# Deterministic stratified sample of N=200 test images across all 7 classes
def sample_stratified(df: pd.DataFrame, n_total: int, seed: int = 42) -> pd.DataFrame:
    per_cls = max(1, n_total // len(CFG["CLASS_NAMES"]))
    parts = []
    for c in CFG["CLASS_NAMES"]:
        sub = df[df["label"] == c]
        parts.append(sub.sample(n=min(per_cls, len(sub)), random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    rem = n_total - len(out)
    if rem > 0:
        rest = df[~df["filename"].isin(set(out["filename"]))]
        if len(rest) > 0:
            out = pd.concat([out, rest.sample(n=min(rem, len(rest)), random_state=seed)], ignore_index=True)
    return out.reset_index(drop=True)

df_xai = sample_stratified(df_test, CFG["XAI_N_SAMPLES"], seed=42)
df_xai.to_csv(XAI_OUT / "xai_stratified_test_subset.csv", index=False)
print(f"Stratified XAI subset: {len(df_xai)} images | {dict(Counter(df_xai['label']))}")

# Preload raw RGB images + normalized tensors + heavily blurred baseline tensors for fast faithfulness eval
xai_imgs_rgb, xai_tensors, xai_blur_tensors, xai_labels = [], [], [], []
for _, row in df_xai.iterrows():
    with Image.open(row["path"]) as im:
        rgb = im.convert("RGB").resize((CFG["IMG_SIZE"], CFG["IMG_SIZE"]), Image.BILINEAR)
        blur = rgb.filter(ImageFilter.GaussianBlur(radius=15))
        xai_imgs_rgb.append(np.array(rgb, dtype=np.uint8))
        xai_tensors.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(transforms.ToTensor()(rgb)))
        xai_blur_tensors.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(transforms.ToTensor()(blur)))
        xai_labels.append(int(row["label_idx"]))

XAI_X = torch.stack(xai_tensors)        # (N, 3, 224, 224)
XAI_BLUR = torch.stack(xai_blur_tensors)
XAI_Y = np.array(xai_labels, dtype=np.int64)


# %% [CELL 2] UNIFIED 7-ARCHITECTURE CLASSIFIER + GRAD-CAM / GRAD-CAM++ / EIGEN-CAM
class UnifiedRoseClassifier(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int = 7):
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == "efficientnet_b3":
            bb = models.efficientnet_b3(weights=None); feat_dim = bb.classifier[1].in_features; bb.classifier = nn.Identity()
        elif backbone_name == "resnet50":
            bb = models.resnet50(weights=None); feat_dim = bb.fc.in_features; bb.fc = nn.Identity()
        elif backbone_name == "densenet121":
            bb = models.densenet121(weights=None); feat_dim = bb.classifier.in_features; bb.classifier = nn.Identity()
        elif backbone_name == "mobilenet_v3_large":
            bb = models.mobilenet_v3_large(weights=None); feat_dim = bb.classifier[0].in_features; bb.classifier = nn.Identity()
        elif backbone_name == "convnext_tiny":
            bb = models.convnext_tiny(weights=None); feat_dim = bb.classifier[2].in_features; bb.classifier[2] = nn.Identity()
        elif backbone_name == "swin_t":
            bb = models.swin_t(weights=None); feat_dim = bb.head.in_features; bb.head = nn.Identity()
        elif backbone_name == "vit_b_16":
            bb = models.vit_b_16(weights=None); feat_dim = bb.heads.head.in_features; bb.heads = nn.Identity()
        else:
            raise ValueError(backbone_name)
        self.backbone = bb
        self.head = nn.Sequential(
            nn.Dropout(p=0.30), nn.Linear(feat_dim, 512), nn.ReLU(inplace=False),
            nn.Dropout(p=0.20), nn.Linear(512, num_classes),
        )

    def get_cam_target_layer(self):
        b = self.backbone_name
        if b == "efficientnet_b3":
            return self.backbone.features[-1]
        if b == "resnet50":
            return self.backbone.layer4[-1]
        if b == "densenet121":
            return self.backbone.features.denseblock4
        if b == "mobilenet_v3_large":
            return self.backbone.features[-1]
        if b == "convnext_tiny":
            return self.backbone.features[-1][-1]
        if b == "swin_t":
            return self.backbone.norm              # Output: (B, 7, 7, 768) -> channels-last!
        if b == "vit_b_16":
            return self.backbone.encoder.layers[-1].ln_1  # Output: (B, 197, 768) -> strip CLS -> (B, 14, 14, 768)
        raise ValueError(b)

    def forward(self, x):
        return self.head(self.backbone(x))

def reshape_to_bchw(tensor: torch.Tensor, backbone_name: str) -> torch.Tensor:
    """Convert backbone-specific target activation/gradient tensor cleanly into standard (B, C, H, W)."""
    if backbone_name == "swin_t":
        return tensor.permute(0, 3, 1, 2).contiguous()
    if backbone_name == "vit_b_16":
        # (B, 1 + H*W, C) -> strip CLS token -> (B, C, H, W)
        tokens = tensor[:, 1:, :]
        b, n_tok, c = tokens.shape
        g = int(round(math.sqrt(n_tok)))
        return tokens.reshape(b, g, g, c).permute(0, 3, 1, 2).contiguous()
    return tensor

class MultiMethodCAM:
    """Inplace-safe unified extractor supporting Grad-CAM, Grad-CAM++, and Eigen-CAM across all 7 models."""
    def __init__(self, model: UnifiedRoseClassifier):
        self.model = model
        self.bb = model.backbone_name
        self.acts = None
        self.grads = None
        self._hook = model.get_cam_target_layer().register_forward_hook(self._fwd_hook)

    def _fwd_hook(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(self._bwd_hook)

    def _bwd_hook(self, grad):
        self.grads = grad

    def remove(self):
        self._hook.remove()

    def _normalize_upsample(self, cam: torch.Tensor, size: int) -> np.ndarray:
        # cam: (B, 1, h, w)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)
        arr = cam.squeeze(1).detach().cpu().numpy()
        out = np.zeros_like(arr, dtype=np.float32)
        for i in range(arr.shape[0]):
            m = arr[i]
            lo, hi = float(m.min()), float(m.max())
            if hi - lo > 1e-8:
                out[i] = (m - lo) / (hi - lo)
        return out

    def compute_batch(self, x: torch.Tensor, method: str = "gradcam", target_classes=None):
        """Returns normalized heatmaps (B, H, W) in [0, 1] and predicted class indices."""
        self.model.eval()
        self.acts = None
        self.grads = None
        x = x.to(DEVICE)

        if method == "eigencam":
            with torch.no_grad():
                logits = self.model(x)
                preds = logits.argmax(dim=1)
                A = reshape_to_bchw(self.acts.float(), self.bb)  # (B, C, h, w)
            b, c, h, w = A.shape
            cams = []
            for i in range(b):
                mat = A[i].reshape(c, h * w)  # (C, HW)
                mat_c = mat - mat.mean(dim=1, keepdim=True)
                try:
                    u, s, vh = torch.linalg.svd(mat_c, full_matrices=False)
                    proj = (u[:, 0:1].T @ mat).reshape(1, 1, h, w)
                except Exception:
                    proj = mat.mean(dim=0, keepdim=True).reshape(1, 1, h, w)
                # Ensure consistent sign (positive mean correlation with mean activation)
                if float((proj * mat.mean(dim=0).reshape(1, 1, h, w)).sum()) < 0:
                    proj = -proj
                cams.append(proj)
            cam_t = torch.cat(cams, dim=0)
            return self._normalize_upsample(cam_t, x.shape[-1]), preds.cpu().numpy()

        # Gradient-based methods: Grad-CAM & Grad-CAM++
        x_req = x.clone().detach().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x_req)
        preds = logits.argmax(dim=1)
        if target_classes is None:
            tgt = preds
        else:
            tgt = torch.tensor(target_classes, dtype=torch.long, device=DEVICE)
        scores = logits.gather(1, tgt.view(-1, 1)).sum()
        scores.backward()

        A = reshape_to_bchw(self.acts.float(), self.bb)   # (B, C, h, w)
        G = reshape_to_bchw(self.grads.float(), self.bb)  # (B, C, h, w)

        if method == "gradcam":
            weights = G.mean(dim=(2, 3), keepdim=True)
            cam_t = (weights * A).sum(dim=1, keepdim=True)
        elif method == "gradcampp":
            g2 = G.pow(2)
            g3 = G.pow(3)
            sum_a_g3 = (A * g3).sum(dim=(2, 3), keepdim=True)
            denom = 2.0 * g2 + sum_a_g3 + 1e-7
            alpha = g2 / denom
            weights = (alpha * F.relu(G)).sum(dim=(2, 3), keepdim=True)
            cam_t = (weights * A).sum(dim=1, keepdim=True)
        else:
            raise ValueError(f"Unknown CAM method: {method}")

        return self._normalize_upsample(cam_t, x.shape[-1]), preds.detach().cpu().numpy()

def border_and_corner_energy(heatmaps: np.ndarray, border_frac: float = 0.10, corner_frac: float = 0.15):
    """Return per-image outer-10% border energy ratio and top-left (0,0) corner energy ratio."""
    n, h, w = heatmaps.shape
    bh, bw = max(1, int(round(h * border_frac))), max(1, int(round(w * border_frac)))
    ch, cw = max(1, int(round(h * corner_frac))), max(1, int(round(w * corner_frac)))
    b_mask = np.ones((h, w), dtype=bool)
    b_mask[bh:h - bh, bw:w - bw] = False
    c_mask = np.zeros((h, w), dtype=bool)
    c_mask[:ch, :cw] = True

    b_ratios, c_ratios = [], []
    for i in range(n):
        m = heatmaps[i]
        tot = float(m.sum()) + 1e-8
        b_ratios.append(float(m[b_mask].sum()) / tot)
        c_ratios.append(float(m[c_mask].sum()) / tot)
    return np.array(b_ratios), np.array(c_ratios)

@torch.no_grad()
def evaluate_deletion_insertion(model: nn.Module, x_clean: torch.Tensor, x_blur: torch.Tensor,
                                heatmaps: np.ndarray, target_cls: np.ndarray, steps: int = 20):
    """Exact Deletion AUC (lower better) & Insertion AUC (higher better) across 21 perturbation steps."""
    model.eval()
    n, _, h, w = x_clean.shape
    n_pix = h * w
    fracs = np.linspace(0.0, 1.0, steps + 1)

    # Sort pixel indices descending by saliency for each image
    orders = [np.argsort(-heatmaps[i].reshape(-1)) for i in range(n)]
    del_curves = np.zeros((n, steps + 1), dtype=np.float64)
    ins_curves = np.zeros((n, steps + 1), dtype=np.float64)

    batch_sz = 32
    for si, f in enumerate(fracs):
        k = int(round(f * n_pix))
        x_del_list, x_ins_list = [], []
        for i in range(n):
            mask = np.zeros(n_pix, dtype=np.float32)
            if k > 0:
                mask[orders[i][:k]] = 1.0
            m_t = torch.from_numpy(mask.reshape(1, h, w))
            # Deletion: replace top-k salient pixels with blurred pixels
            x_del_list.append(x_clean[i] * (1.0 - m_t) + x_blur[i] * m_t)
            # Insertion: start from blurred baseline and insert top-k salient pixels
            x_ins_list.append(x_blur[i] * (1.0 - m_t) + x_clean[i] * m_t)

        x_del = torch.stack(x_del_list)
        x_ins = torch.stack(x_ins_list)
        for st in range(0, n, batch_sz):
            ed = min(st + batch_sz, n)
            p_del = torch.softmax(model(x_del[st:ed].to(DEVICE)), dim=1).cpu().numpy()
            p_ins = torch.softmax(model(x_ins[st:ed].to(DEVICE)), dim=1).cpu().numpy()
            for j, idx_i in enumerate(range(st, ed)):
                c = int(target_cls[idx_i])
                del_curves[idx_i, si] = p_del[j, c]
                ins_curves[idx_i, si] = p_ins[j, c]

    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    del_aucs = np.array([float(trapz_fn(del_curves[i], fracs)) for i in range(n)])
    ins_aucs = np.array([float(trapz_fn(ins_curves[i], fracs)) for i in range(n)])
    return del_aucs, ins_aucs, del_curves.mean(axis=0), ins_curves.mean(axis=0)

def compute_all_maps_for_model(model, method: str, batch_size: int = 16):
    cam_ex = MultiMethodCAM(model)
    maps_all, preds_all = [], []
    for st in range(0, len(XAI_X), batch_size):
        ed = min(st + batch_size, len(XAI_X))
        m, p = cam_ex.compute_batch(XAI_X[st:ed], method=method, target_classes=XAI_Y[st:ed])
        maps_all.append(m)
        preds_all.append(p)
    cam_ex.remove()
    return np.concatenate(maps_all, axis=0), np.concatenate(preds_all, axis=0)

def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for r, i in enumerate(order):
        rmax = max(rmax, min(1.0, pvals[i] * (m - r)))
        adj[i] = rmax
    return adj.tolist()


# %% [CELL 3] PART A: ALL 7 ARCHITECTURES x 3 XAI METHODS (GRAD-CAM, GRAD-CAM++, EIGEN-CAM)
METHODS = ["gradcam", "gradcampp", "eigencam"]
xai_rows = []
saved_gradcam_maps = {}
saved_gradcampp_maps = {}
curve_store = {}

print("=== PART A: 7 ARCHITECTURES x 3 XAI METHODS (N=200 STRATIFIED TEST LEAVES) ===")
for bb in CFG["BACKBONES"]:
    ckpt = OUT_ROOT / "runs" / f"{bb}__pad_reflect__seed42" / "best_model.pth"
    model = UnifiedRoseClassifier(bb, 7).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()

    for meth in METHODS:
        t0 = time.time()
        maps, preds = compute_all_maps_for_model(model, method=meth, batch_size=16)
        b_e, c_e = border_and_corner_energy(maps)
        del_aucs, ins_aucs, del_mean_c, ins_mean_c = evaluate_deletion_insertion(
            model, XAI_X, XAI_BLUR, maps, XAI_Y, steps=CFG["PERTURB_STEPS"]
        )
        if meth == "gradcam":
            saved_gradcam_maps[bb] = maps
            np.savez_compressed(XAI_OUT / "maps" / f"gradcam_{bb}_seed42.npz", maps=maps, preds=preds, targets=XAI_Y)
        elif meth == "gradcampp":
            saved_gradcampp_maps[bb] = maps
        curve_store[(bb, meth)] = {"del_curve": del_mean_c.tolist(), "ins_curve": ins_mean_c.tolist()}

        rec = {
            "backbone": bb, "method": meth, "n": len(XAI_Y),
            "insertion_auc_mean": round(float(ins_aucs.mean()), 4),
            "insertion_auc_sd": round(float(ins_aucs.std(ddof=1)), 4),
            "deletion_auc_mean": round(float(del_aucs.mean()), 4),
            "deletion_auc_sd": round(float(del_aucs.std(ddof=1)), 4),
            "ins_minus_del": round(float((ins_aucs - del_aucs).mean()), 4),
            "border_energy_mean": round(float(b_e.mean()), 4),
            "border_energy_sd": round(float(b_e.std(ddof=1)), 4),
            "corner00_energy_mean": round(float(c_e.mean()), 4),
            "corner00_energy_sd": round(float(c_e.std(ddof=1)), 4),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        xai_rows.append(rec)
        print(f"  {bb:20s} | {meth:10s} | Ins={rec['insertion_auc_mean']:.4f} Del={rec['deletion_auc_mean']:.4f} "
              f"Border={rec['border_energy_mean']:.4f} Corner(0,0)={rec['corner00_energy_mean']:.4f} ({rec['elapsed_sec']}s)")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

df_xai_res = pd.DataFrame(xai_rows)
df_xai_res.to_csv(XAI_OUT / "tables" / "Table_NB3_7Model_3XAI_Quantitative.csv", index=False)
with open(XAI_OUT / "tables" / "xai_faithfulness_curves.json", "w") as f:
    json.dump({f"{k[0]}__{k[1]}": v for k, v in curve_store.items()}, f, indent=2)

# Cross-Model Spatial Agreement IoU (Top-20% saliency masks across all 7 models)
def topk_iou_matrix(maps_dict, top_frac=0.20):
    bbs = list(maps_dict.keys())
    mat = np.ones((len(bbs), len(bbs)), dtype=np.float64)
    bin_masks = {}
    for bb, mp in maps_dict.items():
        bm = np.zeros_like(mp, dtype=bool)
        for i in range(len(mp)):
            thr = np.quantile(mp[i], 1.0 - top_frac)
            bm[i] = mp[i] >= thr
        bin_masks[bb] = bm
    for i, b1 in enumerate(bbs):
        for j, b2 in enumerate(bbs):
            if i < j:
                inter = (bin_masks[b1] & bin_masks[b2]).sum(axis=(1, 2))
                union = (bin_masks[b1] | bin_masks[b2]).sum(axis=(1, 2))
                iou = float(np.mean(inter / np.maximum(1, union)))
                mat[i, j] = mat[j, i] = round(iou, 4)
    return pd.DataFrame(mat, index=bbs, columns=bbs)

df_iou_gc = topk_iou_matrix(saved_gradcam_maps, top_frac=0.20)
df_iou_gcpp = topk_iou_matrix(saved_gradcampp_maps, top_frac=0.20)
df_iou_gc.to_csv(XAI_OUT / "tables" / "Table_NB3_CrossModel_IoU_GradCAM.csv")
df_iou_gcpp.to_csv(XAI_OUT / "tables" / "Table_NB3_CrossModel_IoU_GradCAMPP.csv")
print("\n=== CROSS-MODEL TOP-20% SALIENCY IoU (GRAD-CAM) ===")
print(df_iou_gc.to_string())


# %% [CELL 4] PART B: 3-SEED ZERO-FILL VS REFLECTION-PAD ROTATION ABLATION (EFFICIENTNET-B3)
print("\n=== PART B: 3-SEED ZERO-FILL VS REFLECTION-PAD ROTATION ABLATION ===")
rot_rows = []
for sd in CFG["SEEDS"]:
    per_pad = {}
    for pad_mode in ["zero", "reflect"]:
        ckpt = OUT_ROOT / "runs" / f"efficientnet_b3__pad_{pad_mode}__seed{sd}" / "best_model.pth"
        if not ckpt.exists():
            continue
        model = UnifiedRoseClassifier("efficientnet_b3", 7).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        maps, _ = compute_all_maps_for_model(model, method="gradcam", batch_size=16)
        b_e, c_e = border_and_corner_energy(maps)
        d_auc, i_auc, _, _ = evaluate_deletion_insertion(model, XAI_X, XAI_BLUR, maps, XAI_Y, steps=CFG["PERTURB_STEPS"])
        per_pad[pad_mode] = {"border": b_e, "corner00": c_e, "ins": i_auc, "del": d_auc}
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "zero" in per_pad and "reflect" in per_pad:
        for metric_k in ["ins", "del", "border", "corner00"]:
            v0, v1 = per_pad["zero"][metric_k], per_pad["reflect"][metric_k]
            try:
                _, p_w = stats.wilcoxon(v1, v0)
                p_w = float(p_w)
            except Exception:
                p_w = 1.0
            rot_rows.append({
                "seed": sd, "metric": metric_k,
                "zero_pad_mean": round(float(v0.mean()), 4),
                "reflect_pad_mean": round(float(v1.mean()), 4),
                "delta_reflect_minus_zero": round(float((v1 - v0).mean()), 4),
                "wilcoxon_p_raw": p_w,
            })

df_rot = pd.DataFrame(rot_rows)
if len(df_rot) > 0:
    df_rot["wilcoxon_p_holm"] = holm_bonferroni(df_rot["wilcoxon_p_raw"].tolist())
    df_rot.to_csv(XAI_OUT / "tables" / "Table_NB3_3Seed_RotationPad_Ablation.csv", index=False)
    print(df_rot.to_string(index=False))


# %% [CELL 5] PART C: CONTROLLED CAUSAL INTERNAL CONV2D PADDING EXPERIMENT
# Directly tests internal Conv2d zero-padding vs. reflection-padding causality:
#   Does internal Conv2d zero-padding cause the (0,0) corner / border activation sink?
# Compares 3 controlled variants on EfficientNet-B3 AND ResNet-50:
#   (1) Standard Conv2d(padding_mode='zeros')  [baseline trained model]
#   (2) Conv2d(padding_mode='reflect') Zero-Shot switch [identical weights, reflect padding]
#   (3) Conv2d(padding_mode='reflect') Fine-Tuned (3 epochs) [adapted weights under reflect padding]
# Tested on BOTH real test leaves (N=200) AND synthetic uniform white/gray canvas probes!
print("\n=== PART C: CONTROLLED CAUSAL INTERNAL CONV2D PADDING EXPERIMENT ===")

def convert_conv2d_to_reflect(module: nn.Module) -> int:
    """Switch every Conv2d with non-zero padding cleanly from 'zeros' to 'reflect' padding_mode."""
    changed = 0
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            pad = m.padding if isinstance(m.padding, tuple) else (m.padding, m.padding)
            if any(p > 0 for p in pad):
                m.padding_mode = "reflect"
                changed += 1
    # Dry-run verification to ensure zero shape/padding issues
    with torch.no_grad():
        _ = module(torch.zeros(1, 3, CFG["IMG_SIZE"], CFG["IMG_SIZE"], device=next(module.parameters()).device))
    return changed

class SimpleRoseDS(Dataset):
    def __init__(self, df, tf):
        self.paths = df["path"].tolist()
        self.labels = df["label_idx"].astype(int).tolist()
        self.tf = tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.tf(im.convert("RGB")), self.labels[i]

causal_tf = transforms.Compose([
    transforms.RandomResizedCrop(CFG["IMG_SIZE"], scale=(0.85, 1.0)),
    transforms.RandomHorizontalFlip(0.5),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
tr_loader_causal = DataLoader(SimpleRoseDS(df_train, causal_tf), batch_size=32, shuffle=True, num_workers=2, pin_memory=(DEVICE.type == "cuda"))
te_loader_full = DataLoader(SimpleRoseDS(df_test, eval_tf), batch_size=64, shuffle=False, num_workers=2, pin_memory=(DEVICE.type == "cuda"))

# Synthetic blank probes: pure white (255), pure gray (128), and pure black (0)
def make_constant_tensor(rgb_val: int) -> torch.Tensor:
    img = Image.new("RGB", (CFG["IMG_SIZE"], CFG["IMG_SIZE"]), (rgb_val, rgb_val, rgb_val))
    return eval_tf(img).unsqueeze(0)

SYNTH_PROBES = {
    "white_255": make_constant_tensor(255),
    "gray_128": make_constant_tensor(128),
}

causal_rows = []
causal_visual_maps = {}

for bb in ["efficientnet_b3", "resnet50"]:
    ckpt = OUT_ROOT / "runs" / f"{bb}__pad_reflect__seed42" / "best_model.pth"
    base_state = torch.load(ckpt, map_location="cpu")

    # Variant 1: Standard internal Conv2d zero-padding
    m_zero = UnifiedRoseClassifier(bb, 7).to(DEVICE)
    m_zero.load_state_dict(base_state)

    # Variant 2: Zero-shot switch of all internal Conv2d padding_mode -> 'reflect'
    m_ref_zs = UnifiedRoseClassifier(bb, 7).to(DEVICE)
    m_ref_zs.load_state_dict(base_state)
    n_conv_swapped = convert_conv2d_to_reflect(m_ref_zs)

    # Variant 3: Internal Conv2d 'reflect' fine-tuned for 3 epochs so weights/BN adapt cleanly
    m_ref_ft = UnifiedRoseClassifier(bb, 7).to(DEVICE)
    m_ref_ft.load_state_dict(base_state)
    convert_conv2d_to_reflect(m_ref_ft)
    ft_ckpt = XAI_OUT / f"causal_reflect_conv_{bb}_seed42.pth"
    if ft_ckpt.exists():
        m_ref_ft.load_state_dict(torch.load(ft_ckpt, map_location=DEVICE))
    else:
        print(f"  Fine-tuning {bb} with internal Conv2d(padding_mode='reflect') ({n_conv_swapped} conv layers) for {CFG['CAUSAL_FT_EPOCHS']} epochs...")
        opt = torch.optim.AdamW(m_ref_ft.parameters(), lr=3e-5, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda") if (DEVICE.type == "cuda" and not USE_BF16) else None
        for ep in range(CFG["CAUSAL_FT_EPOCHS"]):
            m_ref_ft.train()
            for imgs, tgts in tr_loader_causal:
                imgs, tgts = imgs.to(DEVICE, non_blocking=True), tgts.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with (torch.amp.autocast("cuda", dtype=AMP_DTYPE) if DEVICE.type == "cuda" else contextlib.nullcontext()):
                    loss = crit(m_ref_ft(imgs), tgts)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(m_ref_ft.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m_ref_ft.parameters(), 1.0)
                    opt.step()
        torch.save(m_ref_ft.state_dict(), ft_ckpt)

    variants = [
        ("internal_conv_zeros", m_zero),
        ("internal_conv_reflect_zeroshot", m_ref_zs),
        ("internal_conv_reflect_finetuned", m_ref_ft),
    ]
    per_var_metrics = {}
    for vname, mod in variants:
        mod.eval()
        # Full 1,853 test accuracy
        all_p, all_y = [], []
        with torch.no_grad():
            for imgs, tgts in te_loader_full:
                all_p.append(mod(imgs.to(DEVICE)).argmax(1).cpu().numpy())
                all_y.append(tgts.numpy())
        test_acc = float(accuracy_score(np.concatenate(all_y), np.concatenate(all_p)) * 100.0)

        # Real leaf Grad-CAM quantitative metrics (N=200)
        maps, _ = compute_all_maps_for_model(mod, method="gradcam", batch_size=16)
        b_e, c_e = border_and_corner_energy(maps)
        d_auc, i_auc, _, _ = evaluate_deletion_insertion(mod, XAI_X, XAI_BLUR, maps, XAI_Y, steps=CFG["PERTURB_STEPS"])
        per_var_metrics[vname] = {"border": b_e, "corner00": c_e, "ins": i_auc, "del": d_auc}

        # Synthetic blank-canvas corner & border energy probes
        cam_ex = MultiMethodCAM(mod)
        white_map, _ = cam_ex.compute_batch(SYNTH_PROBES["white_255"], method="gradcam")
        gray_map, _ = cam_ex.compute_batch(SYNTH_PROBES["gray_128"], method="gradcam")
        cam_ex.remove()
        wb, wc = border_and_corner_energy(white_map)
        gb, gc = border_and_corner_energy(gray_map)
        causal_visual_maps[(bb, vname)] = {"leaf_maps": maps[:6], "white_map": white_map[0], "gray_map": gray_map[0]}

        rec = {
            "backbone": bb, "variant": vname, "n_conv_layers_reflect": n_conv_swapped if "reflect" in vname else 0,
            "full_test_acc_pct": round(test_acc, 2),
            "leaf_corner00_energy": round(float(c_e.mean()), 4),
            "leaf_border_energy": round(float(b_e.mean()), 4),
            "leaf_insertion_auc": round(float(i_auc.mean()), 4),
            "leaf_deletion_auc": round(float(d_auc.mean()), 4),
            "white_canvas_corner00": round(float(wc[0]), 4),
            "white_canvas_border": round(float(wb[0]), 4),
            "gray_canvas_corner00": round(float(gc[0]), 4),
            "gray_canvas_border": round(float(gb[0]), 4),
        }
        causal_rows.append(rec)
        print(f"  {bb:16s} | {vname:31s} | Acc={test_acc:5.2f}% | Leaf Corner(0,0)={rec['leaf_corner00_energy']:.4f} "
              f"Border={rec['leaf_border_energy']:.4f} Ins={rec['leaf_insertion_auc']:.4f} Del={rec['leaf_deletion_auc']:.4f} | "
              f"WhiteCorner={rec['white_canvas_corner00']:.4f}")

    # Wilcoxon paired tests: reflect_finetuned vs zeros on leaf corner00 & border energy
    for mk in ["corner00", "border", "ins", "del"]:
        _, pw = stats.wilcoxon(per_var_metrics["internal_conv_reflect_finetuned"][mk], per_var_metrics["internal_conv_zeros"][mk])
        print(f"    [{bb}] Wilcoxon (reflect_ft vs zeros) on {mk}: p = {pw:.3e}")

    del m_zero, m_ref_zs, m_ref_ft
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

df_causal = pd.DataFrame(causal_rows)
df_causal.to_csv(XAI_OUT / "tables" / "Table_NB3_Causal_Internal_Padding_Test.csv", index=False)


# %% [CELL 6] GENERATE 300-DPI XAI & CAUSAL PADDING PUBLICATION FIGURES
# Figure 1: 7-Architecture x 3-XAI-Method grouped bar chart (Insertion AUC, Deletion AUC, Border Energy)
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
short_names = {"efficientnet_b3": "EffNet-B3", "resnet50": "ResNet-50", "densenet121": "DenseNet-121",
               "mobilenet_v3_large": "MobNetV3-L", "convnext_tiny": "ConvNeXt-T", "swin_t": "Swin-T", "vit_b_16": "ViT-B/16"}
x = np.arange(len(CFG["BACKBONES"]))
w = 0.25
for ax, (col, title, yl) in zip(axes, [
    ("insertion_auc_mean", "(a) Insertion AUC (Higher = Better)", "Insertion AUC"),
    ("deletion_auc_mean", "(b) Deletion AUC (Lower = Better)", "Deletion AUC"),
    ("border_energy_mean", "(c) Outer-10% Border Energy (Lower = Better)", "Border Energy Ratio"),
]):
    for mi, (meth, lbl) in enumerate([("gradcam", "Grad-CAM"), ("gradcampp", "Grad-CAM++"), ("eigencam", "Eigen-CAM")]):
        vals = [float(df_xai_res[(df_xai_res["backbone"] == bb) & (df_xai_res["method"] == meth)][col].iloc[0]) for bb in CFG["BACKBONES"]]
        ax.bar(x + (mi - 1) * w, vals, width=w, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([short_names[b] for b in CFG["BACKBONES"]], rotation=32, ha="right", fontsize=8.5)
    ax.set_title(title, fontweight="bold", fontsize=10)
    ax.set_ylabel(yl, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    if col == "insertion_auc_mean":
        ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(XAI_OUT / "figures" / "Fig_NB3_7Model_3XAI_Comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure 2: Cross-Model Spatial Agreement IoU Heatmap (Grad-CAM)
fig, ax = plt.subplots(figsize=(6.8, 5.8))
im = ax.imshow(df_iou_gc.values, cmap="YlGnBu", vmin=0.0, vmax=1.0)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Top-20% Saliency IoU")
lbls = [short_names[b] for b in df_iou_gc.index]
ax.set_xticks(range(len(lbls))); ax.set_yticks(range(len(lbls)))
ax.set_xticklabels(lbls, rotation=32, ha="right", fontsize=9)
ax.set_yticklabels(lbls, fontsize=9)
for i in range(len(lbls)):
    for j in range(len(lbls)):
        v = df_iou_gc.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.55 else "black", fontsize=8.5)
ax.set_title("Cross-Architecture Grad-CAM Spatial Agreement (Top-20% IoU)", fontweight="bold")
plt.tight_layout()
plt.savefig(XAI_OUT / "figures" / "Fig_NB3_CrossModel_IoU_Heatmap.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure 3: Causal Internal Conv2d Padding Visual Verification (EfficientNet-B3: 3 real leaves + White Canvas)
fig, axes = plt.subplots(4, 4, figsize=(11.5, 11.0))
col_titles = ["Input Image", "Internal Conv: Zero-Pad", "Internal Conv: Reflect (0-Shot)", "Internal Conv: Reflect (FT 3ep)"]
for ci, ct in enumerate(col_titles):
    axes[0, ci].set_title(ct, fontweight="bold", fontsize=9.5)

for ri in range(3):
    img_rgb = xai_imgs_rgb[ri]
    axes[ri, 0].imshow(img_rgb)
    axes[ri, 0].set_ylabel(CFG["CLASS_NAMES"][XAI_Y[ri]], fontweight="bold", fontsize=9)
    for ci, vname in enumerate(["internal_conv_zeros", "internal_conv_reflect_zeroshot", "internal_conv_reflect_finetuned"], start=1):
        hm = causal_visual_maps[("efficientnet_b3", vname)]["leaf_maps"][ri]
        axes[ri, ci].imshow(img_rgb)
        axes[ri, ci].imshow(hm, cmap="jet", alpha=0.48, vmin=0, vmax=1)

# Row 4: Synthetic uniform white canvas probe
axes[3, 0].imshow(np.full((CFG["IMG_SIZE"], CFG["IMG_SIZE"], 3), 245, dtype=np.uint8))
axes[3, 0].set_ylabel("Uniform White\nCanvas Probe", fontweight="bold", fontsize=9)
for ci, vname in enumerate(["internal_conv_zeros", "internal_conv_reflect_zeroshot", "internal_conv_reflect_finetuned"], start=1):
    hm = causal_visual_maps[("efficientnet_b3", vname)]["white_map"]
    axes[3, ci].imshow(hm, cmap="jet", vmin=0, vmax=1)

for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
plt.suptitle("Causal Test of Internal Conv2d Zero-Padding vs Reflection-Padding (EfficientNet-B3)", fontweight="bold", y=0.995)
plt.tight_layout()
plt.savefig(XAI_OUT / "figures" / "Fig_NB3_Causal_Internal_Padding_Test.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("\nNOTEBOOK 3 COMPLETE! Saved all quantitative XAI & causal padding tables and 300-DPI figures.")
print("Proceed directly to Notebook 4 (Deep-Embedding Leakage Audit, Stats Rigor & Master Results Bundle).")
