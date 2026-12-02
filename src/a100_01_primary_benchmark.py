# ==============================================================================
# NOTEBOOK 1: PRIMARY 7-ARCHITECTURE x 3-SEED BENCHMARK (COLAB PRO A100)
# DIU CSE FYDP — Multi-Architecture Rose Leaf Benchmark Suite
#
# Unified strictly controlled protocol across ALL 7 architectures:
#   CNNs:         efficientnet_b3, resnet50, densenet121, mobilenet_v3_large
#   Modern Conv:  convnext_tiny
#   Transformers: swin_t, vit_b_16
# Plus 3-seed Zero-Fill vs Reflection-Pad ablation on efficientnet_b3.
# Total: 24 runs (all IMG_SIZE=224, Stage1=3 ep, Stage2 max=12 ep, patience=3).
# Evaluates: Primary Test (1,853), Ext-284 (284), Ext-M1 (1,108),
#            Ext-M2-Orig (7), Ext-M2-Proc (2,782), Canonical Ext-C2 (3,141 & 2,197).
# Profiles:  GPU FP32, CPU FP32 (1T & multi-T), ONNX FP32/INT8 + exports for Realme 10.
# ==============================================================================

# %% [CELL 1] ENVIRONMENT SETUP, DRIVE MOUNT, HARDWARE PROVENANCE & CONFIG
import os
import sys
import re
import json
import math
import time
import shutil
import random
import hashlib
import zipfile
import platform
import warnings
import subprocess
import contextlib
import urllib.request
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor

def _ensure_pkg(import_name, pip_name=None):
    try:
        __import__(import_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name or import_name])

_ensure_pkg("imagehash", "ImageHash")
_ensure_pkg("onnx", "onnx")
_ensure_pkg("onnxruntime", "onnxruntime")
_ensure_pkg("psutil", "psutil")

if shutil.which("unrar") is None and shutil.which("unar") is None:
    try:
        subprocess.run(["apt-get", "-qq", "update"], check=False)
        subprocess.run(["apt-get", "-qq", "install", "-y", "unrar", "unar", "p7zip-full", "p7zip-rar"], check=False)
    except Exception:
        pass

import imagehash
import psutil
import onnx
import onnxruntime as ort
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
import torchvision.transforms.functional as TF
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

def find_drive_folder(target_name: str, fallback: str) -> Path:
    for c in [Path("/content/drive/MyDrive") / target_name, Path("/content/drive/MyDrive/Shared") / target_name]:
        if c.exists():
            return c
    mydrive = Path("/content/drive/MyDrive")
    if mydrive.exists():
        for p in mydrive.iterdir():
            if p.is_dir() and p.name == target_name:
                return p
            sub = p / target_name
            if p.is_dir() and sub.exists():
                return sub
    return Path(fallback)

ORIG_ROOT = find_drive_folder("Rose_Research", "./Rose_Research")
PREV_Q1_ROOT = find_drive_folder("Rose_Research_Q1_Rerun", "./Rose_Research_Q1_Rerun")
KIT_ROOT = find_drive_folder("Colab_A100_MajorRevision", "./Colab_A100_MajorRevision")
OUT_ROOT = Path("/content/drive/MyDrive/Rose_Research_MajorRevision_A100") if IN_COLAB else Path("./Rose_Research_MajorRevision_A100")

for sub in ["audit", "runs", "external_eval", "tables", "figures", "logs", "mobile_export"]:
    (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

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
    "RUN_ZERO_PAD_ABLATION_3SEEDS": True,
    "PHASH_THRESHOLD": 2,
    "FAST_CACHE_MAX_SIDE": 384,
    # 100% Unified training hyperparameters across ALL 7 architectures
    "IMG_SIZE": 224,
    "BATCH_SIZE": 32,
    "EVAL_BATCH_SIZE": 64,
    "NUM_WORKERS": min(4, os.cpu_count() or 2),
    "STAGE1_EPOCHS": 3,
    "STAGE1_LR": 3e-4,
    "STAGE2_MAX_EPOCHS": 12,
    "STAGE2_LR": 5e-5,
    "WEIGHT_DECAY": 1e-4,
    "EARLY_STOP_PATIENCE": 3,
    "SCHED_FACTOR": 0.5,
    "SCHED_PATIENCE": 2,
    "SCHED_MIN_LR": 1e-6,
    "ECE_BINS": 15,
    "ABSTENTION_THRESHOLDS": [0.0, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98],
    "LATENCY_WARMUP": 50,
    "LATENCY_RUNS": 150,
    "QUICK_SMOKE_TEST": False,
}

if CFG["QUICK_SMOKE_TEST"]:
    CFG["STAGE1_EPOCHS"] = 1
    CFG["STAGE2_MAX_EPOCHS"] = 2
    CFG["SEEDS"] = [42]
    CFG["LATENCY_WARMUP"] = 5
    CFG["LATENCY_RUNS"] = 15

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
    if not USE_AMP:
        return contextlib.nullcontext()
    return torch.amp.autocast("cuda", dtype=AMP_DTYPE)

def make_grad_scaler():
    # BF16 does not require GradScaler; FP16 does.
    if USE_AMP and not USE_BF16:
        return torch.amp.GradScaler("cuda")
    return None

def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()

def get_cpu_model_name() -> str:
    try:
        if os.path.exists("/proc/cpuinfo"):
            for line in open("/proc/cpuinfo"):
                if "model name" in line:
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()

env_info = {
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "python": sys.version,
    "platform": platform.platform(),
    "cpu_model": get_cpu_model_name(),
    "cpu_physical_cores": psutil.cpu_count(logical=False),
    "cpu_logical_cores": psutil.cpu_count(logical=True),
    "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
    "torch_num_threads_default": torch.get_num_threads(),
    "torch_version": torch.__version__,
    "torchvision_version": __import__("torchvision").__version__,
    "onnxruntime_version": ort.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cuda_version": torch.version.cuda,
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
    "amp_dtype": str(AMP_DTYPE) if USE_AMP else "fp32",
    "config": CFG,
}
with open(OUT_ROOT / "logs" / "environment_provenance.json", "w") as f:
    json.dump(env_info, f, indent=2)

print("=" * 78)
print(f"GPU: {env_info['gpu_name']} ({env_info['gpu_vram_gb']} GB VRAM) | AMP: {env_info['amp_dtype']}")
print(f"CPU: {env_info['cpu_model']} | Cores: {env_info['cpu_physical_cores']}P/{env_info['cpu_logical_cores']}L | RAM: {env_info['ram_total_gb']} GB")
print(f"Outputs -> {OUT_ROOT}")
print("=" * 78)


# %% [CELL 2] DATA LOADING: REUSE EXACT VERIFIED SPLITS + FAST LOCAL NVMe CACHE
LOCAL_PRIM = Path("/content/local_a100_prim_raw") if IN_COLAB else Path("./local_a100_prim_raw")
LOCAL_EXT284 = Path("/content/local_a100_ext284_raw") if IN_COLAB else Path("./local_a100_ext284_raw")
LOCAL_CACHE_384 = Path("/content/local_a100_cache_384") if IN_COLAB else Path("./local_a100_cache_384")

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def canonical_class_name(folder_name: str):
    norm = re.sub(r"[^a-z]+", " ", folder_name.lower()).strip()
    mapping = {
        "black spot": "Black Spot", "blackspot": "Black Spot",
        "downy mildew": "Downy Mildew",
        "fresh leaf": "Fresh Leaf", "healthy leaf": "Fresh Leaf", "healthy": "Fresh Leaf",
        "insect hole": "Insect Hole",
        "powdery mildew": "Powdery Mildew",
        "rose mosaic": "Rose Mosaic",
        "rose rust": "Rose Rust",
    }
    return mapping.get(norm, None)

def ensure_raw_primary_and_ext284():
    """Sync primary 13,306 originals & Ext-284 to local NVMe SSD, fetching Mendeley v3 if needed."""
    drive_prim = ORIG_ROOT / "data" / "raw" / "mendeley_original"
    drive_ext = ORIG_ROOT / "data" / "external" / "self_collected_original"
    if not drive_ext.exists() and (KIT_ROOT / "ext284_raw").exists():
        drive_ext = KIT_ROOT / "ext284_raw"

    def _copy_tree(src: Path, dst: Path):
        if not src.exists():
            return 0
        tasks = []
        for p in src.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in VALID_EXTS:
                continue
            if "augment" in str(p).lower():
                continue
            cls = canonical_class_name(p.parent.name)
            if cls is None:
                continue
            out = dst / cls / p.name
            if not out.exists():
                tasks.append((p, out))
        if tasks:
            def _cp(pair):
                pair[1].parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pair[0], pair[1])
            with ThreadPoolExecutor(max_workers=16) as ex:
                list(tqdm(ex.map(_cp, tasks), total=len(tasks), desc=f"Sync {src.name}"))
        return sum(1 for p in dst.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS) if dst.exists() else 0

    n_ext = _copy_tree(drive_ext, LOCAL_EXT284)
    n_prim = _copy_tree(drive_prim, LOCAL_PRIM)
    print(f"Synced from Drive: primary={n_prim:,} | ext284={n_ext:,}")

    if n_prim < 13000:
        print("[DOWNLOAD] Fetching full 13,306 primary dataset (Mendeley 8jtfk9szbg v3)...")
        tmp = Path("/content/tmp_prim_dl") if IN_COLAB else Path("./tmp_prim_dl")
        tmp.mkdir(parents=True, exist_ok=True)
        api = "https://data.mendeley.com/public-api/datasets/8jtfk9szbg/files?folder_id=root&version=3"
        req = urllib.request.Request(api, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            items = json.loads(r.read().decode("utf-8"))
        if isinstance(items, dict):
            items = items.get("data") or items.get("files") or []
        for it in items:
            fn = it.get("filename", "")
            dl = (it.get("content_details") or {}).get("download_url")
            if dl and fn.lower().endswith(".zip"):
                zp = tmp / fn
                if not zp.exists():
                    with urllib.request.urlopen(urllib.request.Request(dl, headers={"User-Agent": "Mozilla/5.0"}), timeout=300) as resp, open(zp, "wb") as f:
                        shutil.copyfileobj(resp, f)
                ex_dir = tmp / zp.stem
                with zipfile.ZipFile(zp) as z:
                    z.extractall(ex_dir)
                _copy_tree(ex_dir, LOCAL_PRIM)
        shutil.rmtree(tmp, ignore_errors=True)
        n_prim = sum(1 for p in LOCAL_PRIM.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS)
        print(f"Primary ready after Mendeley fetch: {n_prim:,}")

# Fast-path: if reusable 384px SSD archive already exists on Drive, hydrate in ~8s and skip raw sync!
prim_cache_zip = OUT_ROOT / "ssd_cache_zips" / "primary_and_ext284_384px.zip"
(OUT_ROOT / "ssd_cache_zips").mkdir(parents=True, exist_ok=True)
if prim_cache_zip.exists() and not (LOCAL_CACHE_384.exists() and any(LOCAL_CACHE_384.rglob("*.jpg"))):
    print(f"[FAST HYDRATE] Unzipping {prim_cache_zip.name} -> {LOCAL_CACHE_384} (~8s)...")
    LOCAL_CACHE_384.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(prim_cache_zip) as zf:
        zf.extractall(LOCAL_CACHE_384)

if not (LOCAL_CACHE_384.exists() and any(LOCAL_CACHE_384.rglob("*.jpg"))):
    ensure_raw_primary_and_ext284()

# Copy verified split manifests from PREV_Q1_ROOT or bundled KIT_ROOT/manifests into OUT_ROOT/audit
for fn in ["dedup_train.csv", "dedup_valid.csv", "dedup_test.csv", "external_manifest.csv",
           "dedup_audit_summary.json", "c2hvz3t6t9_group_splits.csv", "c2_split_audit.json",
           "clean_M1_sfxcjwf6cb.csv", "clean_M2_RoseLeafSet_Proc.csv"]:
    dst_f = OUT_ROOT / "audit" / fn
    if dst_f.exists():
        continue
    for cand in [
        PREV_Q1_ROOT / "audit" / fn,
        PREV_Q1_ROOT / "external_c2_whitebg_adaptation" / "audit" / fn,
        PREV_Q1_ROOT / "external_mendeley_pure_eval" / "audit" / fn,
        KIT_ROOT / "manifests" / fn,
    ]:
        if cand.exists():
            shutil.copy2(cand, dst_f)
            break

df_train = pd.read_csv(OUT_ROOT / "audit" / "dedup_train.csv")
df_valid = pd.read_csv(OUT_ROOT / "audit" / "dedup_valid.csv")
df_test = pd.read_csv(OUT_ROOT / "audit" / "dedup_test.csv")
df_ext284 = pd.read_csv(OUT_ROOT / "audit" / "external_manifest.csv")

# Strict zero-leakage assertions on loaded manifests
assert len(set(df_train["sha256"]) & set(df_test["sha256"])) == 0
assert len(set(df_train["cluster_id"]) & set(df_test["cluster_id"])) == 0
assert len(set(df_valid["cluster_id"]) & set(df_test["cluster_id"])) == 0
assert len(df_train) + len(df_valid) + len(df_test) == 12349, "Expected canonical 12,349 images!"

# Build 384px NVMe SSD turbo cache
def build_ssd_cache(df: pd.DataFrame, raw_root: Path, tag: str) -> pd.DataFrame:
    df = df.copy()
    new_paths = [str(LOCAL_CACHE_384 / tag / lbl / (Path(fn).stem + ".jpg")) for lbl, fn in zip(df["label"], df["filename"])]
    missing_idx = [i for i, p in enumerate(new_paths) if not Path(p).exists()]
    if missing_idx:
        lut = {}
        for p in raw_root.rglob("*"):
            if p.is_file() and p.suffix.lower() in VALID_EXTS:
                lut[(p.parent.name, p.name)] = p
                lut[p.name] = p
        tasks = []
        for i in missing_idx:
            lbl, fn = df.iloc[i]["label"], df.iloc[i]["filename"]
            src = lut.get((lbl, fn)) or lut.get(fn)
            if src is None:
                raise FileNotFoundError(f"Missing image in {raw_root}: {lbl}/{fn}")
            tasks.append((src, Path(new_paths[i])))
        def _one(pair):
            s, d = pair
            d.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(s) as im:
                rgb = im.convert("RGB")
                if max(rgb.size) > CFG["FAST_CACHE_MAX_SIDE"]:
                    _b = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
                    rgb.thumbnail((CFG["FAST_CACHE_MAX_SIDE"], CFG["FAST_CACHE_MAX_SIDE"]), _b)
                rgb.save(d, format="JPEG", quality=95)
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(tqdm(ex.map(_one, tasks), total=len(tasks), desc=f"384px cache ({tag})"))
    df["path"] = new_paths
    return df

df_train = build_ssd_cache(df_train, LOCAL_PRIM, "primary")
df_valid = build_ssd_cache(df_valid, LOCAL_PRIM, "primary")
df_test = build_ssd_cache(df_test, LOCAL_PRIM, "primary")
df_ext284 = build_ssd_cache(df_ext284, LOCAL_EXT284, "ext284")
print(f"Verified splits cached: train={len(df_train):,} | valid={len(df_valid):,} | test={len(df_test):,} | ext284={len(df_ext284):,}")

# Archive fast 384px SSD cache once to Drive so Notebooks 2/3/4 auto-hydrate in ~8 seconds on any fresh Colab VM!
(OUT_ROOT / "ssd_cache_zips").mkdir(parents=True, exist_ok=True)
prim_cache_zip = OUT_ROOT / "ssd_cache_zips" / "primary_and_ext284_384px.zip"
if not prim_cache_zip.exists():
    print(f"Saving reusable 384px SSD cache archive -> {prim_cache_zip} ...")
    with zipfile.ZipFile(prim_cache_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in LOCAL_CACHE_384.rglob("*.jpg"):
            zf.write(p, arcname=str(p.relative_to(LOCAL_CACHE_384)))
    print(f"Saved {prim_cache_zip.name} ({prim_cache_zip.stat().st_size / (1024**2):.1f} MB)")


# %% [CELL 3] TRANSFORMS, DATASET & UNIFIED 7-ARCHITECTURE MODEL FACTORY
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MEAN_GPU = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
STD_GPU = torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)

def apply_gpu_train_aug(imgs: torch.Tensor, rotation_pad: str = "reflect", degrees: float = 15.0) -> torch.Tensor:
    """Fast GPU-batched exact reflection/zero rotation + color jitter + ImageNet normalization.
    Eliminates 2-core CPU PIL bottleneck (~5-6x faster epochs on T4 and A100)."""
    # imgs arrives on GPU in [0, 1] float32
    b = imgs.size(0)
    angles = (torch.rand(b, device=imgs.device) * 2.0 - 1.0) * (degrees * math.pi / 180.0)
    cos_a, sin_a = torch.cos(angles), torch.sin(angles)
    theta = torch.zeros(b, 2, 3, device=imgs.device, dtype=imgs.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    grid = F.affine_grid(theta, imgs.size(), align_corners=False)
    pmode = "reflection" if rotation_pad == "reflect" else "zeros"
    imgs = F.grid_sample(imgs, grid, mode="bilinear", padding_mode=pmode, align_corners=False)

    # Fast GPU brightness (+/-20%), contrast (+/-20%), saturation (+/-20%) jitter
    br = 1.0 + (torch.rand(b, 1, 1, 1, device=imgs.device) * 0.40 - 0.20)
    imgs = (imgs * br).clamp_(0.0, 1.0)
    ct = 1.0 + (torch.rand(b, 1, 1, 1, device=imgs.device) * 0.40 - 0.20)
    mean_img = imgs.mean(dim=(2, 3), keepdim=True)
    imgs = ((imgs - mean_img) * ct + mean_img).clamp_(0.0, 1.0)
    sat = 1.0 + (torch.rand(b, 1, 1, 1, device=imgs.device) * 0.40 - 0.20)
    gray = 0.2989 * imgs[:, 0:1] + 0.5870 * imgs[:, 1:2] + 0.1140 * imgs[:, 2:3]
    imgs = ((imgs - gray) * sat + gray).clamp_(0.0, 1.0)

    return (imgs - MEAN_GPU) / STD_GPU

def get_transforms(img_size: int = 224, rotation_pad: str = "reflect"):
    # Keep CPU DataLoader ultra-light; rotation_pad + color jitter + normalize run on GPU!
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.85, 1.00), ratio=(3.0 / 4.0, 4.0 / 3.0)),
        transforms.RandomHorizontalFlip(p=0.50),
        transforms.ToTensor(),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf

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
    """Unified ImageNet-pretrained 7-backbone factory with identical MLP head & clean norm freeze."""
    def __init__(self, backbone_name: str, num_classes: int = 7, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name

        if backbone_name == "efficientnet_b3":
            bb = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None)
            feat_dim = bb.classifier[1].in_features
            bb.classifier = nn.Identity()
        elif backbone_name == "resnet50":
            bb = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            feat_dim = bb.fc.in_features
            bb.fc = nn.Identity()
        elif backbone_name == "densenet121":
            bb = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
            feat_dim = bb.classifier.in_features
            bb.classifier = nn.Identity()
        elif backbone_name == "mobilenet_v3_large":
            bb = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
            feat_dim = bb.classifier[0].in_features
            bb.classifier = nn.Identity()
        elif backbone_name == "convnext_tiny":
            bb = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
            feat_dim = bb.classifier[2].in_features
            bb.classifier[2] = nn.Identity()  # Preserve LayerNorm2d + Flatten -> (B, 768)
        elif backbone_name == "swin_t":
            bb = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
            feat_dim = bb.head.in_features
            bb.head = nn.Identity()
        elif backbone_name == "vit_b_16":
            bb = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
            feat_dim = bb.heads.head.in_features
            bb.heads = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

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

    def set_stage1_mode(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = True
        self.backbone.eval()
        self.head.train()

    def set_stage2_mode(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        for mod in self.get_upper_modules():
            for p in mod.parameters():
                p.requires_grad = True
            mod.train()
        for p in self.head.parameters():
            p.requires_grad = True
        self.head.train()

    def forward(self, x):
        return self.head(self.backbone(x))

# Quick sanity check of output shapes across all 7 architectures (pretrained=False for instant test)
with torch.no_grad():
    _dummy = torch.randn(2, 3, CFG["IMG_SIZE"], CFG["IMG_SIZE"])
    for _bb in CFG["BACKBONES"]:
        _m = UnifiedRoseClassifier(_bb, 7, pretrained=False).eval()
        _o = _m(_dummy)
        assert _o.shape == (2, 7), f"Shape mismatch for {_bb}: {_o.shape}"
        del _m
print("All 7 architectures verified cleanly at 224x224 -> (B, 7)!")


# %% [CELL 4] METRICS, TEMPERATURE CALIBRATION, ABSTENTION & LATENCY/MOBILE EXPORT
@torch.no_grad()
def collect_logits_fp32(model, loader, device):
    """Strictly FP32 inference (zero FP16 overflow risk in SiLU/SE/Attention)."""
    model.eval()
    all_logits, all_targets = [], []
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        arr = np.nan_to_num(logits.float().cpu().numpy(), nan=0.0, posinf=50.0, neginf=-50.0)
        all_logits.append(arr)
        all_targets.append(targets.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)

def fit_temperature_brent(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    """NaN-proof bounded 1-D Brent search minimizing validation NLL."""
    lt = torch.tensor(val_logits, dtype=torch.float64)
    yt = torch.tensor(val_targets, dtype=torch.long)
    crit = nn.CrossEntropyLoss()
    def obj(t_val: float) -> float:
        with torch.no_grad():
            return float(crit(lt / float(t_val), yt).item())
    res = minimize_scalar(obj, bounds=(0.15, 10.0), method="bounded")
    return float(res.x) if np.isfinite(res.x) and res.x > 0 else 1.0

def compute_full_metrics(logits: np.ndarray, targets: np.ndarray, T: float, class_names):
    """Comprehensive classification + balanced acc + per-class P/R/F1/Specificity + calibration + 8-threshold abstention."""
    present = sorted(set(targets.tolist()))
    n_cls = len(class_names)
    fresh_idx = class_names.index("Fresh Leaf")

    def _cal(t_val: float):
        sc = torch.from_numpy(logits.astype(np.float64) / float(t_val))
        yt = torch.from_numpy(targets).long()
        probs = torch.softmax(sc, dim=1).numpy()
        nll = float(F.cross_entropy(sc, yt).item())
        oh = np.eye(n_cls)[targets]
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

    _, _, _, ece0, nll0, bs0, aurc0 = _cal(1.0)
    probs, preds, confs, ece1, nll1, bs1, aurc1 = _cal(T)

    acc7 = float(accuracy_score(targets, preds) * 100.0)
    bal_acc = float(balanced_accuracy_score(targets, preds) * 100.0)
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(targets, preds, labels=present, average="macro", zero_division=0)
    union_lbls = sorted(set(targets.tolist()) | set(preds.tolist()))
    _, _, f1_union, _ = precision_recall_fscore_support(targets, preds, labels=union_lbls, average="macro", zero_division=0)

    dmg = (targets != fresh_idx)
    fh_rate = float(((preds == fresh_idx) & dmg).sum() / max(1, int(dmg.sum())) * 100.0)
    cm7 = confusion_matrix(targets, preds, labels=list(range(n_cls)))

    # Subset-restricted evaluation (for cohorts with <7 classes)
    sub_probs = torch.softmax(torch.from_numpy(logits[:, present].astype(np.float64) / float(T)), dim=1).numpy()
    sub_preds = np.array([present[i] for i in sub_probs.argmax(axis=1)], dtype=np.int64)
    acc_sub = float(accuracy_score(targets, sub_preds) * 100.0)
    bal_sub = float(balanced_accuracy_score(targets, sub_preds) * 100.0)
    _, _, f1_sub, _ = precision_recall_fscore_support(targets, sub_preds, labels=present, average="macro", zero_division=0)

    # Macro OvR ROC-AUC
    y_bin = label_binarize(targets, classes=list(range(n_cls)))
    aucs = []
    for c in present:
        if y_bin[:, c].sum() > 0 and y_bin[:, c].sum() < len(targets):
            fpr, tpr, _ = roc_curve(y_bin[:, c], probs[:, c])
            aucs.append(float(auc(fpr, tpr)))
    macro_auc = float(np.mean(aucs)) if aucs else float("nan")

    # Per-class precision, recall, F1, specificity, support
    pc_p, pc_r, pc_f1, pc_s = precision_recall_fscore_support(targets, preds, labels=present, average=None, zero_division=0)
    per_class = {}
    for i, c in enumerate(present):
        tp = int(cm7[c, c])
        fn = int(cm7[c, :].sum() - tp)
        fp = int(cm7[:, c].sum() - tp)
        tn = int(cm7.sum() - tp - fn - fp)
        spec = float(tn / max(1, tn + fp))
        per_class[class_names[c]] = {
            "precision": round(float(pc_p[i]), 4),
            "recall": round(float(pc_r[i]), 4),
            "f1": round(float(pc_f1[i]), 4),
            "specificity": round(spec, 4),
            "support": int(pc_s[i]),
        }

    # All 8 selective abstention thresholds
    abstention = []
    for tau in CFG["ABSTENTION_THRESHOLDS"]:
        keep = confs >= tau
        cov_pct = float(keep.mean() * 100.0)
        if keep.sum() > 0:
            s_acc = float((preds[keep] == targets[keep]).mean() * 100.0)
            s_dmg = (targets[keep] != fresh_idx)
            s_fh = float(((preds[keep] == fresh_idx) & s_dmg).sum() / max(1, int(s_dmg.sum())) * 100.0)
        else:
            s_acc, s_fh = float("nan"), float("nan")
        abstention.append({
            "tau": tau,
            "n_kept": int(keep.sum()),
            "coverage_pct": round(cov_pct, 2),
            "selective_acc_pct": round(s_acc, 2) if np.isfinite(s_acc) else None,
            "selective_fh_pct": round(s_fh, 2) if np.isfinite(s_fh) else None,
        })

    return {
        "n": int(len(targets)),
        "T_used": round(float(T), 6),
        "acc_7cls_pct": round(acc7, 3),
        "balanced_acc_7cls_pct": round(bal_acc, 3),
        "macro_precision": round(float(p_m), 4),
        "macro_recall": round(float(r_m), 4),
        "macro_f1_present": round(float(f1_m), 4),
        "macro_f1_union": round(float(f1_union), 4),
        "acc_subset_pct": round(acc_sub, 3),
        "balanced_acc_subset_pct": round(bal_sub, 3),
        "macro_f1_subset": round(float(f1_sub), 4),
        "macro_roc_auc": round(macro_auc, 5),
        "false_healthy_pct": round(fh_rate, 3),
        "ece_before_pct": round(ece0, 4),
        "ece_after_pct": round(ece1, 4),
        "nll_before": round(nll0, 5),
        "nll_after": round(nll1, 5),
        "brier_before": round(bs0, 5),
        "brier_after": round(bs1, 5),
        "aurc_before": round(aurc0, 5),
        "aurc_after": round(aurc1, 5),
        "per_class": per_class,
        "abstention_8pts": abstention,
    }, cm7, preds, probs

def profile_latency_and_export_mobile(model: nn.Module, backbone_name: str, img_size: int):
    """Profile GPU FP32, CPU FP32 (1T + multi-T), ONNX FP32 + INT8 CPU, and save mobile export files."""
    model.eval()
    res = {"cpu_model": env_info["cpu_model"], "gpu_name": env_info["gpu_name"]}

    # 1. GPU FP32 latency (batch=1)
    if torch.cuda.is_available():
        x_gpu = torch.randn(1, 3, img_size, img_size, device=DEVICE)
        with torch.no_grad():
            for _ in range(CFG["LATENCY_WARMUP"]):
                _ = model(x_gpu)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(CFG["LATENCY_RUNS"]):
                _ = model(x_gpu)
            torch.cuda.synchronize()
            res["gpu_fp32_ms"] = round((time.perf_counter() - t0) * 1000.0 / CFG["LATENCY_RUNS"], 3)

    # 2. CPU FP32 latency (1-thread and default multi-thread)
    model_cpu = model.to("cpu").eval()
    x_cpu = torch.randn(1, 3, img_size, img_size)
    orig_threads = torch.get_num_threads()
    for tag, nth in [("cpu_fp32_1t_ms", 1), ("cpu_fp32_mt_ms", orig_threads)]:
        torch.set_num_threads(nth)
        with torch.no_grad():
            for _ in range(10):
                _ = model_cpu(x_cpu)
            n_runs = min(40, CFG["LATENCY_RUNS"])
            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = model_cpu(x_cpu)
            res[tag] = round((time.perf_counter() - t0) * 1000.0 / n_runs, 3)
    torch.set_num_threads(orig_threads)
    res["cpu_multi_threads"] = orig_threads

    # 3. ONNX FP32 + Dynamic INT8 export & CPU latency (also ready for Realme 10 Termux/ORT Mobile!)
    onnx_fp32 = OUT_ROOT / "mobile_export" / f"{backbone_name}_fp32.onnx"
    onnx_int8 = OUT_ROOT / "mobile_export" / f"{backbone_name}_int8.onnx"
    try:
        export_kwargs = dict(
            input_names=["input"], output_names=["logits"],
            opset_version=17, do_constant_folding=True,
        )
        try:
            torch.onnx.export(model_cpu, x_cpu, str(onnx_fp32), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model_cpu, x_cpu, str(onnx_fp32), **export_kwargs)
        res["onnx_fp32_mb"] = round(onnx_fp32.stat().st_size / (1024 ** 2), 2)

        # Quantize dynamic INT8 (Linear/MatMul weights -> INT8)
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QUInt8)
        res["onnx_int8_mb"] = round(onnx_int8.stat().st_size / (1024 ** 2), 2)

        x_np = x_cpu.numpy()
        with torch.no_grad():
            pt_ref = model_cpu(x_cpu).numpy()
        for label, pth in [("ort_cpu_fp32_4t_ms", onnx_fp32), ("ort_cpu_int8_4t_ms", onnx_int8)]:
            so = ort.SessionOptions()
            so.intra_op_num_threads = min(4, orig_threads)
            sess = ort.InferenceSession(str(pth), sess_options=so, providers=["CPUExecutionProvider"])
            ort_out = sess.run(None, {"input": x_np})[0]
            if label == "ort_cpu_fp32_4t_ms":
                res["onnx_fp32_max_abs_diff"] = round(float(np.max(np.abs(pt_ref - ort_out))), 6)
            for _ in range(10):
                sess.run(None, {"input": x_np})
            n_r = 40
            t0 = time.perf_counter()
            for _ in range(n_r):
                sess.run(None, {"input": x_np})
            res[label] = round((time.perf_counter() - t0) * 1000.0 / n_r, 3)
    except Exception as e:
        res["onnx_export_note"] = str(e)

    model.to(DEVICE)
    return res


# %% [CELL 5] RESUME-SAFE 24-RUN TRAINING LOOP (7 MODELS x 3 SEEDS + 3-SEED ZERO-PAD ABLATION)
def run_single_primary_experiment(backbone_name: str, rotation_pad: str, seed: int):
    run_id = f"{backbone_name}__pad_{rotation_pad}__seed{seed}"
    run_dir = OUT_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "run_summary.json"
    if summary_path.exists() and (run_dir / "best_model.pth").exists():
        print(f"[SKIP - COMPLETED] {run_id}")
        return json.loads(summary_path.read_text())

    print("\n" + "=" * 78)
    print(f"TRAINING {run_id} | IMG={CFG['IMG_SIZE']} | S1={CFG['STAGE1_EPOCHS']} S2<={CFG['STAGE2_MAX_EPOCHS']} | AMP={env_info['amp_dtype']}")
    print("=" * 78)
    t_start = time.time()
    seed_everything(seed)

    train_tf, eval_tf = get_transforms(CFG["IMG_SIZE"], rotation_pad=rotation_pad)
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(RoseDataset(df_train, train_tf), batch_size=CFG["BATCH_SIZE"], shuffle=True,
                              num_workers=CFG["NUM_WORKERS"], pin_memory=(DEVICE.type == "cuda"),
                              persistent_workers=(CFG["NUM_WORKERS"] > 0), generator=g)
    val_loader = DataLoader(RoseDataset(df_valid, eval_tf), batch_size=CFG["EVAL_BATCH_SIZE"], shuffle=False,
                            num_workers=CFG["NUM_WORKERS"], pin_memory=(DEVICE.type == "cuda"),
                            persistent_workers=(CFG["NUM_WORKERS"] > 0))
    test_loader = DataLoader(RoseDataset(df_test, eval_tf), batch_size=CFG["EVAL_BATCH_SIZE"], shuffle=False,
                             num_workers=CFG["NUM_WORKERS"], pin_memory=(DEVICE.type == "cuda"))
    ext_loader = DataLoader(RoseDataset(df_ext284, eval_tf), batch_size=CFG["EVAL_BATCH_SIZE"], shuffle=False,
                            num_workers=CFG["NUM_WORKERS"], pin_memory=(DEVICE.type == "cuda"))

    model = UnifiedRoseClassifier(backbone_name, num_classes=len(CFG["CLASS_NAMES"]), pretrained=True).to(DEVICE)
    total_params = int(sum(p.numel() for p in model.parameters()))
    criterion = nn.CrossEntropyLoss()
    scaler = make_grad_scaler()

    def train_one_epoch(set_mode_fn, opt):
        set_mode_fn()
        tl, tc, tn = 0.0, 0, 0
        for imgs, targets in train_loader:
            imgs = apply_gpu_train_aug(imgs.to(DEVICE, non_blocking=True), rotation_pad=rotation_pad, degrees=15.0)
            targets = targets.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with amp_autocast():
                logits = model(imgs)
                loss = criterion(logits, targets)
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
        return tl / max(1, tn), tc / max(1, tn)

    @torch.no_grad()
    def eval_val():
        model.eval()
        vl, vc, vn = 0.0, 0, 0
        for imgs, targets in val_loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)
            logits = model(imgs)  # FP32 val loss
            loss = criterion(logits, targets)
            bs = targets.size(0)
            vl += float(loss.item()) * bs
            vc += int((logits.argmax(1) == targets).sum().item())
            vn += bs
        return vl / max(1, vn), vc / max(1, vn)

    history = []
    best_val_loss = float("inf")
    best_ckpt = run_dir / "best_model.pth"

    # Stage 1: Frozen backbone warm-up
    model.set_stage1_mode()
    s1_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG["STAGE1_LR"], weight_decay=CFG["WEIGHT_DECAY"])
    for ep in range(1, CFG["STAGE1_EPOCHS"] + 1):
        t_ep = time.time()
        tr_l, tr_a = train_one_epoch(model.set_stage1_mode, opt1)
        va_l, va_a = eval_val()
        history.append({"stage": 1, "epoch": ep, "lr": opt1.param_groups[0]["lr"], "train_loss": tr_l, "train_acc": tr_a, "val_loss": va_l, "val_acc": va_a})
        print(f"  [S1 E{ep:02d}] ({time.time()-t_ep:4.1f}s) tr_l={tr_l:.4f} tr_a={tr_a:.4f} | va_l={va_l:.4f} va_a={va_a:.4f}")
        if va_l < best_val_loss:
            best_val_loss = va_l
            torch.save(model.state_dict(), best_ckpt)

    # Stage 2: Selective upper-block fine-tuning
    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE))
    model.set_stage2_mode()
    s2_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG["STAGE2_LR"], weight_decay=CFG["WEIGHT_DECAY"])
    sched2 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt2, mode="min", factor=CFG["SCHED_FACTOR"], patience=CFG["SCHED_PATIENCE"], min_lr=CFG["SCHED_MIN_LR"])

    no_imp = 0
    best_s2_ep = 0
    for ep in range(1, CFG["STAGE2_MAX_EPOCHS"] + 1):
        t_ep = time.time()
        tr_l, tr_a = train_one_epoch(model.set_stage2_mode, opt2)
        va_l, va_a = eval_val()
        lr_now = opt2.param_groups[0]["lr"]
        sched2.step(va_l)
        history.append({"stage": 2, "epoch": ep, "lr": lr_now, "train_loss": tr_l, "train_acc": tr_a, "val_loss": va_l, "val_acc": va_a})
        print(f"  [S2 E{ep:02d}] ({time.time()-t_ep:4.1f}s) lr={lr_now:.1e} | tr_l={tr_l:.4f} tr_a={tr_a:.4f} | va_l={va_l:.4f} va_a={va_a:.4f}")
        if va_l < best_val_loss:
            best_val_loss = va_l
            best_s2_ep = ep
            no_imp = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            no_imp += 1
            if no_imp >= CFG["EARLY_STOP_PATIENCE"]:
                print(f"  Early stopping at Stage 2 epoch {ep} (best va_l={best_val_loss:.4f})")
                break

    elapsed_sec = time.time() - t_start
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    # Reload best checkpoint & archive exact FP32 logits
    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE))
    ckpt_sha = file_sha256(str(best_ckpt))
    ckpt_mb = round(os.path.getsize(best_ckpt) / (1024 ** 2), 2)

    val_lg, val_yt = collect_logits_fp32(model, val_loader, DEVICE)
    test_lg, test_yt = collect_logits_fp32(model, test_loader, DEVICE)
    ext_lg, ext_yt = collect_logits_fp32(model, ext_loader, DEVICE)

    T_star = fit_temperature_brent(val_lg, val_yt)
    np.savez_compressed(run_dir / "val_logits.npz", logits=val_lg, targets=val_yt, T_star=T_star)
    np.savez_compressed(run_dir / "test_logits.npz", logits=test_lg, targets=test_yt, T_star=T_star)
    np.savez_compressed(run_dir / "external_logits.npz", logits=ext_lg, targets=ext_yt, T_star=T_star)

    test_m, test_cm, test_preds, test_probs = compute_full_metrics(test_lg, test_yt, T_star, CFG["CLASS_NAMES"])
    ext_m, ext_cm, ext_preds, ext_probs = compute_full_metrics(ext_lg, ext_yt, T_star, CFG["CLASS_NAMES"])

    pd.DataFrame(test_cm, index=CFG["CLASS_NAMES"], columns=CFG["CLASS_NAMES"]).to_csv(run_dir / "test_confusion_matrix.csv")
    pd.DataFrame(ext_cm, index=CFG["CLASS_NAMES"], columns=CFG["CLASS_NAMES"]).to_csv(run_dir / "external_confusion_matrix.csv")
    pd.DataFrame({
        "filename": df_test["filename"].tolist(), "cluster_id": df_test["cluster_id"].tolist(),
        "true_idx": test_yt, "true_label": [CFG["CLASS_NAMES"][i] for i in test_yt],
        "pred_idx": test_preds, "pred_label": [CFG["CLASS_NAMES"][i] for i in test_preds],
        "confidence": test_probs.max(axis=1), "correct": (test_preds == test_yt).astype(int),
    }).to_csv(run_dir / "test_predictions.csv", index=False)
    pd.DataFrame({
        "filename": df_ext284["filename"].tolist(),
        "true_idx": ext_yt, "true_label": [CFG["CLASS_NAMES"][i] for i in ext_yt],
        "pred_idx": ext_preds, "pred_label": [CFG["CLASS_NAMES"][i] for i in ext_preds],
        "confidence": ext_probs.max(axis=1), "correct": (ext_preds == ext_yt).astype(int),
    }).to_csv(run_dir / "external_predictions.csv", index=False)

    # Profile latency & export mobile ONNX once per backbone (seed 42 reflect)
    latency = profile_latency_and_export_mobile(model, backbone_name, CFG["IMG_SIZE"]) if (seed == CFG["SEEDS"][0] and rotation_pad == "reflect") else {}

    summary = {
        "run_id": run_id,
        "backbone": backbone_name,
        "rotation_pad": rotation_pad,
        "seed": seed,
        "img_size": CFG["IMG_SIZE"],
        "total_params": total_params,
        "stage1_trainable_params": s1_trainable,
        "stage2_trainable_params": s2_trainable,
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_size_mb": ckpt_mb,
        "best_val_loss": round(float(best_val_loss), 5),
        "best_stage2_epoch": best_s2_ep,
        "total_epochs_run": len(history),
        "train_seconds": round(elapsed_sec, 1),
        "T_star": round(T_star, 6),
        "latency": latency,
        "internal_test": test_m,
        "external_ext284": ext_m,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"  DONE {run_id} ({elapsed_sec:.0f}s) | Int Acc={test_m['acc_7cls_pct']:.2f}% BalAcc={test_m['balanced_acc_7cls_pct']:.2f}% "
        f"ECE={test_m['ece_before_pct']:.2f}%->{test_m['ece_after_pct']:.2f}% | "
        f"Ext-284 Acc={ext_m['acc_7cls_pct']:.2f}% BalAcc={ext_m['balanced_acc_7cls_pct']:.2f}% (Sub={ext_m['acc_subset_pct']:.2f}%)"
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary

RUN_PLAN = [(bb, "reflect", sd) for bb in CFG["BACKBONES"] for sd in CFG["SEEDS"]]
if CFG["RUN_ZERO_PAD_ABLATION_3SEEDS"]:
    for sd in CFG["SEEDS"]:
        RUN_PLAN.append(("efficientnet_b3", "zero", sd))

ALL_SUMMARIES = {}
for bb, pad_mode, sd in RUN_PLAN:
    res = run_single_primary_experiment(bb, pad_mode, sd)
    ALL_SUMMARIES[res["run_id"]] = res

print(f"\n=== ALL {len(ALL_SUMMARIES)} PRIMARY RUNS COMPLETED ===")


# %% [CELL 6] CANONICAL EXT-C2 (3,141 / 2,197) + MENDELEY EXTERNAL ZERO-SHOT EVALUATION
# Evaluates all 21 (7 models x 3 seeds) frozen checkpoints on canonical post-compositing Ext-C2 (3,141)
# AND on the exact 70% unseen test split (2,197), PLUS M1/M2-Orig/M2-Proc from Mendeley!
LOCAL_C2_CACHE = Path("/content/local_c2_whitebg_384") if IN_COLAB else Path("./local_c2_whitebg_384")

def rgba_to_white_rgb(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA") or ("transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return im.convert("RGB")

def ensure_canonical_c2_3141():
    """Load/download c2hvz3t6t9.1, white-composite RGBA PNGs, and bind exact verified 3,141 split manifest."""
    prev_split = PREV_Q1_ROOT / "external_c2_whitebg_adaptation" / "audit" / "c2hvz3t6t9_group_splits.csv"
    out_split = OUT_ROOT / "audit" / "c2hvz3t6t9_group_splits.csv"
    if prev_split.exists() and not out_split.exists():
        shutil.copy2(prev_split, out_split)
    prev_audit = PREV_Q1_ROOT / "external_c2_whitebg_adaptation" / "audit" / "c2_split_audit.json"
    if prev_audit.exists() and not (OUT_ROOT / "audit" / "c2_split_audit.json").exists():
        shutil.copy2(prev_audit, OUT_ROOT / "audit" / "c2_split_audit.json")

    assert out_split.exists(), f"Missing c2hvz3t6t9_group_splits.csv in {PREV_Q1_ROOT}!"
    df_c2 = pd.read_csv(out_split)
    assert len(df_c2) == 3141, f"Expected canonical 3,141 Ext-C2 rows, got {len(df_c2)}"

    # Check if local white-bg cache already exists
    sample_path = LOCAL_C2_CACHE / df_c2.iloc[0]["label"] / Path(df_c2.iloc[0]["path"]).name
    if not sample_path.exists():
        print("[DOWNLOAD] Fetching c2hvz3t6t9.1 Dataset.rar to rebuild canonical 3,141 white-composited SSD cache...")
        tmp = Path("/content/tmp_c2_dl") if IN_COLAB else Path("./tmp_c2_dl")
        tmp.mkdir(parents=True, exist_ok=True)
        api = "https://data.mendeley.com/public-api/datasets/c2hvz3t6t9/files?folder_id=root&version=1"
        with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
            items = json.loads(r.read().decode("utf-8"))
        if isinstance(items, dict):
            items = items.get("data") or items.get("files") or []
        chosen = [x for x in items if (x.get("filename") or "").lower().endswith(".rar")][0]
        rar_p = tmp / "Dataset.rar"
        with urllib.request.urlopen(urllib.request.Request(chosen["content_details"]["download_url"], headers={"User-Agent": "Mozilla/5.0"}), timeout=300) as r, open(rar_p, "wb") as f:
            shutil.copyfileobj(r, f)
        ex_dir = tmp / "extracted"
        ex_dir.mkdir(parents=True, exist_ok=True)
        if shutil.which("unrar"):
            subprocess.check_call(["unrar", "x", "-o+", "-idq", str(rar_p), str(ex_dir) + "/"])
        elif shutil.which("unar"):
            subprocess.check_call(["unar", "-q", "-f", "-o", str(ex_dir), str(rar_p)])
        else:
            subprocess.check_call(["7z", "x", "-y", f"-o{ex_dir}", str(rar_p)], stdout=subprocess.DEVNULL)

        # Build lookup by exact filename + sha256
        by_sha = {}
        for p in sorted(ex_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                by_sha[file_sha256(str(p))] = p

        tasks = []
        for _, row in df_c2.iterrows():
            dst = LOCAL_C2_CACHE / row["label"] / Path(row["path"]).name
            if not dst.exists():
                src = by_sha.get(row["sha256"])
                if src is None:
                    raise FileNotFoundError(f"Could not match c2hvz3t6t9 sha256 {row['sha256']} ({row['filename']})")
                tasks.append((src, dst))
        def _proc(pair):
            s, d = pair
            d.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(s) as im:
                rgb = rgba_to_white_rgb(im)
                if max(rgb.size) > CFG["FAST_CACHE_MAX_SIDE"]:
                    _b = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
                    rgb.thumbnail((CFG["FAST_CACHE_MAX_SIDE"], CFG["FAST_CACHE_MAX_SIDE"]), _b)
                rgb.save(d, format="JPEG", quality=95)
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(tqdm(ex.map(_proc, tasks), total=len(tasks), desc="Rebuild canonical 3,141 white-bg cache"))
        shutil.rmtree(tmp, ignore_errors=True)

    df_c2["path"] = [str(LOCAL_C2_CACHE / lbl / Path(p).name) for lbl, p in zip(df_c2["label"], df_c2["path"])]
    assert all(Path(p).exists() for p in df_c2["path"]), "Missing cached Ext-C2 file!"
    c2_cache_zip = OUT_ROOT / "ssd_cache_zips" / "c2_3141_whitebg_384px.zip"
    if not c2_cache_zip.exists():
        with zipfile.ZipFile(c2_cache_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            for p in LOCAL_C2_CACHE.rglob("*.jpg"):
                zf.write(p, arcname=str(p.relative_to(LOCAL_C2_CACHE)))
        print(f"Saved reusable Ext-C2 cache archive: {c2_cache_zip.name} ({c2_cache_zip.stat().st_size / (1024**2):.1f} MB)")
    return df_c2

df_c2_3141 = ensure_canonical_c2_3141()
df_c2_test2197 = df_c2_3141[df_c2_3141["split"] == "test"].reset_index(drop=True)
print(f"Canonical Ext-C2 ready: full={len(df_c2_3141):,} | unseen 70% test={len(df_c2_test2197):,}")

# Score all 21 (7 architectures x 3 seeds) frozen checkpoints on BOTH full 3,141 and unseen 2,197 Ext-C2!
_, eval_tf = get_transforms(CFG["IMG_SIZE"], "reflect")
c2_full_loader = DataLoader(RoseDataset(df_c2_3141, eval_tf), batch_size=CFG["EVAL_BATCH_SIZE"], shuffle=False,
                            num_workers=CFG["NUM_WORKERS"], pin_memory=(DEVICE.type == "cuda"))
c2_test_mask = (df_c2_3141["split"] == "test").values

ext_c2_rows = []
for bb in CFG["BACKBONES"]:
    for sd in CFG["SEEDS"]:
        run_id = f"{bb}__pad_reflect__seed{sd}"
        out_npz = OUT_ROOT / "external_eval" / f"zeroshot_c2_3141__{run_id}.npz"
        out_js = OUT_ROOT / "external_eval" / f"zeroshot_c2_3141__{run_id}.json"
        T_star = ALL_SUMMARIES[run_id]["T_star"]

        if out_npz.exists() and out_js.exists():
            rec = json.loads(out_js.read_text())
        else:
            model = UnifiedRoseClassifier(bb, 7, pretrained=False).to(DEVICE)
            model.load_state_dict(torch.load(OUT_ROOT / "runs" / run_id / "best_model.pth", map_location=DEVICE))
            lg_full, yt_full = collect_logits_fp32(model, c2_full_loader, DEVICE)
            np.savez_compressed(out_npz, logits=lg_full, targets=yt_full, test_mask=c2_test_mask, T_star=T_star)
            m_full, _, _, _ = compute_full_metrics(lg_full, yt_full, T_star, CFG["CLASS_NAMES"])
            m_test, _, _, _ = compute_full_metrics(lg_full[c2_test_mask], yt_full[c2_test_mask], T_star, CFG["CLASS_NAMES"])
            rec = {"run_id": run_id, "backbone": bb, "seed": sd, "c2_full_3141": m_full, "c2_unseen_2197": m_test}
            out_js.write_text(json.dumps(rec, indent=2))
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        ext_c2_rows.append({
            "backbone": bb, "seed": sd,
            "c2_3141_acc": rec["c2_full_3141"]["acc_7cls_pct"],
            "c2_3141_bal_acc": rec["c2_full_3141"]["balanced_acc_7cls_pct"],
            "c2_3141_f1": rec["c2_full_3141"]["macro_f1_present"],
            "c2_3141_sub_acc": rec["c2_full_3141"]["acc_subset_pct"],
            "c2_3141_fh": rec["c2_full_3141"]["false_healthy_pct"],
            "c2_3141_ece_before": rec["c2_full_3141"]["ece_before_pct"],
            "c2_3141_ece_after": rec["c2_full_3141"]["ece_after_pct"],
            "c2_2197_acc": rec["c2_unseen_2197"]["acc_7cls_pct"],
            "c2_2197_bal_acc": rec["c2_unseen_2197"]["balanced_acc_7cls_pct"],
            "c2_2197_sub_acc": rec["c2_unseen_2197"]["acc_subset_pct"],
            "c2_2197_fh": rec["c2_unseen_2197"]["false_healthy_pct"],
            "c2_2197_ece_after": rec["c2_unseen_2197"]["ece_after_pct"],
        })

df_c2_zs = pd.DataFrame(ext_c2_rows)
df_c2_zs.to_csv(OUT_ROOT / "tables" / "Table_NB1_ExtC2_3141_ZeroShot_All21.csv", index=False)

# Master 7-Architecture 3-Seed Summary Table
bench_rows = []
for bb in CFG["BACKBONES"]:
    runs = [ALL_SUMMARIES[f"{bb}__pad_reflect__seed{sd}"] for sd in CFG["SEEDS"]]
    lat = runs[0].get("latency", {})
    sub_c2 = df_c2_zs[df_c2_zs["backbone"] == bb]
    bench_rows.append({
        "backbone": bb,
        "params_M": round(runs[0]["total_params"] / 1e6, 2),
        "ckpt_MB": runs[0]["checkpoint_size_mb"],
        "onnx_int8_MB": lat.get("onnx_int8_mb", np.nan),
        "gpu_fp32_ms": lat.get("gpu_fp32_ms", np.nan),
        "cpu_fp32_1t_ms": lat.get("cpu_fp32_1t_ms", np.nan),
        "cpu_fp32_mt_ms": lat.get("cpu_fp32_mt_ms", np.nan),
        "ort_int8_4t_ms": lat.get("ort_cpu_int8_4t_ms", np.nan),
        "int_acc_mean": round(float(np.mean([r["internal_test"]["acc_7cls_pct"] for r in runs])), 2),
        "int_acc_sd": round(float(np.std([r["internal_test"]["acc_7cls_pct"] for r in runs], ddof=1)), 2) if len(runs) > 1 else 0.0,
        "int_bal_acc_mean": round(float(np.mean([r["internal_test"]["balanced_acc_7cls_pct"] for r in runs])), 2),
        "int_f1_mean": round(float(np.mean([r["internal_test"]["macro_f1_present"] for r in runs])), 4),
        "int_auc_mean": round(float(np.mean([r["internal_test"]["macro_roc_auc"] for r in runs])), 4),
        "int_fh_mean": round(float(np.mean([r["internal_test"]["false_healthy_pct"] for r in runs])), 2),
        "int_ece_before": round(float(np.mean([r["internal_test"]["ece_before_pct"] for r in runs])), 2),
        "int_ece_after": round(float(np.mean([r["internal_test"]["ece_after_pct"] for r in runs])), 2),
        "ext284_acc_mean": round(float(np.mean([r["external_ext284"]["acc_7cls_pct"] for r in runs])), 2),
        "ext284_acc_sd": round(float(np.std([r["external_ext284"]["acc_7cls_pct"] for r in runs], ddof=1)), 2) if len(runs) > 1 else 0.0,
        "ext284_bal_acc_mean": round(float(np.mean([r["external_ext284"]["balanced_acc_7cls_pct"] for r in runs])), 2),
        "ext284_f1_present": round(float(np.mean([r["external_ext284"]["macro_f1_present"] for r in runs])), 4),
        "ext284_sub_acc": round(float(np.mean([r["external_ext284"]["acc_subset_pct"] for r in runs])), 2),
        "ext284_fh_mean": round(float(np.mean([r["external_ext284"]["false_healthy_pct"] for r in runs])), 2),
        "c2_3141_acc_mean": round(float(sub_c2["c2_3141_acc"].mean()), 2),
        "c2_3141_acc_sd": round(float(sub_c2["c2_3141_acc"].std(ddof=1)), 2) if len(sub_c2) > 1 else 0.0,
        "c2_3141_bal_acc_mean": round(float(sub_c2["c2_3141_bal_acc"].mean()), 2),
        "c2_3141_fh_mean": round(float(sub_c2["c2_3141_fh"].mean()), 2),
    })

df_bench = pd.DataFrame(bench_rows)
df_bench.to_csv(OUT_ROOT / "tables" / "Table_NB1_7Architecture_3Seed_Summary.csv", index=False)
print("\n=== MASTER 7-ARCHITECTURE x 3-SEED SUMMARY (224x224 UNIFIED) ===")
print(df_bench.to_string(index=False))

# %% [CELL 7] SCORE ALL 21 CHECKPOINTS ON CLEAN EXT-M1 (1,108) & EXT-M2-PROC (2,782) + MOBILE ZIP
LOCAL_M1M2_CACHE = Path("/content/local_ext_m1m2_384") if IN_COLAB else Path("./local_ext_m1m2_384")

def ensure_mendeley_cohort(cohort_key: str, mendeley_id: str, version: int, zip_filter, manifest_csv: Path):
    if not manifest_csv.exists():
        print(f"[SKIP] Manifest missing: {manifest_csv}")
        return None
    df_m = pd.read_csv(manifest_csv)
    target_shas = set(df_m["sha256"].tolist())
    cohort_dir = LOCAL_M1M2_CACHE / cohort_key
    sample_dst = cohort_dir / df_m.iloc[0]["label"] / Path(df_m.iloc[0]["path"]).name
    if not sample_dst.exists():
        print(f"[DOWNLOAD] Fetching {cohort_key} (Mendeley {mendeley_id} v{version})...")
        tmp = Path(f"/content/tmp_{cohort_key}") if IN_COLAB else Path(f"./tmp_{cohort_key}")
        tmp.mkdir(parents=True, exist_ok=True)
        api = f"https://data.mendeley.com/public-api/datasets/{mendeley_id}/files?folder_id=root&version={version}"
        with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
            items = json.loads(r.read().decode("utf-8"))
        if isinstance(items, dict):
            items = items.get("data") or items.get("files") or []
        chosen = None
        for it in items:
            fn = it.get("filename", "")
            if zip_filter is None and fn.lower().endswith(".zip"):
                chosen = it; break
            if zip_filter is not None and zip_filter.lower() in fn.lower():
                chosen = it; break
        if chosen is None:
            print(f"[WARN] Could not locate archive for {cohort_key}")
            return None
        zp = tmp / chosen["filename"]
        with urllib.request.urlopen(urllib.request.Request(chosen["content_details"]["download_url"], headers={"User-Agent": "Mozilla/5.0"}), timeout=300) as r, open(zp, "wb") as f:
            shutil.copyfileobj(r, f)
        ex_dir = tmp / "extracted"
        with zipfile.ZipFile(zp) as z:
            z.extractall(ex_dir)
        by_sha = {}
        for p in sorted(ex_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in VALID_EXTS:
                sha = file_sha256(str(p))
                if sha in target_shas:
                    by_sha[sha] = p
        tasks = []
        for _, row in df_m.iterrows():
            dst = cohort_dir / row["label"] / Path(row["path"]).name
            if not dst.exists() and row["sha256"] in by_sha:
                tasks.append((by_sha[row["sha256"]], dst))
        def _c(pair):
            s, d = pair
            d.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(s) as im:
                rgb = rgba_to_white_rgb(im)
                if max(rgb.size) > CFG["FAST_CACHE_MAX_SIDE"]:
                    _b = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
                    rgb.thumbnail((CFG["FAST_CACHE_MAX_SIDE"], CFG["FAST_CACHE_MAX_SIDE"]), _b)
                rgb.save(d, format="JPEG", quality=95)
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(tqdm(ex.map(_c, tasks), total=len(tasks), desc=f"Cache {cohort_key}"))
        shutil.rmtree(tmp, ignore_errors=True)
    df_m["path"] = [str(cohort_dir / lbl / Path(p).name) for lbl, p in zip(df_m["label"], df_m["path"])]
    df_m = df_m[df_m["path"].map(lambda x: Path(x).exists())].reset_index(drop=True)
    return df_m

m1m2_rows = []
for ckey, mid, ver, zflt, mfn in [
    ("M1_sfxcjwf6cb", "sfxcjwf6cb", 1, None, "clean_M1_sfxcjwf6cb.csv"),
    ("M2_RoseLeafSet_Proc", "9g668bfhy5", 3, "Processed Image.zip", "clean_M2_RoseLeafSet_Proc.csv"),
]:
    df_ext_m = ensure_mendeley_cohort(ckey, mid, ver, zflt, OUT_ROOT / "audit" / mfn)
    if df_ext_m is None or len(df_ext_m) == 0:
        continue
    loader_m = DataLoader(RoseDataset(df_ext_m, eval_tf), batch_size=CFG["EVAL_BATCH_SIZE"], shuffle=False,
                          num_workers=CFG["NUM_WORKERS"], pin_memory=(DEVICE.type == "cuda"))
    for bb in CFG["BACKBONES"]:
        for sd in CFG["SEEDS"]:
            run_id = f"{bb}__pad_reflect__seed{sd}"
            out_js = OUT_ROOT / "external_eval" / f"zeroshot_{ckey}__{run_id}.json"
            T_star = ALL_SUMMARIES[run_id]["T_star"]
            if out_js.exists():
                m_res = json.loads(out_js.read_text())
            else:
                model = UnifiedRoseClassifier(bb, 7, pretrained=False).to(DEVICE)
                model.load_state_dict(torch.load(OUT_ROOT / "runs" / run_id / "best_model.pth", map_location=DEVICE))
                lg_m, yt_m = collect_logits_fp32(model, loader_m, DEVICE)
                m_res, _, _, _ = compute_full_metrics(lg_m, yt_m, T_star, CFG["CLASS_NAMES"])
                out_js.write_text(json.dumps(m_res, indent=2))
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            m1m2_rows.append({
                "cohort": ckey, "n": m_res["n"], "backbone": bb, "seed": sd,
                "acc_7cls": m_res["acc_7cls_pct"], "bal_acc": m_res["balanced_acc_7cls_pct"],
                "f1_present": m_res["macro_f1_present"], "acc_sub": m_res["acc_subset_pct"],
                "macro_auc": m_res["macro_roc_auc"], "fh_pct": m_res["false_healthy_pct"],
                "ece_after": m_res["ece_after_pct"],
            })

if m1m2_rows:
    df_m1m2 = pd.DataFrame(m1m2_rows)
    df_m1m2.to_csv(OUT_ROOT / "tables" / "Table_NB1_ExtM1_ExtM2Proc_ZeroShot_All21.csv", index=False)
    print("\n=== EXT-M1 (1,108) & EXT-M2-PROC (2,782) 3-SEED SUMMARY ===")
    print(df_m1m2.groupby(["cohort", "backbone"])[["acc_7cls", "bal_acc", "acc_sub", "fh_pct"]].agg(["mean", "std"]).round(2).to_string())

# Bundle ONNX mobile models for easy download to Realme 10
mob_zip = OUT_ROOT / "mobile_export" / "Realme10_ONNX_Models.zip"
with zipfile.ZipFile(mob_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted((OUT_ROOT / "mobile_export").glob("*.onnx")):
        zf.write(p, arcname=p.name)
print(f"\nSaved Realme 10 ONNX bundle: {mob_zip} ({mob_zip.stat().st_size / (1024**2):.1f} MB)")
print("NOTEBOOK 1 COMPLETE! Proceed directly to Notebook 2 (Fair 3-Seed Ext-C2 Adaptation).")
