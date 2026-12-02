# Multi-Architecture Rose Leaf Disease Classification (DIU CSE FYDP)

**Final Year Design Project (FYDP) — Department of Computer Science and Engineering, Daffodil International University (DIU), Dhaka, Bangladesh**

- **Lead Researcher & Principal System Developer:** Sadman Sami (ID: `0242310005101921`)
- **Team Member:** Md Ashiqur Rahman (ID: `0242310005101226`)
- **Supervisor:** Mayen Uddin Mojumdar, Assistant Professor, Dept. of CSE, DIU
- **Co-Supervisor:** Md. Sadekur Rahman, Assistant Professor, Dept. of CSE, DIU

---

## Project Overview

This repository contains the complete, reproducible codebase, locked dataset split manifests, raw predictions, statistical verification scripts, causal explainability tests, and native Android ARM64 benchmarking harness for our seven-class rose leaf disease classification capstone:

- **Multi-stage duplicate & cross-archive auditing:** Byte-level SHA-256 hashing, exhaustive 12,349 × 12,349 64-bit DCT pHash sweep (`dH <= 2`), 64-bit dHash, ImageNet-pretrained ResNet-50 (2,048-D) cosine checks, forensic inspection of all 105 canonical mixed-label clusters, and cross-archive screening across three public Mendeley repositories plus our self-collected 284-image outdoor smartphone cohort (**Ext-284**).
- **Unified 7-architecture × 3-seed benchmark (`224×224`):** Four CNNs (`EfficientNet-B3`, `ResNet-50`, `DenseNet-121`, `MobileNetV3-Large`), `ConvNeXt-Tiny`, `Swin-Tiny`, and `ViT-B/16` trained across seeds `42`, `102`, and `202` (24 primary runs + calibrated soft-voting ensembles), verified with omnibus Cochran's $Q$, 21 Holm–Bonferroni corrected pairwise exact McNemar tests, and Cohen's $g$.
- **Fair 3-seed cross-site adaptation & 8-threshold abstention:** 63 adapted runs across all seven models at 5% (`155`), 10% (`312`), and 20% (`629`) budgets on canonical white-composited **Ext-C2** (`3,141` unique leaves; `2,197` held-out unseen test leaves) with a `420`-image primary replay buffer, target-domain temperature scaling, primary 7-class retention tracking, and 8 confidence gates (`tau = 0.00–0.98`).
- **Multi-method quantitative XAI & causal `Conv2d` padding test:** `Grad-CAM`, `Grad-CAM++`, and `Eigen-CAM` across all seven models (`N = 200` stratified leaves) plus a controlled intervention replacing internal zero-padded `Conv2d` layers with reflection padding on real leaves and blank white/gray canvases.
- **Native physical smartphone benchmarking:** 12 exported ONNX opset-17 models (FP32 + dynamic INT8) executed directly over USB ADB via Microsoft ONNX Runtime Android `1.32.0` (`OrtBench.java`) on a physical **Realme 10** (`MediaTek Helio G99`, `8 GB RAM`, `Android 14`).

![Four-Stage Pipeline Overview](figures/Fig_Pipeline_Overview.png)

---

## Key Verified Results

### 1. Unified 7-Architecture 3-Seed Benchmark (`224×224`) & 20% Ext-C2 Adaptation

| Architecture | Params | Primary Test (`n=1,853`) | Calibrated ECE | Ext-284 (`n=284`) | Ext-C2 0% (`n=3,141`) | Ext-C2 20% (`n=2,197`) | Primary Drop (`dPrim`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Swin-Tiny** | 27.92M | **98.33 ± 0.30%** | 0.67% | 57.86 ± 2.60% | 68.22 ± 1.89% | 89.20 ± 0.59% | -2.57 pp |
| **MobileNetV3-Large** | **3.47M** | 98.13 ± 0.20% | 0.67% | 60.80 ± 2.50% | **71.77 ± 1.71%** | 86.22 ± 0.11% | -3.00 pp |
| **ResNet-50** | 24.56M | 98.11 ± 0.11% | 0.73% | 61.97 ± 5.21% | 64.78 ± 1.61% | 88.17 ± 0.24% | -3.26 pp |
| **ViT-B/16** | 86.20M | 97.95 ± 0.30% | **0.56%** | 56.92 ± 3.27% | 69.46 ± 1.08% | 88.67 ± 0.55% | -2.36 pp |
| **ConvNeXt-Tiny** | 28.22M | 97.93 ± 0.46% | 0.62% | **64.08 ± 2.31%** | 71.16 ± 1.21% | **89.50 ± 1.01%** | **-1.33 pp** |
| **DenseNet-121** | 7.48M | 97.84 ± 0.11% | 0.58% | 56.92 ± 2.29% | 64.27 ± 1.66% | 87.86 ± 0.44% | -3.15 pp |
| **EfficientNet-B3** | 11.49M | 97.30 ± 0.34% | 0.82% | 61.62 ± 2.82% | 68.91 ± 1.52% | 84.11 ± 0.54% | -7.14 pp |
| **Calibrated Ensemble** | — | **98.60%** (Top-3) | — | **65.14%** (Top-3) | **73.42%** (All-7*) | **90.94%** (All-7) | — |

*\*Evaluated on the held-out 2,197 Ext-C2 test split. Target-calibrated abstention at `tau = 0.95` reduces ConvNeXt-Tiny's false-healthy rate (`FH%`) to **1.99%** at **97.39%** selective accuracy.*

### 2. Causal Internal `Conv2d` Reflection-Padding Proof (`EfficientNet-B3`)
- **Blank white canvas `(0, 0)` corner energy:** `75.10%` → **`0.00%`**
- **Real leaf `(0, 0)` corner energy (`N = 200`):** `14.43%` → **`1.24%`** (`11.6×` drop, Wilcoxon `p = 1.50e-34`)

### 3. Physical Realme 10 Smartphone Benchmark (`Helio G99`, Android 14, ONNX Runtime `1.32.0`, 4 Threads)

| Model | FP32 Size (MB) | FP32 4T Latency (FPS) | INT8 Size (MB) | INT8 4T Latency (FPS) | INT8 Speedup | Peak VmRSS (MB) |
|---|---:|---:|---:|---:|---:|---:|
| **MobileNetV3-Large** | **13.22** | **28.12 ms (35.6 FPS)** | **3.53** | 53.53 ms (18.7 FPS) | 0.53× | **189.5** |
| **ResNet-50** | 93.62 | 242.13 ms (4.1 FPS) | 23.60 | **111.84 ms (8.9 FPS)** | **2.16×** | 219.1 |
| **Swin-Tiny** | 108.92 | 241.75 ms (4.1 FPS) | 29.85 | 126.89 ms (7.9 FPS) | **1.91×** | 286.7 |
| **DenseNet-121** | 28.94 | 178.04 ms (5.6 FPS) | 8.02 | 127.20 ms (7.9 FPS) | 1.40× | 210.3 |
| **EfficientNet-B3** | 43.78 | 111.71 ms (9.0 FPS) | 11.57 | 213.40 ms (4.7 FPS) | 0.52× | 226.3 |
| **ConvNeXt-Tiny** | 107.73 | 260.96 ms (3.8 FPS) | 27.32 | 246.80 ms (4.1 FPS) | 1.06× | 223.1 |

![Realme 10 ARM64 NEON Latency Comparison](figures/Fig_Realme10_Latency_Bars.png)

---

## Repository Structure

```text
rose-leaf-disease-fydp/
├── notebooks/                        # 4 reproducible Colab GPU notebooks (01–04)
├── src/                              # Modular Python engines (a100_01..04)
├── scripts/                          # Standalone offline confusion-matrix & statistical verifiers
├── mobile_benchmark/                 # OrtBench.java, USB ADB runner, and 24-pass Realme 10 logs
├── manifests/                        # Locked cluster-grouped primary & Ext-C2 split CSVs
├── tables/                           # 19 verified experimental & audit CSV tables
├── predictions/                      # Raw FP32 predictions, per-epoch history.csv & summaries (24 runs)
├── logs/                             # Environment provenance JSON + 63 Ext-C2 adaptation histories
├── audits/                           # 48 reverified confusion matrices, stats JSONs & DOI report
├── ext284/                           # Privacy-rounded EXIF provenance CSV & metadata audit JSON
├── figures/                          # High-resolution benchmark, XAI, and hardware plots
├── CHECKPOINTS_INDEX.csv             # SHA-256 digests, disk sizes & fitted T* for all 24 checkpoints
├── DATA_AND_ANNOTATION_PROVENANCE.md # Dataset DOIs, audit methodology, and Ext-284 capture details
├── AI_USAGE_DISCLOSURE.md            # Transparent generative AI usage declaration
└── requirements.txt                  # Pinned Python dependencies
```

---

## Quick Verification (Offline, No GPU Required)

All confusion matrices, Cochran's $Q$, and 21 Holm–Bonferroni exact McNemar comparisons can be re-verified offline directly from the archived FP32 predictions:

```bash
pip install -r requirements.txt
python scripts/generate_confusion_matrices.py
python scripts/run_statistical_tests.py
```

---

## Datasets & Provenance

- **Primary Corpus:** Multifaceted Rose Leaf Disease Dataset v3 — [DOI: 10.17632/8jtfk9szbg.3](https://doi.org/10.17632/8jtfk9szbg.3)
- **Canonical Cross-Site Set (Ext-C2):** Disease detection in rose leaves — [DOI: 10.17632/c2hvz3t6t9.1](https://doi.org/10.17632/c2hvz3t6t9.1)
- **Overlap Audit Probes:** RoseLeafSet v3 ([DOI: 10.17632/9g668bfhy5.3](https://doi.org/10.17632/9g668bfhy5.3)) and Nursery Set Ext-M1 ([DOI: 10.17632/sfxcjwf6cb.1](https://doi.org/10.17632/sfxcjwf6cb.1))
- **Outdoor Field Set (Ext-284):** 284 natural-daylight rose leaf photos collected across Birulia and Savar, Dhaka Division (249 Xiaomi Civi 4 Pro + 35 Apple iPhone 14 Pro; full EXIF metadata in `ext284/ext284_full_exif_metadata.csv`).

*Note: Large binary model weights (`.pth` / `.onnx`, > 2.2 GB) are excluded from Git tracking; exact SHA-256 digests for all 24 primary checkpoints are indexed in `CHECKPOINTS_INDEX.csv`.*
