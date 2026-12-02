#!/usr/bin/env python3
"""
Real On-Device Android Smartphone Inference Benchmark (Realme 10 / ARM64-v8a)
DIU CSE FYDP — On-Device Smartphone Benchmark

Run inside Termux on your Realme 10:
  1. pkg update && pkg install -y python python-numpy clang cmake
  2. pip install onnxruntime psutil
  3. Unzip Realme10_ONNX_Models.zip into ~/rose_bench/models/
  4. python benchmark_realme10.py --models_dir ~/rose_bench/models --out ~/rose_bench/realme10_benchmark_results.json

Measures real on-device ARM64 single-image inference latency (1-thread & 4-thread),
FPS, model size (MB), and peak RSS RAM (MB) for FP32 and INT8 ONNX models across all 7 architectures.
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

try:
    import psutil
except ImportError:
    psutil = None


def getprop(prop: str) -> str:
    try:
        return subprocess.check_output(["getprop", prop], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def get_device_info() -> dict:
    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2) if psutil else None
    cpu_cores = os.cpu_count()
    soc = getprop("ro.soc.model") or getprop("ro.board.platform") or getprop("ro.hardware")
    model = getprop("ro.product.model") or getprop("ro.product.marketname") or "Realme 10"
    brand = getprop("ro.product.brand") or "realme"
    android_ver = getprop("ro.build.version.release")
    abi = getprop("ro.product.cpu.abi") or platform.machine()
    return {
        "brand": brand,
        "model": model,
        "soc": soc,
        "android_version": android_ver,
        "cpu_abi": abi,
        "cpu_cores": cpu_cores,
        "ram_total_gb": ram_gb,
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def benchmark_model(onnx_path: Path, threads: int, warmup: int, runs: int) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x = np.random.randn(1, 3, 224, 224).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {inp_name: x})

    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: x})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 1) if psutil else None
    del sess
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "sd_ms": round(float(arr.std(ddof=1)), 2) if len(arr) > 1 else 0.0,
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / float(arr.mean()), 2),
        "rss_mb": rss_mb,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_dir", type=str, default=".", help="Directory containing *.onnx models")
    ap.add_argument("--out", type=str, default="realme10_benchmark_results.json")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=30)
    args = ap.parse_args()

    dev = get_device_info()
    print("=== REAL ANDROID DEVICE BENCHMARK ===")
    print(json.dumps(dev, indent=2))

    models_dir = Path(args.models_dir)
    onnx_files = sorted(models_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx files found in {models_dir}")

    rows = []
    for p in onnx_files:
        stem = p.stem
        precision = "INT8" if stem.endswith("_int8") else "FP32"
        backbone = stem.replace("_int8", "").replace("_fp32", "")
        size_mb = round(p.stat().st_size / (1024 ** 2), 2)
        for n_th in [1, 4]:
            print(f"Benchmarking {p.name:32s} ({size_mb:6.2f} MB) | {n_th}T ...", end=" ", flush=True)
            res = benchmark_model(p, threads=n_th, warmup=args.warmup, runs=args.runs)
            print(f"{res['mean_ms']:6.2f} +/- {res['sd_ms']:5.2f} ms ({res['fps']:5.2f} FPS) | RSS={res['rss_mb']} MB")
            rows.append({
                "backbone": backbone, "precision": precision, "file": p.name,
                "size_mb": size_mb, "threads": n_th, **res,
            })

    out_json = Path(args.out)
    out_json.write_text(json.dumps({"device": dev, "results": rows}, indent=2))
    out_csv = out_json.with_suffix(".csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nDONE! Copy BOTH files back to your PC:\n  {out_json}\n  {out_csv}")


if __name__ == "__main__":
    main()
