#!/usr/bin/env python3
"""
Tensor Core vs CUDA Cores Evaluation Analyzer
Copyright 2026 Álvaro Corrochano López

Parses benchmark CSV results (GEMM, Jacobi, Multigrid, NBody) and computes:
  - Speedup of Tensor Cores over the CUDA-core baseline (gpu mode, fp32)
  - GPU energy savings (Joules) and power draw (Watts)
  - Exports a summary CSV and Markdown report
"""

import argparse
import csv
import glob
import os
import re
from pathlib import Path


def load_timing_csv(file_path):
    """Returns dict of dtype -> {'mean_s': float, 'peak_s': float}."""
    results = {}
    if not os.path.isfile(file_path):
        return results
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=";")
        header = None
        for row in reader:
            if not row or not row[0].strip():
                continue
            if header is None:
                header = [c.strip() for c in row]
                continue
            dtype = row[0].strip().lower()
            try:
                # In Jacobi/Multigrid: datatype;iterations;MeanTime_s;PeakTime_s
                # In GEMM: datatype;MeanTime_s;PeakTime_s
                if len(row) >= 4 and "iterations" in header[1].lower():
                    mean_s = float(row[2].strip())
                    peak_s = float(row[3].strip())
                elif len(row) >= 3:
                    mean_s = float(row[1].strip())
                    peak_s = float(row[2].strip())
                else:
                    continue
                results[dtype] = {"mean_s": mean_s, "peak_s": peak_s}
            except (ValueError, IndexError):
                continue
    return results


def load_energy_csv(file_path):
    """Returns dict of dtype -> {'energy_j': float, 'mean_power_w': float, 'peak_power_w': float}."""
    results = {}
    if not os.path.isfile(file_path):
        return results
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=";")
        header = None
        for row in reader:
            if not row or not row[0].strip():
                continue
            if header is None:
                header = [c.strip().lower() for c in row]
                continue
            dtype = row[0].strip().lower()
            try:
                # datatype;iterations;runtimes;gpu_energy_J;gpu_mean_power_W;gpu_peak_power_W;samples
                energy_idx = header.index("gpu_energy_j") if "gpu_energy_j" in header else 3
                mean_p_idx = header.index("gpu_mean_power_w") if "gpu_mean_power_w" in header else 4
                peak_p_idx = header.index("gpu_peak_power_w") if "gpu_peak_power_w" in header else 5
                results[dtype] = {
                    "energy_j": float(row[energy_idx].strip()),
                    "mean_power_w": float(row[mean_p_idx].strip()),
                    "peak_power_w": float(row[peak_p_idx].strip()),
                }
            except (ValueError, IndexError):
                continue
    return results


def analyze_benchmark(name, directory):
    """Analyze all sizes for a given benchmark directory."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return []

    prefix = name.lower()
    pattern = dir_path / f"{prefix}_*x*_gpu.csv"
    gpu_files = glob.glob(str(pattern))

    records = []

    for gpu_file in sorted(gpu_files):
        # Extract size from filename, e.g. gemm_4096x4096_gpu.csv
        match = re.search(rf"{prefix}_(\d+)x(\d+)_gpu\.csv$", os.path.basename(gpu_file))
        if not match:
            continue
        size_x, size_y = int(match.group(1)), int(match.group(2))
        size_str = f"{size_x}x{size_y}"

        tc_file = dir_path / f"{prefix}_{size_str}_tensorcores.csv"
        gpu_energy_file = dir_path / f"{prefix}_gpuEnergy_{size_str}_gpu.csv"
        tc_energy_file = dir_path / f"{prefix}_gpuEnergy_{size_str}_tensorcores.csv"

        gpu_timing = load_timing_csv(gpu_file)
        tc_timing = load_timing_csv(tc_file)
        gpu_energy = load_energy_csv(gpu_energy_file)
        tc_energy = load_energy_csv(tc_energy_file)

        # Baseline: gpu mode, fp32 (pure CUDA cores)
        baseline_timing = gpu_timing.get("fp32")
        baseline_energy = gpu_energy.get("fp32")

        if not baseline_timing:
            continue

        base_time = baseline_timing["mean_s"]
        base_energy_j = baseline_energy["energy_j"] if baseline_energy else None
        base_power_w = baseline_energy["mean_power_w"] if baseline_energy else None

        for tc_dtype, tc_t in tc_timing.items():
            t_time = tc_t["mean_s"]
            speedup = base_time / t_time if t_time > 0 else 0.0

            t_energy_data = tc_energy.get(tc_dtype)
            t_energy_j = t_energy_data["energy_j"] if t_energy_data else None
            t_power_w = t_energy_data["mean_power_w"] if t_energy_data else None

            energy_savings_pct = None
            if base_energy_j and t_energy_j and base_energy_j > 0:
                energy_savings_pct = (1.0 - (t_energy_j / base_energy_j)) * 100.0

            records.append({
                "benchmark": name,
                "size": size_str,
                "tc_dtype": tc_dtype.upper(),
                "base_time_s": base_time,
                "tc_time_s": t_time,
                "speedup": speedup,
                "base_energy_j": base_energy_j,
                "tc_energy_j": t_energy_j,
                "energy_savings_pct": energy_savings_pct,
                "base_power_w": base_power_w,
                "tc_power_w": t_power_w,
            })

    return records


def print_comparison_table(records):
    if not records:
        print("[INFO] No matching benchmark results found. Run benchmarks first (e.g. ./runAll.sh).")
        return

    current_bm = None
    for r in records:
        if r["benchmark"] != current_bm:
            current_bm = r["benchmark"]
            print("\n" + "=" * 105)
            print(f"  Benchmark: {current_bm} — CUDA Cores (FP32) vs Tensor Cores")
            print("=" * 105)
            header = (
                f"{'Size':<12} | {'TC Dtype':<8} | {'CUDA Baseline':<14} | "
                f"{'Tensor Cores':<13} | {'Speedup':<9} | {'CUDA Energy':<12} | "
                f"{'TC Energy':<10} | {'Energy Saved':<12}"
            )
            print(header)
            print("-" * 105)

        base_t_str = f"{r['base_time_s']:.6f}s"
        tc_t_str = f"{r['tc_time_s']:.6f}s"
        speedup_str = f"{r['speedup']:.2f}x"
        base_e_str = f"{r['base_energy_j']:.3f}J" if r['base_energy_j'] is not None else "N/A"
        tc_e_str = f"{r['tc_energy_j']:.3f}J" if r['tc_energy_j'] is not None else "N/A"
        savings_str = f"{r['energy_savings_pct']:+.1f}%" if r['energy_savings_pct'] is not None else "N/A"

        row = (
            f"{r['size']:<12} | {r['tc_dtype']:<8} | {base_t_str:<14} | "
            f"{tc_t_str:<13} | {speedup_str:<9} | {base_e_str:<12} | "
            f"{tc_e_str:<10} | {savings_str:<12}"
        )
        print(row)
    print("=" * 105 + "\n")


def export_csv(records, output_path):
    if not records:
        return
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "benchmark", "size", "tc_dtype",
            "base_time_s", "tc_time_s", "speedup",
            "base_energy_j", "tc_energy_j", "energy_savings_pct",
            "base_power_w", "tc_power_w",
        ], delimiter=";")
        writer.writeheader()
        writer.writerows(records)
    print(f"[SUCCESS] Exported summary CSV to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare GPU CUDA Cores (no Tensor Cores) vs Tensor Cores results."
    )
    parser.add_argument(
        "--output-csv", default="results_tensorcore_comparison.csv",
        help="Path for export CSV summary (default: results_tensorcore_comparison.csv)"
    )
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parent

    all_records = []
    for bm in ["GEMM", "Jacobi", "Multigrid", "NBody"]:
        bm_dir = repo_dir / bm
        all_records.extend(analyze_benchmark(bm, bm_dir))

    print_comparison_table(all_records)
    if all_records:
        export_csv(all_records, args.output_csv)


if __name__ == "__main__":
    main()
