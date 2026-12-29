#!/usr/bin/env python3
"""
ft-fit — FreeToken model fit checker (PROTOTYPE)

Detects GPU VRAM + system RAM and reports which FreeToken-supported models fit,
and by how much they fall short. Estimates only — real fit depends on context
length, batch size, and FreeToken's MoE strategy (fused vs offload).

This is the seed for the `ft models` idea:
  -> /opt/data/notes/freetoken-contribution-ideas.md (#1)

Runs anywhere with Python 3 (stdlib only). No FreeToken, Docker, or GPU driver
required — use --vram/--ram to check a machine you're not sitting at.

Usage:
  ft-fit.py                      auto-detect this machine's GPU + RAM
  ft-fit.py --vram 12 --ram 48   check a 12GB-GPU / 48GB-RAM box (e.g. the 3060)
  ft-fit.py --vram 32 --ram 96   check the 5090 box
  ft-fit.py --format Q6_K        evaluate every model at one quant
  ft-fit.py --json               machine-readable output
"""

import argparse
import json
import shutil
import subprocess
import sys

# ---------------------------------------------------------------------------
# Quant size model: effective bits-per-weight (approximate).
# Total weights (GB) ~= total_params_B * bits / 8. Weights only; real serving
# adds KV cache + runtime overhead (a few GB depending on context length).
# ---------------------------------------------------------------------------
QUANT_BITS = {
    "FP4": 4.5, "NVFP4": 4.5, "MXFP4": 4.5,
    "IQ4_XS": 4.5, "Q4_K_M": 4.8, "Q5_K_M": 5.5, "Q6_K": 6.6,
    "Q8_0": 8.5, "FP8": 8.5, "BF16": 16.0, "FP16": 16.0,
}

# ---------------------------------------------------------------------------
# Starter catalog — models from FreeToken's docs/models.md "Supported models".
#   total_b = total params (billions; ALL experts for MoE — that's what's stored)
#   active_b = active params (affects speed, NOT memory)
# Sizes are ESTIMATES from total_b * bits/8. This is a snapshot to refine, not
# authoritative — verify against actual downloads before committing to a model.
# ---------------------------------------------------------------------------
CATALOG = [
    {"name": "Qwen4-35B-A3B", "total_b": 35, "active_b": 3, "moe": True,
     "hf": "Qwen/Qwen4-35B-A3B",
     "formats": ["IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "FP8", "NVFP4"]},
    {"name": "Qwen3.6-35B-A3B", "total_b": 35, "active_b": 3, "moe": True,
     "hf": "Qwen/Qwen3.6-35B-A3B",
     "formats": ["Q4_K_M", "Q5_K_M", "Q6_K", "FP8"]},
    {"name": "Qwen3-30B-A3B", "total_b": 30.5, "active_b": 3.3, "moe": True,
     "hf": "Qwen/Qwen3-30B-A3B",
     "formats": ["Q4_K_M", "Q5_K_M", "Q6_K", "FP8"]},
    {"name": "Qwen3.8-27B", "total_b": 27, "active_b": None, "moe": False,
     "hf": "Qwen/Qwen3.8-27B",
     "formats": ["Q4_K_M", "Q5_K_M", "FP8", "NVFP4"]},
    {"name": "gpt-oss-120b", "total_b": 117, "active_b": 5.1, "moe": True,
     "hf": "openai/gpt-oss-120b",
     "formats": ["MXFP4"]},
    {"name": "gpt-oss-20b", "total_b": 21, "active_b": 3.6, "moe": True,
     "hf": "openai/gpt-oss-20b",
     "formats": ["MXFP4"]},
    {"name": "Gemma-4-12B-it", "total_b": 12, "active_b": None, "moe": False,
     "hf": "google/gemma-4-12B-it",
     "formats": ["Q4_K_M", "Q6_K", "FP8"]},
]


def detect_vram_gb():
    """Return (vram_gb, gpu_name) via nvidia-smi, or (None, None)."""
    if not shutil.which("nvidia-smi"):
        return None, None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,name",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
        line = out.strip().splitlines()[0]
        mib, name = [x.strip() for x in line.split(",", 1)]
        return round(int(mib) / 1024, 1), name
    except Exception:
        return None, None


def detect_ram_gb():
    """Return available system RAM (GB) from /proc/meminfo (MemAvailable)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
    except Exception:
        pass
    return None


def size_gb(total_b, fmt):
    bits = QUANT_BITS.get(fmt)
    if bits is None:
        return None
    return round(total_b * bits / 8, 1)


def verdict(gb, vram_gb, ram_gb):
    """Return (status_label, deficit_gb). status in {gpu, offload, no}."""
    if gb <= vram_gb:
        return "gpu", 0.0
    if gb <= vram_gb + ram_gb:
        return "offload", 0.0
    return "no", round(gb - (vram_gb + ram_gb), 1)


STATUS_LABEL = {
    "gpu": "FITS (GPU)",
    "offload": "FITS (GPU+RAM offload)",
    "no": "DOES NOT FIT",
}


def evaluate(vram_gb, ram_gb, only_format=None):
    results = []
    for model in CATALOG:
        for fmt in model["formats"]:
            if only_format and fmt != only_format:
                continue
            gb = size_gb(model["total_b"], fmt)
            if gb is None:
                continue
            status, deficit = verdict(gb, vram_gb, ram_gb)
            results.append({
                "model": model["name"],
                "total_b": model["total_b"],
                "active_b": model["active_b"],
                "moe": model["moe"],
                "hf": model["hf"],
                "format": fmt,
                "size_gb": gb,
                "status": status,
                "deficit_gb": deficit,
            })
    return results


def print_table(results, vram_gb, ram_gb, gpu_name):
    hw = f"GPU: {gpu_name} — {vram_gb} GB VRAM" if gpu_name else f"VRAM: {vram_gb} GB"
    print(f"Hardware : {hw} + {ram_gb} GB RAM available")
    print("Note     : estimates (weights only). Real fit adds KV cache + overhead.")
    print()
    header = (f"{'Model':<22}{'Params':>9}  {'Format':<8}{'Size':>7}  "
              f"{'Verdict':<26}{'Short by':>9}")
    print(header)
    print("-" * len(header))
    for r in results:
        params = f"{r['total_b']:g}B"
        if r["moe"] and r["active_b"]:
            params += f"·{r['active_b']:g}A"
        label = STATUS_LABEL[r["status"]]
        if r["status"] == "no":
            label += f" (-{r['deficit_gb']:g}GB)"
        short = f"{r['deficit_gb']:g} GB" if r["status"] == "no" else "—"
        print(f"{r['model']:<22}{params:>9}  {r['format']:<8}{r['size_gb']:>6.1f}  "
              f"{label:<26}{short:>9}")


def main():
    ap = argparse.ArgumentParser(description="FreeToken model fit checker (prototype)")
    ap.add_argument("--vram", type=float, help="override GPU VRAM in GB")
    ap.add_argument("--ram", type=float, help="override available system RAM in GB")
    ap.add_argument("--format", help="only evaluate this quant (e.g. Q4_K_M)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()

    det_vram, gpu_name = detect_vram_gb()
    det_ram = detect_ram_gb()

    vram_gb = args.vram if args.vram is not None else det_vram
    ram_gb = args.ram if args.ram is not None else det_ram

    if vram_gb is None or ram_gb is None:
        missing = []
        if vram_gb is None:
            missing.append("VRAM (no NVIDIA GPU / nvidia-smi found?)")
        if ram_gb is None:
            missing.append("RAM (could not read /proc/meminfo?)")
        print("Could not auto-detect: " + "; ".join(missing), file=sys.stderr)
        print("Re-run with --vram and --ram, e.g. --vram 12 --ram 48", file=sys.stderr)
        sys.exit(1)

    results = evaluate(vram_gb, ram_gb, args.format)

    if args.json:
        json.dump({
            "vram_gb": vram_gb, "ram_gb": ram_gb, "gpu": gpu_name,
            "estimate": True, "results": results,
        }, sys.stdout, indent=2)
        print()
        return

    print_table(results, vram_gb, ram_gb, gpu_name)

    # quick summary
    fits_gpu = sum(1 for r in results if r["status"] == "gpu")
    fits_off = sum(1 for r in results if r["status"] == "offload")
    no = sum(1 for r in results if r["status"] == "no")
    print()
    print(f"Summary: {fits_gpu} fit on GPU alone · {fits_off} need GPU+RAM offload · "
          f"{no} do not fit")


if __name__ == "__main__":
    main()