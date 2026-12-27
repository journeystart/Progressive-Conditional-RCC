"""
Real `.prc2` / `.bin` Progressive Benchmark Evaluator & BD-Rate Plotter
======================================================================
Evaluates `FullSanaProgressiveCodec` checkpoints (using EMA weights by default) strictly
from real files written to and re-read from disk:
  - In `prc2` mode: writes ONE `all.prc2` file per image, slices `prefix1..prefixK.bin`,
    verifies 0-ULP latent replay, and evaluates ALL K progressive prefixes (1-step & 4-step ODE).
  - In `e8_uq` / `sq_baseline` mode: evaluates standard `.bin` streams across `--mults`.
  - Computes BD-Rate (%) vs Official DiT-IC (CVPR 2026) and NeFIC (ECCV 2026) on Kodak,
    plus channel fidelity diagnostics (noise_power, residual_corr, signal_gain) & R-D-P curves.
"""

import os
import gc
import csv
import math
import glob
import json
import time
import argparse
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity
import pyiqa

from prc2_codec.model_full import FullSanaProgressiveCodec
from prc2_codec.losses_gan import PatchFIDMetric, update_mentzer_patch_fid

# Official DiT-IC (CVPR 2026) Kodak benchmark curve
OFFICIAL_DIT_IC_KODAK = {
    "bpp":     [0.0156, 0.0287, 0.0446, 0.0611, 0.0802, 0.1022, 0.1353],
    "psnr":    [21.24,  22.32,  23.22,  24.00,  24.66,  25.31,  25.99],
    "ms_ssim": [0.703,  0.773,  0.818,  0.846,  0.867,  0.884,  0.905],
    "lpips":   [0.191,  0.155,  0.124,  0.105,  0.094,  0.083,  0.072],
    "dists":   [0.102,  0.086,  0.075,  0.067,  0.059,  0.054,  0.051],
}

# Official NeFIC (ECCV 2026, CogVideoX-5B) ultra-low-bitrate Kodak reference points
OFFICIAL_NEFIC_KODAK = {
    "bpp":   [0.0052, 0.0136, 0.0212, 0.0367],
    "lpips": [0.2665, 0.1733, 0.1400, 0.1057],
}


def compute_bd_rate(
    anchor_bpp: List[float],
    anchor_q: List[float],
    test_bpp: List[float],
    test_q: List[float],
    lower_is_better: bool = False,
) -> float:
    """Standard Bjontegaard Delta Rate (%) over overlapping quality range (negative = bitrate savings)."""
    if len(anchor_bpp) < 2 or len(test_bpp) < 2:
        return float("nan")
    a_q = -np.asarray(anchor_q, dtype=np.float64) if lower_is_better else np.asarray(anchor_q, dtype=np.float64)
    t_q = -np.asarray(test_q, dtype=np.float64) if lower_is_better else np.asarray(test_q, dtype=np.float64)
    a_lr = np.log(np.asarray(anchor_bpp, dtype=np.float64))
    t_lr = np.log(np.asarray(test_bpp, dtype=np.float64))

    idx_a, idx_t = np.argsort(a_q), np.argsort(t_q)
    a_q, a_lr = a_q[idx_a], a_lr[idx_a]
    t_q, t_lr = t_q[idx_t], t_lr[idx_t]

    q_min = max(a_q.min(), t_q.min())
    q_max = min(a_q.max(), t_q.max())
    if q_max <= q_min + 1e-6:
        return float("nan")

    pa = np.polyfit(a_q, a_lr, min(3, len(a_q) - 1))
    pt = np.polyfit(t_q, t_lr, min(3, len(t_q) - 1))
    ia, it = np.polyint(pa), np.polyint(pt)
    avg_diff = ((np.polyval(it, q_max) - np.polyval(it, q_min)) - (np.polyval(ia, q_max) - np.polyval(ia, q_min))) / (q_max - q_min)
    return float((math.exp(avg_diff) - 1.0) * 100.0)


@torch.no_grad()
def evaluate_dataset_progressive(
    model: FullSanaProgressiveCodec,
    image_files: List[str],
    out_bin_dir: str,
    rate_scale_mult: float = 1.0,
    ode_steps: int = 1,
    seed: int = 2026,
    save_img_dir: str = "",
    stages_to_decode: Optional[List[int]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluates ALL progressive prefixes R1..RK (for `mode="prc2"`) or single point (for `e8_uq`/`sq_baseline`)
    on `image_files`. Returns dict keyed by stage tag (e.g., {"R1": {...}, ..., "R4": {...}}).
    """
    model.eval()
    model.update_entropy_tables()
    os.makedirs(out_bin_dir, exist_ok=True)
    if save_img_dir:
        os.makedirs(save_img_dir, exist_ok=True)
        to_pil = transforms.ToPILImage()
    device = next(model.parameters()).device

    psnr_m = pyiqa.create_metric("psnr", device="cpu")
    msssim_m = pyiqa.create_metric("ms_ssim", device="cpu")
    dists_m = pyiqa.create_metric("dists").to(device)
    lpips_m = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

    if model.mode == "prc2":
        st_list = stages_to_decode or list(range(1, len(model.fracs) + 1))
        tags = [f"R{k}" for k in st_list]
    else:
        st_list = [1]
        tags = [model.mode]

    buckets = {
        tag: {
            "bpp": [], "hyper_B": [], "psnr": [], "ms_ssim": [], "lpips": [], "dists": [],
            "noise_power": [], "residual_corr": [], "signal_gain": [], "ms": [],
            "fid_m": PatchFIDMetric().cpu(),
        }
        for tag in tags
    }

    for idx, fp in enumerate(image_files):
        fname = os.path.splitext(os.path.basename(fp))[0]
        im = tf(Image.open(fp).convert("RGB")).unsqueeze(0).to(device)
        H, W = im.shape[2:]
        pad_h = (math.ceil(H / 128) * 128) - H
        pad_w = (math.ceil(W / 128) * 128) - W
        im_p = F.pad(im, (0, pad_w, 0, pad_h), mode="reflect")
        gt_01 = (im * 0.5 + 0.5).clamp(0.0, 1.0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if model.mode == "prc2":
            stage_res = model.compress_and_decompress_prc2_prefixes(
                im_p,
                out_dir=out_bin_dir,
                stem=fname,
                shared_seed=seed + idx,
                rate_scale_mult=rate_scale_mult,
                ode_steps=ode_steps,
                stages_to_decode=st_list,
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(stage_res))
            for item in stage_res:
                tag = f"R{item['stage']}"
                b = buckets[tag]
                rec_01 = (item["rec_img"][:, :, :H, :W] * 0.5 + 0.5).clamp(0.0, 1.0)
                if save_img_dir:
                    to_pil(rec_01[0].cpu()).save(os.path.join(save_img_dir, f"{fname}_{tag}.png"))
                update_mentzer_patch_fid(gt_01.cpu(), rec_01.cpu(), fid_metric=b["fid_m"])
                b["bpp"].append(item["total_bits"] / float(H * W))
                b["hyper_B"].append(item["hyper_bytes"])
                b["psnr"].append(psnr_m(rec_01.cpu(), gt_01.cpu()).item())
                b["ms_ssim"].append(msssim_m(rec_01.cpu(), gt_01.cpu()).item())
                b["lpips"].append(lpips_m(rec_01, gt_01).item())
                b["dists"].append(dists_m(rec_01, gt_01).item())
                b["noise_power"].append(item["noise_power"])
                b["residual_corr"].append(item["residual_corr"])
                b["signal_gain"].append(item["signal_gain"])
                b["ms"].append(dt_ms)
        else:
            bin_p = os.path.join(out_bin_dir, f"{fname}.bin")
            rec_p, tot_bits = model.compress_and_decompress_real_bin(
                im_p, bin_p, shared_seed=seed + idx, rate_scale_mult=rate_scale_mult, ode_steps=ode_steps
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            tag = model.mode
            b = buckets[tag]
            rec_01 = (rec_p[:, :, :H, :W] * 0.5 + 0.5).clamp(0.0, 1.0)
            if save_img_dir:
                to_pil(rec_01[0].cpu()).save(os.path.join(save_img_dir, f"{fname}.png"))
            update_mentzer_patch_fid(gt_01.cpu(), rec_01.cpu(), fid_metric=b["fid_m"])
            b["bpp"].append(tot_bits / float(H * W))
            b["hyper_B"].append(0.0)
            b["psnr"].append(psnr_m(rec_01.cpu(), gt_01.cpu()).item())
            b["ms_ssim"].append(msssim_m(rec_01.cpu(), gt_01.cpu()).item())
            b["lpips"].append(lpips_m(rec_01, gt_01).item())
            b["dists"].append(dists_m(rec_01, gt_01).item())
            b["noise_power"].append(1.0)
            b["residual_corr"].append(0.0)
            b["signal_gain"].append(1.0)
            b["ms"].append(dt_ms)

    summary = {}
    for tag, b in buckets.items():
        try:
            fid_val = float(b["fid_m"].compute().item())
        except Exception:
            fid_val = float("nan")
        summary[tag] = {
            "bpp": round(float(np.mean(b["bpp"])), 5),
            "hyper_B": round(float(np.mean(b["hyper_B"])), 1),
            "psnr": round(float(np.mean(b["psnr"])), 3),
            "ms_ssim": round(float(np.mean(b["ms_ssim"])), 4),
            "lpips": round(float(np.mean(b["lpips"])), 4),
            "dists": round(float(np.mean(b["dists"])), 4),
            "fid": round(fid_val, 2) if math.isfinite(fid_val) else float("nan"),
            "noise_power": round(float(np.mean(b["noise_power"])), 4),
            "residual_corr": round(float(np.mean(b["residual_corr"])), 4),
            "signal_gain": round(float(np.mean(b["signal_gain"])), 4),
            "avg_ms": round(float(np.mean(b["ms"])), 1),
        }

    del psnr_m, msssim_m, dists_m, lpips_m, buckets
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def save_rdp_plot(curves: Dict[str, List[Dict]], out_png: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), dpi=160)
    metrics = [
        ("psnr", "PSNR (dB) ↑", axes[0, 0]),
        ("ms_ssim", "MS-SSIM ↑", axes[0, 1]),
        ("lpips", "LPIPS (Alex) ↓", axes[1, 0]),
        ("dists", "DISTS ↓", axes[1, 1]),
    ]
    colors = ["#d95f02", "#e7298a", "#1b9e77", "#7570b3"]
    for m_key, m_title, ax in metrics:
        ax.plot(
            OFFICIAL_DIT_IC_KODAK["bpp"],
            OFFICIAL_DIT_IC_KODAK[m_key],
            "k--o",
            lw=2.0,
            label="Official DiT-IC (CVPR 2026)",
        )
        if m_key == "lpips":
            ax.plot(
                OFFICIAL_NEFIC_KODAK["bpp"],
                OFFICIAL_NEFIC_KODAK["lpips"],
                "b:d",
                lw=1.8,
                ms=5.5,
                label="Official NeFIC (ECCV 2026, 5B Video)",
            )
        for ci, (label, pts) in enumerate(curves.items()):
            pts_s = sorted(pts, key=lambda d: d["bpp"])
            ax.plot(
                [p["bpp"] for p in pts_s],
                [p[m_key] for p in pts_s],
                "-^",
                color=colors[ci % len(colors)],
                lw=2.3,
                ms=6.5,
                label=label,
            )
        ax.set_xlabel("Bitrate (BPP, real .prc2 / .bin)")
        ax.set_ylabel(m_title)
        ax.set_title(f"Kodak Benchmark: {m_title}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sana_dir", type=str, required=True)
    parser.add_argument("--ckpts", type=str, nargs="+", required=True)
    parser.add_argument("--test_dir", type=str, default="datasets/kodak")
    parser.add_argument("--out_dir", type=str, default="eval_outputs")
    parser.add_argument("--mults", type=float, nargs="+", default=[1.0])
    parser.add_argument("--ode_steps", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--use_ema", type=int, default=1)
    parser.add_argument("--save_imgs", type=int, default=0)
    parser.add_argument("--max_images", type=int, default=0, help="0 = evaluate all images in test_dir")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    test_files = sorted(glob.glob(os.path.join(args.test_dir, "*.png")))
    if args.max_images > 0:
        test_files = test_files[: args.max_images]
    assert len(test_files) > 0, f"No .png images found in {args.test_dir}"

    curves_by_ode = {f"PRC2 ({k}-step Flow ODE)": [] for k in args.ode_steps}
    csv_rows = []

    for ckpt_idx, ckpt_path in enumerate(args.ckpts):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("args", {})
        mode = cfg.get("mode", "prc2")
        model = FullSanaProgressiveCodec(
            sana_model_dir=args.sana_dir,
            mode=mode,
            lora_rank_dit=cfg.get("lora_dit", 128),
            lora_rank_vae=cfg.get("lora_vae", 64),
            hyper_ch=cfg.get("hyper_ch", 96),
            ctx_ch=cfg.get("ctx_ch", 96),
            coset_hidden=cfg.get("coset_hidden", 128),
            cond_d_model=cfg.get("cond_d_model", 512),
            grad_checkpointing=False,
            r_cap=cfg.get("r_cap", 5.5),
            margin=cfg.get("margin", 5.5),
            max_bits=cfg.get("max_bits", 11),
            device="cuda",
        )
        model.load_trainable_state_dict(ckpt["model"])
        if args.use_ema and "ema" in ckpt:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in ckpt["ema"]:
                        p.data.copy_(ckpt["ema"][n].to(device=p.device, dtype=p.dtype))

        for k_ode in args.ode_steps:
            label = f"PRC2 ({k_ode}-step Flow ODE)"
            for mult in args.mults:
                bin_sub = os.path.join(args.out_dir, f"bins_c{ckpt_idx}_ode{k_ode}_m{mult}")
                img_sub = os.path.join(args.out_dir, f"imgs_c{ckpt_idx}_ode{k_ode}_m{mult}") if args.save_imgs else ""
                stage_map = evaluate_dataset_progressive(
                    model, test_files, bin_sub, rate_scale_mult=mult, ode_steps=k_ode, save_img_dir=img_sub
                )
                for st_tag, res in stage_map.items():
                    rec = {"ckpt": os.path.basename(ckpt_path), "mode": mode, "ode_steps": k_ode, "mult": mult, "stage": st_tag, **res}
                    curves_by_ode[label].append(rec)
                    csv_rows.append(rec)
                    print(f"[ODE={k_ode} | mult={mult:.2f} | {st_tag:4s} | {rec['ckpt']}] {res}", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    bd_summary = {}
    for label, pts in curves_by_ode.items():
        if len(pts) >= 2:
            b = [p["bpp"] for p in pts]
            bd_summary[label] = {
                "bd_rate_psnr_pct": round(compute_bd_rate(OFFICIAL_DIT_IC_KODAK["bpp"], OFFICIAL_DIT_IC_KODAK["psnr"], b, [p["psnr"] for p in pts], False), 2),
                "bd_rate_lpips_pct": round(compute_bd_rate(OFFICIAL_DIT_IC_KODAK["bpp"], OFFICIAL_DIT_IC_KODAK["lpips"], b, [p["lpips"] for p in pts], True), 2),
                "bd_rate_dists_pct": round(compute_bd_rate(OFFICIAL_DIT_IC_KODAK["bpp"], OFFICIAL_DIT_IC_KODAK["dists"], b, [p["dists"] for p in pts], True), 2),
            }
            print(f"\n>>> BD-Rate vs Official DiT-IC [{label}]: {bd_summary[label]}", flush=True)

    with open(os.path.join(args.out_dir, "benchmark_results.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    with open(os.path.join(args.out_dir, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "curves": curves_by_ode,
                "bd_rate_vs_official_dit_ic": bd_summary,
                "official_dit_ic": OFFICIAL_DIT_IC_KODAK,
                "official_nefic": OFFICIAL_NEFIC_KODAK,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    save_rdp_plot(curves_by_ode, os.path.join(args.out_dir, "kodak_rdp_benchmark.png"))
    print(f"\nSaved benchmark JSON, CSV, and R-D-P curves to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
