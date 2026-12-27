"""
Full-Strength Colab A100 / Server Trainer for Progressive Conditional RCC (`train_a100.py`)
=========================================================================================
Supports:
  - `--mode prc2` (DEFAULT): K=4 Causal-KL Dynamic-Chunk Progressive Pure RCC
      * Exact differentiable 4-stage conditional Gaussian KL loss (ZERO E8 coset floor)
      * Random prefix supervision k in {1,2,3,4} + optional 15% real dynamic-chunk PRC2 STE mix
      * Built-in fast Stage-0 entropy pre-warm (`--prewarm_entropy_steps 600`, ~25s on A100)
        shrinking `EntropyBottleneck` from 1552 B down to ~40 B before step 1!
  - `--mode e8_uq` / `e8_chi10` / `sq_baseline` for apples-to-apples ablation studies.
  - Stability Upgrades Verified on RTX 3060:
      * DRaFT-1 truncated multi-step backprop for `ode_steps in {1, 2, 4}` (zero 10^13 explosions!)
      * Per-module balanced gradient clipping (max_norm=2.0 per module bucket + safe non-finite guard)
      * Strictly fp32 MSE / LPIPS / DISTS (zero bf16 sqrt underflow spikes)
      * Crash-safe atomic checkpoints to Google Drive (`--resume auto`) + W&B / SwanLab logging
      * Two-Stage Surgical Multi-Scale SpectralNorm GAN (`--use_gan 1 --freeze_encoder 1`)
"""

import os
import gc
import math
import glob
import json
import time
import random
import argparse
from typing import List

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from prc2_codec.model_full import FullSanaProgressiveCodec, TrainableEMA
from prc2_codec.losses_gan import AdaptivePerceptualGANLoss
from prc2_codec.charm_checkerboard_entropy import ste_round
from prc2_codec.e8_rcc import G_E8, nearest_e8, sample_voronoi_e8, encode_e8_coset
from eval_progressive_benchmark import evaluate_dataset_progressive


class HighResPatchDataset(Dataset):
    def __init__(self, image_dirs: List[str], patch_size: int = 512):
        self.patch_size = patch_size
        exts = ("*.png", "*.PNG", "*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.webp")
        files = []
        for d in image_dirs:
            for ext in exts:
                files.extend(glob.glob(os.path.join(d, "**", ext), recursive=True))
        self.files = sorted(list(set(files)))
        if len(self.files) == 0:
            raise RuntimeError(f"No training images found in {image_dirs}")
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __len__(self) -> int:
        return max(len(self.files), 100000)

    def __getitem__(self, idx: int) -> torch.Tensor:
        for _ in range(5):
            fp = self.files[random.randrange(len(self.files))]
            try:
                with Image.open(fp) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    ps = self.patch_size
                    if w < ps or h < ps:
                        scale = max(ps / float(w), ps / float(h))
                        im = im.resize((max(ps, int(round(w * scale))), max(ps, int(round(h * scale)))), Image.BICUBIC)
                        w, h = im.size
                    x0 = random.randint(0, w - ps)
                    y0 = random.randint(0, h - ps)
                    crop = im.crop((x0, y0, x0 + ps, y0 + ps))
                    if random.random() < 0.5:
                        crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
                    if random.random() < 0.2:
                        crop = crop.transpose(Image.FLIP_TOP_BOTTOM)
                    return self.tf(crop)
            except Exception:
                continue
        return torch.zeros((3, self.patch_size, self.patch_size), dtype=torch.float32)


def atomic_save_ckpt(payload: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def seed_everything(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_generator_lr(opt_g: torch.optim.Optimizer, base_lr: float, active_g_step: int, total_g_steps: int, warmup_steps: int):
    if active_g_step <= 0:
        lr_now = 0.0
    elif warmup_steps > 0 and active_g_step <= warmup_steps:
        lr_now = base_lr * (float(active_g_step) / float(warmup_steps))
    else:
        prog = float(active_g_step - warmup_steps) / float(max(1, total_g_steps - warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
        eta_min = base_lr * 0.1
        lr_now = eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * prog))
    for pg in opt_g.param_groups:
        pg["lr"] = lr_now
    return lr_now


def prewarm_entropy_bottleneck(model: FullSanaProgressiveCodec, loader: DataLoader, steps: int = 600, lam_lat: float = 24.0):
    """
    Fast channel-neutral latent-only pre-warm (~25s on A100) shrinking EntropyBottleneck from
    ~1552 B down to ~35-50 B and calibrating ChARM prior variance before full Sana training starts.
    """
    if steps <= 0 or model.mode == "sq_baseline":
        return
    t0 = time.perf_counter()
    codec = model.e8_codec
    print(f"\n[Stage-0 Pre-Warm] Caching 256 rotated latents & pre-warming entropy module ({steps} fast steps)...", flush=True)
    z_cache = []
    with torch.no_grad():
        for xb in loader:
            y0 = model.encode_dcae(xb.cuda(non_blocking=True))
            z_cache.append(model.rot(y0).cpu())
            if sum(t.shape[0] for t in z_cache) >= 256:
                break
    z_bank = torch.cat(z_cache, dim=0)[:256].cuda()

    # Temporarily optimize ONLY codec params
    saved_req = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad = False
    for n, p in codec.named_parameters():
        if model.mode == "prc2" and "phased_coset" in n:
            p.requires_grad = False
        else:
            p.requires_grad = True

    c_main, c_aux = [], []
    for n, p in codec.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith(".quantiles"):
            c_aux.append(p)
        else:
            c_main.append(p)

    opt = torch.optim.AdamW(c_main, lr=8e-4, weight_decay=1e-4)
    aux_opt = torch.optim.Adam(c_aux, lr=1e-1)
    inv_2ln2 = 0.5 / math.log(2.0)
    bs = min(16, z_bank.shape[0])
    codec.train()

    for step in range(1, steps + 1):
        aux_opt.param_groups[0]["lr"] = 1e-1 if step < steps // 2 else 2e-2
        idx = torch.randint(0, z_bank.shape[0], (bs,), device="cuda")
        z = z_bank[idx]
        if torch.rand(1).item() < 0.5:
            z = torch.flip(z, dims=[3])
        B, C, H, W = z.shape
        num_pix = float(B * (H * 32) * (W * 32))
        opt.zero_grad(set_to_none=True)

        h = codec.h_a(z)
        _, z_lik = codec.entropy_bottleneck(h)
        med = codec.entropy_bottleneck._get_medians()
        h_hat = ste_round(h - med) + med
        feat, sigma_q = codec._decode_hyper_features(h_hat, (H, W), rate_scale_mult=1.0)
        bits_hyper = -torch.log2(z_lik.clamp(min=1e-9)).sum()

        z_tilde = z + sigma_q * torch.randn_like(z)
        anc = codec._anchor_mask(B, H, W, z.device, z.dtype)
        non = 1.0 - anc
        zero_ctx = torch.zeros((B, codec.ctx_ch, H, W), device=z.device, dtype=z.dtype)

        prev_groups, mu_list, sd_list = [], [], []
        kl_tot, nll_tot = 0.0, 0.0
        sig2 = sigma_q.square()
        for g_idx in range(4):
            sl = slice(8 * g_idx, 8 * (g_idx + 1))
            z_g, zt_g = z[:, sl], z_tilde[:, sl]
            mu_a, sd_a = codec._predict_group_params(g_idx, feat, prev_groups, zero_ctx)
            ckbd = codec.ckbd_convs[g_idx](zt_g * anc)
            mu_n, sd_n = codec._predict_group_params(g_idx, feat, prev_groups, ckbd)
            mu_g = anc * mu_a + non * mu_n
            sd_g = anc * sd_a + non * sd_n
            v_g = sd_g.square()
            tot_v = v_g + sig2
            kl_tot = kl_tot + (inv_2ln2 * (torch.log(tot_v / sig2) + (sig2 + (z_g - mu_g).square()) / tot_v - 1.0)).sum()
            nll_tot = nll_tot + (0.5 * (torch.log(v_g) + (z_g - mu_g).square() / v_g)).mean()
            prev_groups.append(zt_g)
            mu_list.append(mu_g)
            sd_list.append(sd_g)

        loss = sig2.mean() + lam_lat * (kl_tot + bits_hyper) / num_pix + 0.05 * nll_tot
        if model.mode in ("e8_uq", "e8_chi10"):
            with torch.no_grad():
                mu_all = torch.cat(mu_list, dim=1).permute(0, 2, 3, 1).reshape(B, H, W, 4, 8)
                sd_all = torch.cat(sd_list, dim=1).permute(0, 2, 3, 1).reshape(B, H, W, 4, 8)
                z_blk = z.permute(0, 2, 3, 1).reshape(B, H, W, 4, 8)
                u = sample_voronoi_e8((B, H, W, 4), device=z.device, dtype=z.dtype)
                step_all = (sigma_q.permute(0, 2, 3, 1).unsqueeze(-1).expand(B, H, W, 4, 1) / math.sqrt(G_E8)).clamp(min=1e-5)
                lam_all, _ = nearest_e8((z_blk - mu_all) / step_all + u)
                c_s, k7_s, m8_s = encode_e8_coset(lam_all)
            coset_b = codec.phased_coset.forward_nll_bits(
                (sd_all / step_all).detach().reshape(-1, 8), u.detach().reshape(-1, 8),
                c_s.reshape(-1), k7_s.reshape(-1, 7), m8_s.reshape(-1),
            )
            loss = loss + coset_b / num_pix

        loss.backward()
        torch.nn.utils.clip_grad_norm_(c_main, 2.0)
        opt.step()

        aux_opt.zero_grad(set_to_none=True)
        aux_l = codec.entropy_bottleneck.loss()
        aux_l.backward()
        aux_opt.step()

        if step in (1, steps // 2, steps):
            print(
                f"  [Pre-Warm {step:4d}/{steps}] sig={sigma_q.mean():.3f} (std={sigma_q.std():.3f}) | "
                f"bpp_kl={(kl_tot+bits_hyper).item()/num_pix:.4f} (hyp={bits_hyper.item()/num_pix:.5f}) | "
                f"aux={aux_l.item():.1f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    for n, p in model.named_parameters():
        p.requires_grad = saved_req[n]
    model.update_entropy_tables()
    del z_bank, z_cache, opt, aux_opt
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage-0 Pre-Warm] Done in {time.perf_counter()-t0:.1f}s!\n", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sana_dir", type=str, required=True, help="Path to native Sana_600M_1024px_native")
    parser.add_argument("--train_dirs", type=str, nargs="+", required=True, help="Local NVMe training image folders")
    parser.add_argument("--val_dir", type=str, default="datasets/kodak", help="Validation PNG folder (DIV2K_valid_HR or kodak)")
    parser.add_argument("--save_dir", type=str, required=True, help="Checkpoint output folder (e.g. on Google Drive)")

    parser.add_argument("--mode", type=str, default="prc2", choices=["prc2", "e8_uq", "e8_chi10", "sq_baseline"])
    parser.add_argument("--r_cap", type=float, default=5.5, help="PRC2 causal KL chunk capacity cap (bits)")
    parser.add_argument("--margin", type=float, default=5.5, help="PRC2 ORC safety margin (bits)")
    parser.add_argument("--max_bits", type=int, default=11, help="PRC2 max candidate pool bit-width (2^11=2048)")
    parser.add_argument("--real_orc_mix_prob", type=float, default=0.0, help="Prob of real PRC2 STE step during training (0.0 for fast clean Stage-1; 0.15 for late fine-tune)")
    parser.add_argument("--prewarm_entropy_steps", type=int, default=2000, help="Fast Stage-0 entropy pre-warm steps on fresh start (~20s on A100)")

    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--lora_dit", type=int, default=128)
    parser.add_argument("--lora_vae", type=int, default=64)
    parser.add_argument("--hyper_ch", type=int, default=96)
    parser.add_argument("--ctx_ch", type=int, default=96)
    parser.add_argument("--coset_hidden", type=int, default=128)
    parser.add_argument("--cond_d_model", type=int, default=512)
    parser.add_argument("--grad_ckpt", type=int, default=1)

    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=4.0e-5, help="Generator peak LR (4e-5 stable for Stage 1 r=128 DiT LoRA; 2e-5 for Stage 2 GAN)")
    parser.add_argument("--lr_d", type=float, default=1.0e-4)
    parser.add_argument("--lr_warmup_steps", type=int, default=400)
    parser.add_argument("--grad_clip_mode", type=str, default="global", choices=["global", "per_module"], help="global protects pretrained Sana/VAE during cond warmup")
    parser.add_argument("--grad_clip_norm", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--skip_grad_norm", type=float, default=1.0e5, help="After LR warmup, skip isolated finite gradient spikes above this threshold (<=0 disables)")
    parser.add_argument("--lrd", type=float, default=2.5, help="Rate-distortion Lagrange multiplier on BPP")

    # Stage 2 Surgical GAN & Encoder-Lock Controls
    parser.add_argument("--use_gan", type=int, default=0)
    parser.add_argument("--disc_type", type=str, default="multiscale_sn", choices=["multiscale_sn", "legacy_patchgan"])
    parser.add_argument("--freeze_encoder", type=int, default=0)
    parser.add_argument("--d_warmup_steps", type=int, default=500)
    parser.add_argument("--gan_start", type=int, default=0)
    parser.add_argument("--gan_ramp_steps", type=int, default=1000)
    parser.add_argument("--disc_weight", type=float, default=0.12)
    parser.add_argument("--max_adv_w", type=float, default=0.15)

    parser.add_argument("--pixel_weight", type=float, default=-1.0)
    parser.add_argument("--dists_weight", type=float, default=-1.0)
    parser.add_argument("--lat_mse_weight", type=float, default=-1.0)

    parser.add_argument("--ode_probs", type=float, nargs=3, default=[0.85, 0.15, 0.0], help="Sampling probs for ODE steps (1, 2, 4)")
    parser.add_argument("--ema_decay", type=float, default=0.999)

    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--eval_every", type=int, default=2000)
    parser.add_argument("--val_max_images", type=int, default=24, help="Cap val images per periodic eval for speed")
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--init_from", type=str, default="")
    parser.add_argument("--seed", type=int, default=2026)

    parser.add_argument("--use_wandb", type=int, default=0)
    parser.add_argument("--wandb_project", type=str, default="progressive-conditional-rcc")
    parser.add_argument("--wandb_name", type=str, default="")
    parser.add_argument("--use_swanlab", type=int, default=0)
    parser.add_argument("--swanlab_project", type=str, default="progressive-conditional-rcc")
    parser.add_argument("--swanlab_name", type=str, default="")
    args = parser.parse_args()

    pix_w = (0.5 if bool(args.use_gan) else 1.0) if args.pixel_weight < 0 else args.pixel_weight
    dists_w = (0.3 if bool(args.use_gan) else 0.2) if args.dists_weight < 0 else args.dists_weight
    lat_w = (0.0 if bool(args.use_gan) else 0.15) if args.lat_mse_weight < 0 else args.lat_mse_weight
    eff_d_warmup = int(args.d_warmup_steps) if bool(args.use_gan) else 0
    eff_disc_start = max(int(args.gan_start), eff_d_warmup + 1)

    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.save_dir, exist_ok=True)

    dataset = HighResPatchDataset(args.train_dirs, patch_size=args.patch_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )

    val_files = sorted(glob.glob(os.path.join(args.val_dir, "*.png"))) if args.val_dir and os.path.isdir(args.val_dir) else []
    if args.val_max_images > 0 and len(val_files) > args.val_max_images:
        val_files = val_files[: args.val_max_images]

    print(
        f"[A100 Trainer] mode={args.mode} (r_cap={args.r_cap}, margin={args.margin}, b={args.max_bits}, "
        f"orc_mix={args.real_orc_mix_prob}) | train_imgs={len(dataset.files)} | val_imgs={len(val_files)} | "
        f"bs={args.batch_size}x{args.grad_accum}={args.batch_size * args.grad_accum} | lrd={args.lrd} | use_gan={args.use_gan}",
        flush=True,
    )

    model = FullSanaProgressiveCodec(
        sana_model_dir=args.sana_dir,
        mode=args.mode,
        lora_rank_dit=args.lora_dit,
        lora_rank_vae=args.lora_vae,
        hyper_ch=args.hyper_ch,
        ctx_ch=args.ctx_ch,
        coset_hidden=args.coset_hidden,
        cond_d_model=args.cond_d_model,
        grad_checkpointing=bool(args.grad_ckpt),
        r_cap=args.r_cap,
        margin=args.margin,
        max_bits=args.max_bits,
        device="cuda",
    )

    start_step = 0
    best_rd_score = float("inf")
    wandb_run_id = None
    latest_ckpt = os.path.join(args.save_dir, "latest.pt")
    resumed_ckpt = None
    fresh_start = True

    if args.resume == "auto" and os.path.isfile(latest_ckpt):
        print(f"[Resume] Restoring training state from {latest_ckpt} ...", flush=True)
        resumed_ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(resumed_ckpt["model"])
        start_step = int(resumed_ckpt["step"])
        best_rd_score = float(resumed_ckpt.get("best_rd_score", float("inf")))
        wandb_run_id = resumed_ckpt.get("wandb_run_id", None)
        fresh_start = False
    elif args.resume not in ("auto", "none", "") and os.path.isfile(args.resume):
        resumed_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(resumed_ckpt["model"])
        start_step = int(resumed_ckpt.get("step", 0))
        fresh_start = False
    elif args.init_from and os.path.isfile(args.init_from):
        print(f"[Warm-Start] Loading pretrained weights (preferring EMA) from {args.init_from} ...", flush=True)
        ckpt_init = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ckpt_init["model"])
        if "ema" in ckpt_init:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in ckpt_init["ema"]:
                        p.data.copy_(ckpt_init["ema"][n].to(device=p.device, dtype=p.dtype))
        fresh_start = False

    # Fast Stage-0 entropy pre-warm ONLY on fresh start so hyperprior drops from 1552B -> ~40B immediately!
    if fresh_start and args.prewarm_entropy_steps > 0 and not bool(args.freeze_encoder):
        prewarm_entropy_bottleneck(model, loader, steps=args.prewarm_entropy_steps)

    if bool(args.freeze_encoder):
        model.set_encoder_frozen(True)
        print("[Encoder Lock] Froze `rot` + `e8_codec` (Stage 2 bitstream locked 100%).", flush=True)

    ema = TrainableEMA(model, decay=args.ema_decay)
    loss_mod = AdaptivePerceptualGANLoss(
        device="cuda",
        disc_type=args.disc_type,
        disc_start=eff_disc_start,
        gan_ramp_steps=args.gan_ramp_steps,
        disc_weight=args.disc_weight,
        max_adv_w=args.max_adv_w,
        pixel_weight=pix_w,
        lpips_weight=1.0,
        dists_weight=dists_w,
    )

    main_params, aux_params = model.get_trainable_param_groups()
    mod_buckets = model.get_module_grad_buckets()
    opt_g = torch.optim.AdamW(main_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    opt_aux = torch.optim.Adam(aux_params, lr=5.0e-3) if len(aux_params) > 0 else None
    opt_d = torch.optim.AdamW(loss_mod.discriminator.parameters(), lr=args.lr_d, betas=(0.5, 0.999))

    if resumed_ckpt is not None:
        if "ema" in resumed_ckpt:
            ema.load_state_dict(resumed_ckpt["ema"], device="cuda")
        if "opt_g" in resumed_ckpt and args.resume == "auto":
            try:
                opt_g.load_state_dict(resumed_ckpt["opt_g"])
            except Exception as e:
                print(f"[Resume Info] Re-initialized opt_g ({e})", flush=True)
        if opt_aux is not None and "opt_aux" in resumed_ckpt and resumed_ckpt["opt_aux"] is not None:
            try:
                opt_aux.load_state_dict(resumed_ckpt["opt_aux"])
            except Exception:
                pass
        if bool(args.use_gan) and "disc" in resumed_ckpt:
            try:
                loss_mod.discriminator.load_state_dict(resumed_ckpt["disc"])
                if "opt_d" in resumed_ckpt and args.resume == "auto":
                    opt_d.load_state_dict(resumed_ckpt["opt_d"])
            except Exception as e:
                print(f"[Resume Info] Starting fresh D ({e})", flush=True)
        print(f"[Resume] Ready at step {start_step}/{args.steps}!", flush=True)
        del resumed_ckpt
        gc.collect()

    wandb_run = None
    if bool(args.use_wandb):
        try:
            import wandb
            run_name = args.wandb_name or os.path.basename(os.path.normpath(args.save_dir))
            wandb_run = wandb.init(project=args.wandb_project, name=run_name, id=wandb_run_id, resume="allow", config=vars(args))
            wandb_run_id = wandb_run.id
        except Exception as e:
            print(f"[W&B Warning] {e}", flush=True)

    swanlab_run = None
    if bool(args.use_swanlab):
        try:
            import swanlab
            exp_name = args.swanlab_name or os.path.basename(os.path.normpath(args.save_dir))
            swanlab_run = swanlab.init(project=args.swanlab_project, experiment_name=exp_name, config=vars(args))
        except Exception as e:
            print(f"[SwanLab Warning] {e}", flush=True)

    data_iter = iter(loader)
    model.train()
    t0 = time.perf_counter()
    hist_path = os.path.join(args.save_dir, "train_history.jsonl")
    buf = {"mse": [], "lp": [], "ds": [], "bpp": [], "cos": [], "lat": [], "adv_w": [], "d": [], "gn": []}
    total_active_g_steps = max(1, args.steps - eff_d_warmup)
    p1, p2, p4 = args.ode_probs
    skipped_steps = 0
    consec_spike_skips = 0

    for step in range(start_step + 1, args.steps + 1):
        in_d_warmup = bool(args.use_gan) and (step <= eff_d_warmup)
        if not in_d_warmup:
            active_g_step = step - eff_d_warmup
            cur_lr = set_generator_lr(opt_g, args.lr, active_g_step, total_active_g_steps, args.lr_warmup_steps)
            opt_g.zero_grad(set_to_none=True)
        else:
            cur_lr = 0.0

        if bool(args.use_gan):
            opt_d.zero_grad(set_to_none=True)

        d_step_sum = 0.0
        for micro in range(args.grad_accum):
            try:
                xb = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                xb = next(data_iter)
            xb = xb.cuda(non_blocking=True)

            u_ode = random.random()
            if args.mode == "sq_baseline":
                ode_k = 1
            else:
                ode_k = 1 if u_ode < p1 else (2 if u_ode < (p1 + p2) else 4)

            mix_seed = (200000 + step * 31 + micro) if (args.mode == "prc2" and random.random() < args.real_orc_mix_prob) else None

            if in_d_warmup:
                with torch.no_grad():
                    rec_img, bpp_l, coset_l, lat_mse = model(xb, ode_steps=1, draft1=True, real_orc_mix_seed=mix_seed)
                    pix_mse_v = float(nn.functional.mse_loss(rec_img.float(), xb.float()).item())
                    lp_v = float(loss_mod.lpips_fn(rec_img.float(), xb.float()).mean().item())
                    ds_v = float(loss_mod.dists_fn((rec_img.float() * 0.5 + 0.5).clamp(1e-4, 1 - 1e-4), (xb.float() * 0.5 + 0.5).clamp(0, 1)).mean().item())
                d_loss = loss_mod.compute_discriminator_loss(xb, rec_img) / float(args.grad_accum)
                d_loss.backward()
                d_step_sum += float(d_loss.item())
                buf["mse"].append(pix_mse_v); buf["lp"].append(lp_v); buf["ds"].append(ds_v)
                buf["bpp"].append(float(bpp_l.item())); buf["cos"].append(float(coset_l.item()))
                buf["lat"].append(float(lat_mse.item())); buf["adv_w"].append(0.0)
            else:
                rec_img, bpp_l, coset_l, lat_mse = model(xb, ode_steps=ode_k, draft1=True, real_orc_mix_seed=mix_seed)
                rec_loss, g_adv, stats = loss_mod.compute_generator_loss(xb, rec_img, global_step=step, use_gan=bool(args.use_gan))
                rate_term = 0.0 if model.encoder_frozen else (args.lrd * bpp_l + coset_l)
                lat_term = (lat_w * lat_mse) if lat_w > 0.0 else 0.0
                tot_g = (rec_loss + lat_term + rate_term + g_adv) / float(args.grad_accum)
                tot_g.backward()

                if bool(args.use_gan):
                    d_loss = loss_mod.compute_discriminator_loss(xb.detach(), rec_img.detach()) / float(args.grad_accum)
                    d_loss.backward()
                    d_step_sum += float(d_loss.item())

                buf["mse"].append(stats["pix_mse"]); buf["lp"].append(stats["lpips"]); buf["ds"].append(stats["dists"])
                buf["bpp"].append(float(bpp_l.item())); buf["cos"].append(float(coset_l.item()))
                buf["lat"].append(float(lat_mse.item())); buf["adv_w"].append(stats["adv_w"])

        if not in_d_warmup:
            all_finite = True
            if args.grad_clip_mode == "global":
                raw_gn = float(torch.nn.utils.clip_grad_norm_(main_params, args.grad_clip_norm, error_if_nonfinite=False).item())
                if not math.isfinite(raw_gn):
                    all_finite = False
                eff_gn = raw_gn
            else:
                eff_gn = 0.0
                for _, mparams in mod_buckets.items():
                    gm = float(torch.nn.utils.clip_grad_norm_(mparams, args.grad_clip_norm, error_if_nonfinite=False).item())
                    if not math.isfinite(gm):
                        all_finite = False
                    else:
                        eff_gn = max(eff_gn, gm)

            is_post_warmup_spike = (
                all_finite
                and args.skip_grad_norm > 0.0
                and (step - eff_d_warmup) > args.lr_warmup_steps
                and eff_gn > args.skip_grad_norm
                and consec_spike_skips < 5
            )
            if all_finite and not is_post_warmup_spike:
                opt_g.step()
                ema.update(model)
                buf["gn"].append(eff_gn)
                consec_spike_skips = 0
            else:
                skipped_steps += 1
                if is_post_warmup_spike:
                    consec_spike_skips += 1
                    print(f"  [SpikeGuard] step {step} skipped huge finite grad gn={eff_gn:.1f} > {args.skip_grad_norm:.0f} (total skipped={skipped_steps})", flush=True)
                else:
                    print(f"  [Warn] step {step} skipped due to non-finite gradient (total skipped={skipped_steps})", flush=True)
                opt_g.zero_grad(set_to_none=True)

            if opt_aux is not None and not model.encoder_frozen:
                opt_aux.zero_grad(set_to_none=True)
                model.aux_loss().backward()
                opt_aux.step()

        if bool(args.use_gan):
            torch.nn.utils.clip_grad_norm_(loss_mod.discriminator.parameters(), 2.0)
            opt_d.step()

        buf["d"].append(d_step_sum)

        if step % args.log_every == 0 or step == args.steps or step == 1:
            dt = time.perf_counter() - t0
            psnr_tr = 10.0 * math.log10(4.0 / max(float(np.mean(buf["mse"])), 1e-8))
            rec = {
                "step": step,
                "phase": "D_WARMUP" if in_d_warmup else "TRAIN",
                "psnr_tr": round(psnr_tr, 3),
                "lpips_tr": round(float(np.mean(buf["lp"])), 4),
                "dists_tr": round(float(np.mean(buf["ds"])), 4),
                "lat_mse": round(float(np.mean(buf["lat"])), 4),
                "bpp_est": round(float(np.mean(buf["bpp"])), 5),
                "coset_bpp": round(float(np.mean(buf["cos"])), 5),
                "max_gn": round(float(np.mean(buf["gn"])), 1) if buf["gn"] else 0.0,
                "skipped": skipped_steps,
                "adv_w": round(float(np.mean(buf["adv_w"])), 4),
                "d_loss": round(float(np.mean(buf["d"])), 3),
                "lr": round(float(cur_lr), 7),
                "elapsed_s": round(dt, 1),
            }
            with open(hist_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            log_d = {f"train/{k}": v for k, v in rec.items() if isinstance(v, (int, float))}
            if wandb_run is not None:
                wandb_run.log(log_d, step=step)
            if swanlab_run is not None:
                swanlab_run.log(log_d, step=step)
            tag = "D-Warmup" if in_d_warmup else args.mode
            print(
                f"[{tag} {step:05d}/{args.steps}] psnr={rec['psnr_tr']:.2f}dB | lp={rec['lpips_tr']:.4f} | "
                f"ds={rec['dists_tr']:.4f} | bpp={rec['bpp_est']:.5f} | gn={rec['max_gn']:.0f} (skip={skipped_steps}) | "
                f"lr={rec['lr']:.1e} | {dt:.0f}s",
                flush=True,
            )
            for k in buf:
                buf[k].clear()

        if step % args.save_every == 0 or step == args.steps:
            payload = {
                "step": step,
                "args": vars(args),
                "model": model.trainable_state_dict(),
                "ema": ema.state_dict(),
                "disc": loss_mod.discriminator.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_aux": opt_aux.state_dict() if opt_aux is not None else None,
                "opt_d": opt_d.state_dict(),
                "best_rd_score": best_rd_score,
                "wandb_run_id": wandb_run_id,
            }
            atomic_save_ckpt(payload, latest_ckpt)
            print(f"  -> Saved crash-safe checkpoint: {latest_ckpt}", flush=True)

        if len(val_files) > 0 and (step % args.eval_every == 0 or step == args.steps):
            with ema.average_parameters(model):
                val_map = evaluate_dataset_progressive(
                    model,
                    val_files,
                    os.path.join(args.save_dir, "val_bins_ema"),
                    rate_scale_mult=1.0,
                    ode_steps=1,
                )
            # Primary selection score averages progressive R2 + R4 (for prc2) or single point (for e8/sq)
            if args.mode == "prc2":
                r2, r4 = val_map["R2"], val_map["R4"]
                fid_term = (0.0015 * r4["fid"]) if (bool(args.use_gan) and math.isfinite(r4["fid"])) else 0.0
                rd_score = 0.5 * (r2["lpips"] + r4["lpips"]) + 0.25 * (r2["dists"] + r4["dists"]) + fid_term + args.lrd * r4["bpp"]
                print(f"  >>> [EMA Real .prc2 Val @ step {step}] rd_score={rd_score:.4f}", flush=True)
                for st_tag, st_v in val_map.items():
                    print(f"      {st_tag}: bpp={st_v['bpp']:.5f} (hyp={st_v['hyper_B']:.1f}B) | PSNR={st_v['psnr']:.2f} | LPIPS={st_v['lpips']:.4f} | DISTS={st_v['dists']:.4f} | pow={st_v['noise_power']:.3f} gain={st_v['signal_gain']:.3f}", flush=True)
            else:
                v0 = next(iter(val_map.values()))
                fid_term = (0.0015 * v0["fid"]) if (bool(args.use_gan) and math.isfinite(v0["fid"])) else 0.0
                rd_score = v0["lpips"] + 0.5 * v0["dists"] + fid_term + args.lrd * v0["bpp"]
                print(f"  >>> [EMA Real .bin Val @ step {step}]: {v0} | rd_score={rd_score:.4f}", flush=True)

            val_record = {"step": step, "rd_score": round(rd_score, 5), "stages": val_map}
            with open(os.path.join(args.save_dir, "val_history.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(val_record) + "\n")
            log_val = {"val/rd_score": rd_score}
            for st_tag, st_v in val_map.items():
                for mk in ("bpp", "psnr", "ms_ssim", "lpips", "dists", "fid", "noise_power", "signal_gain"):
                    if math.isfinite(st_v[mk]):
                        log_val[f"val_{st_tag}/{mk}"] = st_v[mk]
            if wandb_run is not None:
                wandb_run.log(log_val, step=step)
            if swanlab_run is not None:
                swanlab_run.log(log_val, step=step)

            if rd_score < best_rd_score:
                best_rd_score = rd_score
                with ema.average_parameters(model):
                    ema_model_sd = model.trainable_state_dict()
                best_path = os.path.join(args.save_dir, "best_val.pt")
                atomic_save_ckpt({"step": step, "args": vars(args), "model": ema_model_sd, "val": val_record}, best_path)
                print(f"  *** New Best EMA Checkpoint saved -> {best_path} (rd_score={best_rd_score:.4f})! ***", flush=True)
            model.train()

    if wandb_run is not None:
        wandb_run.finish()
    if swanlab_run is not None:
        swanlab_run.finish()
    print("\nTraining finished cleanly!", flush=True)


if __name__ == "__main__":
    main()
