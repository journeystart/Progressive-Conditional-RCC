# Progressive Conditional RCC (`PRC2`) for Flow-Aligned Generative Image Compression

Self-contained PyTorch + CompressAI implementation of **K=4 Causal-KL Dynamic-Chunk Progressive Conditional Reverse Channel Coding (`PRC2`)** built directly on untouched native **`Sana-600M` (`Efficient-Large-Model/Sana_600M_1024px_diffusers`)** and **`DC-AE f32c32`**, designed for ultra-low-bitrate (`0.005 ~ 0.05 bpp`) single-stream progressive compression on **Google Colab A100** / Linux GPU servers.

![PRC2 Architecture Flowchart](assets/fig_prc2_architecture_flowchart.png)

## Key Innovations

1. **Zero-Encoder-Diffusion Progressive Conditional Gaussian Bridge (`prc2_codec/dynamic_rcc.py`)**
   - Non-uniform `K=4` cumulative log-SNR precision schedule (`18% / 40% / 68% / 100%`) splits one `.prc2` bitstream into four 0-ULP independently decodable byte prefixes (`prefix1.bin .. prefix4.bin`) spanning **`~0.007 → 0.014 → 0.021 → 0.031+ bpp`**.
   - Closed-form conditional Gaussian bridge $(m_j, s_j^2)$ transmits strictly incremental information relative to previous stage $S_{j-1}$ without double-paying bits.
2. **Zero-Side-Info Causal KL-Matched Dynamic Chunking (`partition_chunks_causal`)**
   - Encoder and decoder deterministically compute identical per-coordinate causal expected KL $r_{j,i} = \log_2(s_{j,i})$ from decoded hyperprior + 4-group ChARM + 2-pass checkerboard context.
   - Flat/ultra-low-rate regions pack up to 128 dims into one chunk (or **0-bit skip** below `0.02 bit`), **eliminating E8's coset bitrate floor (`~195 B`)**; high-KL complex regions automatically split into small chunks with safety headroom (`max_bits=11`, `M ≤ 2048`), **eliminating fixed-block capacity overflow** (`-64.8%` excess residual energy, `signal_gain → 0.97`).
   - Compressed with 14-mode shifted-Pareto / Zipf streaming multi-bit-depth rANS.
3. **Pure Differentiable 4-Stage Conditional KL Training + `DRaFT-1` Multi-Step Stability (`train_a100.py`)**
   - Replaces E8 `PhasedCoset` surrogate with exact telescoping 4-stage conditional Gaussian KL (`coset=0`) + random prefix stage supervision `k ∈ {1,2,3,4}` + 15% real-PRC2 STE mixing.
   - Integrates **Stage-0 automatic entropy pre-warm** (`hyper_B`: `1552 B → ~40 B` in ~25s), **`DRaFT-1`** truncated multi-step backprop (`ode_steps ∈ {1,2,4}`), **per-module balanced gradient clipping**, and **fp32 perceptual losses** (`MSE + LPIPS + DISTS`), completely eliminating 28-layer Sana multi-step gradient explosions.
4. **Apples-to-Apples Ablations Built In**
   - Supports `--mode prc2` (default), `e8_uq`, `e8_chi10`, and `sq_baseline` on the exact same `FullSanaProgressiveCodec` backbone (`Orthogonal32`, `ChARM+Checkerboard`, `SpatialTimestepModulator`, `SpatialLatentConditioner`, `DiT LoRA r=128`, `DC-AE Dec LoRA r=64`).

---

## Quick Start on Google Colab A100

Open **`colab_a100_train.ipynb`** directly in Google Colab (**File → Open notebook → GitHub → `journeystart/Progressive-Conditional-RCC`**), or run:

```bash
git clone https://github.com/journeystart/Progressive-Conditional-RCC.git
cd Progressive-Conditional-RCC
pip install -r requirements.txt

# 1. Pull native Sana-600M transformer + DC-AE vae + scheduler (~2.27 GiB, ~25s on Colab)
python download_sana_native.py --out_dir /content/Sana_600M_native --endpoint https://huggingface.co

# 2. Stage 1 Training: K=4 Dynamic-Chunk PRC2 (No-GAN, 20k steps, DIV2K_valid selection, Drive auto-resume)
python train_a100.py \
  --sana_dir /content/Sana_600M_native \
  --train_dirs /content/dataset/DIV2K_train_HR /content/dataset/CLIC2020_pro /content/dataset/CLIC2020_mob \
  --val_dir /content/dataset/DIV2K_valid_HR --val_max_images 24 \
  --save_dir /content/drive/MyDrive/prc2_runs/prc2_lrd2.5_stage1 \
  --mode prc2 --r_cap 5.5 --margin 5.5 --max_bits 11 \
  --real_orc_mix_prob 0.15 --prewarm_entropy_steps 2000 \
  --patch_size 512 --batch_size 8 --grad_accum 2 \
  --lora_dit 128 --lora_vae 64 --lr 1e-4 --lrd 2.5 --use_gan 0 --steps 20000 --resume auto

# 3. Stage 2 Training: Bitstream-Locked Multi-Scale SpectralNorm GAN Refinement (5k steps)
python train_a100.py \
  --sana_dir /content/Sana_600M_native \
  --train_dirs /content/dataset/DIV2K_train_HR /content/dataset/CLIC2020_pro /content/dataset/CLIC2020_mob \
  --val_dir /content/dataset/DIV2K_valid_HR --val_max_images 24 \
  --save_dir /content/drive/MyDrive/prc2_runs/prc2_lrd2.5_stage2_gan \
  --init_from /content/drive/MyDrive/prc2_runs/prc2_lrd2.5_stage1/best_val.pt \
  --mode prc2 --r_cap 5.5 --margin 5.5 --max_bits 11 \
  --real_orc_mix_prob 0.15 --prewarm_entropy_steps 0 \
  --patch_size 512 --batch_size 8 --grad_accum 2 \
  --lr 2e-5 --lr_d 1e-4 --lrd 2.5 \
  --use_gan 1 --disc_type multiscale_sn --freeze_encoder 1 \
  --d_warmup_steps 500 --gan_ramp_steps 1000 --disc_weight 0.12 --max_adv_w 0.15 \
  --steps 5000 --eval_every 1000 --resume auto

# 4. Blind Benchmark on Bundled Kodak 24 Full-Res (Single .prc2 -> 4 Prefixes, 1-Step & 4-Step ODE)
python eval_progressive_benchmark.py \
  --sana_dir /content/Sana_600M_native \
  --ckpts /content/drive/MyDrive/prc2_runs/prc2_lrd2.5_stage2_gan/best_val.pt \
  --test_dir datasets/kodak \
  --out_dir /content/drive/MyDrive/prc2_runs/eval_kodak \
  --mults 1.0 0.72 1.45 --ode_steps 1 4 --save_imgs 1
```

## Datasets Note

- **Kodak 24 full-res PNGs (`14.7 MB`)** are bundled directly in `datasets/kodak/` for instant zero-download evaluation.
- Full lossless training datasets (`DIV2K_train_HR` 800 + `CLIC2020 Pro & Mobile` 1,638 + optional `Flickr2K` 2,650, `~9–20 GB`) exceed GitHub's 100 MB file limit. `colab_a100_train.ipynb` Cell 3 automatically unpacks `/content/drive/MyDrive/dataset_2k_png.tar` if present on your Google Drive (~20s), or downloads the official lossless zips directly onto Colab's NVMe SSD (~90s). To pack your local datasets into a single Drive archive, run `python pack_local_dataset_tar.py`.
