"""
Optional Local Helper: Pack Local High-Res PNG Datasets into `dataset_2k_png.tar`
=================================================================================
GitHub enforces a 100 MB per-file limit, so the 20 GB training PNGs (DIV2K + CLIC2020 + Flickr2K)
should NOT be committed to Git. Instead, either:
  1. Let `colab_a100_train.ipynb` Cell 3 auto-download DIV2K + CLIC2020 on Colab's 1 Gbps network (~90s), OR
  2. Run this script once locally to create `dataset_2k_png.tar` and upload it to Google Drive
     (`/content/drive/MyDrive/dataset_2k_png.tar`) so every Colab session unpacks in ~20s!
"""
import argparse
import os
import tarfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", type=str, default=r"E:\AI\dataset")
    ap.add_argument("--out_tar", type=str, default=r"E:\AI\dataset_2k_png.tar")
    ap.add_argument("--include_flickr2k", action="store_true", help="Include 11GB Flickr2K (otherwise DIV2K + CLIC2020 ~9.1GB)")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    folders = [
        ("DIV2K_train_HR_official/DIV2K_train_HR", "DIV2K_train_HR"),
        ("DIV2K_valid_HR_official/DIV2K_valid_HR", "DIV2K_valid_HR"),
        ("CLIC2020Professional_train", "CLIC2020_pro"),
        ("CLIC2020Mobile_train", "CLIC2020_mob"),
    ]
    if args.include_flickr2k:
        folders.append(("Flickr2K", "Flickr2K"))

    total_files = 0
    with tarfile.open(args.out_tar, "w") as tf:
        for rel_src, arc_dst in folders:
            src_dir = root / rel_src
            if not src_dir.is_dir():
                print(f"[Skip] Missing {src_dir}")
                continue
            pngs = sorted(src_dir.rglob("*.png"))
            print(f"[Pack] {src_dir} -> {arc_dst} ({len(pngs)} PNGs)...", flush=True)
            for p in pngs:
                tf.add(p, arcname=f"{arc_dst}/{p.name}")
                total_files += 1
    size_gb = os.path.getsize(args.out_tar) / (1024 ** 3)
    print(f"\nDONE! Packed {total_files} PNGs into {args.out_tar} ({size_gb:.2f} GiB). Upload to Google Drive MyDrive/dataset_2k_png.tar.")


if __name__ == "__main__":
    main()
