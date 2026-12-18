#!/usr/bin/env python3
"""
Packs all 32,269 EvalMI training images into a fast-transfer uncompressed tar archive
(/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_32k_512q94.tar) resized cleanly to
max_side=512 (BICUBIC, 4:4:4 chroma subsampling=0, quality=94) using 16 CPU workers.
"""

import io
import os
import time
import tarfile
from multiprocessing import Pool, cpu_count
import pandas as pd
from PIL import Image

TRAIN_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv"
IMG_ROOT = "/home/ovais/EvalMi-50K/AIGI2025"
OUT_TAR = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_32k_512q94.tar"
OUT_MANIFEST = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_32k_manifest.csv"
MAX_SIDE = 512


def encode_one(img_name: str):
    src = os.path.join(IMG_ROOT, str(img_name))
    stem = os.path.splitext(str(img_name))[0]
    arcname = f"images/{stem}.jpg"
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > MAX_SIDE:
            if w >= h:
                nw, nh = MAX_SIDE, max(1, int(round(h * MAX_SIDE / w)))
            else:
                nh, nw = MAX_SIDE, max(1, int(round(w * MAX_SIDE / h)))
            im = im.resize((nw, nh), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=94, subsampling=0)
        data = buf.getvalue()
    return img_name, arcname, data


def main():
    t0 = time.time()
    df = pd.read_csv(TRAIN_CSV)
    names = df["image_name"].astype(str).tolist()
    print(f"Packing {len(names)} EvalMI train images from {IMG_ROOT} -> {OUT_TAR}...")

    if os.path.exists(OUT_TAR) and os.path.exists(OUT_MANIFEST):
        mdf = pd.read_csv(OUT_MANIFEST)
        if len(mdf) == len(df) and os.path.getsize(OUT_TAR) > 500_000_000:
            print(f"Already packed ({os.path.getsize(OUT_TAR)/1e9:.2f} GB). Skipping.")
            return

    n_workers = min(16, max(4, cpu_count()))
    tmp_tar = OUT_TAR + ".tmp"
    arcnames = []
    done = 0

    with tarfile.open(tmp_tar, mode="w") as tf, Pool(processes=n_workers) as pool:
        for img_name, arcname, data in pool.imap(encode_one, names, chunksize=64):
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(data)
            ti.mtime = int(t0)
            tf.addfile(ti, io.BytesIO(data))
            arcnames.append(arcname)
            done += 1
            if done % 4000 == 0 or done == len(names):
                print(f"  Packed {done}/{len(names)} ({time.time()-t0:.1f}s)...", flush=True)

    os.replace(tmp_tar, OUT_TAR)
    out_df = df[["image_name", "prompt", "gt_score"]].copy()
    out_df["arcname"] = arcnames
    out_df.to_csv(OUT_MANIFEST, index=False)
    sz_gb = os.path.getsize(OUT_TAR) / (1024 ** 3)
    print(f"DONE in {time.time()-t0:.1f}s: {OUT_TAR} ({sz_gb:.2f} GB) + {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
