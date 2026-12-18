#!/usr/bin/env python3
"""
Precomputes and caches EVA-CLIP ViT-g/14 visual tokens for HPDv3 test unique images (4,133 images).
Saves cache to: /home/ovais/QFormer_IQA_TTA/dataset/HPDv3/hpdv3_test_vit_cache.pt
"""

import os
import sys
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
from tqdm import tqdm
from lavis.models import load_model_and_preprocess

CSV_PATH = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/hpdv3_test_unique_images.csv"
IMG_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/images"
CACHE_PT = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/hpdv3_test_vit_cache.pt"


class SimpleImageDataset(Dataset):
    def __init__(self, img_dir, img_names):
        self.img_dir = img_dir
        self.img_names = list(img_names)
        self.tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        nm = self.img_names[idx]
        p = os.path.join(self.img_dir, nm)
        im = Image.open(p).convert("RGB")
        return nm, self.tf(im)


def main():
    if os.path.exists(CACHE_PT):
        cache = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
        print(f"[HPDv3-ViT] Cache already exists at {CACHE_PT} with {len(cache)} images.", flush=True)
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[HPDv3-ViT] Loading BLIP-2 ViT encoder on {device}...", flush=True)

    vis_model, vis_processors, _ = load_model_and_preprocess(
        name="blip2_feature_extractor",
        model_type="pretrain",
        is_eval=True,
        device=device,
    )
    vis_model.eval()

    df = pd.read_csv(CSV_PATH)
    img_names = df["image_name"].astype(str).tolist()
    print(f"[HPDv3-ViT] Extracting ViT tokens for {len(img_names)} images...", flush=True)

    eval_tf = vis_processors["eval"]

    class LoadedDataset(Dataset):
        def __init__(self, nms):
            self.nms = nms
        def __len__(self):
            return len(self.nms)
        def __getitem__(self, i):
            nm = self.nms[i]
            p = os.path.join(IMG_DIR, nm)
            im = Image.open(p).convert("RGB")
            return nm, eval_tf(im)

    ds = LoadedDataset(img_names)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)

    vit_cache = {}
    with torch.no_grad():
        for nms, imgs in tqdm(loader, desc="HPDv3 ViT-g/14"):
            imgs = imgs.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                tokens = vis_model.ln_vision(vis_model.visual_encoder(imgs))
            for i, nm in enumerate(nms):
                vit_cache[str(nm)] = tokens[i].half().cpu()

    torch.save(vit_cache, CACHE_PT)
    print(f"[HPDv3-ViT] Saved {len(vit_cache)} ViT embeddings to {CACHE_PT}!", flush=True)


if __name__ == "__main__":
    main()
