#!/usr/bin/env python3
"""
Precompute TTA-IQA (Roy et al., ICCV 2023) relative-rank distortion pairs as EVA-CLIP ViT-g/14 tokens.

Faithful to the official implementation (github.com/subhadeeproy2000/TTA-IQA, MUSIQ/test_time_training.py
+ MUSIQ/data/koniq.py), with the paper's INTENDED semantics ("high" = stronger distortion):
  * Blur : torchvision GaussianBlur(kernel=5) on the 224x224 image, sigma_high ~ U[40,60], sigma_low ~ U[5,20]
  * Noise: skimage-style additive Gaussian noise on [0,1] image (clipped), var_high ~ U[0.05,0.10],
           var_low ~ U[0.005,0.010]
  * JPEG : compress the ORIGINAL-resolution image, quality_high ~ U[40,60] (stronger), quality_low ~ U[80,90],
           then the standard BLIP-2 eval transform (resize 224 bicubic + CLIP normalisation).
  * Adaptive per-sample selection (official): with the SOURCE (un-adapted) model, pick the distortion type
    with the largest |pred(low) - pred(high)|; keep only that (low, high) pair.

Two known bugs of the public code are NOT reproduced (they contradict the paper):
  - rank mode swaps nos_low/nos_high (koniq.py L91 vs L115);
  - JPEG saves '.bmp' but reads a stale 'Compressed_1.jpg' for both severities.

Because the ViT is frozen and the selection uses the frozen source model, the selected pairs are identical for
every parameter mode / step, so they are computed once and cached.

Output: /home/ovais/QFormer_IQA_TTA/dataset/ttaiqa_distortion_cache/<dataset>.pt
        {image_name: {"low": fp16[257,1408], "high": fp16[257,1408], "type": 0|1|2}}  (0=blur,1=noise,2=jpeg)
"""
import io
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

_ONLY = sys.argv[1:]  # optional subset of dataset names (captured before legacy modules parse argv)
sys.argv = [sys.argv[0]]
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files")

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/ttaiqa_distortion_cache"
S = "/home/ovais/QFormer_IQA_TTA/scratch"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
SEED = 2021  # official default seed
TYPE_NAMES = ["blur", "noise", "jpeg"]

DATASETS = {
    "EvalMI-Val_800": ("evalmi", "/home/ovais/EvalMi-50K/AIGI2025"),
    "AGIQA-20K_1320": ("a20k", "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/agiqa-20k/AIGCQA-30K-Image/train"),
    "AGHI-QA_800": ("aghi", "/home/ovais/dataset_extract/AGHI-QA/images/images"),
    "Q-Eval_8566": ("qeval", "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/Q-Eval-100K"),
    "AGIQA-3K_800": ("a3k", "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800/images"),
    "HPDv2_3539": ("hpd2", "/home/ovais/QFormer_IQA_TTA/dataset/HPDv2/images"),
}


def load_df_and_clean_cache(key):
    """Returns (df with image_name/prompt, {name: clean fp16 tokens} for validation)."""
    if key == "evalmi":
        d = torch.load(f"{S}/evalmi_val_800_metagate_features.pt", map_location="cpu", weights_only=False)
    elif key in ("a20k", "aghi"):
        b = torch.load(f"{S}/evalmi_cross_metagate_bundle.pt", map_location="cpu", weights_only=False)
        d = b["a20k_data" if key == "a20k" else "aghi_data"]
        del b
    elif key == "qeval":
        d = torch.load(f"{S}/qeval_full_8566_metagate_features.pt", map_location="cpu", weights_only=False)
    elif key == "hpd2":
        d = torch.load(f"{S}/hpd_metagate_extracted_features.pt", map_location="cpu", weights_only=False)
    elif key == "a3k":
        df = pd.read_csv("/home/ovais/QFormer_IQA_TTA/dataset/a3k_800/a3k_800_PT1_normalized.csv")
        vit = torch.load("/home/ovais/QFormer_IQA_TTA/dataset/a3k_800/a3k_800_vit_cache.pt", map_location="cpu", weights_only=False)
        names = df["image_name"].astype(str).tolist()
        return df, {n: vit[n] for n in names[:16]}
    df = d["df"]
    names = df["image_name"].astype(str).tolist()
    clean = {}
    for b in d["cached_batches"]:
        for j, i in enumerate(b["idxs"].tolist()):
            if i < 16:
                clean[names[i]] = b["img_emb"][j]
    return df, clean


def add_noise(x01, var, rng):
    noise = torch.from_numpy(rng.normal(0.0, np.sqrt(var), size=tuple(x01.shape)).astype(np.float32))
    return (x01 + noise).clamp(0.0, 1.0)  # skimage random_noise(clip=True)


def jpeg(pil, quality):
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class DistortionDataset(Dataset):
    def __init__(self, root, names):
        self.root, self.names = root, names
        self.resize = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor()])
        self.norm = T.Normalize(CLIP_MEAN, CLIP_STD)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        nm = self.names[i]
        path = os.path.join(self.root, nm)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing image for TTA-IQA distortions: {path}")
        rng = np.random.RandomState(SEED + i)
        pil = Image.open(path).convert("RGB")
        x01 = self.resize(pil)
        s_hi, s_lo = 40 + rng.random_sample() * 20, 5 + rng.random_sample() * 15
        v_hi, v_lo = 0.05 + rng.random_sample() * 0.05, 0.005 + rng.random_sample() * 0.005
        q_hi, q_lo = 40 + rng.random_sample() * 20, 80 + rng.random_sample() * 10
        outs = [
            T.GaussianBlur(kernel_size=5, sigma=s_lo)(x01), T.GaussianBlur(kernel_size=5, sigma=s_hi)(x01),
            add_noise(x01, v_lo, rng), add_noise(x01, v_hi, rng),
            self.resize(jpeg(pil, q_lo)), self.resize(jpeg(pil, q_hi)),
            x01,
        ]
        return nm, torch.stack([self.norm(o) for o in outs])  # [7, 3, 224, 224]; order lo/hi per type, clean last


def main():
    from lavis.models import load_model_and_preprocess
    from agent4_utils import load_seed42_models

    only = _ONLY
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = torch.device("cuda:0")
    vis, _, _ = load_model_and_preprocess(name="blip2_feature_extractor", model_type="pretrain", is_eval=True, device=dev)
    visual_encoder, ln_vision = vis.visual_encoder, vis.ln_vision  # already eval (is_eval=True); LAVIS patches .train
    assert not visual_encoder.training
    del vis.Qformer
    model, _ = load_seed42_models(dev)
    tok = model.model.tokenizer

    def vit(x):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            return ln_vision(visual_encoder(x)).half()

    for ds_name, (key, root) in DATASETS.items():
        out_pt = os.path.join(OUT_DIR, f"{ds_name}.pt")
        if (only and ds_name not in only) or os.path.exists(out_pt):
            print(f"[skip] {ds_name}", flush=True)
            continue
        df, clean_ref = load_df_and_clean_cache(key)
        names = df["image_name"].astype(str).tolist()
        prompts = dict(zip(names, df["prompt"].fillna("").astype(str).tolist()))
        assert len(set(names)) == len(names), f"{ds_name}: duplicate image names"
        loader = DataLoader(DistortionDataset(root, names), batch_size=16, num_workers=8, shuffle=False)

        cache, type_counts, max_cos_err, t0 = {}, np.zeros(3, int), 0.0, time.time()
        for bnames, imgs in loader:
            Bn = imgs.shape[0]
            toks = vit(imgs.view(-1, 3, 224, 224).to(dev)).view(Bn, 7, 257, 1408)
            # alignment check vs. the clean cache used by the benchmark
            for j, nm in enumerate(bnames):
                if nm in clean_ref:
                    c = F.cosine_similarity(toks[j, 6].float().flatten(), clean_ref[nm].to(dev).float().flatten(), dim=0).item()
                    max_cos_err = max(max_cos_err, 1 - c)
            p = [prompts[n] for n in bnames]
            t = tok(p, return_tensors="pt", padding=True, truncation=True, max_length=128)
            ids = t.input_ids.to(dev)
            mm = torch.cat([torch.ones(Bn, 32, dtype=torch.long), t.attention_mask], 1).to(dev)
            with torch.no_grad():
                preds = torch.stack([
                    model.forward_cached_batch(toks[:, k].float(), ids, mm, need_l10=False)["pred_mm"].float()
                    for k in range(6)
                ], dim=1)  # [Bn, 6]
            diffs = (preds[:, 1::2] - preds[:, 0::2]).abs()  # [Bn, 3] |pred_hi - pred_lo| per type
            sel = diffs.argmax(dim=1).tolist()
            for j, nm in enumerate(bnames):
                s = sel[j]
                cache[nm] = {"low": toks[j, 2 * s].cpu().clone(), "high": toks[j, 2 * s + 1].cpu().clone(), "type": s}
                type_counts[s] += 1
        assert len(cache) == len(names), f"{ds_name}: {len(cache)} != {len(names)}"
        assert max_cos_err < 1e-2, f"{ds_name}: recomputed clean tokens disagree with benchmark cache (1-cos={max_cos_err:.4g})"
        torch.save(cache, out_pt)
        print(f"[done] {ds_name}: N={len(cache)} types(blur/noise/jpeg)={type_counts.tolist()} "
              f"clean-cache 1-cos_max={max_cos_err:.2e} [{time.time()-t0:.0f}s] -> {out_pt}", flush=True)
        del cache


if __name__ == "__main__":
    main()
