#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Fast extraction of 4 real images per aspect (16 images total) from EvalMI-Val (800)
where CleanMetaNet assigns the highest weights w_k (Technical, Aesthetics, Naturalness, Defects).
"""
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

EVALMI_IMG_ROOT = "/home/ovais/EvalMi-50K/AIGI2025"
VAL800_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_val_800_metagate_features.pt"
META_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/metanet_clean_pureret_with_ycos_384d.pth"
ASSETS_DIR = "/home/ovais/QFormer_IQA_TTA/AmazonMLChallenge/assets"
os.makedirs(ASSETS_DIR, exist_ok=True)


class CleanMetaNet(nn.Module):
    def __init__(self, dim_in=768, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temp = temp
        self.prompt_proj = nn.Sequential(
            nn.Linear(dim_in, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.img_proj = nn.Sequential(
            nn.Linear(dim_in, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.aspect_proj = nn.ModuleList([nn.Linear(50, hidden_dim // 4, bias=False) for _ in range(4)])
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, 4)
        )

    def forward(self, t_prompt, v_qformer):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(v_qformer)
        hp_u = F.normalize(hp, dim=-1)
        hv_u = F.normalize(hv, dim=-1)
        hp_n = hp_u * np.sqrt(self.hidden_dim)
        hv_n = hv_u * np.sqrt(self.hidden_dim)
        feat = torch.cat([hp_n, hv_n, hp_n * hv_n], dim=-1)
        logits = self.gate_mlp(feat) / self.temp
        return F.softmax(logits, dim=-1)


def main():
    meta = CleanMetaNet()
    meta.load_state_dict(torch.load(META_CKPT, map_location="cpu", weights_only=False))
    meta.eval()

    # Build fast basename -> path map once
    path_map = {}
    for dirpath, _, filenames in os.walk(EVALMI_IMG_ROOT):
        for fn in filenames:
            path_map[fn] = os.path.join(dirpath, fn)

    print("Loading evalmi_val_800_metagate_features.pt...", flush=True)
    dv = torch.load(VAL800_PT, map_location="cpu", weights_only=False)
    with torch.no_grad():
        w = meta(dv["t_prompt"].float(), dv["v_qformer"].float()).numpy()
    df = dv["df"].reset_index(drop=True)
    gt = dv["gt"].numpy()

    candidates = []
    for idx in range(len(df)):
        nm = str(df.loc[idx, "image_name"]).strip()
        p = os.path.join(EVALMI_IMG_ROOT, nm)
        if not os.path.exists(p):
            p = path_map.get(os.path.basename(nm))
        if p and os.path.exists(p):
            candidates.append({
                "idx": idx,
                "path": p,
                "name": nm,
                "prompt": str(df.loc[idx, "prompt"]),
                "mos": float(gt[idx]),
                "w": w[idx],
            })

    print(f"Matched {len(candidates)} images. W stats mean={w.mean(0).round(4)}, max={w.max(0).round(4)}, min={w.min(0).round(4)}", flush=True)
    W = np.stack([c["w"] for c in candidates], axis=0)
    aspect_names = ["Technical", "Aesthetics", "Naturalness", "Defects"]
    out_tags = ["tech", "aes", "nat", "def"]

    used_paths = set()
    rows = []
    for k, (aname, otag) in enumerate(zip(aspect_names, out_tags)):
        order = np.argsort(-W[:, k])
        picked = []
        for pos in order:
            c = candidates[pos]
            if c["path"] in used_paths:
                continue
            used_paths.add(c["path"])
            picked.append(c)
            if len(picked) == 4:
                break

        print(f"\n=== TOP 4 FOR {aname.upper()} (w_{k}) ===", flush=True)
        for j, c in enumerate(picked, 1):
            ws = [round(float(x), 4) for x in c["w"]]
            out_fn = f"aspect_{otag}_{j}.jpg"
            save_p = os.path.join(ASSETS_DIR, out_fn)
            im = Image.open(c["path"]).convert("RGB")
            im.thumbnail((512, 512))
            im.save(save_p, quality=92)
            print(f"  #{j} ({out_fn}): w={ws} | MOS={c['mos']:.3f} | prompt={c['prompt'][:90]}", flush=True)
            rows.append({
                "aspect": aname,
                "rank": j,
                "file": out_fn,
                "w_Tech": ws[0],
                "w_Aes": ws[1],
                "w_Nat": ws[2],
                "w_Def": ws[3],
                "mos": round(c["mos"], 4),
                "prompt": c["prompt"],
                "image_name": c["name"],
            })

    csv_p = os.path.join(ASSETS_DIR, "aspect_4x4_examples.csv")
    pd.DataFrame(rows).to_csv(csv_p, index=False)
    print(f"\nSaved 16 aspect-dominant images + {csv_p}", flush=True)


if __name__ == "__main__":
    main()
