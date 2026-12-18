import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
from torchvision import transforms
from lavis.models import load_model_and_preprocess

def main():
    device = "cuda:0"
    model, _, _ = load_model_and_preprocess(
        name="blip2_feature_extractor", model_type="pretrain",
        is_eval=True, device=device
    )
    model.eval()

    image_tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),
    ])

    configs = [
        {
            "name": "evalmi",
            "img_root": "/home/ovais/EvalMi-50K/AIGI2025",
            "csv_path": "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/Evalmi_new/evalmi_test_full_gen_responses_PT1.csv",
            "out_csv": "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_1k_tta.csv",
            "out_embed": "/home/ovais/QFormer_IQA_TTA/scratch/embeddings/evalmi"
        }
    ]

    for cfg in configs:
        print(f"\nProcessing {cfg['name']}...")
        os.makedirs(cfg["out_embed"], exist_ok=True)

        df = pd.read_csv(cfg["csv_path"])
        df.columns = df.columns.str.strip()
        df = df.dropna(subset=["gt_score"]).reset_index(drop=True)

        # Same sample logic as eval_lm_loss_cross_dataset.py (random_state=42, n=1000)
        if len(df) > 1000:
            df = df.sample(n=1000, random_state=42).reset_index(drop=True)

        df.to_csv(cfg["out_csv"], index=False)
        print(f"Saved subset CSV to {cfg['out_csv']} with {len(df)} rows.")

        missing = 0
        for _, row in tqdm(df.iterrows(), total=len(df)):
            img_name = str(row["image_name"])

            # Determine output .npz path (mirrors subdirectory structure)
            base = img_name
            for ext in (".png", ".jpg", ".jpeg"):
                base = base.replace(ext, ".npz")
            out_path = os.path.join(cfg["out_embed"], base)

            if os.path.exists(out_path):
                continue

            # Resolve image path with fallbacks
            image_path = os.path.join(cfg["img_root"], img_name)
            if not os.path.exists(image_path):
                fallback = os.path.join(cfg["img_root"], os.path.basename(img_name))
                if os.path.exists(fallback):
                    image_path = fallback
                else:
                    found = False
                    for sub in ['train', 'val', 'test']:
                        sub_fallback = os.path.join(cfg["img_root"], sub, os.path.basename(img_name))
                        if os.path.exists(sub_fallback):
                            image_path = sub_fallback
                            found = True
                            break
                    if not found:
                        missing += 1
                        continue

            try:
                image = Image.open(image_path).convert("RGB")
                image = image_tf(image).unsqueeze(0).to(device)

                with torch.no_grad():
                    with model.maybe_autocast():
                        embeds = model.ln_vision(model.visual_encoder(image))
                embeds = embeds.float().cpu().squeeze(0).numpy()

                # Create parent subdirs (e.g. embeddings/qeval/Images/sd3.0-medium/)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                np.savez(out_path, embed=embeds)

            except Exception as e:
                missing += 1

        print(f"Missing images for {cfg['name']}: {missing}")

if __name__ == '__main__':
    main()
