import os
import torch
import pandas as pd
from tqdm import tqdm
from open_clip.transformer import text_global_pool
import open_clip

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CSV_FILES = [
    "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A20K_4desc.csv",
    "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/Q-Eval_4desc.csv",
    "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/AGHI-QA_4desc.csv",
]

OUT_PATH = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_linear50.pt"
LINEAR_DIR = "/home/ovais/xaigd_work/evalmi_10_samples/linear50"

ASPECTS = [
    ("technical", "Technical Quality"),
    ("aesthetics", "Aesthetics"),
    ("naturalness", "Naturalness"),
    ("defects", "Generated Defects")
]

def load_transforms():
    transforms = {}
    for short_name, _ in ASPECTS:
        path = os.path.join(LINEAR_DIR, f"{short_name}_encoder_transform.pt")
        ckpt = torch.load(path, map_location=DEVICE)
        transforms[short_name] = {
            "weight": ckpt["weight"].to(DEVICE), # [50, 1024]
            "bias": ckpt["bias"].to(DEVICE)      # [50]
        }
    return transforms

def extract_eva_clip(model, tokenizer, texts, device):
    text_tokens = tokenizer(texts).to(device)
    with torch.no_grad():
        features = model.encode_text(text_tokens)
    return features.float()

def main():
    print(f"Loading EVA01-g-14 text encoder on {DEVICE}...")
    model, _, _ = open_clip.create_model_and_transforms('EVA01-g-14', pretrained='laion400m_s11b_b41k')
    model = model.to(DEVICE)
    model.eval()
    tokenizer = open_clip.get_tokenizer('EVA01-g-14')

    print("Loading linear transforms...")
    transforms = load_transforms()

    all_embeddings = {}
    
    for csv_file in CSV_FILES:
        print(f"\nProcessing {os.path.basename(csv_file)}...")
        df = pd.read_csv(csv_file)
        
        batch_size = 64
        for i in tqdm(range(0, len(df), batch_size)):
            batch_df = df.iloc[i:i+batch_size]
            
            img_names = batch_df['image_name'].tolist()
            
            batch_embs_50d = [] # Will be list of [B, 50]
            
            for short_name, col_name in ASPECTS:
                texts = batch_df[col_name].fillna("").astype(str).tolist()
                # 1024D representation
                features_1024 = extract_eva_clip(model, tokenizer, texts, DEVICE) # [B, 1024]
                
                # Project to 50D
                w = transforms[short_name]["weight"] # [50, 1024]
                b = transforms[short_name]["bias"]   # [50]
                
                # z = x @ W^T + b
                features_50 = features_1024 @ w.T + b # [B, 50]
                batch_embs_50d.append(features_50)
            
            # Stack to [B, 4, 50]
            batch_embs_stacked = torch.stack(batch_embs_50d, dim=1).cpu()
            
            for idx, img_name in enumerate(img_names):
                all_embeddings[img_name] = batch_embs_stacked[idx]

    torch.save(all_embeddings, OUT_PATH)
    print(f"\nSaved {len(all_embeddings)} embeddings to {OUT_PATH}")

if __name__ == "__main__":
    main()
