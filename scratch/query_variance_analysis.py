import torch
import os
import json
import numpy as np

checkpoints = {
    "Baseline (768)": "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed42/best.pth",
    "Linear AE 50 (Layer 4)": "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_layer4_seed42/best_layer4.pth",
    "VAE 50 (Layer 4)": "/home/ovais/QFormer_IQA_TTA/checkpoints/vae50_attnpool_layer4_seed42/best_layer4.pth",
    "Raw 1024 (Layer 4)": "/home/ovais/QFormer_IQA_TTA/checkpoints/raw1024_attnpool_layer4_seed42/best_layer4.pth"
}

results = {}

for name, path in checkpoints.items():
    if not os.path.exists(path):
        print(f"Skipping {name} - Not found at {path}")
        continue
    
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        # Check where query_tokens are stored
        if "query_tokens" in ckpt:
            tokens = ckpt["query_tokens"]
        elif "qformer.Qformer" in ckpt and "query_tokens" in ckpt["qformer.Qformer"]:
            tokens = ckpt["qformer.Qformer"]["query_tokens"]
        elif "model" in ckpt and "query_tokens" in ckpt["model"]:
            tokens = ckpt["model"]["query_tokens"]
        else:
            print(f"Could not find query_tokens in {name}")
            continue

        # tokens shape should be [1, 32, 768]
        tokens = tokens.squeeze(0).numpy() # shape [32, 768]
        
        # Mean across tokens
        mean_token = np.mean(tokens, axis=0) # shape [768]
        
        # Variance of each token's mean activation
        token_means = np.mean(tokens, axis=1) # shape [32]
        token_mean_var = np.var(token_means)
        
        # Variance across the 32 tokens (diversity)
        # For each dimension, calculate the variance across the 32 tokens, then take the mean variance
        dim_variances = np.var(tokens, axis=0) # shape [768]
        mean_dim_variance = np.mean(dim_variances)
        
        # Overall variance of all parameters
        overall_variance = np.var(tokens)
        overall_mean = np.mean(tokens)
        
        # L2 Norm of tokens
        token_norms = np.linalg.norm(tokens, axis=1)
        mean_norm = np.mean(token_norms)
        var_norm = np.var(token_norms)

        results[name] = {
            "overall_mean": float(overall_mean),
            "overall_variance": float(overall_variance),
            "mean_dim_variance_across_tokens": float(mean_dim_variance),
            "token_mean_activation_variance": float(token_mean_var),
            "mean_l2_norm": float(mean_norm),
            "l2_norm_variance": float(var_norm)
        }
        print(f"--- {name} ---")
        for k, v in results[name].items():
            print(f"  {k}: {v:.6f}")

    except Exception as e:
        print(f"Error processing {name}: {e}")

with open("query_variance_results.json", "w") as f:
    json.dump(results, f, indent=4)
