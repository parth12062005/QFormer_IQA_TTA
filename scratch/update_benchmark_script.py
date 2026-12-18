import re

SCRIPT_PATH = "/home/ovais/QFormer_IQA_TTA/scratch/benchmark_external_tta_baselines.py"

with open(SCRIPT_PATH, "r") as f:
    content = f.read()

# 1. Update HPDV3_VIT_CACHE_PT path definition
if "HPDV3_VIT_CACHE_PT" not in content:
    target = 'HPDV3_UNIQUE_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/hpdv3_test_unique_images.csv"'
    replacement = target + '\nHPDV3_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/hpdv3_test_vit_cache.pt"'
    content = content.replace(target, replacement)

# 2. Update compute_llm_quality_scores_eq2 function
eq2_target = """def compute_llm_quality_scores_eq2(
    model: nn.Module,
    img_emb: torch.Tensor,
    t_good_proj: torch.Tensor,
    t_poor_proj: torch.Tensor,
    tau: float = 0.07,
) -> torch.Tensor:
    \"\"\"
    Equation (2) from Bashir et al. (LLM-TTA):
      S_I = exp(L_I(good)) / (exp(L_I(good)) + exp(L_I(poor)))
    Prompt: "The quality of the image is "
    Score tokens: "good" vs "poor"
    \"\"\"
    B = img_emb.shape[0]
    with torch.no_grad():
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=img_emb.device)
        query_tokens = model.model.query_tokens.expand(B, -1, -1)
        query_out = model.model.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            use_cache=True,
            return_dict=True,
        )
        q_feats = query_out.last_hidden_state[:, :32, :]
        v_proj = F.normalize(model.model.vision_proj(q_feats.mean(dim=1)), dim=-1)  # [B, 256]

        logit_good = (v_proj @ t_good_proj.squeeze()) / tau
        logit_poor = (v_proj @ t_poor_proj.squeeze()) / tau

        max_l = torch.maximum(logit_good, logit_poor)
        e_good = torch.exp(logit_good - max_l)
        e_poor = torch.exp(logit_poor - max_l)
        s_score = e_good / (e_good + e_poor + 1e-12)
    return s_score"""

eq2_replacement = """def compute_llm_quality_scores_eq2(
    model: nn.Module,
    img_emb: torch.Tensor,
    mask_input_ids: torch.Tensor,
    mask_pos: int = 7,
) -> torch.Tensor:
    \"\"\"
    Equation (2) from Bashir et al. (LLM-TTA - IEEE TAI):
      S_I = exp(L_I(good)) / (exp(L_I(good)) + exp(L_I(poor)))
    Prompt: "The quality of the image is [MASK]"
    Extracts vocabulary logits for tokens 'good' (ID 2204) and 'poor' (ID 3532)
    using the Q-Former BERT MLM head (cls).
    \"\"\"
    B = img_emb.shape[0]
    with torch.no_grad():
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=img_emb.device)
        query_tokens = model.model.query_tokens.expand(B, -1, -1)
        in_ids = mask_input_ids.expand(B, -1)
        mm_m = torch.cat([
            torch.ones(B, 32, dtype=torch.long, device=img_emb.device),
            torch.ones_like(in_ids)
        ], dim=1)

        query_out = model.model.Qformer.bert(
            in_ids,
            attention_mask=mm_m,
            query_embeds=query_tokens,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            return_dict=True,
            is_decoder=True
        )
        seq_out = query_out.last_hidden_state
        logits = model.model.Qformer.cls(seq_out[:, 32 + mask_pos, :])
        l_good = logits[:, 2204]
        l_poor = logits[:, 3532]
        max_l = torch.maximum(l_good, l_poor)
        e_good = torch.exp(l_good - max_l)
        e_poor = torch.exp(l_poor - max_l)
        s_score = e_good / (e_good + e_poor + 1e-12)
    return s_score"""

if eq2_target in content:
    content = content.replace(eq2_target, eq2_replacement)
    print("Updated compute_llm_quality_scores_eq2 function.")
else:
    print("Warning: eq2_target not matched exactly.")

# 3. Update the duplicate elif and call site in run_method_on_cached_batches
# Add prompt tokenization in run_method_on_cached_batches
init_target = """    model.model.query_tokens.requires_grad_(True)
    query_snapshot = model.model.query_tokens.detach().clone()

    step_preds = {s: [] for s in EVAL_STEPS}"""

init_replacement = """    model.model.query_tokens.requires_grad_(True)
    query_snapshot = model.model.query_tokens.detach().clone()

    step_preds = {s: [] for s in EVAL_STEPS}

    # Setup prompt for Eq (2) token logit extraction in LLM-TTA
    tokenizer = model.model.tokenizer
    prompt_str = "The quality of the image is [MASK]"
    tok_mask = tokenizer(prompt_str, return_tensors="pt").to(device)
    mask_input_ids = tok_mask.input_ids
    mask_pos = (mask_input_ids == tokenizer.mask_token_id).nonzero(as_tuple=True)[1].item()"""

if init_target in content:
    content = content.replace(init_target, init_replacement)
    print("Added prompt setup in run_method_on_cached_batches.")

# Fix duplicate elif block
dup_pattern = re.compile(
    r'elif method_name == "02_LLM_TTA":\s*elif method_name == "02_LLM_TTA":.*?loss = compute_llm_tta_loss\(z_mm, pred_mm, pairwise_prefs=prefs, tau=0\.5, margin=0\.05\)',
    re.DOTALL
)

clean_llm_tta = """elif method_name == "02_LLM_TTA":
                # LLM-TTA (Bashir et al., IEEE TAI - Vinit Jakhetiya's Lab)
                # Equation (2) Softmax logit score S_I over tokens 'good' vs 'poor'
                loss = compute_llm_tta_loss(z_mm, pred_mm, s_scores_vlm=s_i_llm, tau=0.5, margin=0.05)"""

if dup_pattern.search(content):
    content = dup_pattern.sub(clean_llm_tta, content)
    print("Replaced duplicate elif block with clean LLM-TTA call.")
else:
    print("Warning: duplicate elif pattern not matched.")

# Add s_i_llm computation right before optimizer loop
opt_target = """        optimizer = torch.optim.AdamW([model.model.query_tokens], lr=lr, weight_decay=1e-4)"""

opt_replacement = """        # If running LLM-TTA, compute external LLM quality score S_I via Eq (2)
        if method_name == "02_LLM_TTA":
            s_i_llm = compute_llm_quality_scores_eq2(
                model=model,
                img_emb=img_emb,
                mask_input_ids=mask_input_ids,
                mask_pos=mask_pos,
            )
        else:
            s_i_llm = None

        optimizer = torch.optim.AdamW([model.model.query_tokens], lr=lr, weight_decay=1e-4)"""

if opt_target in content:
    content = content.replace(opt_target, opt_replacement)
    print("Added s_i_llm computation before optimizer loop.")

# 4. Update HPDv3 in load_all_evaluation_datasets
hpd3_target = """    # 7. HPDv3 (14,400 pairs / 4,133 unique images)
    print("  • Loading HPDv3 (14,400 pairs / 4,133 images)...", flush=True)
    if os.path.exists(HPDV3_PAIRS_CSV) and os.path.exists(HPDV3_UNIQUE_CSV):
        df_hpd3_pairs = pd.read_csv(HPDV3_PAIRS_CSV)
        df_hpd3_unique = pd.read_csv(HPDV3_UNIQUE_CSV)
        datasets["HPDv3 (14,400 pairs)"] = {
            "type": "hpdv3_pairwise",
            "df_pairs": df_hpd3_pairs,
            "df_unique": df_hpd3_unique,
        }"""

hpd3_replacement = """    # 7. HPDv3 (14,400 pairs / 4,133 unique images)
    print("  • Loading HPDv3 (14,400 pairs / 4,133 images)...", flush=True)
    if os.path.exists(HPDV3_PAIRS_CSV) and os.path.exists(HPDV3_UNIQUE_CSV):
        df_hpd3_pairs = pd.read_csv(HPDV3_PAIRS_CSV)
        df_hpd3_unique = pd.read_csv(HPDV3_UNIQUE_CSV)
        if os.path.exists(HPDV3_VIT_CACHE_PT):
            hpd3_vit = torch.load(HPDV3_VIT_CACHE_PT, map_location="cpu", weights_only=False)
            from run_pipeline_a_sequential_l10only_meanpool import L10OnlyMeanPoolQFormer
            from train_qformer_best_of_all_v2 import OUT_DIR
            qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
            temp_model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
            temp_model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))

            N = len(df_hpd3_unique)
            bs = 64
            hpd3_batches = []
            img_names = df_hpd3_unique["image_name"].astype(str).tolist()
            prompts = df_hpd3_unique["prompt"].fillna("").astype(str).tolist()

            for start in range(0, N, bs):
                end = min(start + bs, N)
                b_names = img_names[start:end]
                img_b = torch.stack([hpd3_vit[n].float() for n in b_names], dim=0)
                p_b = prompts[start:end]
                tok = temp_model.model.tokenizer(
                    p_b, padding="max_length", truncation=True, max_length=temp_model.max_txt_len, return_tensors="pt"
                )
                mm_m = torch.cat([
                    torch.ones(len(p_b), temp_model.num_query_token, dtype=torch.long),
                    tok.attention_mask
                ], dim=1)
                hpd3_batches.append({
                    "img_emb": img_b,
                    "input_ids": tok.input_ids,
                    "mm_mask": mm_m,
                    "has_emb": torch.zeros(len(p_b), dtype=torch.bool),
                    "tgt_embs": torch.zeros((len(p_b), 4, 50), dtype=torch.float32),
                    "w_aspect": torch.ones((len(p_b), 4), dtype=torch.float32) * 0.25,
                    "t_prompt": torch.zeros((len(p_b), 768), dtype=torch.float32),
                    "pred_zs": torch.zeros(len(p_b), dtype=torch.float32),
                })
            del temp_model
            datasets["HPDv3 (14,400 pairs)"] = {
                "type": "pairwise_preference",
                "batches": hpd3_batches,
                "df": df_hpd3_unique,
                "df_pairs": df_hpd3_pairs,
            }
        else:
            print("    [Notice] HPDv3 ViT cache not found yet. Run extract_hpdv3_test_vit_cache.py to enable HPDv3.", flush=True)"""

if hpd3_target in content:
    content = content.replace(hpd3_target, hpd3_replacement)
    print("Updated HPDv3 loader.")

with open(SCRIPT_PATH, "w") as f:
    f.write(content)
print("Saved updated benchmark script successfully!")
