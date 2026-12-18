#!/usr/bin/env python3
"""
Updates scratch/benchmark_external_tta_baselines.py to wire in Qwen-VL S_I scores
directly from /home/ovais/QFormer_IQA_TTA/scratch/qwen_llm_tta_scores.pt
"""

import re

BENCH_FILE = "/home/ovais/QFormer_IQA_TTA/scratch/benchmark_external_tta_baselines.py"

with open(BENCH_FILE, "r") as f:
    code = f.read()

# 1. Add constant
if "QWEN_LLM_SCORES_PT =" not in code:
    code = code.replace(
        'HPDV3_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/hpdv3_test_vit_cache.pt"\n',
        'HPDV3_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/hpdv3_test_vit_cache.pt"\nQWEN_LLM_SCORES_PT = "/home/ovais/QFormer_IQA_TTA/scratch/qwen_llm_tta_scores.pt"\n'
    )

# 2. In run_method_on_cached_batches, remove old prompt mask setup and use batch.get("s_i_llm")
old_mask_setup = """    # Setup prompt for Eq (2) token logit extraction in LLM-TTA
    tokenizer = model.model.tokenizer
    prompt_str = "The quality of the image is [MASK]"
    tok_mask = tokenizer(prompt_str, return_tensors="pt").to(device)
    mask_input_ids = tok_mask.input_ids
    mask_pos = (mask_input_ids == tokenizer.mask_token_id).nonzero(as_tuple=True)[1].item()"""

if old_mask_setup in code:
    code = code.replace(old_mask_setup, "    # Precomputed Qwen-VL S_I scores are attached directly to each batch")

old_s_i_call = """        # If running LLM-TTA, compute external LLM quality score S_I via Eq (2)
        if method_name == "02_LLM_TTA":
            s_i_llm = compute_llm_quality_scores_eq2(
                model=model,
                img_emb=img_emb,
                mask_input_ids=mask_input_ids,
                mask_pos=mask_pos,
            )
        else:
            s_i_llm = None"""

new_s_i_call = """        # Retrieve external VLM quality score S_I (Eq. 2) for LLM-TTA
        s_i_llm = batch.get("s_i_llm", torch.ones(B) * 0.5).to(device)"""

if old_s_i_call in code:
    code = code.replace(old_s_i_call, new_s_i_call)

# 3. In load_all_evaluation_datasets, load qwen_scores and populate each dataset
old_load_start = 'def load_all_evaluation_datasets(device: torch.device) -> Dict[str, Dict[str, Any]]:\n    print("\\n[Data-Loader] Loading evaluation datasets & caches...", flush=True)\n    datasets = {}'

new_load_start = """def load_all_evaluation_datasets(device: torch.device) -> Dict[str, Dict[str, Any]]:
    print("\\n[Data-Loader] Loading evaluation datasets & caches...", flush=True)
    datasets = {}

    qwen_scores = torch.load(QWEN_LLM_SCORES_PT, map_location="cpu", weights_only=False) if os.path.exists(QWEN_LLM_SCORES_PT) else {}
    print(f"  • Loaded {len(qwen_scores)} precomputed Qwen-VL LLM-TTA quality scores.", flush=True)"""

if old_load_start in code:
    code = code.replace(old_load_start, new_load_start)

# EvalMI batch population
old_evalmi = """    # 1. EvalMI-Test (800)
    print("  • Loading EvalMI-Test (800)...", flush=True)
    d_evalmi = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    datasets["EvalMI-Test (800)"] = {
        "type": "scalar_mos",
        "batches": d_evalmi["cached_batches"],
        "gt": d_evalmi["gt"].numpy(),
        "df": d_evalmi["df"],
    }"""

new_evalmi = """    # 1. EvalMI-Test (800)
    print("  • Loading EvalMI-Test (800)...", flush=True)
    d_evalmi = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    df_evalmi = d_evalmi["df"]
    for b in d_evalmi["cached_batches"]:
        b_names = df_evalmi["image_name"].iloc[b["idxs"]].astype(str).tolist()
        b["s_i_llm"] = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
    datasets["EvalMI-Test (800)"] = {
        "type": "scalar_mos",
        "batches": d_evalmi["cached_batches"],
        "gt": d_evalmi["gt"].numpy(),
        "df": df_evalmi,
    }"""

if old_evalmi in code:
    code = code.replace(old_evalmi, new_evalmi)

# A20K & AGHI
old_bundle = """    # 2 & 3. AGIQA-20K (1,320) & AGHI-QA (800)
    print("  • Loading AGIQA-20K (1,320) & AGHI-QA (800)...", flush=True)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    d_a20k = bundle["a20k_data"]
    datasets["AGIQA-20K (1,320)"] = {
        "type": "scalar_mos",
        "batches": d_a20k["cached_batches"],
        "gt": d_a20k["gt"].numpy(),
        "df": d_a20k["df"],
    }

    d_aghi = bundle["aghi_data"]
    datasets["AGHI-QA (800)"] = {
        "type": "scalar_mos",
        "batches": d_aghi["cached_batches"],
        "gt": d_aghi["gt"].numpy(),
        "df": d_aghi["df"],
    }
    del bundle"""

new_bundle = """    # 2 & 3. AGIQA-20K (1,320) & AGHI-QA (800)
    print("  • Loading AGIQA-20K (1,320) & AGHI-QA (800)...", flush=True)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    d_a20k = bundle["a20k_data"]
    df_a20k = d_a20k["df"]
    for b in d_a20k["cached_batches"]:
        b_names = df_a20k["image_name"].iloc[b["idxs"]].astype(str).tolist()
        b["s_i_llm"] = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
    datasets["AGIQA-20K (1,320)"] = {
        "type": "scalar_mos",
        "batches": d_a20k["cached_batches"],
        "gt": d_a20k["gt"].numpy(),
        "df": df_a20k,
    }

    d_aghi = bundle["aghi_data"]
    df_aghi = d_aghi["df"]
    for b in d_aghi["cached_batches"]:
        b_names = df_aghi["image_name"].iloc[b["idxs"]].astype(str).tolist()
        b["s_i_llm"] = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
    datasets["AGHI-QA (800)"] = {
        "type": "scalar_mos",
        "batches": d_aghi["cached_batches"],
        "gt": d_aghi["gt"].numpy(),
        "df": df_aghi,
    }
    del bundle"""

if old_bundle in code:
    code = code.replace(old_bundle, new_bundle)

# Q-Eval
old_qeval = """    # 4. Q-Eval Full (8,566)
    print("  • Loading Q-Eval Full (8,566)...", flush=True)
    d_qeval = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    datasets["Q-Eval Full (8,566)"] = {
        "type": "scalar_mos",
        "batches": d_qeval["cached_batches"],
        "gt": d_qeval["gt"].numpy(),
        "df": d_qeval["df"],
    }"""

new_qeval = """    # 4. Q-Eval Full (8,566)
    print("  • Loading Q-Eval Full (8,566)...", flush=True)
    d_qeval = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    df_qeval = d_qeval["df"]
    for b in d_qeval["cached_batches"]:
        b_names = df_qeval["image_name"].iloc[b["idxs"]].astype(str).tolist()
        b["s_i_llm"] = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
    datasets["Q-Eval Full (8,566)"] = {
        "type": "scalar_mos",
        "batches": d_qeval["cached_batches"],
        "gt": d_qeval["gt"].numpy(),
        "df": df_qeval,
    }"""

if old_qeval in code:
    code = code.replace(old_qeval, new_qeval)

# A3K
old_a3k_append = """            tgt_b = torch.stack([a3k_ae50[n].float() if n in a3k_ae50 else torch.zeros(4, 50) for n in b_names], dim=0)
            a3k_batches.append({
                "img_emb": img_b,
                "input_ids": tok.input_ids,
                "mm_mask": mm_m,
                "has_emb": torch.tensor([n in a3k_ae50 for n in b_names], dtype=torch.bool),
                "tgt_embs": tgt_b,
                "w_aspect": torch.ones((len(p_b), 4), dtype=torch.float32) * 0.25,
                "t_prompt": torch.zeros((len(p_b), 768), dtype=torch.float32),
                "pred_zs": torch.zeros(len(p_b), dtype=torch.float32),
            })"""

new_a3k_append = """            tgt_b = torch.stack([a3k_ae50[n].float() if n in a3k_ae50 else torch.zeros(4, 50) for n in b_names], dim=0)
            s_i_b = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
            a3k_batches.append({
                "img_emb": img_b,
                "input_ids": tok.input_ids,
                "mm_mask": mm_m,
                "has_emb": torch.tensor([n in a3k_ae50 for n in b_names], dtype=torch.bool),
                "tgt_embs": tgt_b,
                "w_aspect": torch.ones((len(p_b), 4), dtype=torch.float32) * 0.25,
                "t_prompt": torch.zeros((len(p_b), 768), dtype=torch.float32),
                "pred_zs": torch.zeros(len(p_b), dtype=torch.float32),
                "s_i_llm": s_i_b,
            })"""

if old_a3k_append in code:
    code = code.replace(old_a3k_append, new_a3k_append)

# HPDv2
old_hpd2 = """    # 6. HPDv2 (7,725 pairs / 3,539 unique images)
    print("  • Loading HPDv2 (7,725 pairs / 3,539 images)...", flush=True)
    d_hpd2 = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_hpd2_pairs = pd.read_csv(HPD_CSV)
    df_hpd2_pairs.columns = df_hpd2_pairs.columns.str.strip()
    datasets["HPDv2 (7,725 pairs)"] = {
        "type": "pairwise_preference",
        "batches": d_hpd2["cached_batches"],
        "df": d_hpd2["df"],
        "df_pairs": df_hpd2_pairs,
    }"""

new_hpd2 = """    # 6. HPDv2 (7,725 pairs / 3,539 unique images)
    print("  • Loading HPDv2 (7,725 pairs / 3,539 images)...", flush=True)
    d_hpd2 = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_hpd2 = d_hpd2["df"]
    for b in d_hpd2["cached_batches"]:
        b_names = df_hpd2["image_name"].iloc[b["idxs"]].astype(str).tolist()
        b["s_i_llm"] = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
    df_hpd2_pairs = pd.read_csv(HPD_CSV)
    df_hpd2_pairs.columns = df_hpd2_pairs.columns.str.strip()
    datasets["HPDv2 (7,725 pairs)"] = {
        "type": "pairwise_preference",
        "batches": d_hpd2["cached_batches"],
        "df": df_hpd2,
        "df_pairs": df_hpd2_pairs,
    }"""

if old_hpd2 in code:
    code = code.replace(old_hpd2, new_hpd2)

# HPDv3
old_hpd3_append = """                hpd3_batches.append({
                    "img_emb": img_b,
                    "input_ids": tok.input_ids,
                    "mm_mask": mm_m,
                    "has_emb": torch.zeros(len(p_b), dtype=torch.bool),
                    "tgt_embs": torch.zeros((len(p_b), 4, 50), dtype=torch.float32),
                    "w_aspect": torch.ones((len(p_b), 4), dtype=torch.float32) * 0.25,
                    "t_prompt": torch.zeros((len(p_b), 768), dtype=torch.float32),
                    "pred_zs": torch.zeros(len(p_b), dtype=torch.float32),
                })"""

new_hpd3_append = """                s_i_b = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
                hpd3_batches.append({
                    "img_emb": img_b,
                    "input_ids": tok.input_ids,
                    "mm_mask": mm_m,
                    "has_emb": torch.zeros(len(p_b), dtype=torch.bool),
                    "tgt_embs": torch.zeros((len(p_b), 4, 50), dtype=torch.float32),
                    "w_aspect": torch.ones((len(p_b), 4), dtype=torch.float32) * 0.25,
                    "t_prompt": torch.zeros((len(p_b), 768), dtype=torch.float32),
                    "pred_zs": torch.zeros(len(p_b), dtype=torch.float32),
                    "s_i_llm": s_i_b,
                })"""

if old_hpd3_append in code:
    code = code.replace(old_hpd3_append, new_hpd3_append)

with open(BENCH_FILE, "w") as f:
    f.write(code)

print("Successfully updated benchmark_external_tta_baselines.py with Qwen-VL S_I score wiring!")
