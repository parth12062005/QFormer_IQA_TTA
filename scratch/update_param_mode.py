import re

SCRIPT_PATH = "/home/ovais/QFormer_IQA_TTA/scratch/benchmark_external_tta_baselines.py"

with open(SCRIPT_PATH, "r") as f:
    code = f.read()

# 1. Update EVAL_STEPS
old_eval = "EVAL_STEPS = (0, 1, 5, 10, 15, 20, 25)"
new_eval = "EVAL_STEPS = (0, 1, 2, 3, 4, 5, 10, 15, 20, 25)"
if old_eval in code:
    code = code.replace(old_eval, new_eval)
    print("Updated EVAL_STEPS to (0, 1, 2, 3, 4, 5, 10, 15, 20, 25)")

# 2. Add helper functions for parameter adaptation regimes: Query, LayerNorm, or Both
helper_code = '''
def setup_trainable_parameters(model: nn.Module, param_mode: str = "both") -> Tuple[List[nn.Parameter], Dict[str, Any]]:
    """
    Configures adaptable parameters and snapshots for episodic TTA:
      - 'query': 32 query_tokens ONLY (24,576 params)
      - 'layernorm': Q-Former LayerNorm affine weights/biases ONLY (67,584 params)
      - 'both': query_tokens + Q-Former LayerNorms (92,160 params)
    """
    for p in model.parameters():
        p.requires_grad_(False)

    trainable_params = []
    snapshots = {}

    if param_mode in ("query", "both"):
        model.model.query_tokens.requires_grad_(True)
        trainable_params.append(model.model.query_tokens)
        snapshots["query_tokens"] = model.model.query_tokens.detach().clone()

    if param_mode in ("layernorm", "both"):
        ln_params = [p for n, p in model.model.Qformer.named_parameters() if "LayerNorm" in n or "layer_norm" in n]
        for p in ln_params:
            p.requires_grad_(True)
            trainable_params.append(p)
        snapshots["layernorms"] = [(p, p.detach().clone()) for p in ln_params]

    return trainable_params, snapshots


def reset_parameters_from_snapshot(model: nn.Module, snapshots: Dict[str, Any]):
    """Restores model parameters to their initial pretrained state for episodic isolation."""
    if "query_tokens" in snapshots:
        model.model.query_tokens.copy_(snapshots["query_tokens"])
    if "layernorms" in snapshots:
        for p, s in snapshots["layernorms"]:
            p.copy_(s)
'''

# Insert helper functions before run_method_on_cached_batches
if "def setup_trainable_parameters" not in code:
    marker = "# Episodic TTA Engine"
    code = code.replace(marker, helper_code + "\n" + marker)
    print("Added setup_trainable_parameters and reset_parameters_from_snapshot.")

# 3. Update run_method_on_cached_batches signature and implementation to use param_mode
old_run_sig = """def run_method_on_cached_batches(
    method_name: str,
    model: nn.Module,
    meta_net: nn.Module,
    cached_batches: List[Dict[str, Any]],
    ssa_stats: Dict[str, torch.Tensor],
    device: torch.device,
    lr: float = 1e-3,
    max_steps: int = 25,
) -> Dict[int, np.ndarray]:
    for p in model.parameters():
        p.requires_grad_(False)
    for p in meta_net.parameters():
        p.requires_grad_(False)

    model.model.query_tokens.requires_grad_(True)
    query_snapshot = model.model.query_tokens.detach().clone()

    step_preds = {s: [] for s in EVAL_STEPS}

    # Setup prompt for Eq (2) token logit extraction in LLM-TTA
    tokenizer = model.model.tokenizer
    prompt_str = "The quality of the image is [MASK]"
    tok_mask = tokenizer(prompt_str, return_tensors="pt").to(device)
    mask_input_ids = tok_mask.input_ids
    mask_pos = (mask_input_ids == tokenizer.mask_token_id).nonzero(as_tuple=True)[1].item()"""

new_run_sig = """def run_method_on_cached_batches(
    method_name: str,
    model: nn.Module,
    meta_net: nn.Module,
    cached_batches: List[Dict[str, Any]],
    ssa_stats: Dict[str, torch.Tensor],
    device: torch.device,
    param_mode: str = "both",
    lr: float = 1e-3,
    max_steps: int = 25,
) -> Dict[int, np.ndarray]:
    for p in meta_net.parameters():
        p.requires_grad_(False)

    trainable_params, snapshots = setup_trainable_parameters(model, param_mode=param_mode)

    step_preds = {s: [] for s in EVAL_STEPS}

    # Setup prompt for Eq (2) token logit extraction in LLM-TTA
    tokenizer = model.model.tokenizer
    prompt_str = "The quality of the image is [MASK]"
    tok_mask = tokenizer(prompt_str, return_tensors="pt").to(device)
    mask_input_ids = tok_mask.input_ids
    mask_pos = (mask_input_ids == tokenizer.mask_token_id).nonzero(as_tuple=True)[1].item()"""

if old_run_sig in code:
    code = code.replace(old_run_sig, new_run_sig)
    print("Updated run_method_on_cached_batches signature to support param_mode.")
else:
    print("Warning: old_run_sig not matched directly.")

# Update reset inside batch loop
old_reset = """        with torch.no_grad():
            model.model.query_tokens.copy_(query_snapshot)
            out_zs = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=True)
            step_preds[0].append(out_zs["pred_mm"].cpu().numpy())"""

new_reset = """        with torch.no_grad():
            reset_parameters_from_snapshot(model, snapshots)
            out_zs = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=True)
            step_preds[0].append(out_zs["pred_mm"].cpu().numpy())"""

if old_reset in code:
    code = code.replace(old_reset, new_reset)
    print("Updated episodic parameter reset to use snapshots.")

# Update optimizer to use trainable_params
old_opt = """        optimizer = torch.optim.AdamW([model.model.query_tokens], lr=lr, weight_decay=1e-4)"""
new_opt = """        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)"""
if old_opt in code:
    code = code.replace(old_opt, new_opt)
    print("Updated optimizer to adapt trainable_params.")

with open(SCRIPT_PATH, "w") as f:
    f.write(code)
print("Saved update successfully!")
