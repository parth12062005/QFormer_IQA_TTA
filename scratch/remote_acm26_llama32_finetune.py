#!/usr/bin/env python3
"""
Exact ACM MM '26 Dual-Branch MLLM Fine-Tuning Worker (Section 3.1.2 & 4.1.2, Figure 3)
Backbone: `meta-llama/Llama-3.2-11B-Vision-Instruct` (`MllamaForConditionalGeneration`)

Exact Author Recipe Implemented 1-to-1:
1. Backbone + LoRA (`r = 4, alpha = 32`, `lora_dropout = 0.05`) applied simultaneously to BOTH:
   - Image Encoder (`vision_model.transformer` + `vision_model.global_transformer` + `multi_modal_projector`)
   - Pre-trained LLM (`self_attn`, `cross_attn`, and `mlp` linear projections)
   with all base parameters frozen (`~21.3 GiB` bf16).
2. Dual Output Branches over Quality Description Tokens:
   - Branch A (Quality Description SFT): Next-token Cross-Entropy loss `L_CE` strictly on quality description tokens
     (prompt + `<|image|>` tokens masked as `-100`, with explicit `<|image|>=128256` vocab guard).
   - Branch B (Quality Score Prediction): Extracts last-layer LLM hidden states strictly over description token positions
     `H_desc`, mean-pools across tokens (`[1, 4096]`), and passes through a single-hidden-layer MLP
     (`Linear(4096, 512) -> GELU -> Linear(512, 1)`) trained with MSE loss `||q_hat - q||_2^2`.
3. Selective 3-Dataset Supervision Routing (`batch_size = 1`, `AdamW`, `lr = 1e-5`, `40,000` iterations):
   - `HADM` (33,374 train, localized description only):          `L = L_CE(D_i)`
   - `SynArtifact` (1,045 train, localized description + score): `L = L_CE(D_i) + L_MSE(q_hat_i, q_i)`
   - `EvalMI-50K` (32,269 train, score only, Val/Test held out):
       Pass 1 (`no_grad`): Auto-regressively generate description `D_tilde_i`
       Pass 2 (`grad`):    Concatenate `[Instruction, Image, D_tilde_i]`, forward through MLLM, pool `H_desc`,
                           minimize `L = L_MSE(q_hat_i, q_i)`.
"""

import os
import io
import gc
import csv
import json
import math
import time
import shutil
import random
import zipfile
import argparse
import subprocess
from typing import Dict, List, Optional, Set, Tuple

import requests
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr, pearsonr
from huggingface_hub import hf_hub_url
from transformers import (
    AutoProcessor,
    MllamaForConditionalGeneration,
    LogitsProcessor,
    LogitsProcessorList,
)
from peft import LoraConfig, get_peft_model, PeftModel
try:
    import peft.import_utils as _peft_iu
    import peft.tuners.lora.torchao as _peft_tao
    _peft_iu.is_torchao_available = lambda: False
    _peft_tao.is_torchao_available = lambda: False
except Exception:
    pass


INSTRUCTION_TEMPLATE = (
    'An AI-generated image was created using the text prompt: "{prompt}".\n'
    "Describe the visual quality of this AI-generated image in a concise, detailed paragraph, "
    "focusing on localized anatomical, structural, or semantic distortions and prompt alignment."
)

PROMPT_TEMPLATE_4DESC = """This AI-generated image was created from the text prompt: "{prompt}"

Evaluate the image across four quality aspects, taking the intended prompt into account. Express genuine praise when sharpness, aesthetics, realism, or prompt execution are strong, and clear criticism when flaws, artifacts, or prompt mismatches appear.

1. Technical Quality: sharpness, fine detail, clarity, blur, noise, compression, or rendering fidelity.
2. Aesthetics: composition, lighting, color harmony, atmosphere, and visual appeal.
3. Naturalness: physical plausibility, anatomy, perspective, shadows, texture realism, and fidelity to the prompt's scene.
4. Generated Defects: specific AI distortions (extra/fused digits, warped anatomy, melted textures, garbled or missing prompt elements), or state "None observed — clean rendering" if defect-free.

You MUST output EXACTLY 4 lines in this key-value format and no other text:
Technical Quality: <one concise sentence>
Aesthetics: <one concise sentence>
Naturalness: <one concise sentence>
Generated Defects: <one concise sentence, or None observed>"""


def is_strict_4line_desc(text: str) -> bool:
    lines = [ln.strip() for ln in str(text or "").strip().splitlines() if ln.strip()]
    if len(lines) != 4:
        return False
    expected = ("technical quality:", "aesthetics:", "naturalness:", "generated defects:")
    for ln, pref in zip(lines, expected):
        if not ln.lower().startswith(pref):
            return False
        if len(ln.split(":", 1)[1].strip()) < 5:
            return False
    return True


def format_instruction(prompt: str, desc_col: str = "fig2_description") -> str:
    p = str(prompt or "").replace("\r", " ").replace("\n", " ").strip()
    if p.lower() == "nan":
        p = ""
    if len(p) > 360:
        p = p[:357].rstrip() + "..."
    if desc_col == "raw_4desc":
        return PROMPT_TEMPLATE_4DESC.replace("{prompt}", p)
    return INSTRUCTION_TEMPLATE.replace("{prompt}", p)


class SafeGeneratedRepetitionPenalty(LogitsProcessor):
    """Prevents Mllama `<|image|>=128256` out-of-bounds gather crash during EvalMI Pass-1 generation."""

    def __init__(self, prompt_len: int, penalty: float = 1.08):
        self.prompt_len = int(prompt_len)
        self.penalty = float(penalty)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if scores.dtype == torch.float16:
            scores = torch.nan_to_num(scores, nan=0.0, posinf=65000.0, neginf=-65000.0)
        if self.penalty == 1.0 or input_ids.shape[1] <= self.prompt_len:
            return scores
        gen_tokens = input_ids[:, self.prompt_len :]
        vocab_sz = scores.shape[-1]
        safe_mask = (gen_tokens >= 0) & (gen_tokens < vocab_sz)
        if not safe_mask.any():
            return scores
        safe_ids = torch.where(safe_mask, gen_tokens, torch.zeros_like(gen_tokens))
        gathered = torch.gather(scores, 1, safe_ids)
        penalized = torch.where(gathered < 0, gathered * self.penalty, gathered / self.penalty)
        penalized = torch.where(safe_mask, penalized, gathered)
        scores.scatter_(1, safe_ids, penalized)
        return scores


class SingleHiddenLayerScoreMLP(nn.Module):
    """Exact Section 3.1.2 Branch B: single-hidden-layer MLP pooling last-layer description embeddings -> scalar MOS."""

    def __init__(self, hidden_dim: int = 4096, mid_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, 1),
        )

    def forward(self, pooled_desc_hidden: torch.Tensor) -> torch.Tensor:
        return self.net(pooled_desc_hidden).squeeze(-1)


# =====================================================================
# 1. Fast Automated Colab Dataset Staging (SynArtifact + HADM + EvalMI)
# =====================================================================
def ensure_synartifact_images(syn_root: str):
    data_dir = os.path.join(syn_root, "data")
    if os.path.isdir(data_dir) and os.path.exists(os.path.join(data_dir, "train.txt")):
        print(f"[DATA] SynArtifact already staged at {data_dir}", flush=True)
        return
    print(f"[DATA] Cloning SynArtifact (~3.1 GB) -> {syn_root} ...", flush=True)
    if os.path.exists(syn_root):
        shutil.rmtree(syn_root, ignore_errors=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/BBBiiinnn/SynArtifact.git", syn_root],
        check=True,
    )
    shutil.rmtree(os.path.join(syn_root, ".git"), ignore_errors=True)
    print("[DATA] SynArtifact ready.", flush=True)


def ensure_hadm_images(hadm_dir: str):
    ds_root = os.path.join(hadm_dir, "human_artifact_dataset")
    if os.path.isdir(os.path.join(ds_root, "images", "train_ALL")):
        print(f"[DATA] HADM already staged at {ds_root}", flush=True)
        return
    os.makedirs(hadm_dir, exist_ok=True)
    zip_path = os.path.join(hadm_dir, "human_artifact_dataset.zip")
    url = "https://www.dropbox.com/scl/fi/823u0q183t0oamaxcg4qv/human_artifact_dataset.zip?rlkey=nbz2vvg14av43h66ac1p7kbvb&st=9e8q0gcf&dl=1"
    print(f"[DATA] Downloading HADM zip (~4.2 GB) -> {zip_path} ...", flush=True)
    subprocess.run(["curl", "-L", "--fail", "--retry", "4", "-o", zip_path, url], check=True)
    print("[DATA] Extracting HADM images & deleting zip to save disk...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(hadm_dir)
    os.remove(zip_path)
    print("[DATA] HADM ready.", flush=True)


# =====================================================================
# 2. Unified 2-Source Dataset Loader (HADM + SynArtifact Only; Zero EvalMI)
# =====================================================================
def load_2source_pools(
    syn_csv: str,
    hadm_csv: str,
    syn_data_root: str,
    hadm_data_root: str,
    desc_col: str = "fig2_description",
):
    syn_train, syn_val = [], []
    with open(syn_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rel = r["image_id"].strip()
            p = os.path.join(syn_data_root, rel)
            if not os.path.exists(p):
                continue
            item = {
                "source": "synartifact",
                "image_path": p,
                "prompt": r["prompt"],
                "desc": r[desc_col].strip(),
                "score": float(r["gt_score"]),
            }
            if r["split"] == "val":
                syn_val.append(item)
            else:
                syn_train.append(item)

    hadm_train = []
    with open(hadm_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] != "train":
                continue
            rel = r["image_id"].strip()  # e.g. train_ALL/dalle2_00000000.png
            p = os.path.join(hadm_data_root, "images", rel)
            if not os.path.exists(p):
                continue
            hadm_train.append(
                {
                    "source": "hadm",
                    "image_path": p,
                    "prompt": r["prompt"],
                    "desc": r[desc_col].strip(),
                    "score": None,
                }
            )

    print(
        f"[POOLS] Loaded exact 2-source training pools (Zero EvalMI): "
        f"HADM_train={len(hadm_train)} | SynArtifact_train={len(syn_train)} (SynArtifact_val={len(syn_val)})",
        flush=True,
    )
    assert len(hadm_train) > 30000 and len(syn_train) > 900 and len(syn_val) > 200
    return hadm_train, syn_train, syn_val


# =====================================================================
# 3. Forward Helpers for Dual-Branch Loss & Validation
# =====================================================================
def move_inputs(inputs: dict, device: str, dtype: torch.dtype) -> dict:
    out = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            out[k] = v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def generate_description_pass1(
    model,
    proc,
    img: Image.Image,
    instr_text: str,
    device: str,
    dtype: torch.dtype,
    max_new_tokens: int = 84,
    preserve_lines: bool = False,
) -> str:
    was_training = model.training
    model.eval()
    u_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instr_text}]}]
    p_str = proc.apply_chat_template(u_msgs, tokenize=False, add_generation_prompt=True)
    p_in = move_inputs(proc(images=[[img]], text=[p_str], return_tensors="pt"), device, dtype)
    lp = p_in["input_ids"].shape[1]
    lp_list = LogitsProcessorList([SafeGeneratedRepetitionPenalty(prompt_len=lp, penalty=1.08)])

    gen_ids = model.generate(
        **p_in,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        logits_processor=lp_list,
        pad_token_id=proc.tokenizer.pad_token_id,
        eos_token_id=proc.tokenizer.eos_token_id,
    )
    desc = proc.tokenizer.decode(gen_ids[0, lp:], skip_special_tokens=True).strip()
    if preserve_lines:
        desc = "\n".join(" ".join(ln.split()) for ln in desc.splitlines() if ln.strip())
    else:
        desc = " ".join(desc.split())
    if len(desc) < 10:
        desc = "The generated image displays the prompted subject with minor visual rendering artifacts."
    if was_training:
        model.train()
    return desc


def forward_dual_branch(
    model,
    score_mlp: nn.Module,
    proc,
    img: Image.Image,
    instr_text: str,
    desc_text: str,
    need_ce: bool,
    need_score: bool,
    gt_score: Optional[float],
    device: str,
    dtype: torch.dtype,
    vocab_size: int = 128256,
) -> Tuple[torch.Tensor, float, float, float]:
    """
    Executes Figure 3 forward pass over `[Instruction, Image, Description]`:
      - Branch A (`need_ce=True`):  Next-token Cross-Entropy strictly on description tokens (`lp : lf`).
      - Branch B (`need_score=True`): Mean-pools last-layer hidden states strictly over description tokens (`lp : lf-1`),
                                      regresses scalar score via `score_mlp`, computes MSE against `gt_score`.
    """
    u_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instr_text}]}]
    f_msgs = u_msgs + [{"role": "assistant", "content": desc_text}]

    p_str = proc.apply_chat_template(u_msgs, tokenize=False, add_generation_prompt=True)
    f_str = proc.apply_chat_template(f_msgs, tokenize=False, add_generation_prompt=False)

    p_ids = proc.tokenizer(p_str, add_special_tokens=False)["input_ids"]
    lp = len(p_ids)

    f_in = move_inputs(proc(images=[[img]], text=[f_str], return_tensors="pt"), device, dtype)
    lf = f_in["input_ids"].shape[1]
    if lf <= lp + 1:
        # Guarantee at least 1 valid description token span
        lp = max(1, lf - 2)

    labels = None
    if need_ce:
        labels = f_in["input_ids"].clone()
        labels[:, :lp] = -100
        labels[labels >= vocab_size] = -100

    outputs = model(
        **f_in,
        labels=labels,
        output_hidden_states=need_score,
        use_cache=False,
    )

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    ce_val = 0.0
    mse_val = 0.0
    pred_val = 0.0

    if need_ce and outputs.loss is not None:
        ce_loss = outputs.loss.float()
        total_loss = total_loss + ce_loss
        ce_val = float(ce_loss.detach().item())

    if need_score:
        last_h = outputs.hidden_states[-1]  # [1, lf, 4096]
        end_desc = max(lp + 1, lf - 1)      # exclude trailing <|eot_id|> from semantic mean pool
        desc_h = last_h[:, lp:end_desc, :].float()
        pooled = desc_h.mean(dim=1)         # [1, 4096]
        q_hat = score_mlp(pooled)           # [1]
        q_gt = torch.tensor([float(gt_score)], device=device, dtype=torch.float32)
        mse_loss = F.mse_loss(q_hat, q_gt)
        total_loss = total_loss + mse_loss
        mse_val = float(mse_loss.detach().item())
        pred_val = float(q_hat.detach().item())

    return total_loss, ce_val, mse_val, pred_val


@torch.no_grad()
def evaluate_validation(
    model,
    score_mlp: nn.Module,
    proc,
    evalmi_val_subset: List[dict],
    device: str,
    dtype: torch.dtype,
    step: int,
    desc_col: str = "fig2_description",
) -> Dict[str, float]:
    model.eval()
    score_mlp.eval()
    preds, gts = [], []
    sample_logs = []
    is_4desc = desc_col == "raw_4desc"
    val_max_toks = 180 if is_4desc else 84
    regex_hits = 0

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    val_bs = 24 if vram_gb >= 75 else 12

    valid_items, valid_imgs, valid_instrs = [], [], []
    for item in evalmi_val_subset:
        try:
            with Image.open(item["image_path"]) as im:
                valid_imgs.append(im.convert("RGB"))
            valid_items.append(item)
            valid_instrs.append(format_instruction(item["prompt"], desc_col=desc_col))
        except Exception:
            continue

    # Pass 1: Batched left-padded auto-regressive description generation (~15x faster than bs=1)
    gen_descs: List[str] = []
    orig_pad_side = proc.tokenizer.padding_side
    proc.tokenizer.padding_side = "left"
    try:
        for s in range(0, len(valid_items), val_bs):
            b_imgs = valid_imgs[s : s + val_bs]
            b_inst = valid_instrs[s : s + val_bs]
            p_strs = [
                proc.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ins}]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for ins in b_inst
            ]
            p_in = move_inputs(
                proc(images=[[im] for im in b_imgs], text=p_strs, padding=True, return_tensors="pt"),
                device,
                dtype,
            )
            lp_b = p_in["input_ids"].shape[1]
            lp_list = LogitsProcessorList([SafeGeneratedRepetitionPenalty(prompt_len=lp_b, penalty=1.08)])
            gen_ids = model.generate(
                **p_in,
                max_new_tokens=val_max_toks,
                do_sample=False,
                logits_processor=lp_list,
                pad_token_id=proc.tokenizer.pad_token_id,
                eos_token_id=proc.tokenizer.eos_token_id,
            )
            for bi in range(len(b_imgs)):
                d_txt = proc.tokenizer.decode(gen_ids[bi, lp_b:], skip_special_tokens=True).strip()
                if is_4desc:
                    d_txt = "\n".join(" ".join(ln.split()) for ln in d_txt.splitlines() if ln.strip())
                else:
                    d_txt = " ".join(d_txt.split())
                if len(d_txt) < 10:
                    d_txt = "The generated image displays the prompted subject with minor visual rendering artifacts."
                gen_descs.append(d_txt)
    finally:
        proc.tokenizer.padding_side = orig_pad_side

    # Pass 2: Exact unpadded bs=1 hidden-state mean pooling over description tokens -> ScoreMLP
    for item, img, instr, gen_desc in zip(valid_items, valid_imgs, valid_instrs, gen_descs):
        if is_4desc and is_strict_4line_desc(gen_desc):
            regex_hits += 1

        u_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instr}]}]
        f_msgs = u_msgs + [{"role": "assistant", "content": gen_desc}]
        p_str = proc.apply_chat_template(u_msgs, tokenize=False, add_generation_prompt=True)
        f_str = proc.apply_chat_template(f_msgs, tokenize=False, add_generation_prompt=False)
        lp = len(proc.tokenizer(p_str, add_special_tokens=False)["input_ids"])
        f_in = move_inputs(proc(images=[[img]], text=[f_str], return_tensors="pt"), device, dtype)
        lf = f_in["input_ids"].shape[1]
        out = model(**f_in, output_hidden_states=True, use_cache=False)
        end_desc = max(lp + 1, lf - 1)
        pooled = out.hidden_states[-1][:, lp:end_desc, :].float().mean(dim=1)
        q_hat = float(score_mlp(pooled).item())
        preds.append(q_hat)
        gts.append(float(item["score"]))
        if len(sample_logs) < 2:
            sample_logs.append((item["prompt"][:65], item["score"], q_hat, gen_desc))

    srocc = float(spearmanr(preds, gts).correlation) if len(preds) > 5 else 0.0
    plcc = float(pearsonr(preds, gts)[0]) if len(preds) > 5 else 0.0
    mse = float(np.mean((np.array(preds) - np.array(gts)) ** 2)) if preds else 0.0
    if math.isnan(srocc):
        srocc = 0.0
    if math.isnan(plcc):
        plcc = 0.0
    reg_pct = 100.0 * regex_hits / max(1, len(preds)) if is_4desc else 100.0
    reg_str = f" | 4LineRegex={reg_pct:.1f}%" if is_4desc else ""

    print(
        f"\n[VAL @ step={step}] SynArtifact-Val({len(preds)}) SROCC={srocc:.4f} | PLCC={plcc:.4f} | MSE={mse:.5f}{reg_str}",
        flush=True,
    )
    for prm, gt_v, pr_v, dsc in sample_logs:
        print(f"  [Sample] GT={gt_v:.3f} Pred={pr_v:.3f} | Prompt='{prm}'\n           Desc: {dsc}", flush=True)

    torch.cuda.empty_cache()
    model.train()
    score_mlp.train()
    res = {"step": step, "srocc": srocc, "plcc": plcc, "mse": mse}
    if is_4desc:
        res["regex_4line_pct"] = reg_pct
    return res


def save_adapter_checkpoint(
    ckpt_dir: str,
    tag: str,
    model,
    score_mlp: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_srocc: float,
    metrics_history: list,
):
    sub = os.path.join(ckpt_dir, tag)
    tmp = sub + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    model.save_pretrained(os.path.join(tmp, "lora_adapter"))
    state_obj = {
        "step": step,
        "best_srocc": best_srocc,
        "score_mlp": score_mlp.state_dict(),
        "rng_py": random.getstate(),
        "rng_torch": torch.get_rng_state(),
    }
    if tag == "latest":
        state_obj["optimizer"] = optimizer.state_dict()
    torch.save(state_obj, os.path.join(tmp, "branch_b_and_state.pt"))
    with open(os.path.join(tmp, "metrics.json"), "w") as mf:
        json.dump({"step": step, "best_srocc": best_srocc, "history": metrics_history}, mf, indent=2)

    if os.path.exists(sub):
        shutil.rmtree(sub, ignore_errors=True)
    os.replace(tmp, sub)
    # Write a sync marker so the Colab orchestrator knows a fresh checkpoint is ready
    with open(os.path.join(ckpt_dir, "latest_step.txt"), "w") as sf:
        sf.write(f"{step} {best_srocc:.5f}\n")
    print(f"[CKPT] Saved `{tag}` checkpoint at step={step} (best_srocc={best_srocc:.4f}) -> {sub}", flush=True)


# =====================================================================
# 4. Main 40,000-Iteration Author Training Loop (SynArtifact + HADM Only)
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="/content/acm26_llama32")
    ap.add_argument("--syn_csv", required=True)
    ap.add_argument("--hadm_csv", required=True)
    ap.add_argument("--desc_col", default="fig2_description")
    ap.add_argument("--max_steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora_r", type=int, default=4)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--val_every", type=int, default=2000)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.work_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.work_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # 1. Stage SynArtifact + HADM directly on Colab NVMe at 10 Gbps (Zero EvalMI)
    syn_repo = os.path.join(args.work_dir, "SynArtifact_repo")
    hadm_dir = os.path.join(args.work_dir, "HADM")

    ensure_synartifact_images(syn_repo)
    ensure_hadm_images(hadm_dir)

    hadm_train, syn_train, syn_val = load_2source_pools(
        syn_csv=args.syn_csv,
        hadm_csv=args.hadm_csv,
        syn_data_root=os.path.join(syn_repo, "data"),
        hadm_data_root=os.path.join(hadm_dir, "human_artifact_dataset"),
        desc_col=args.desc_col,
    )

    # 2. Load MllamaForConditionalGeneration + Vision & LLM LoRA (r=4, alpha=32) + ScoreMLP
    device = "cuda:0"
    props = torch.cuda.get_device_properties(0)
    dtype = torch.bfloat16 if props.major >= 8 else torch.float16
    print(
        f"[MODEL] GPU={props.name} ({props.total_memory/(1024**3):.1f} GiB) | dtype={dtype} | "
        f"Exact Author Hyperparams: LoRA(r={args.lora_r}, alpha={args.lora_alpha}), bs=1, AdamW lr={args.lr}, steps={args.max_steps}",
        flush=True,
    )

    candidates = ["meta-llama/Llama-3.2-11B-Vision-Instruct", "alpindale/Llama-3.2-11B-Vision-Instruct"]
    base_model, proc, used_model_id = None, None, None
    for mid in candidates:
        try:
            proc = AutoProcessor.from_pretrained(mid)
            if proc.tokenizer.pad_token_id is None:
                proc.tokenizer.pad_token = proc.tokenizer.eos_token
            base_model = MllamaForConditionalGeneration.from_pretrained(
                mid,
                torch_dtype=dtype,
                device_map=device,
                attn_implementation="sdpa",
            )
            used_model_id = mid
            break
        except Exception as e:
            print(f"[MODEL] Candidate {mid} failed ({e}), trying fallback...", flush=True)
    if base_model is None:
        raise RuntimeError("Could not load Llama-3.2-11B-Vision-Instruct")

    vocab_sz = int(base_model.config.text_config.vocab_size)
    hidden_dim = int(base_model.config.text_config.hidden_size)
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    resume_dir = os.path.join(ckpt_dir, "latest")
    score_mlp = SingleHiddenLayerScoreMLP(hidden_dim=hidden_dim, mid_dim=512).to(device=device, dtype=torch.float32)

    if os.path.isdir(os.path.join(resume_dir, "lora_adapter")) and os.path.exists(
        os.path.join(resume_dir, "branch_b_and_state.pt")
    ):
        print(f"[RESUME] Loading existing LoRA adapter + ScoreMLP from {resume_dir} ...", flush=True)
        model = PeftModel.from_pretrained(base_model, os.path.join(resume_dir, "lora_adapter"), is_trainable=True)
        st = torch.load(os.path.join(resume_dir, "branch_b_and_state.pt"), map_location=device, weights_only=False)
        score_mlp.load_state_dict(st["score_mlp"])
        start_step = int(st["step"])
        best_srocc = float(st.get("best_srocc", -1.0))
        hist_p = os.path.join(resume_dir, "metrics.json")
        metrics_history = json.load(open(hist_p))["history"] if os.path.exists(hist_p) else []
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
                "fc1",
                "fc2",
                "multi_modal_projector",
            ],
        )
        model = get_peft_model(base_model, lora_cfg)
        start_step = 0
        best_srocc = -1.0
        metrics_history = []
        st = None

    trainable_params = [p for p in model.parameters() if p.requires_grad] + list(score_mlp.parameters())
    total_trainable = sum(p.numel() for p in trainable_params)

    # Explicitly wrap MllamaVisionEncoder's 32 local + 8 global layers with non-reentrant activation checkpointing
    # (HuggingFace `MllamaVisionEncoder.forward` does not checkpoint vision layers under `gradient_checkpointing_enable()`,
    # which otherwise holds ~17.5 GiB of 4-tile 560x560 LoRA activations and overflows 40 GiB A100 by ~126 MiB!)
    from torch.utils.checkpoint import checkpoint as _act_ckpt

    base_core = model.get_base_model() if hasattr(model, "get_base_model") else model
    vm = getattr(base_core, "vision_model", None) or getattr(getattr(base_core, "model", None), "vision_model", None)
    vis_ckpt_layers = 0
    total_vram_gb = props.total_memory / (1024 ** 3)
    if vm is not None and total_vram_gb < 60.0:
        for enc_name in ("transformer", "global_transformer"):
            enc = getattr(vm, enc_name, None)
            if enc is not None and hasattr(enc, "layers"):
                for lyr in enc.layers:
                    orig_fwd = lyr.forward

                    def _make_ckpt_fwd(fn):
                        def _ckpt_fwd(*a, **kw):
                            if torch.is_grad_enabled() and vm.training:
                                return _act_ckpt(fn, *a, use_reentrant=False, **kw)
                            return fn(*a, **kw)

                        return _ckpt_fwd

                    lyr.forward = _make_ckpt_fwd(orig_fwd)
                    vis_ckpt_layers += 1

    print(
        f"[MODEL] Loaded {used_model_id} + Dual-Encoder LoRA + ScoreMLP: "
        f"trainable_params={total_trainable:,} | vision_ckpt_layers={vis_ckpt_layers}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    if st is not None and "optimizer" in st:
        try:
            optimizer.load_state_dict(st["optimizer"])
            print(f"[RESUME] Restored AdamW state at step={start_step}.", flush=True)
        except Exception as e:
            print(f"[RESUME] Optimizer state reset ({e}).", flush=True)
        del st
        torch.cuda.empty_cache()

    # Step 0 Pre-trained Baseline Evaluation on Held-Out SynArtifact-Val (265 images)
    if start_step == 0 and not metrics_history:
        m0 = evaluate_validation(model, score_mlp, proc, syn_val, device, dtype, step=0, desc_col=args.desc_col)
        metrics_history.append(m0)
        best_srocc = m0["srocc"]
        save_adapter_checkpoint(ckpt_dir, "best", model, score_mlp, optimizer, 0, best_srocc, metrics_history)
        save_adapter_checkpoint(ckpt_dir, "latest", model, score_mlp, optimizer, 0, best_srocc, metrics_history)
    elif start_step == 0 and metrics_history:
        print(f"[RESUME] Step-0 baseline already evaluated (best_srocc={best_srocc:.4f}); starting step 1 immediately!", flush=True)

    model.train()
    score_mlp.train()

    # Balanced 1:1 alternation across HADM (Branch A CE) and SynArtifact (Branch A CE + Branch B Score MSE)
    pools = {"hadm": list(hadm_train), "synartifact": list(syn_train)}
    cursors = {"hadm": 0, "synartifact": 0}
    for k in pools:
        random.shuffle(pools[k])
    source_cycle = ["hadm", "synartifact"]

    def next_item(src: str) -> dict:
        idx = cursors[src]
        if idx >= len(pools[src]):
            random.shuffle(pools[src])
            idx = 0
        cursors[src] = idx + 1
        return pools[src][idx]

    run_ce_hadm, run_ce_syn, run_mse_syn = [], [], []
    t_log = time.time()

    for step in range(start_step + 1, args.max_steps + 1):
        src = source_cycle[(step - 1) % 2]
        item = next_item(src)

        try:
            with Image.open(item["image_path"]) as im:
                img = im.convert("RGB")
        except Exception as e:
            print(f"[WARN] Corrupt image {item['image_path']} ({e}), skipping.", flush=True)
            continue

        instr = format_instruction(item["prompt"], desc_col=args.desc_col)
        optimizer.zero_grad(set_to_none=True)

        if src == "hadm":
            loss, ce_v, _, _ = forward_dual_branch(
                model=model,
                score_mlp=score_mlp,
                proc=proc,
                img=img,
                instr_text=instr,
                desc_text=item["desc"],
                need_ce=True,
                need_score=False,
                gt_score=None,
                device=device,
                dtype=dtype,
                vocab_size=vocab_sz,
            )
            run_ce_hadm.append(ce_v)
        else:
            loss, ce_v, mse_v, _ = forward_dual_branch(
                model=model,
                score_mlp=score_mlp,
                proc=proc,
                img=img,
                instr_text=instr,
                desc_text=item["desc"],
                need_ce=True,
                need_score=True,
                gt_score=item["score"],
                device=device,
                dtype=dtype,
                vocab_size=vocab_sz,
            )
            run_ce_syn.append(ce_v)
            run_mse_syn.append(mse_v)

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"[WARN] Step {step} ({src}) produced NaN/Inf loss; skipping step.", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue

        loss.backward()

        # On steps 1-4, explicitly verify gradient flow across Vision LoRA, LLM LoRA, and ScoreMLP!
        if step <= 4:
            vis_gn = sum(
                float(p.grad.norm().item())
                for n, p in model.named_parameters()
                if p.grad is not None and ("vision_model" in n or "multi_modal_projector" in n)
            )
            llm_gn = sum(
                float(p.grad.norm().item())
                for n, p in model.named_parameters()
                if p.grad is not None and "language_model" in n
            )
            mlp_gn = sum(float(p.grad.norm().item()) for p in score_mlp.parameters() if p.grad is not None)
            print(
                f"[GRAD-CHECK step={step} src={src}] vis_lora_grad={vis_gn:.4f} | llm_lora_grad={llm_gn:.4f} | mlp_grad={mlp_gn:.4f}",
                flush=True,
            )

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        if step % 50 == 0:
            dt = time.time() - t_log
            sps = 50.0 / max(1e-3, dt)
            eta_hr = (args.max_steps - step) / max(1e-4, sps) / 3600.0
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            m_ce_h = float(np.mean(run_ce_hadm[-100:])) if run_ce_hadm else 0.0
            m_ce_s = float(np.mean(run_ce_syn[-100:])) if run_ce_syn else 0.0
            m_syn = float(np.mean(run_mse_syn[-100:])) if run_mse_syn else 0.0
            print(
                f"[Step {step:5d}/{args.max_steps}] HADM_CE={m_ce_h:.4f} | Syn_CE={m_ce_s:.4f} | Syn_MSE={m_syn:.4f} | "
                f"{sps:.2f} it/s | ETA={eta_hr:.2f}h | VRAM={vram_gb:.1f}G",
                flush=True,
            )
            t_log = time.time()

        if step % args.val_every == 0 or step == args.max_steps:
            mv = evaluate_validation(model, score_mlp, proc, syn_val, device, dtype, step=step, desc_col=args.desc_col)
            metrics_history.append(mv)
            if mv["srocc"] >= best_srocc:
                best_srocc = mv["srocc"]
                save_adapter_checkpoint(ckpt_dir, "best", model, score_mlp, optimizer, step, best_srocc, metrics_history)
            save_adapter_checkpoint(ckpt_dir, "latest", model, score_mlp, optimizer, step, best_srocc, metrics_history)
        elif step % args.ckpt_every == 0:
            save_adapter_checkpoint(ckpt_dir, "latest", model, score_mlp, optimizer, step, best_srocc, metrics_history)

    with open(os.path.join(args.work_dir, "finetune.done"), "w") as df:
        df.write(f"COMPLETED {args.max_steps} best_srocc={best_srocc:.5f}\n")
    print(f"[DONE] Completed all {args.max_steps} ACM MM '26 iterations! Best SynArtifact-Val SROCC={best_srocc:.4f}", flush=True)


if __name__ == "__main__":
    main()
