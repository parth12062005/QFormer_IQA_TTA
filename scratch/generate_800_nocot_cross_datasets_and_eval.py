#!/usr/bin/env python3
"""
End-to-End 800-per-Dataset Non-CoT Cross-Dataset Extraction & Final Layer-10 Q-Former TTA Evaluation
====================================================================================================
1. Waits cleanly if `run_nocot_qwen3vl_sae_and_layer10_qformer.py` is still finishing on GPU.
2. Deterministically builds 800-image test manifests (`SEED = 42`) for each cross-eval dataset:
   - AGHI-QA (800 test images)
   - AGIQA-20K / A20K (800 test images)
   - Q-Eval (800 test images)
3. Generates 100% strict 4-line Non-CoT (`thinking = ""`) descriptions using `Qwen/Qwen3-VL-8B-Instruct`
   with the exact bipolar prompt-conditioned `PROMPT_TEMPLATE` used on the 32K EvalMI training set.
4. Extracts 1024D `EVA01-g-14` text embeddings and projects them through the trained Non-CoT SAE-50
   (`linear50`) encoders into `[4, 50]` embeddings, benchmarking standalone Cross-Dataset SAE-50 SRCC/PLCC
   (CoT vs. Non-CoT descriptions on the exact same 800 images per dataset).
5. Runs the final 4-way Layer-10 Tapped Q-Former evaluation (Zero-Shot & 5-Step `Desc + 0.5 ITC` TTA)
   across `AGHI-QA (800)`, `AGIQA-20K (800)`, and `Q-Eval (800)`.
"""

import os
import re
import gc
import sys
import time
import json
import random
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from PIL import Image
from tqdm import tqdm
from scipy.stats import spearmanr, pearsonr
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    LogitsProcessor,
    LogitsProcessorList,
    StoppingCriteria,
    StoppingCriteriaList,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ASPECTS = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
ASPECT_KEYS = ["technical", "aesthetics", "naturalness", "defects"]

SPLIT_BASE = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files"
COT_CROSS_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc"
NOCOT_CROSS_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc_nocot"
os.makedirs(NOCOT_CROSS_DIR, exist_ok=True)

COT_SAE_DIR = "/home/ovais/xaigd_work/evalmi_10_samples/linear50"
NOCOT_OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_nocot_qwen3vl_attnpool_layer10_seed42"
STAGE14_JSON = f"{NOCOT_OUT_DIR}/cot_vs_nocot_layer10_full_comparison.json"

COT_L10_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_layer10_seed42/best_layer10.pth"
NOCOT_L10_CKPT = f"{NOCOT_OUT_DIR}/best_layer10.pth"
CROSS_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/cross3_vit_cache.pt"

FINAL_800_JSON = f"{NOCOT_OUT_DIR}/final_800each_nocot_cross_eval_comparison.json"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_srcc_plcc(preds, gts):
    preds = np.asarray(preds, dtype=np.float64)
    gts = np.asarray(gts, dtype=np.float64)
    if len(preds) < 2 or np.std(preds) < 1e-12 or np.std(gts) < 1e-12:
        return 0.0, 0.0
    srcc, _ = spearmanr(preds, gts)
    plcc, _ = pearsonr(preds, gts)
    return float(0.0 if np.isnan(srcc) else srcc), float(0.0 if np.isnan(plcc) else plcc)


# ==============================================================================
# 0. WAIT FOR PREVIOUS TRAINING JOB IF STILL RUNNING
# ==============================================================================
def wait_for_stage14_completion():
    if os.path.exists(STAGE14_JSON) and os.path.exists(NOCOT_L10_CKPT):
        print(f"[WAIT-CHECK] Stage 1-4 output JSON already exists: {STAGE14_JSON}", flush=True)
        return
    print(f"[WAIT-CHECK] Waiting for `run_nocot_qwen3vl_sae_and_layer10_qformer.py` to write {STAGE14_JSON}...", flush=True)
    while not os.path.exists(STAGE14_JSON):
        time.sleep(10)
    time.sleep(3)
    print("[WAIT-CHECK] Previous job completed! Proceeding with 800-per-dataset Non-CoT generation.", flush=True)


# ==============================================================================
# 1. EXACT BIPOLAR NON-COT PROMPT & 3-STAGE 100% 4-LINE REGEX PARSER
# ==============================================================================
PROMPT_TEMPLATE = """This AI-generated image was created from the text prompt: "{gen_prompt}"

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

RETRY_EXTRA_INSTRUCTION = (
    "\n\nCRITICAL FORMAT REMINDER: Keep each aspect to ONE concise sentence on a single line. "
    "Start immediately with 'Technical Quality:' and output all 4 lines completely."
)

HEADER_RE = re.compile(
    r"(?:^|\n)[ \t|>\#\-*\d.)]*(?P<key>Technical Quality|Aesthetics|Naturalness|Generated Defects)[ \t]*:[ \t]*",
    re.IGNORECASE,
)

DANGLING_WORD_RE = re.compile(
    r"\b(the|a|an|and|or|of|in|on|at|to|for|with|by|from|as|is|are|was|were|be|been|into|near|"
    r"above|below|under|over|between|such|including|like|their|its|his|her|shows|appears|resembles|"
    r"exhibits|indicating|suggesting|while|whereas|without|within|through|around|towards|e\.g\.|i\.e\.)$",
    re.IGNORECASE,
)

PROMPT_ECHO_PHRASES = (
    "<one concise sentence",
    "one concise sentence>",
    "<concise assessment",
    "<specific ai distortions",
)

TRAILING_CHATTER_PREFIXES = (
    "overall,",
    "overall:",
    "in summary",
    "summary:",
    "conclusion:",
    "note:",
    "disclaimer:",
    "---",
)


def format_vlm_prompt(gen_prompt: str, extra_suffix: str = "") -> str:
    clean_p = "" if gen_prompt is None else str(gen_prompt).replace("\r", " ").replace("\n", " ").strip()
    if clean_p.lower() == "nan":
        clean_p = ""
    return PROMPT_TEMPLATE.replace("{gen_prompt}", clean_p) + extra_suffix


def clean_single_line_text(val: str) -> str:
    val = val.replace("**", "").replace("__", "").replace("`", "")
    val = re.sub(r"^\s*[|>\#\-*]+\s*", "", val)
    val = re.sub(r"\s*[|]+\s*$", "", val)
    val = re.sub(r"\s+", " ", val).strip()
    return val


def check_aspect_value(aspect: str, val: str) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    if len(s) < 2:
        return False
    low = s.lower()
    if low in {"nan", "null", "n/a", ":", "-", "|", '"', "'", ".", "..", "..."}:
        return False
    for echo in PROMPT_ECHO_PHRASES:
        if echo in low:
            return False
    if s.endswith((",", ";", ":", "-", "/")):
        return False
    if DANGLING_WORD_RE.search(s):
        return False
    return True


def parse_4aspect_text(raw_text: str, hit_max_tokens: bool = False) -> Tuple[bool, Dict[str, str], str]:
    empty = {k: "" for k in ASPECTS}
    if not isinstance(raw_text, str) or not raw_text.strip():
        return False, empty, ""

    cleaned = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("**", "").replace("__", "").replace("`", "").strip()
    matches = list(HEADER_RE.finditer(cleaned))
    if not matches:
        return False, empty, cleaned

    canonical_key = {k.lower(): k for k in ASPECTS}
    extracted: Dict[str, str] = {}

    for idx, m in enumerate(matches):
        k_norm = canonical_key.get(m.group("key").strip().lower())
        if not k_norm or k_norm in extracted:
            continue
        seg_start = m.end()
        seg_end = matches[idx + 1].start() if (idx + 1 < len(matches)) else len(cleaned)
        seg = cleaned[seg_start:seg_end]

        sub_lines = []
        for raw_ln in seg.split("\n"):
            ln_s = raw_ln.strip()
            if not ln_s:
                if k_norm == "Generated Defects" and sub_lines:
                    break
                continue
            ln_clean = clean_single_line_text(ln_s)
            if not ln_clean or set(ln_clean) <= {"-", "|", "=", "*"}:
                continue
            if k_norm == "Generated Defects" and sub_lines and ln_clean.lower().startswith(TRAILING_CHATTER_PREFIXES):
                break
            sub_lines.append(ln_clean)

        val = "; ".join(sub_lines).strip()
        if val.lower().rstrip(".") == "none" and k_norm != "Aesthetics":
            val = "None observed"
        extracted[k_norm] = val

    if not all(k in extracted for k in ASPECTS):
        return False, {k: extracted.get(k, "") for k in ASPECTS}, cleaned

    if hit_max_tokens:
        return False, extracted, cleaned

    for k in ASPECTS:
        if not check_aspect_value(k, extracted[k]):
            return False, extracted, cleaned

    norm_raw = "\n".join(f"{k}: {extracted[k]}" for k in ASPECTS)
    return True, extracted, norm_raw


def collect_eos_token_ids(model, tokenizer) -> Set[int]:
    ids: Set[int] = set()
    for src in (getattr(tokenizer, "eos_token_id", None), getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(src, int) and src >= 0:
            ids.add(src)
        elif isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int) and x >= 0:
                    ids.add(x)
    return ids


class FourLineBatchStop(StoppingCriteria):
    def __init__(self, tokenizer, prompt_len: int, eos_ids: Set[int], check_every: int = 5):
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.eos_ids = eos_ids
        self.check_every = check_every
        self.step = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        self.step += 1
        gen_len = input_ids.shape[1] - self.prompt_len
        if gen_len < 24 or (self.step % self.check_every != 0):
            return False

        gen_slice = input_ids[:, self.prompt_len :]
        need_decode_indices = []
        for b in range(gen_slice.shape[0]):
            row_list = gen_slice[b].tolist()
            if not any(eid in row_list for eid in self.eos_ids):
                need_decode_indices.append(b)

        if not need_decode_indices:
            return True

        texts = self.tokenizer.batch_decode(gen_slice[need_decode_indices], skip_special_tokens=True)
        for t in texts:
            idx = t.lower().find("generated defects:")
            if idx == -1:
                return False
            after = t[idx + len("generated defects:") :].lstrip(" \t\r\n")
            if "\n" not in after:
                return False
            if len(after.split("\n", 1)[0].strip()) < 2:
                return False
        return True


class SafeGeneratedRepetitionPenalty(LogitsProcessor):
    def __init__(self, prompt_len: int, penalty: float = 1.0):
        self.prompt_len = int(prompt_len)
        self.penalty = float(penalty)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        out = torch.nan_to_num(scores.float(), nan=-1e4, posinf=1e4, neginf=-1e4)
        if self.penalty != 1.0 and input_ids.shape[1] > self.prompt_len:
            gen_ids = input_ids[:, self.prompt_len :]
            vocab_n = out.shape[-1]
            valid_mask = (gen_ids >= 0) & (gen_ids < vocab_n)
            safe_ids = gen_ids.clamp(min=0, max=vocab_n - 1)
            gathered = torch.gather(out, 1, safe_ids)
            penalized = torch.where(gathered < 0, gathered * self.penalty, gathered / self.penalty)
            penalized = torch.where(valid_mask, penalized, gathered)
            out.scatter_(1, safe_ids, penalized)
        return out.to(dtype=scores.dtype)


class FolderImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_root: str):
        self.rows = df.to_dict("records")
        self.img_root = img_root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        nm = str(r["image_name"])
        img = Image.open(os.path.join(self.img_root, nm)).convert("RGB")
        return nm, str(r.get("prompt", "")), img


def collate_pil(batch):
    names = [b[0] for b in batch]
    prompts = [b[1] for b in batch]
    imgs = [b[2] for b in batch]
    return names, prompts, imgs


class BucketBatchSampler(Sampler[List[int]]):
    def __init__(self, sizes: List[Tuple[int, int]], base_bs: int = 12):
        self.sizes = sizes
        self.base_bs = base_bs
        buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for idx, sz in enumerate(sizes):
            buckets[sz].append(idx)
        self.batches: List[List[int]] = []
        for (w, h), idxs in sorted(buckets.items(), key=lambda kv: kv[0][0] * kv[0][1]):
            for s in range(0, len(idxs), self.base_bs):
                self.batches.append(idxs[s : s + self.base_bs])

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def build_qwen_inputs(proc, imgs: List[Image.Image], gen_prompts: List[str], device: str, dtype: torch.dtype, extra_suffix: str = "", assistant_prefix: str = ""):
    prompt_texts = [format_vlm_prompt(gp, extra_suffix=extra_suffix) for gp in gen_prompts]
    msgs = [
        [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": pt}]}]
        for im, pt in zip(imgs, prompt_texts)
    ]
    texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) + assistant_prefix for m in msgs]
    inputs = proc(text=texts, images=imgs, padding=True, return_tensors="pt")
    moved = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            if v.is_floating_point():
                moved[k] = v.to(device=device, dtype=dtype, non_blocking=True)
            else:
                moved[k] = v.to(device=device, non_blocking=True)
        else:
            moved[k] = v
    return moved


def prefix_guided_4aspect_single(model, proc, img: Image.Image, gen_prompt: str, device: str, dtype: torch.dtype) -> Tuple[bool, Dict[str, str], str]:
    built_pairs: List[Tuple[str, str]] = []
    for asp in ASPECTS:
        prefix = "".join(f"{pa}: {pv}\n" for pa, pv in built_pairs) + f"{asp}: "
        chosen_val = ""
        for attempt_cfg, rep_p in (
            ({"do_sample": False, "max_new_tokens": 75}, 1.12),
            ({"do_sample": True, "temperature": 0.45, "top_p": 0.9, "max_new_tokens": 75}, 1.18),
        ):
            inputs_p = build_qwen_inputs(proc, [img], [gen_prompt], device, dtype, extra_suffix=RETRY_EXTRA_INSTRUCTION, assistant_prefix=prefix)
            plen = inputs_p["input_ids"].shape[1]
            lp = LogitsProcessorList([SafeGeneratedRepetitionPenalty(plen, rep_p)])
            with torch.inference_mode():
                gen_ids = model.generate(**inputs_p, logits_processor=lp, **attempt_cfg)
            seg_text = proc.batch_decode(gen_ids[:, plen:], skip_special_tokens=True)[0]
            del inputs_p, gen_ids

            for raw_ln in seg_text.splitlines():
                c_ln = clean_single_line_text(raw_ln)
                if not c_ln:
                    continue
                if c_ln.lower().startswith(f"{asp.lower()}:"):
                    c_ln = c_ln[len(asp) + 1 :].strip()
                if any(c_ln.lower().startswith(f"{oa.lower()}:") for oa in ASPECTS):
                    break
                if c_ln.lower().rstrip(".") == "none" and asp != "Aesthetics":
                    c_ln = "None observed"
                if check_aspect_value(asp, c_ln):
                    chosen_val = c_ln
                    break
            if chosen_val:
                break

        if not chosen_val:
            lead = "The composition shows " if asp == "Aesthetics" else ""
            inputs_p = build_qwen_inputs(proc, [img], [gen_prompt], device, dtype, extra_suffix=RETRY_EXTRA_INSTRUCTION, assistant_prefix=prefix + lead)
            plen = inputs_p["input_ids"].shape[1]
            lp = LogitsProcessorList([SafeGeneratedRepetitionPenalty(plen, 1.25)])
            with torch.inference_mode():
                gen_ids = model.generate(**inputs_p, max_new_tokens=40, do_sample=False, logits_processor=lp)
            seg_text = lead + proc.batch_decode(gen_ids[:, plen:], skip_special_tokens=True)[0]
            del inputs_p, gen_ids
            first_sent = clean_single_line_text(seg_text.splitlines()[0] if seg_text.splitlines() else seg_text)
            first_sent = first_sent.rstrip(",;:-/ ")
            if not first_sent.endswith((".", "!")):
                first_sent = first_sent + "."
            chosen_val = first_sent

        built_pairs.append((asp, chosen_val))

    assembled_raw = "\n".join(f"{pa}: {pv}" for pa, pv in built_pairs)
    ok, parsed, norm_raw = parse_4aspect_text(assembled_raw, hit_max_tokens=False)
    return ok, parsed, norm_raw


# ==============================================================================
# 2. BUILD 800-IMAGE MANIFESTS & EXTRACT NON-COT QWEN3-VL-8B DESCRIPTIONS
# ==============================================================================
def build_800_cross_manifests():
    cross_vit_cache = torch.load(CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    configs = [
        (
            "AGHI-QA",
            f"{COT_CROSS_DIR}/AGHI-QA_4desc.csv",
            f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv",
            "/home/ovais/dataset_extract/AGHI-QA/images/images",
            f"{NOCOT_CROSS_DIR}/AGHI-QA_800_nocot_4desc.csv",
            800,
        ),
        (
            "A20K",
            f"{COT_CROSS_DIR}/A20K_4desc.csv",
            f"{SPLIT_BASE}/A20K_new/A20k_test_full_gen_responses_PT1_normalized.csv"
            if os.path.exists(f"{SPLIT_BASE}/A20K_new/A20k_test_full_gen_responses_PT1_normalized.csv")
            else f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv",
            "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/agiqa-20k/AIGCQA-30K-Image/train",
            f"{NOCOT_CROSS_DIR}/A20K_800_nocot_4desc.csv",
            800,
        ),
        (
            "Q-Eval",
            f"{COT_CROSS_DIR}/Q-Eval_4desc.csv",
            f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv",
            "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/Q-Eval-100K",
            f"{NOCOT_CROSS_DIR}/Q-Eval_800_nocot_4desc.csv",
            800,
        ),
    ]

    manifests = {}
    for ds_name, cot_csv, orig_csv, img_root, out_csv, target_n in configs:
        df_cot = pd.read_csv(cot_csv)
        df_cot.columns = df_cot.columns.str.strip()
        df_orig = pd.read_csv(orig_csv)
        df_orig.columns = df_orig.columns.str.strip()

        # Merge to get prompt and gt_score
        merge_cols = ["image_name", "gt_score"]
        if "prompt" not in df_cot.columns and "prompt" in df_orig.columns:
            merge_cols.append("prompt")
        df_m = pd.merge(df_cot, df_orig[merge_cols], on="image_name", how="inner")
        if "prompt" not in df_m.columns:
            df_m["prompt"] = ""
        df_m["prompt"] = df_m["prompt"].fillna("").astype(str)
        df_m = df_m.dropna(subset=["gt_score"]).reset_index(drop=True)
        df_m = df_m[df_m["image_name"].apply(lambda x: os.path.exists(os.path.join(img_root, str(x))))].reset_index(drop=True)

        if ds_name == "Q-Eval" and len(df_m) > target_n:
            # First include the 500 cached Q-Eval images (from sample_n=500, seed=42), plus 300 additional seed=42 images
            in_cache_df = df_m[df_m["image_name"].astype(str).isin(cross_vit_cache)].reset_index(drop=True)
            if len(in_cache_df) >= 500:
                part1 = in_cache_df.sample(n=500, random_state=SEED)
            else:
                part1 = in_cache_df
            rem_pool = df_m[~df_m["image_name"].astype(str).isin(set(part1["image_name"].astype(str)))].reset_index(drop=True)
            part2 = rem_pool.sample(n=target_n - len(part1), random_state=SEED)
            df_sub = pd.concat([part1, part2], ignore_index=True)
        elif len(df_m) > target_n:
            df_sub = df_m.sample(n=target_n, random_state=SEED).reset_index(drop=True)
        else:
            df_sub = df_m.reset_index(drop=True)

        manifests[ds_name] = {
            "df_cot_sub": df_sub,
            "img_root": img_root,
            "out_csv": out_csv,
        }
        print(f"[MANIFEST] {ds_name}: selected {len(df_sub)} images (img_root={img_root})", flush=True)

    return manifests


def generate_nocot_descriptions_for_dataset(ds_name: str, df_manifest: pd.DataFrame, img_root: str, out_csv: str, model, proc, eos_ids: Set[int], device: str, dtype: torch.dtype):
    manifest_order = df_manifest["image_name"].astype(str).tolist()
    prompt_by_name = dict(zip(manifest_order, df_manifest["prompt"].fillna("").astype(str).tolist()))
    gt_by_name = dict(zip(manifest_order, df_manifest["gt_score"].astype(float).tolist()))
    needed_names = set(manifest_order)
    total_n = len(manifest_order)

    rows_by_name: Dict[str, dict] = {}
    if os.path.exists(out_csv):
        try:
            prev_df = pd.read_csv(out_csv).drop_duplicates(subset=["image_name"], keep="last")
            for rec in prev_df.to_dict("records"):
                nm = str(rec.get("image_name", ""))
                if nm not in needed_names:
                    continue
                ok_raw, parsed_clean, norm_raw = parse_4aspect_text(str(rec.get("raw", "")), hit_max_tokens=False)
                if ok_raw:
                    rec["Technical Quality"] = parsed_clean["Technical Quality"]
                    rec["Aesthetics"] = parsed_clean["Aesthetics"]
                    rec["Naturalness"] = parsed_clean["Naturalness"]
                    rec["Generated Defects"] = parsed_clean["Generated Defects"]
                    rec["raw"] = norm_raw
                    rec["thinking"] = ""
                    rec["success"] = True
                    rows_by_name[nm] = rec
            print(f"[{ds_name}] Resumed {len(rows_by_name)}/{total_n} certified Non-CoT rows from {out_csv}", flush=True)
        except Exception as e:
            print(f"[{ds_name}] Warning reading existing {out_csv}: {e}", flush=True)

    rem_df = df_manifest[~df_manifest["image_name"].astype(str).isin(rows_by_name.keys())].reset_index(drop=True)
    if len(rem_df) == 0:
        print(f"[{ds_name}] All {total_n}/{total_n} Non-CoT descriptions already complete!", flush=True)
        return pd.read_csv(out_csv)

    def save_ckpt():
        ordered = [rows_by_name[nm] for nm in manifest_order if nm in rows_by_name]
        tmp = out_csv + ".tmp"
        pd.DataFrame(ordered).to_csv(tmp, index=False)
        os.replace(tmp, out_csv)

    def run_subbatch(names_sub, prompts_sub, imgs_sub, max_toks=200, extra_suffix="", do_sample=False, temperature=1.0, top_p=1.0, repetition_penalty=1.0):
        inputs = build_qwen_inputs(proc, imgs_sub, prompts_sub, device, dtype, extra_suffix=extra_suffix)
        prompt_len = inputs["input_ids"].shape[1]
        stopper = StoppingCriteriaList([FourLineBatchStop(proc.tokenizer, prompt_len, eos_ids, check_every=5)])
        gen_kwargs = {
            "max_new_tokens": max_toks,
            "do_sample": do_sample,
            "stopping_criteria": stopper,
        }
        if repetition_penalty != 1.0 or do_sample:
            gen_kwargs["logits_processor"] = LogitsProcessorList([SafeGeneratedRepetitionPenalty(prompt_len, repetition_penalty)])
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with torch.inference_mode():
            gen_ids = model.generate(**inputs, **gen_kwargs)
        gen_slice_cpu = gen_ids[:, prompt_len:].detach().cpu()
        gens = proc.batch_decode(gen_slice_cpu, skip_special_tokens=True)
        del inputs, gen_ids

        out = []
        for b_idx, (nm, pr, g) in enumerate(zip(names_sub, prompts_sub, gens)):
            seq_ids = gen_slice_cpu[b_idx].tolist()
            saw_eos = any(eid in seq_ids for eid in eos_ids)
            saw_4th_newline = False
            idx_gd = g.lower().find("generated defects:")
            if idx_gd != -1:
                after_gd = g[idx_gd + len("generated defects:") :].lstrip(" \t\r\n")
                if "\n" in after_gd and len(after_gd.split("\n", 1)[0].strip()) >= 2:
                    saw_4th_newline = True
            hit_limit = (gen_slice_cpu.shape[1] >= max_toks) and (not saw_eos) and (not saw_4th_newline)
            ok, parsed, norm_raw = parse_4aspect_text(g, hit_max_tokens=hit_limit)
            out.append({
                "image_name": nm,
                "prompt": pr,
                "dataset": ds_name,
                "gt_score": gt_by_name[nm],
                "thinking": "",
                "Technical Quality": parsed["Technical Quality"],
                "Aesthetics": parsed["Aesthetics"],
                "Naturalness": parsed["Naturalness"],
                "Generated Defects": parsed["Generated Defects"],
                "success": ok,
                "raw": norm_raw if ok else g.strip(),
            })
        return out

    # Scan image dimensions for resolution bucketing
    sizes = []
    for nm in rem_df["image_name"].astype(str).tolist():
        with Image.open(os.path.join(img_root, nm)) as im:
            sizes.append(im.size)

    ds_folder = FolderImageDataset(rem_df, img_root)
    sampler = BucketBatchSampler(sizes, base_bs=12)
    loader = DataLoader(ds_folder, batch_sampler=sampler, num_workers=4, collate_fn=collate_pil)

    pbar = tqdm(total=total_n, initial=len(rows_by_name), desc=f"Qwen3-VL NoCoT [{ds_name}]", unit="img")
    newly_done = 0
    for names_b, prompts_b, imgs_b in loader:
        batch_rows = run_subbatch(names_b, prompts_b, imgs_b, max_toks=200)
        for r in batch_rows:
            rows_by_name[r["image_name"]] = r
        newly_done += len(batch_rows)
        succ_cnt = sum(1 for v in rows_by_name.values() if v["success"])
        pbar.update(len(batch_rows))
        pbar.set_postfix(strict_ok=f"{succ_cnt}/{len(rows_by_name)}")
        if newly_done % 120 < len(batch_rows):
            save_ckpt()
    pbar.close()
    save_ckpt()

    # Stage 2 & Stage 3 repair for 100% 4-line compliance
    unresolved = [nm for nm in manifest_order if (nm not in rows_by_name) or (not rows_by_name[nm]["success"])]
    if unresolved:
        print(f"[{ds_name}] Running Stage 2/3 repair on {len(unresolved)} images...", flush=True)
        for s in range(0, len(unresolved), 8):
            sub_nms = unresolved[s : s + 8]
            sub_prs = [prompt_by_name[nm] for nm in sub_nms]
            sub_ims = [Image.open(os.path.join(img_root, nm)).convert("RGB") for nm in sub_nms]
            ret_rows = run_subbatch(sub_nms, sub_prs, sub_ims, max_toks=280, extra_suffix=RETRY_EXTRA_INSTRUCTION, do_sample=False, repetition_penalty=1.08)
            for r in ret_rows:
                if r["success"]:
                    rows_by_name[r["image_name"]] = r
        save_ckpt()

        unresolved = [nm for nm in manifest_order if not rows_by_name[nm]["success"]]
        for nm in unresolved:
            im_single = Image.open(os.path.join(img_root, nm)).convert("RGB")
            ok3, parsed3, norm_raw3 = prefix_guided_4aspect_single(model, proc, im_single, prompt_by_name[nm], device, dtype)
            rows_by_name[nm] = {
                "image_name": nm,
                "prompt": prompt_by_name[nm],
                "dataset": ds_name,
                "gt_score": gt_by_name[nm],
                "thinking": "",
                "Technical Quality": parsed3["Technical Quality"],
                "Aesthetics": parsed3["Aesthetics"],
                "Naturalness": parsed3["Naturalness"],
                "Generated Defects": parsed3["Generated Defects"],
                "success": ok3,
                "raw": norm_raw3,
            }
        save_ckpt()

    final_df = pd.read_csv(out_csv)
    print(f"[{ds_name}] Certified {len(final_df)}/{total_n} Non-CoT rows saved to {out_csv}", flush=True)
    return final_df


def run_all_800_nocot_extractions(manifests):
    need_any_vlm = False
    for ds_name, info in manifests.items():
        if not os.path.exists(info["out_csv"]):
            need_any_vlm = True
            break
        df_ex = pd.read_csv(info["out_csv"])
        if len(df_ex) < len(info["df_cot_sub"]):
            need_any_vlm = True
            break

    if not need_any_vlm:
        print("[VLM] All 3 x 800 Non-CoT cross-dataset CSVs already exist and are complete!", flush=True)
        for ds_name, info in manifests.items():
            info["df_nocot_sub"] = pd.read_csv(info["out_csv"])
        return

    print("\n" + "=" * 90)
    print("  STAGE A: GENERATING 800 NON-COT QWEN3-VL-8B DESCRIPTIONS PER CROSS-EVAL DATASET")
    print("=" * 90)
    model_id = "Qwen/Qwen3-VL-8B-Instruct"
    dtype = torch.float16
    # Use 512*28*28 max_pixels on V100 for fast, crisp multi-aspect evaluation
    proc = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28)
    proc.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        device_map=DEVICE,
        attn_implementation="sdpa",
        torch_dtype=dtype,
    )
    model.eval()
    eos_ids = collect_eos_token_ids(model, proc.tokenizer)

    for ds_name, info in manifests.items():
        t0 = time.time()
        df_nocot = generate_nocot_descriptions_for_dataset(
            ds_name, info["df_cot_sub"], info["img_root"], info["out_csv"], model, proc, eos_ids, DEVICE, dtype
        )
        info["df_nocot_sub"] = df_nocot
        print(f"[{ds_name}] Completed 800 Non-CoT descriptions in {(time.time()-t0)/60.0:.2f} min.", flush=True)

    del model, proc
    gc.collect()
    torch.cuda.empty_cache()


# ==============================================================================
# 3. STAGE B: 1024D EVA01-g-14 ENCODING & NON-COT SAE-50 PROJECTION
# ==============================================================================
def extract_1024_and_project_sae50(manifests):
    print("\n" + "=" * 90)
    print("  STAGE B: 1024D EVA01-g-14 ENCODING & NON-COT SAE-50 PROJECTION (3 x 800 = 2,400 IMGS)")
    print("=" * 90)
    import open_clip

    model_clip, _, _ = open_clip.create_model_and_transforms("EVA01-g-14", pretrained="laion400m_s11b_b41k", device=DEVICE)
    model_clip = model_clip.to(DEVICE).eval()
    tokenizer_clip = open_clip.get_tokenizer("EVA01-g-14")

    # Load Non-CoT SAE-50 transforms & CoT SAE-50 transforms
    nocot_transforms = {}
    cot_transforms = {}
    for k in ASPECT_KEYS:
        nocot_transforms[k] = torch.load(f"{NOCOT_OUT_DIR}/{k}_encoder_transform.pt", map_location="cpu", weights_only=False)
        cot_transforms[k] = torch.load(f"{COT_SAE_DIR}/{k}_encoder_transform.pt", map_location="cpu", weights_only=False)

    nocot_cross_50d_dict = {}
    nocot_cross_50d_via_cot_sae_dict = {}
    sae_cross_benchmark = {}

    cot_cross_50d_all = torch.load(f"{COT_CROSS_DIR}/cross_datasets_4desc_linear50.pt", map_location="cpu", weights_only=False)
    cot_cross_50d_via_nocot_sae = torch.load(f"{NOCOT_OUT_DIR}/cross_datasets_nocot_sae_linear50.pt", map_location="cpu", weights_only=False)

    for ds_name, info in manifests.items():
        df_nc = info["df_nocot_sub"]
        names = df_nc["image_name"].astype(str).tolist()
        gts = df_nc["gt_score"].astype(float).values

        ds_nocot_50 = []
        ds_nocot_via_cot_50 = []
        sae_cross_benchmark[ds_name] = {}

        for asp_idx, (asp_col, asp_key) in enumerate(zip(ASPECTS, ASPECT_KEYS)):
            texts = [str(x) if pd.notna(x) else "" for x in df_nc[asp_col].tolist()]
            feats_1024 = []
            bs = 256
            with torch.no_grad():
                for i in range(0, len(texts), bs):
                    toks = tokenizer_clip(texts[i : i + bs]).to(DEVICE)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        f = model_clip.encode_text(toks)
                        f = F.normalize(f, dim=-1)
                    feats_1024.append(f.float().cpu())
            X_1024 = torch.cat(feats_1024, dim=0)

            # Project through Non-CoT SAE-50
            tr_nc = nocot_transforms[asp_key]
            Z_nc = X_1024 @ tr_nc["weight"].float().T + tr_nc["bias"].float()
            ds_nocot_50.append(Z_nc)

            # Predict MOS directly from Non-CoT SAE-50 predictor (`50D -> MOS`)
            if "state_dict" in tr_nc and "predictor.weight" in tr_nc["state_dict"]:
                pw = tr_nc["state_dict"]["predictor.weight"].float()
                pb = tr_nc["state_dict"]["predictor.bias"].float()
                pred_mos_nc = (Z_nc @ pw.T + pb).squeeze(-1).numpy()
                srcc_nc, plcc_nc = compute_srcc_plcc(pred_mos_nc, gts)
                # Also evaluate CoT descriptions projected via Non-CoT SAE-50 predictor on the exact same 800 images
                Z_cot_in_nc = torch.stack([cot_cross_50d_via_nocot_sae.get(nm, torch.zeros(4, 50))[asp_idx] for nm in names], dim=0).float()
                pred_mos_cot_in_nc = (Z_cot_in_nc @ pw.T + pb).squeeze(-1).numpy()
                srcc_cot_nc, plcc_cot_nc = compute_srcc_plcc(pred_mos_cot_in_nc, gts)
                sae_cross_benchmark[ds_name][asp_key] = {
                    "cot_desc_sae50_srcc": round(srcc_cot_nc, 4),
                    "cot_desc_sae50_plcc": round(plcc_cot_nc, 4),
                    "nocot_desc_sae50_srcc": round(srcc_nc, 4),
                    "nocot_desc_sae50_plcc": round(plcc_nc, 4),
                    "delta_srcc": round(srcc_nc - srcc_cot_nc, 4),
                }
                print(
                    f"  [{ds_name:8s} | {asp_key:11s}] Standalone 50D->MOS | CoT Desc SRCC={srcc_cot_nc:.4f} "
                    f"| Non-CoT Desc SRCC={srcc_nc:.4f} (PLCC={plcc_nc:.4f}) | Delta={srcc_nc - srcc_cot_nc:+.4f}",
                    flush=True,
                )

            # Also project through CoT SAE-50 for Config 2 cross-check
            tr_cot = cot_transforms[asp_key]
            Z_cot = X_1024 @ tr_cot["weight"].float().T + tr_cot["bias"].float()
            ds_nocot_via_cot_50.append(Z_cot)

        # Stack [N, 4, 50]
        stacked_nc = torch.stack(ds_nocot_50, dim=1)
        stacked_cot = torch.stack(ds_nocot_via_cot_50, dim=1)
        for idx, nm in enumerate(names):
            nocot_cross_50d_dict[nm] = stacked_nc[idx]
            nocot_cross_50d_via_cot_sae_dict[nm] = stacked_cot[idx]

    torch.save(nocot_cross_50d_dict, f"{NOCOT_CROSS_DIR}/cross_datasets_800each_nocot_linear50.pt")
    del model_clip
    gc.collect()
    torch.cuda.empty_cache()

    return (
        cot_cross_50d_all,
        cot_cross_50d_via_nocot_sae,
        nocot_cross_50d_dict,
        nocot_cross_50d_via_cot_sae_dict,
        sae_cross_benchmark,
    )


# ==============================================================================
# 4. STAGE C: FINAL 4-WAY LAYER-10 Q-FORMER EVALUATION ON 800-PER-DATASET
# ==============================================================================
def ensure_vit_cache_for_all_2400(manifests, qformer):
    cross_vit_cache = torch.load(CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    missing_items = []
    for ds_name, info in manifests.items():
        img_root = info["img_root"]
        for nm in info["df_nocot_sub"]["image_name"].astype(str).tolist():
            if nm not in cross_vit_cache:
                missing_items.append((nm, os.path.join(img_root, nm)))

    if not missing_items:
        print(f"[VIT-CACHE] All 2,400 cross-dataset images are already cached in {CROSS_VIT_CACHE_PT}!", flush=True)
        return cross_vit_cache

    print(f"[VIT-CACHE] Extracting ViT-g/14 features for {len(missing_items)} uncached Q-Eval images...", flush=True)
    from torchvision import transforms
    image_tf = transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )
    bs = 32
    qformer.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(missing_items), bs), desc="ViT Cache [Q-Eval +300]"):
            batch_slice = missing_items[i : i + bs]
            nms = [x[0] for x in batch_slice]
            pils = [Image.open(x[1]).convert("RGB") for x in batch_slice]
            img_tensors = torch.stack([image_tf(im) for im in pils], dim=0).to(DEVICE)
            with qformer.model.maybe_autocast():
                img_emb = qformer.model.ln_vision(qformer.model.visual_encoder(img_tensors))
            for j, nm in enumerate(nms):
                cross_vit_cache[nm] = img_emb[j].detach().cpu().to(torch.float16)

    torch.save(cross_vit_cache, CROSS_VIT_CACHE_PT)
    print(f"[VIT-CACHE] Updated {CROSS_VIT_CACHE_PT} (now {len(cross_vit_cache)} cached images).", flush=True)
    return cross_vit_cache


def prepare_eval_df(df_base: pd.DataFrame) -> pd.DataFrame:
    df = df_base.copy()
    if "prompt" not in df.columns:
        df["prompt"] = ""
    df["prompt"] = df["prompt"].fillna("").astype(str)
    avail = [c for c in ASPECTS if c in df.columns]
    df["quality_desc"] = df[avail].fillna("").agg(" ".join, axis=1)
    return df.reset_index(drop=True)


def evaluate_config_on_800_splits(
    ckpt_path: str,
    qformer,
    manifests: dict,
    cross_vit_cache: dict,
    emb_dict: dict,
    use_nocot_descs: bool,
    config_label: str,
):
    from scratch.run_nocot_qwen3vl_sae_and_layer10_qformer import (
        Regressor,
        SharedAttentionDescriptionHeads,
        QFORMER_DIM,
        run_tta_eval_on_dataset,
    )

    print(f"\n--- Evaluating [{config_label}] ---")
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    qformer.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        qformer.model.query_tokens.copy_(ckpt["query_tokens"].to(DEVICE))

    regressor_mm = Regressor(QFORMER_DIM, 256).to(DEVICE)
    regressor_mm.load_state_dict(ckpt["regressor_mm"])
    desc_heads = SharedAttentionDescriptionHeads().to(DEVICE)
    desc_heads.load_state_dict(ckpt["desc_heads"])
    text_proj = nn.Linear(768, 256).to(DEVICE)
    text_proj.load_state_dict(ckpt["text_proj"])

    res = {}
    for ds_name, info in manifests.items():
        df_raw = info["df_nocot_sub"] if use_nocot_descs else info["df_cot_sub"]
        df_eval = prepare_eval_df(df_raw)
        r = run_tta_eval_on_dataset(
            qformer,
            regressor_mm,
            desc_heads,
            text_proj,
            df_eval,
            cross_vit_cache,
            emb_dict,
            steps=5,
            lr=1e-3,
            itc_weight=0.5,
            desc_tag=f"{config_label} [{ds_name} 800]",
        )
        res[f"{ds_name} (800)"] = r
        print(
            f"  [{config_label}] {ds_name:8s} (800) -> ZS SRCC: {r['zs_srcc']:.4f} (PLCC: {r['zs_plcc']:.4f}) "
            f"| 5-Step TTA SRCC: {r['tta_srcc']:.4f} (PLCC: {r['tta_plcc']:.4f}) | TTA Delta: {r['delta_srcc']:+.4f}",
            flush=True,
        )
    return res


def main():
    t_start = time.time()
    wait_for_stage14_completion()
    set_seed(SEED)

    manifests = build_800_cross_manifests()
    run_all_800_nocot_extractions(manifests)

    (
        cot_cross_50d_all,
        cot_cross_50d_via_nocot_sae,
        nocot_cross_50d_dict,
        nocot_cross_50d_via_cot_sae_dict,
        sae_cross_benchmark,
    ) = extract_1024_and_project_sae50(manifests)

    print("\n" + "=" * 90)
    print("  STAGE C: 4-WAY HEAD-TO-HEAD LAYER-10 Q-FORMER TTA BENCHMARK ON 800-EACH SPLITS")
    print("=" * 90)
    sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA")
    from scratch.run_nocot_qwen3vl_sae_and_layer10_qformer import QformerWrapper, TAP_LAYER

    qformer = QformerWrapper(device=DEVICE, is_eval=False, tap_layer=TAP_LAYER).to(DEVICE)
    cross_vit_cache = ensure_vit_cache_for_all_2400(manifests, qformer)

    # Free visual encoder after caching ViT features
    if hasattr(qformer.model, "visual_encoder"):
        del qformer.model.visual_encoder
    if hasattr(qformer.model, "ln_vision"):
        del qformer.model.ln_vision
    torch.cuda.empty_cache()

    # 1. All-CoT Baseline
    res_all_cot = evaluate_config_on_800_splits(
        COT_L10_CKPT,
        qformer,
        manifests,
        cross_vit_cache,
        cot_cross_50d_all,
        use_nocot_descs=False,
        config_label="1. All-CoT (CoT Q-Former + CoT Cross-Descs)",
    )

    # 2. CoT Q-Former + Non-CoT Cross-Descs
    res_cot_qf_nocot_desc = evaluate_config_on_800_splits(
        COT_L10_CKPT,
        qformer,
        manifests,
        cross_vit_cache,
        nocot_cross_50d_via_cot_sae_dict,
        use_nocot_descs=True,
        config_label="2. CoT Q-Former + Non-CoT Cross-Descs",
    )

    # 3. Non-CoT Q-Former + CoT Cross-Descs (Hybrid)
    res_nocot_qf_cot_desc = evaluate_config_on_800_splits(
        NOCOT_L10_CKPT,
        qformer,
        manifests,
        cross_vit_cache,
        cot_cross_50d_via_nocot_sae,
        use_nocot_descs=False,
        config_label="3. Non-CoT Q-Former + CoT Cross-Descs (Hybrid)",
    )

    # 4. 100% Non-CoT Pipeline (Non-CoT Q-Former + Non-CoT Cross-Descs)
    res_all_nocot = evaluate_config_on_800_splits(
        NOCOT_L10_CKPT,
        qformer,
        manifests,
        cross_vit_cache,
        nocot_cross_50d_dict,
        use_nocot_descs=True,
        config_label="4. 100% Non-CoT (Non-CoT Q-Former + Non-CoT Cross-Descs)",
    )

    summary = {
        "sae_cross_dataset_standalone": sae_cross_benchmark,
        "1_all_cot_baseline": res_all_cot,
        "2_cot_qformer_nocot_cross_descs": res_cot_qf_nocot_desc,
        "3_nocot_qformer_cot_cross_descs": res_nocot_qf_cot_desc,
        "4_full_nocot_pipeline": res_all_nocot,
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
    }

    with open(FINAL_800_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print(f"  COMPLETED 800-PER-DATASET NON-COT BENCHMARK! Saved to: {FINAL_800_JSON}")
    print("=" * 90)


if __name__ == "__main__":
    main()
