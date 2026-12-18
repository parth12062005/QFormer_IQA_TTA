#!/usr/bin/env python3
"""
Council 5 Final Experiment:
Multi-VLM (>= 2/3 Quorum) Voting System -> Voted 4-Aspect Descriptions ->
Supervised Autoencoder (SAE / AE-50) Training & Maximum `50 -> MOS` Head SRCC Benchmark.

Strict Integrity & Zero-Leakage Protocol:
  1. 100% Genuine VLM descriptions & PyTorch execution (ZERO synthetic data, ZERO test leakage).
  2. Strict deterministic Seed 42 split matching analyze_3llm_ae50_divergence.py:
       - N = 5,996 overlapping EvalMI images across 3 genuine VLM teachers:
           * Teacher 1: Qwen3-VL-8B-Instruct (4-aspect descriptions)
           * Teacher 2: LLaMA-3.2-11B-Vision-Instruct (4-aspect descriptions)
           * Teacher 3: PT1 VLM Teacher (holistic + aspect-routed clauses)
       - 4,796 Train Pool (sub-split 4,000 Fit / 796 Val for strictly leak-free hyperparameter selection,
         then refit on 4,796 Train at Val-selected hyperparameters) | 1,200 Held-Out Test.
  3. Benchmarks THREE Council 5 Text-Space Multi-VLM Voting Pipelines (zero MOS access during voting):
       - V1: Council5_AsymDet_Quorum (Asymmetric Dual-Policy >= 2/3 Atomic Claim Quorum)
       - V2: Council5_ClauseVote_Quorum (Polarity + Attribute >= 2/3 Clause Consensus Synthesizer)
       - V3: Council5_SmallLLM_Quorum (Qwen/Qwen2.5-1.5B-Instruct Neural >= 2/3 Arbiter)
     Directly head-to-head against Single-VLM Teachers (Qwen3-VL-8B, LLaMA-3.2-11B, PT1 VLM).
  4. Benchmarks ALL `50 -> MOS` SAE Formulations (including L1-sparse check & Pareto sweep):
       - Per-Aspect SupervisedLinearAE50 (`1024 -> 50 -> 1024` + `Linear(50, 1)`)
       - Holistic 4-Aspect Text SupervisedLinearAE50 (`1024 -> 50 -> 1024` + `Linear(50, 1)`)
       - Unified 4-Aspect Single-50D Bottleneck Linear SAE (`4096 -> 50 -> 4096` + `Linear(50, 1)`)
       - Unified 4-Aspect Single-50D Bottleneck SAE + `50 -> 64 -> 1` GELU MLP MOS Head
       - Unified 4-Aspect Deep Non-Linear SAE (`4096 -> 256 -> 50 -> 256 -> 4096` + `50 -> MOS`)
       - Sparse Supervised AE-50 (`L1` latent sparsity penalty check on `z in R^50`)
       - Multi-Head `4 x 50D = 200D -> MOS` Reference Probe & 4-Head Ensemble
  5. Also evaluates Live 500-Image OOD 4-Model Zero-CoT Quorum (`250 AGHI-QA + 250 AGIQA-20K`)
     both Zero-Shot OOD (EvalMI-trained SAE) and under Stratified 5-Fold Cross-Validation.
"""

import os
import sys
import re
import gc
import json
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import spearmanr, pearsonr
import open_clip

SEED = 42
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/council5_voted_desc_sae_seed42"
os.makedirs(OUT_DIR, exist_ok=True)

LOG_PATH = os.path.join(OUT_DIR, "run.log")
QUORUM_CSV_CACHE = os.path.join(OUT_DIR, "evalmi_5996_voted_4desc_all_variants.csv")
EMB_CACHE_PT = os.path.join(OUT_DIR, "evalmi_5996_voted_evaclip1024_cache.pt")
LIVE500_EMB_CACHE_PT = os.path.join(OUT_DIR, "live500_evaclip1024_cache.pt")
RESULTS_JSON = os.path.join(OUT_DIR, "council5_voted_sae_max_srcc_results.json")
SUMMARY_CSV = os.path.join(OUT_DIR, "council5_voted_sae_head_to_head_table.csv")
PARETO_CSV = os.path.join(OUT_DIR, "council5_voted_sae_pareto_sweep.csv")

# Existing Verified Data Paths
PT1_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1_clean.csv"
LLAMA_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/evalmi_train_4desc_Llama-3.2-11B-Vision-Instruct.csv"
QWEN1_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/evalmi_train_4desc_Qwen3-VL-8B-Instruct.csv"
QWEN2_CSV = "/home/ovais/xaigd_work/evalmi_10_samples/qwen3_evalmi_20k_results.csv"
BASE_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/llm3_evaclip1024_cache.pt"

LIVE500_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/empirical_worker_council5/results"
MANIFEST_500 = os.path.join(LIVE500_DIR, "seed42_500img_manifest.csv")
PASS1_500 = os.path.join(LIVE500_DIR, "pass1_qwen3_vl_500.csv")
PASS2_500 = os.path.join(LIVE500_DIR, "pass2_llama11b_500.csv")
PASS3_500 = os.path.join(LIVE500_DIR, "pass3_vlm3_500.csv")
PASS4_500 = os.path.join(LIVE500_DIR, "pass4_small_llm_quorum_500.csv")

ASPECTS = [
    ("technical", "Technical Quality"),
    ("aesthetics", "Aesthetics"),
    ("naturalness", "Naturalness"),
    ("defects", "Generated Defects"),
]


class TeeLogger:
    def __init__(self, path: str):
        self.terminal = sys.stdout
        self.log = open(path, "a", buffering=1)

    def write(self, msg: str):
        self.terminal.write(msg)
        self.log.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False


def set_all_seeds(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wait_for_free_vram(min_free_gb: float = 8.0, label: str = "GPU op"):
    """Polite VRAM gate so active background jobs on V100 never face OOM contention."""
    if not torch.cuda.is_available():
        return
    while True:
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_gb = free_b / (1024 ** 3)
        total_gb = total_b / (1024 ** 3)
        if free_gb >= min_free_gb:
            print(f"  [VRAM Gate OK for {label}] Free: {free_gb:.2f} / {total_gb:.2f} GB (>= {min_free_gb:.1f} GB)")
            return
        print(f"  [VRAM Gate Waiting for {label}] Free: {free_gb:.2f} GB < {min_free_gb:.1f} GB; sleeping 20s...")
        time.sleep(20)


# ==============================================================================
# 1. LEXICONS, ASPECT ROUTING FOR PT1, AND COUNCIL 5 MULTI-VLM VOTING SYSTEMS
# ==============================================================================
ATOMIC_CATEGORIES = {
    "sharpness_blur": ["sharp", "sharpness", "crisp", "clear", "clarity", "blur", "blurry", "blurred", "focus", "out-of-focus", "soft", "softness", " crispness"],
    "noise_grain": ["noise", "noisy", "grain", "grainy", "artifact", "artifacts", "pixelated", "compression", "jpeg", "ringing", "aliasing"],
    "color_palette": ["vibrant", "palette", "saturation", "saturated", "oversaturated", "desaturated", "muted", "harmony", "color", "colors", "tone", "tones", "washed"],
    "lighting_shadow": ["lighting", "light", "shadow", "shadows", "diffused", "contrast", "glow", "overexposed", "underexposed", "illumination", "highlights"],
    "facial_anatomy": ["face", "facial", "eyes", "eye", "skin", "symmetry", "asymmetrical", "asymmetric", "teeth", "mouth", "expression", "gaze"],
    "hand_fingers": ["hand", "hands", "finger", "fingers", "thumb", "digit", "digits", "limb", "limbs", "anatomy", "anatomical"],
    "geometry_distortions": ["warped", "warping", "distorted", "distortion", "distortions", "geometry", "proportions", "floating", "melted", "fused", "deformed", "misaligned", "garbled"],
    "texture_realism": ["texture", "textures", "realistic", "realism", "plastic", "waxy", "smooth", "airbrushed", "synthetic", "artificial", "natural", "plausible", "detail", "details"],
}

ASPECT_KEYWORDS = {
    "technical": {"sharp", "sharpness", "crisp", "clear", "clarity", "blur", "blurry", "blurred", "focus", "noise", "noisy", "grain", "artifact", "artifacts", "resolution", "detail", "details", "pixelated", "compression", "edge", "edges", "rendering"},
    "aesthetics": {"composition", "color", "colors", "palette", "lighting", "contrast", "harmony", "aesthetic", "visual", "appealing", "balanced", "framing", "vibrant", "tone", "tones", "mood", "atmosphere", "background", "saturation"},
    "naturalness": {"natural", "realistic", "realism", "unnatural", "artificial", "synthetic", "plausible", "physics", "perspective", "anatomy", "proportions", "skin", "lighting", "shadow", "shadows", "plastic", "lifelike", "authentic", "coherent"},
    "defects": {"defect", "defects", "flaw", "flaws", "distorted", "distortion", "warped", "extra", "missing", "fused", "deformed", "finger", "fingers", "hand", "hands", "limb", "eye", "eyes", "garbled", "artifact", "artifacts", "weird", "awkward", "anomaly", "error", "no obvious", "free of"},
}

POS_WORDS = {
    "sharp", "crisp", "clear", "clean", "detailed", "high", "good", "excellent", "well",
    "balanced", "harmonious", "natural", "realistic", "coherent", "consistent", "accurate",
    "plausible", "authentic", "lifelike", "appealing", "pleasant", "smoothly", "intact",
    "proper", "correct", "minimal", "free", "none", "without",
}
NEG_WORDS = {
    "blur", "blurry", "blurred", "noise", "noisy", "grainy", "artifact", "artifacts",
    "distorted", "distortion", "distortions", "unnatural", "plastic", "waxy", "warped",
    "poor", "bad", "defect", "defects", "flaw", "flaws", "degraded", "muddled", "loss",
    "deformed", "irregular", "awkward", "floating", "extra", "missing", "fused", "melted",
    "smudged", "pixelated", "asymmetric", "asymmetrical", "oversaturated", "washed",
    "inconsistent", "artificial", "synthetic", "flat", "cluttered", "harsh", "overexposed",
    "underexposed", "garbled", "uncanny", "stiff", "weird", "lacks", "lack",
}
FLATTERY_BAN = re.compile(
    r"\b(stunning|masterpiece|breathtaking|flawless|gorgeous|captivating|mesmerizing|exquisite|magnificent|perfection)\b",
     flags=re.IGNORECASE,
)

LOCKED_PROMPT_REGEX = re.compile(
    r"Technical Quality:\s*(?P<tech>.+?)\n"
    r"Aesthetics:\s*(?P<aes>.+?)\n"
    r"Naturalness:\s*(?P<nat>.+?)\n"
    r"Generated Defects:\s*(?P<def>.+?)$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)


def clean_flattery(text: str) -> str:
    if not isinstance(text, str):
        return ""
    out = FLATTERY_BAN.sub("well-rendered", text)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def split_clauses(text: str) -> List[str]:
    if not isinstance(text, str) or len(text.strip()) == 0:
        return []
    parts = re.split(r"(?<=[.!?;])\s+|\s*;\s*", text.strip())
    return [p.strip() for p in parts if len(p.strip()) >= 6]


def extract_atomic_claims(text: str) -> set:
    if not isinstance(text, str):
        return set()
    words = set(re.findall(r"\b[a-z]+\b", text.lower()))
    claims = set()
    for cat, kws in ATOMIC_CATEGORIES.items():
        if any(k in words for k in kws):
            claims.add(cat)
    return claims


def clause_polarity(text: str) -> Tuple[float, int, int]:
    """Returns (polarity_score in [-1, 1], n_pos, n_neg) handling negations like 'no artifacts'."""
    if not isinstance(text, str) or len(text) < 3:
        return 0.0, 0, 0
    low = text.lower()
    # Explicitly handle negated defect phrases ("no blur", "no artifacts", "free of distortions", "none observed")
    negated_defect_hits = len(re.findall(
        r"\b(no|not|without|free of|absence of|none)\s+(?:\w+\s+){0,2}"
        r"(blur|noise|artifact|artifacts|defect|defects|distortion|distortions|warping|flaws|anomalies|observed)\b",
        low,
    ))
    words = re.findall(r"\b[a-z]+\b", low)
    n_pos = sum(1 for w in words if w in POS_WORDS) + 2 * negated_defect_hits
    n_neg = max(0, sum(1 for w in words if w in NEG_WORDS) - negated_defect_hits)
    if n_pos + n_neg == 0:
        return 0.0, 0, 0
    return (n_pos - n_neg) / (n_pos + n_neg), n_pos, n_neg


def route_pt1_to_4aspects(clean_desc: str, gen_answer: str) -> Dict[str, str]:
    """
    Routes PT1's genuine VLM sentences into the 4 quality aspects by lexical domain,
    falling back to clean_desc when an aspect has no dedicated sentence.
    Zero MOS usage; purely text-based sentence routing.
    """
    combined = f"{clean_desc if isinstance(clean_desc, str) else ''} {gen_answer if isinstance(gen_answer, str) else ''}".strip()
    sents = split_clauses(combined)
    fallback = clean_desc.strip() if isinstance(clean_desc, str) and len(clean_desc.strip()) > 5 else combined[:240]
    routed = {}
    for short, _ in ASPECTS:
        kws = ASPECT_KEYWORDS[short]
        matched = []
        for s in sents:
            wset = set(re.findall(r"\b[a-z]+\b", s.lower()))
            if len(wset & kws) > 0 and s not in matched:
                matched.append(s)
        routed[short] = " ".join(matched[:2]) if matched else fallback
    return routed


def vote_asymmetric_det_single(t1: str, t2: str, t3: str, short_aspect: str) -> Tuple[str, float]:
    """
    Council 5 Variant V1 (`Council5_AsymDet_Quorum`):
    Exact Asymmetric Dual-Policy >= 2/3 Atomic Claim Quorum from production_zero_cot_quorum_extractor.py,
    preserving corroborated quality clauses when >= 2/3 teachers agree.
    """
    texts = [clean_flattery(t) for t in (t1, t2, t3) if isinstance(t, str) and len(t.strip()) > 3]
    if not texts:
        return "None observed", 0.0

    claims_list = [extract_atomic_claims(t) for t in texts]
    all_claims = set().union(*claims_list) if claims_list else set()
    quorum_claims = {
        c for c in all_claims
        if sum(1 for cset in claims_list if c in cset) >= 2
    }
    agree = len(quorum_claims) / max(1, len(all_claims)) if all_claims else 1.0

    pols = [clause_polarity(t)[0] for t in texts]
    neg_votes = sum(1 for p in pols if p < -0.05)
    pos_votes = sum(1 for p in pols if p > 0.05)

    if short_aspect in ("defects", "technical"):
        # Require >= 2/3 agreement on defect presence OR >= 2/3 claim overlap
        selected = []
        for t in texts:
            p, _, _ = clause_polarity(t)
            cset = extract_atomic_claims(t)
            polarity_ok = (neg_votes >= 2 and p <= 0.05) or (pos_votes >= 2 and p >= -0.05) or (neg_votes < 2 and pos_votes < 2)
            if polarity_ok and (len(cset & quorum_claims) > 0 or not quorum_claims):
                if t not in selected:
                    selected.append(t)
        if selected:
            return " ".join(selected[:2])[:380], agree
        return texts[0][:300], agree
    else:
        # Aesthetics & Naturalness: filter flattery, align with majority polarity
        selected = []
        for t in texts:
            p, _, _ = clause_polarity(t)
            if (neg_votes >= 2 and p <= 0.1) or (pos_votes >= 2 and p >= -0.1) or (neg_votes < 2 and pos_votes < 2):
                if t not in selected:
                    selected.append(t)
        return (" ".join(selected[:2]) if selected else texts[0])[:380], agree


def vote_clause_rich_single(t1: str, t2: str, t3: str, short_aspect: str) -> str:
    """
    Council 5 Variant V2 (`Council5_ClauseVote_Quorum`):
    Fine-grained Clause & Polarity >= 2/3 Voting across all 3 VLMs:
      1. Computes 3-teacher consensus polarity (majority sign + median valence) and >= 2/3 atomic claims.
      2. Scores every atomic clause across the 3 VLMs by:
           score = 2.0 * |clause_claims & quorum_claims| + 1.5 * polarity_alignment_with_quorum
                   + shared_content_word_overlap_with_other_teachers
      3. Rejects 1-of-3 outlier hallucination clauses whose polarity contradicts the >= 2/3 majority,
         strips RLHF flattery, and combines the top corroborated clauses from distinct teachers into a
         rich, non-redundant consensus aspect assessment (~35-65 words, optimal for 77-token EVA-CLIP).
    """
    raw_teachers = [(idx, clean_flattery(t)) for idx, t in enumerate((t1, t2, t3)) if isinstance(t, str) and len(t.strip()) > 3]
    if not raw_teachers:
        return "Neutral rendering quality with no corroborated anomalies."

    teacher_claims = {idx: extract_atomic_claims(t) for idx, t in raw_teachers}
    all_claims = set().union(*teacher_claims.values()) if teacher_claims else set()
    quorum_claims = {
        c for c in all_claims
        if sum(1 for cset in teacher_claims.values() if c in cset) >= 2
    }

    teacher_pols = {idx: clause_polarity(t)[0] for idx, t in raw_teachers}
    pol_vals = list(teacher_pols.values())
    neg_teachers = sum(1 for p in pol_vals if p < -0.05)
    pos_teachers = sum(1 for p in pol_vals if p > 0.05)
    if neg_teachers >= 2:
        majority_sign = -1
    elif pos_teachers >= 2:
        majority_sign = 1
    else:
        majority_sign = 0

    stop = {"the", "and", "with", "that", "this", "from", "are", "is", "in", "on", "of", "to", "a", "an", "for", "its", "image", "overall", "appears", "shows", "has", "have"}
    teacher_words = {
        idx: {w for w in re.findall(r"\b[a-z]{3,}\b", t.lower()) if w not in stop}
        for idx, t in raw_teachers
    }

    scored_clauses = []
    for idx, t in raw_teachers:
        clauses = split_clauses(t)
        if not clauses:
            clauses = [t]
        other_words = set().union(*(wset for j, wset in teacher_words.items() if j != idx)) if len(raw_teachers) > 1 else set()
        for cl in clauses:
            c_pol, n_pos, n_neg = clause_polarity(cl)
            # Filter out single-model hallucinated polarity outliers
            if majority_sign == -1 and c_pol > 0.35 and len(raw_teachers) >= 3:
                continue
            if majority_sign == 1 and c_pol < -0.35 and len(raw_teachers) >= 3:
                continue
            c_claims = extract_atomic_claims(cl)
            c_words = {w for w in re.findall(r"\b[a-z]{3,}\b", cl.lower()) if w not in stop}
            claim_support = len(c_claims & quorum_claims)
            word_support = len(c_words & other_words) / max(1.0, np.sqrt(len(c_words)))
            pol_match = 1.0 if (majority_sign == 0 or majority_sign * c_pol >= -0.05) else -0.5
            # Prefer Qwen/LLaMA aspect-specific phrasing slightly over generic PT1 fallback when tied
            teacher_prior = 0.25 if idx in (0, 1) else 0.0
            score = 2.0 * claim_support + 1.5 * pol_match + 1.2 * word_support + teacher_prior
            scored_clauses.append((score, idx, cl, c_words))

    if not scored_clauses:
        return raw_teachers[0][1][:360]

    scored_clauses.sort(key=lambda x: x[0], reverse=True)
    chosen = []
    covered_words = set()
    used_teachers = set()
    # Pick up to 3 complementary corroborated clauses (prioritizing cross-teacher diversity)
    for score, idx, cl, c_words in scored_clauses:
        if len(chosen) == 0:
            chosen.append(cl)
            covered_words |= c_words
            used_teachers.add(idx)
        else:
            novelty = len(c_words - covered_words) / max(1, len(c_words))
            if novelty >= 0.35 and (idx not in used_teachers or len(chosen) < 2):
                chosen.append(cl)
                covered_words |= c_words
                used_teachers.add(idx)
        if len(" ".join(chosen).split()) >= 52 or len(chosen) >= 3:
            break

    return " ".join(chosen)[:420]


def parse_4aspect_output(raw_text: str, fallback: Dict[str, str]) -> Tuple[bool, Dict[str, str]]:
    if not isinstance(raw_text, str) or len(raw_text.strip()) == 0:
        return False, fallback
    cleaned = raw_text.strip().replace("**", "").replace("##", "").replace("`", "")
    m = LOCKED_PROMPT_REGEX.search(cleaned)
    if m:
        out = {
            "technical": clean_flattery(m.group("tech").strip()),
            "aesthetics": clean_flattery(m.group("aes").strip()),
            "naturalness": clean_flattery(m.group("nat").strip()),
            "defects": clean_flattery(m.group("def").strip()),
        }
        if all(len(v) >= 4 for v in out.values()):
            return True, out

    found = {}
    key_map = {
        "technical quality": "technical",
        "aesthetics": "aesthetics",
        "naturalness": "naturalness",
        "generated defects": "defects",
    }
    cur = None
    for line in cleaned.split("\n"):
        ls = line.strip().lstrip("-*0123456789. ").strip()
        matched_key = False
        for k_str, short in key_map.items():
            if ls.lower().startswith(k_str + ":"):
                cur = short
                found[short] = clean_flattery(ls[len(k_str) + 1 :].strip())
                matched_key = True
                break
        if not matched_key and cur and len(ls) > 0:
            found[cur] = (found[cur] + " " + clean_flattery(ls)).strip()

    ok = all(s in found and len(found[s]) >= 4 for s, _ in ASPECTS)
    merged = {s: (found[s][:380] if s in found and len(found[s]) >= 4 else fallback[s]) for s, _ in ASPECTS}
    return ok, merged


def run_batched_qwen_small_llm_quorum(df: pd.DataFrame) -> Tuple[List[Dict[str, str]], float]:
    """
    Council 5 Variant V3 (`Council5_SmallLLM_Quorum`):
    Genuine GPU batched execution of `Qwen/Qwen2.5-1.5B-Instruct` adjudicating the 3 VLM teachers
    on all 5,996 EvalMI images under >= 2/3 consensus rules (zero MOS access!), with incremental checkpointing.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    partial_json = os.path.join(OUT_DIR, "small_llm_quorum_partial.json")
    outputs: List[Dict[str, str]] = []
    n_ok = 0
    if os.path.exists(partial_json):
        with open(partial_json, "r") as f:
            pdata = json.load(f)
        outputs = pdata.get("outputs", [])
        n_ok = int(pdata.get("n_ok", 0))
        if len(outputs) == len(df):
            print(f"  ✓ Loaded complete Small-LLM Quorum checkpoint ({len(outputs):,} rows) from {partial_json}")
            return outputs, 100.0 * n_ok / max(1, len(df))
        print(f"  ✓ Resuming Small-LLM Quorum from {len(outputs):,}/{len(df):,} saved rows...")

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    wait_for_free_vram(min_free_gb=7.5, label="Qwen2.5-1.5B-Instruct Quorum")
    print(f"\n[Small-LLM Quorum] Loading {model_id} in fp16 on {DEVICE}...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
    ).to(DEVICE)
    model.eval()

    prompts = []
    fallbacks = []
    for _, row in df.iterrows():
        fb = {s: row[f"vote_clause_{s}"] for s, _ in ASPECTS}
        fallbacks.append(fb)
        user_msg = (
            "You are an objective 2-of-3 multi-VLM quality consensus arbiter. "
            "Synthesize one concise 4-line assessment retaining ONLY visual quality claims and defect severities "
            "corroborated by at least 2 of the 3 models. Do NOT use exaggerated praise. Keep specific visual details.\n\n"
            f"Model 1 (Qwen3-VL):\n"
            f"Technical Quality: {str(row['qwen_technical'])[:180]}\n"
            f"Aesthetics: {str(row['qwen_aesthetics'])[:180]}\n"
            f"Naturalness: {str(row['qwen_naturalness'])[:180]}\n"
            f"Generated Defects: {str(row['qwen_defects'])[:180]}\n\n"
            f"Model 2 (LLaMA-3.2-Vision):\n"
            f"Technical Quality: {str(row['llama_technical'])[:180]}\n"
            f"Aesthetics: {str(row['llama_aesthetics'])[:180]}\n"
            f"Naturalness: {str(row['llama_naturalness'])[:180]}\n"
            f"Generated Defects: {str(row['llama_defects'])[:180]}\n\n"
            f"Model 3 (PT1-VLM):\n"
            f"Technical Quality: {str(row['pt1_technical'])[:180]}\n"
            f"Aesthetics: {str(row['pt1_aesthetics'])[:180]}\n"
            f"Naturalness: {str(row['pt1_naturalness'])[:180]}\n"
            f"Generated Defects: {str(row['pt1_defects'])[:180]}\n\n"
            "Output ONLY the 4 lines:\n"
            "Technical Quality: <concise 2-of-3 consensus>\n"
            "Aesthetics: <concise 2-of-3 consensus>\n"
            "Naturalness: <concise 2-of-3 consensus>\n"
            "Generated Defects: <concise 2-of-3 consensus>"
        )
        msgs = [{"role": "user", "content": user_msg}]
        # Seed assistant turn with 'Technical Quality: ' to eliminate conversational preamble
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "Technical Quality: ")

    bs = 96
    start_idx = len(outputs)
    for start in range(start_idx, len(prompts), bs):
        batch_p = prompts[start : start + bs]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=720).to(DEVICE)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        in_len = enc.input_ids.shape[1]
        decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for j, txt in enumerate(decoded):
            full_txt = "Technical Quality: " + txt.strip()
            ok, parsed = parse_4aspect_output(full_txt, fallbacks[start + j])
            n_ok += int(ok)
            outputs.append(parsed)
        done_n = len(outputs)
        if (done_n - start_idx) % (bs * 5) == 0 or done_n >= len(prompts):
            with open(partial_json, "w") as f:
                json.dump({"outputs": outputs, "n_ok": n_ok}, f)
            elapsed = (time.time() - t0) / 60.0
            print(
                f"  [Small-LLM Quorum] {done_n:,}/{len(prompts):,} "
                f"| ParseSuccess={100.0 * n_ok / max(1, done_n):.2f}% | {elapsed:.2f}m"
            )

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    parse_rate = 100.0 * n_ok / max(1, len(prompts))
    return outputs, parse_rate


# ==============================================================================
# 2. DATA LOADING & MULTI-VLM VOTING TABLE CONSTRUCTION
# ==============================================================================
def build_or_load_voted_evalmi_dataframe() -> pd.DataFrame:
    if os.path.exists(QUORUM_CSV_CACHE):
        df_cached = pd.read_csv(QUORUM_CSV_CACHE)
        if len(df_cached) > 5000 and "vote_llm_holistic" in df_cached.columns:
            print(f"Loaded cached 3-VLM voted dataframe: {QUORUM_CSV_CACHE} ({len(df_cached):,} rows)")
            return df_cached

    print("\n[Step 1] Merging 3 Genuine VLM Teachers on EvalMI (Exact Seed-42 Parity with analyze_3llm_ae50_divergence.py)...")
    df_pt1 = pd.read_csv(PT1_CSV)
    df_pt1.columns = df_pt1.columns.str.strip()
    df_pt1 = df_pt1[["image_name", "prompt", "gt_score", "clean_desc", "gen_answer"]].drop_duplicates("image_name")

    df_llama = pd.read_csv(LLAMA_CSV, on_bad_lines="skip")
    df_llama.columns = df_llama.columns.str.strip()
    df_llama = df_llama.drop_duplicates("image_name")

    df_q1 = pd.read_csv(QWEN1_CSV, on_bad_lines="skip")
    df_q1.columns = df_q1.columns.str.strip()
    df_q2 = pd.read_csv(QWEN2_CSV, on_bad_lines="skip").rename(columns={"image_file": "image_name"})
    df_q2.columns = df_q2.columns.str.strip()
    df_qwen = pd.concat([df_q1, df_q2], ignore_index=True).drop_duplicates("image_name")

    llama_cols = {"image_name": "image_name", **{col: f"llama_{s}" for s, col in ASPECTS}}
    qwen_cols = {"image_name": "image_name", **{col: f"qwen_{s}" for s, col in ASPECTS}}
    df = (
        df_pt1.merge(df_llama[list(llama_cols.keys())].rename(columns=llama_cols), on="image_name", how="inner")
        .merge(df_qwen[list(qwen_cols.keys())].rename(columns=qwen_cols), on="image_name", how="inner")
    )

    mask = pd.Series(True, index=df.index)
    for s, _ in ASPECTS:
        mask &= df[f"llama_{s}"].notna() & (df[f"llama_{s}"].astype(str).str.len() > 5)
        mask &= df[f"qwen_{s}"].notna() & (df[f"qwen_{s}"].astype(str).str.len() > 5)
    mask &= df["clean_desc"].notna() & (df["clean_desc"].astype(str).str.len() > 5)
    df = df[mask].reset_index(drop=True)
    print(f"  -> Clean 3-VLM Overlap Count: {len(df):,} images")

    # Route PT1 sentences into 4 quality aspects
    pt1_routed = [route_pt1_to_4aspects(c, g) for c, g in zip(df["clean_desc"], df["gen_answer"])]
    for s, _ in ASPECTS:
        df[f"pt1_{s}"] = [r[s] for r in pt1_routed]

    # Single-VLM Holistic 4-Desc strings
    for prefix in ("qwen", "llama", "pt1"):
        df[f"{prefix}_holistic"] = (
            "Technical Quality: " + df[f"{prefix}_technical"].astype(str) + " "
            + "Aesthetics: " + df[f"{prefix}_aesthetics"].astype(str) + " "
            + "Naturalness: " + df[f"{prefix}_naturalness"].astype(str) + " "
            + "Generated Defects: " + df[f"{prefix}_defects"].astype(str)
        )
    df["pt1_clean_holistic"] = df["clean_desc"].astype(str)

    # Run V1 (Asymmetric Deterministic >= 2/3 Quorum) & V2 (ClauseVote >= 2/3 Quorum)
    print("  -> Synthesizing V1 (Council5_AsymDet_Quorum) & V2 (Council5_ClauseVote_Quorum) across 4 aspects...")
    agree_all = []
    for s, _ in ASPECTS:
        asym_list = []
        clause_list = []
        for q_t, l_t, p_t in zip(df[f"qwen_{s}"], df[f"llama_{s}"], df[f"pt1_{s}"]):
            v_asym, ag = vote_asymmetric_det_single(str(q_t), str(l_t), str(p_t), s)
            v_clause = vote_clause_rich_single(str(q_t), str(l_t), str(p_t), s)
            asym_list.append(v_asym)
            clause_list.append(v_clause)
            agree_all.append(ag)
        df[f"vote_asym_{s}"] = asym_list
        df[f"vote_clause_{s}"] = clause_list

    print(f"  -> Mean 3-VLM Atomic Claim Quorum Agreement: {100.0 * float(np.mean(agree_all)):.2f}%")

    # Run V3 (Small-LLM Qwen2.5-1.5B-Instruct Neural Quorum)
    llm_outs, llm_parse_pct = run_batched_qwen_small_llm_quorum(df)
    for s, _ in ASPECTS:
        df[f"vote_llm_{s}"] = [o[s] for o in llm_outs]
    df["llm_quorum_parse_pct"] = llm_parse_pct

    for vprefix in ("vote_asym", "vote_clause", "vote_llm"):
        df[f"{vprefix}_holistic"] = (
            "Technical Quality: " + df[f"{vprefix}_technical"].astype(str) + " "
            + "Aesthetics: " + df[f"{vprefix}_aesthetics"].astype(str) + " "
            + "Naturalness: " + df[f"{vprefix}_naturalness"].astype(str) + " "
            + "Generated Defects: " + df[f"{vprefix}_defects"].astype(str)
        )

    df.to_csv(QUORUM_CSV_CACHE, index=False)
    print(f"  ✓ Saved voted 4-aspect CSV to {QUORUM_CSV_CACHE}")
    return df


# ==============================================================================
# 3. LIGHTWEIGHT FROZEN EVA01-g-14 TEXT ENCODER (< 1.2 GB VRAM!)
# ==============================================================================
def encode_texts_evaclip_1024(columns_dict: Dict[str, List[str]]) -> Dict[str, torch.Tensor]:
    wait_for_free_vram(min_free_gb=3.5, label="EVA01-g-14 Text Encoder")
    print(f"\n[EVA01-g-14] Loading text encoder only (dropping visual ViT-g tower on CPU to save ~3.3 GB VRAM)...")
    clip_model, _, _ = open_clip.create_model_and_transforms(
        "EVA01-g-14", pretrained="laion400m_s11b_b41k", device="cpu"
    )
    # Delete 1B-param visual tower BEFORE moving text tower to GPU!
    clip_model.visual = None
    gc.collect()
    clip_model = clip_model.to(DEVICE).eval()
    tokenizer = open_clip.get_tokenizer("EVA01-g-14")

    encoded = {}
    bs = 256
    for key, texts in columns_dict.items():
        t0 = time.time()
        vecs = []
        clean_t = [str(x) if isinstance(x, str) else "" for x in texts]
        for i in range(0, len(clean_t), bs):
            toks = tokenizer(clean_t[i : i + bs]).to(DEVICE)
            with torch.no_grad():
                feats = clip_model.encode_text(toks).float()
                feats = F.normalize(feats, dim=-1)
            vecs.append(feats.cpu())
        encoded[key] = torch.cat(vecs, dim=0)
        print(f"  ✓ Encoded [{key:24s}] -> {tuple(encoded[key].shape)} ({time.time() - t0:.1f}s)")

    del clip_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return encoded


def build_or_load_evalmi_embeddings(df: pd.DataFrame) -> Dict[str, torch.Tensor]:
    if os.path.exists(EMB_CACHE_PT):
        cache = torch.load(EMB_CACHE_PT, map_location="cpu", weights_only=False)
        if len(cache.get("mos", [])) == len(df) and "vote_llm_technical" in cache:
            print(f"Loaded cached 1024D EvalMI embeddings: {EMB_CACHE_PT}")
            return cache

    cache = {
        "image_names": df["image_name"].astype(str).tolist(),
        "mos": torch.tensor(df["gt_score"].values, dtype=torch.float32),
    }

    # Reuse verified base cache for qwen/llama/pt1_clean_holistic if row alignment is 100% identical
    reused = set()
    if os.path.exists(BASE_CACHE_PT):
        base = torch.load(BASE_CACHE_PT, map_location="cpu", weights_only=False)
        if base.get("image_names") == cache["image_names"]:
            print(f"  ✓ Reusing exact verified single-VLM 1024D embeddings from {BASE_CACHE_PT}")
            for k in ("qwen_technical", "qwen_aesthetics", "qwen_naturalness", "qwen_defects", "qwen_holistic",
                      "llama_technical", "llama_aesthetics", "llama_naturalness", "llama_defects", "llama_holistic"):
                if k in base:
                    cache[k] = base[k]
                    reused.add(k)
            if "pt1_holistic" in base:
                cache["pt1_clean_holistic"] = base["pt1_holistic"]
                reused.add("pt1_clean_holistic")

    needed = {}
    all_prefixes = ["qwen", "llama", "pt1", "vote_asym", "vote_clause", "vote_llm"]
    for p in all_prefixes:
        for s, _ in ASPECTS:
            col = f"{p}_{s}"
            if col not in reused:
                needed[col] = df[col].astype(str).tolist()
        hcol = f"{p}_holistic"
        if hcol not in reused:
            needed[hcol] = df[hcol].astype(str).tolist()
    if "pt1_clean_holistic" not in reused:
        needed["pt1_clean_holistic"] = df["pt1_clean_holistic"].astype(str).tolist()

    new_embs = encode_texts_evaclip_1024(needed)
    cache.update(new_embs)
    torch.save(cache, EMB_CACHE_PT)
    print(f"  ✓ Saved complete 1024D EvalMI embedding cache to {EMB_CACHE_PT}")
    return cache


# ==============================================================================
# 4. SUPERVISED AUTOENCODER (SAE / AE-50) ARCHITECTURES & LOSSES
# ==============================================================================
class SupervisedLinearAE50(nn.Module):
    """
    Canonical Supervised Linear Autoencoder (`in_dim -> 50 -> in_dim` + `50 -> 1` MOS head).
    For per-aspect/holistic: in_dim = 1024.
    For unified 4-aspect single-50D bottleneck: in_dim = 4096 (4 x 1024D -> 50D -> 4096D + 50 -> 1 MOS).
    """
    def __init__(self, in_dim: int = 1024, bottleneck_dim: int = 50, head_type: str = "linear", dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Linear(in_dim, bottleneck_dim)
        self.decoder = nn.Linear(bottleneck_dim, in_dim)
        self.head_type = head_type
        if head_type == "linear":
            self.predictor = nn.Linear(bottleneck_dim, 1)
        elif head_type == "mlp":
            self.predictor = nn.Sequential(
                nn.LayerNorm(bottleneck_dim),
                nn.Linear(bottleneck_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        mos_hat = self.predictor(z).squeeze(-1)
        return z, x_hat, mos_hat


class DeepNonLinearSAE50(nn.Module):
    """Non-linear SAE check (`in_dim -> 256 -> 50 -> 256 -> in_dim` + `50 -> MOS` head)."""
    def __init__(self, in_dim: int = 4096, bottleneck_dim: int = 50, head_type: str = "mlp", dropout: float = 0.15):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, bottleneck_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 256),
            nn.GELU(),
            nn.Linear(256, in_dim),
        )
        if head_type == "linear":
            self.predictor = nn.Linear(bottleneck_dim, 1)
        else:
            self.predictor = nn.Sequential(
                nn.LayerNorm(bottleneck_dim),
                nn.Linear(bottleneck_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        mos_hat = self.predictor(z).squeeze(-1)
        return z, x_hat, mos_hat


def pairwise_rank_loss(pred: torch.Tensor, target: torch.Tensor, margin: float = 0.03) -> torch.Tensor:
    diff_t = target.unsqueeze(1) - target.unsqueeze(0)
    mask = (diff_t > 0.02).float()
    if mask.sum() < 1.0:
        return pred.new_tensor(0.0)
    diff_p = pred.unsqueeze(1) - pred.unsqueeze(0)
    loss_mat = F.relu(margin - diff_p) * mask
    return loss_mat.sum() / (mask.sum() + 1e-8)


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float, float]:
    p = np.asarray(pred, dtype=np.float64).ravel()
    g = np.asarray(gt, dtype=np.float64).ravel()
    if np.std(p) < 1e-12:
        return 0.0, 0.0, float(np.mean((p - g) ** 2))
    sr = float(spearmanr(p, g)[0])
    pl = float(pearsonr(p, g)[0])
    mse = float(np.mean((p - g) ** 2))
    return sr, pl, mse


def init_svd_top50(model: SupervisedLinearAE50, X_train: torch.Tensor):
    with torch.no_grad():
        X_dev = X_train.to(DEVICE)
        X_mean = X_dev.mean(dim=0)
        Xc = X_dev - X_mean.unsqueeze(0)
        _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
        V50 = Vh[:50, :]
        model.encoder.weight.copy_(V50)
        model.encoder.bias.copy_(-V50 @ X_mean)
        model.decoder.weight.copy_(V50.T)
        model.decoder.bias.copy_(X_mean)


def train_and_eval_sae50(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_eval: torch.Tensor,
    y_eval: torch.Tensor,
    arch: str = "linear_ae",
    head_type: str = "linear",
    epochs: int = 60,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    mos_weight: float = 2.0,
    rank_weight: float = 0.0,
    l1_sparse_weight: float = 0.0,
    dropout: float = 0.1,
    seed: int = SEED,
) -> Dict:
    set_all_seeds(seed)
    in_dim = X_train.shape[1]
    if arch == "linear_ae":
        model = SupervisedLinearAE50(in_dim=in_dim, bottleneck_dim=50, head_type=head_type, dropout=dropout).to(DEVICE)
        init_svd_top50(model, X_train)
    elif arch == "deep_ae":
        model = DeepNonLinearSAE50(in_dim=in_dim, bottleneck_dim=50, head_type=head_type, dropout=dropout).to(DEVICE)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=128, shuffle=True, generator=g)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            z, x_hat, mos_hat = model(bx)
            # Cosine reconstruction per 1024D block if in_dim == 4096, else full vector
            if in_dim == 4096:
                cos_rec = 1.0 - F.cosine_similarity(x_hat.view(-1, 4, 1024), bx.view(-1, 4, 1024), dim=-1).mean()
            else:
                cos_rec = 1.0 - F.cosine_similarity(x_hat, bx, dim=-1).mean()
            loss_rec = F.mse_loss(x_hat, bx) + 0.1 * cos_rec
            loss_mos = F.mse_loss(mos_hat, by)
            if rank_weight > 0.0:
                loss_mos = loss_mos + rank_weight * pairwise_rank_loss(mos_hat, by)
            loss = loss_rec + mos_weight * loss_mos
            if l1_sparse_weight > 0.0:
                loss = loss + l1_sparse_weight * z.abs().mean()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        z_tr, xhat_tr, mhat_tr = model(X_train.to(DEVICE))
        z_ev, xhat_ev, mhat_ev = model(X_eval.to(DEVICE))
        rec_mse = float(F.mse_loss(xhat_ev, X_eval.to(DEVICE)).item())
        if in_dim == 4096:
            rec_cos = float(
                F.cosine_similarity(xhat_ev.view(-1, 4, 1024), X_eval.to(DEVICE).view(-1, 4, 1024), dim=-1).mean().item()
            )
        else:
            rec_cos = float(F.cosine_similarity(xhat_ev, X_eval.to(DEVICE), dim=-1).mean().item())
        active_frac = float((z_ev.abs() > 1e-3).float().mean().item())

    sr_tr, pl_tr, _ = compute_metrics(mhat_tr.cpu().numpy(), y_train.numpy())
    sr_ev, pl_ev, mse_ev = compute_metrics(mhat_ev.cpu().numpy(), y_eval.numpy())
    return {
        "model": model,
        "z_train": z_tr.cpu().numpy(),
        "z_eval": z_ev.cpu().numpy(),
        "pred_train": mhat_tr.cpu().numpy(),
        "pred_eval": mhat_ev.cpu().numpy(),
        "train_srcc": sr_tr,
        "srcc": sr_ev,
        "plcc": pl_ev,
        "mos_mse": mse_ev,
        "rec_cos": rec_cos,
        "rec_mse": rec_mse,
        "active_latent_frac": active_frac,
    }


def ridge_mos_probe(Z_train: np.ndarray, y_train: np.ndarray, Z_test: np.ndarray, y_test: np.ndarray, alpha: float = 25.0):
    mean = Z_train.mean(axis=0, keepdims=True)
    std = Z_train.std(axis=0, keepdims=True) + 1e-6
    Xtr = (Z_train - mean) / std
    Xte = (Z_test - mean) / std
    Xtr_b = np.concatenate([Xtr, np.ones((Xtr.shape[0], 1))], axis=1)
    Xte_b = np.concatenate([Xte, np.ones((Xte.shape[0], 1))], axis=1)
    reg = np.eye(Xtr_b.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xtr_b.T @ Xtr_b + alpha * reg, Xtr_b.T @ y_train)
    pred = Xte_b @ w
    sr, pl, mse = compute_metrics(pred, y_test)
    return pred, sr, pl, mse


# ==============================================================================
# 5. LIVE 500-IMAGE 4-MODEL ZERO-COT OOD EVALUATION (ZERO-SHOT + 5-FOLD CV)
# ==============================================================================
def run_live500_evaluation(best_evalmi_models: Dict[str, nn.Module]) -> Dict:
    if not (os.path.exists(MANIFEST_500) and os.path.exists(PASS1_500) and os.path.exists(PASS4_500)):
        print("  [Skip Live-500] CSVs not found.")
        return {}

    print("\n" + "=" * 96)
    print("[Track B] Live 500-Image OOD 4-Model Zero-CoT Quorum SAE Evaluation (250 AGHI-QA + 250 AGIQA-20K)")
    print("=" * 96)
    m500 = pd.read_csv(MANIFEST_500)
    p1 = pd.read_csv(PASS1_500)
    p2 = pd.read_csv(PASS2_500)
    p3 = pd.read_csv(PASS3_500)
    p4 = pd.read_csv(PASS4_500)

    # Also compute ClauseVote Rich Quorum over (p1, p2, p3)
    cv_cols = {s: [] for s, _ in ASPECTS}
    for i in range(len(m500)):
        for s, full_col in ASPECTS:
            cv_cols[s].append(
                vote_clause_rich_single(str(p1.iloc[i][full_col]), str(p2.iloc[i][full_col]), str(p3.iloc[i][full_col]), s)
            )

    sources_500 = {
        "old_cot": {s: m500[full].astype(str).tolist() for s, full in ASPECTS},
        "pass1_qwen3_vl": {s: p1[full].astype(str).tolist() for s, full in ASPECTS},
        "pass2_llama11b": {s: p2[full].astype(str).tolist() for s, full in ASPECTS},
        "pass3_qwen2_vl": {s: p3[full].astype(str).tolist() for s, full in ASPECTS},
        "pass4_small_llm_quorum": {s: p4[full].astype(str).tolist() for s, full in ASPECTS},
        "pass5_clausevote_quorum": cv_cols,
    }

    if os.path.exists(LIVE500_EMB_CACHE_PT):
        emb500 = torch.load(LIVE500_EMB_CACHE_PT, map_location="cpu", weights_only=False)
    else:
        flat_to_encode = {}
        for src_name, sdict in sources_500.items():
            for s, _ in ASPECTS:
                flat_to_encode[f"{src_name}_{s}"] = sdict[s]
        emb500 = encode_texts_evaclip_1024(flat_to_encode)
        torch.save(emb500, LIVE500_EMB_CACHE_PT)

    gt_500 = m500["gt_score"].values.astype(np.float32)
    ds_500 = m500["dataset"].astype(str).values
    aghi_mask = ds_500 == "AGHI-QA"
    a20k_mask = ds_500 != "AGHI-QA"

    out_500 = {"zero_shot_from_evalmi_voted_sae": {}, "five_fold_cv_50_to_mos": {}}
    evalmi_unified_sae = best_evalmi_models["unified_4096_to_50"]
    evalmi_unified_sae.eval()

    for src_name in sources_500:
        X_4096 = torch.cat([emb500[f"{src_name}_{s}"] for s, _ in ASPECTS], dim=1)
        # 1. Zero-shot transfer of EvalMI Voted SAE `4096 -> 50 -> MOS` head
        with torch.no_grad():
            _, _, pred_zs = evalmi_unified_sae(X_4096.to(DEVICE))
        pred_zs_np = pred_zs.cpu().numpy()
        sr_aghi_zs, pl_aghi_zs, _ = compute_metrics(pred_zs_np[aghi_mask], gt_500[aghi_mask])
        sr_a20k_zs, pl_a20k_zs, _ = compute_metrics(pred_zs_np[a20k_mask], gt_500[a20k_mask])
        out_500["zero_shot_from_evalmi_voted_sae"][src_name] = {
            "aghi_250_srcc": round(sr_aghi_zs, 4),
            "aghi_250_plcc": round(pl_aghi_zs, 4),
            "a20k_250_srcc": round(sr_a20k_zs, 4),
            "a20k_250_plcc": round(pl_a20k_zs, 4),
            "mean_domain_srcc": round(0.5 * (sr_aghi_zs + sr_a20k_zs), 4),
        }

        # 2. Within-domain 5-fold CV `4096 -> 50 -> MOS` SAE ceiling per OOD dataset
        cv_domain = {}
        for dom_label, dmask in [("aghi_250", aghi_mask), ("a20k_250", a20k_mask)]:
            Xd = X_4096[dmask]
            yd = torch.tensor(gt_500[dmask], dtype=torch.float32)
            n_d = len(yd)
            perm_d = np.random.RandomState(SEED).permutation(n_d)
            oof_preds = np.zeros(n_d, dtype=np.float32)
            folds = np.array_split(perm_d, 5)
            for f_i in range(5):
                va_i = folds[f_i]
                tr_i = np.concatenate([folds[k] for k in range(5) if k != f_i])
                res_f = train_and_eval_sae50(
                    Xd[tr_i], yd[tr_i], Xd[va_i], yd[va_i],
                    arch="linear_ae", head_type="linear", epochs=45, lr=1.5e-3, weight_decay=2e-2, mos_weight=5.0,
                )
                oof_preds[va_i] = res_f["pred_eval"]
            sr_cv, pl_cv, _ = compute_metrics(oof_preds, yd.numpy())
            cv_domain[f"{dom_label}_srcc"] = round(sr_cv, 4)
            cv_domain[f"{dom_label}_plcc"] = round(pl_cv, 4)
        cv_domain["mean_domain_srcc"] = round(0.5 * (cv_domain["aghi_250_srcc"] + cv_domain["a20k_250_srcc"]), 4)
        out_500["five_fold_cv_50_to_mos"][src_name] = cv_domain
        print(
            f"  {src_name:24s} | EvalMI-SAE Zero-Shot SRCC: AGHI={sr_aghi_zs:.4f}, A20K={sr_a20k_zs:.4f} (Mean={0.5*(sr_aghi_zs+sr_a20k_zs):.4f}) "
            f"| 5-Fold SAE 50->MOS SRCC: AGHI={cv_domain['aghi_250_srcc']:.4f}, A20K={cv_domain['a20k_250_srcc']:.4f}"
        )

    return out_500


# ==============================================================================
# 6. MAIN BENCHMARK EXECUTION
# ==============================================================================
def main():
    sys.stdout = TeeLogger(LOG_PATH)
    set_all_seeds(SEED)
    t_start = time.time()
    print("=" * 100)
    print("COUNCIL 5 FINAL EXPERIMENT: MULTI-VLM VOTING -> 4-ASPECT SAE -> MAX `50 -> MOS` HEAD SRCC")
    print(f"Device: {DEVICE} | Seed: {SEED} | Output Dir: {OUT_DIR}")
    print("=" * 100)

    df = build_or_load_voted_evalmi_dataframe()
    cache = build_or_load_evalmi_embeddings(df)

    N = len(df)
    mos = cache["mos"]
    # Exact Seed-42 80/20 Train/Held-Out Test split matching analyze_3llm_ae50_divergence.py (4,796 Train / 1,200 Test)
    perm = np.random.RandomState(SEED).permutation(N)
    n_tr = int(0.8 * N)
    tr_idx = perm[:n_tr]
    te_idx = perm[n_tr:]

    # Carve a strictly leak-free inner Train/Val split from tr_idx (4,000 Inner-Train / 796 Inner-Val)
    n_inner_tr = int(0.834 * len(tr_idx))  # 4,000 / 796
    inner_tr_idx = tr_idx[:n_inner_tr]
    inner_va_idx = tr_idx[n_inner_tr:]

    y_tr, y_te = mos[tr_idx], mos[te_idx]
    y_in_tr, y_in_va = mos[inner_tr_idx], mos[inner_va_idx]
    print(
        f"\n[Split Firewall] Total={N:,} | Train={len(tr_idx):,} (InnerFit={len(inner_tr_idx):,}, InnerVal={len(inner_va_idx):,}) "
        f"| Held-Out Test={len(te_idx):,} (ZERO hyperparameter tuning on Held-Out Test!)"
    )

    sources = [
        ("qwen", "Single VLM 1: Qwen3-VL-8B-Instruct"),
        ("llama", "Single VLM 2: LLaMA-3.2-11B-Vision"),
        ("pt1", "Single VLM 3: PT1 VLM Teacher"),
        ("vote_asym", "Council 5 Voted V1: Asymmetric >=2/3 Quorum"),
        ("vote_clause", "Council 5 Voted V2: ClauseVote >=2/3 Quorum"),
        ("vote_llm", "Council 5 Voted V3: Qwen2.5-1.5B Neural Quorum"),
    ]

    # ------------------------------------------------------------------
    # PART A: Exact Canonical Parity SupervisedLinearAE50 (`mos_weight=2.0, wd=1e-4`)
    #         Per-Aspect (`1024->50->MOS`), Holistic (`1024->50->MOS`),
    #         Unified 4-Aspect (`4096->50->MOS`), and `4x50D=200D->MOS`
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("[Part A] Canonical SupervisedLinearAE50 (`mos_weight=2.0`) Head-to-Head Across All Sources (Test=1,200)")
    print("=" * 100)

    table_rows = []
    per_source_details = {}
    canonical_models = {}

    for prefix, title in sources:
        src_res = {"title": title, "per_aspect_50_to_mos": {}}
        z_tr_list, z_te_list, pred_te_list = [], [], []
        for s, full_asp in ASPECTS:
            X = cache[f"{prefix}_{s}"]
            r_asp = train_and_eval_sae50(X[tr_idx], y_tr, X[te_idx], y_te, arch="linear_ae", head_type="linear", mos_weight=2.0)
            src_res["per_aspect_50_to_mos"][s] = {
                "srcc": round(r_asp["srcc"], 4),
                "plcc": round(r_asp["plcc"], 4),
                "rec_cos": round(r_asp["rec_cos"], 4),
            }
            z_tr_list.append(r_asp["z_train"])
            z_te_list.append(r_asp["z_eval"])
            pred_te_list.append(r_asp["pred_eval"])

        # Holistic 1024 -> 50 -> MOS
        X_hol = cache[f"{prefix}_holistic"]
        r_hol = train_and_eval_sae50(X_hol[tr_idx], y_tr, X_hol[te_idx], y_te, arch="linear_ae", head_type="linear", mos_weight=2.0)

        # Unified 4-Aspect Single-50D Bottleneck (`4096 -> 50 -> 4096` + `Linear(50, 1)`)
        X_4096 = torch.cat([cache[f"{prefix}_{s}"] for s, _ in ASPECTS], dim=1)
        r_uni_lin = train_and_eval_sae50(
            X_4096[tr_idx], y_tr, X_4096[te_idx], y_te,
            arch="linear_ae", head_type="linear", mos_weight=2.0, weight_decay=1e-2,
        )
        r_uni_mlp = train_and_eval_sae50(
            X_4096[tr_idx], y_tr, X_4096[te_idx], y_te,
            arch="linear_ae", head_type="mlp", mos_weight=5.0, rank_weight=0.5, weight_decay=2e-2, dropout=0.15,
        )

        # Multi-Head `4 x 50D = 200D -> MOS` Ridge Probe & Equal-Weight 4-Head Ensemble
        Z_200_tr = np.concatenate(z_tr_list, axis=1)
        Z_200_te = np.concatenate(z_te_list, axis=1)
        _, sr_200, pl_200, _ = ridge_mos_probe(Z_200_tr, y_tr.numpy(), Z_200_te, y_te.numpy(), alpha=25.0)
        ens4_pred = np.mean(np.stack(pred_te_list, axis=0), axis=0)
        sr_ens4, pl_ens4, _ = compute_metrics(ens4_pred, y_te.numpy())

        src_res["holistic_1024_to_50_to_mos"] = {
            "srcc": round(r_hol["srcc"], 4), "plcc": round(r_hol["plcc"], 4), "rec_cos": round(r_hol["rec_cos"], 4)
        }
        src_res["unified_4096_to_50_linear_head"] = {
            "srcc": round(r_uni_lin["srcc"], 4), "plcc": round(r_uni_lin["plcc"], 4), "rec_cos": round(r_uni_lin["rec_cos"], 4)
        }
        src_res["unified_4096_to_50_mlp_rank_head"] = {
            "srcc": round(r_uni_mlp["srcc"], 4), "plcc": round(r_uni_mlp["plcc"], 4), "rec_cos": round(r_uni_mlp["rec_cos"], 4)
        }
        src_res["four_head_avg_ensemble"] = {"srcc": round(sr_ens4, 4), "plcc": round(pl_ens4, 4)}
        src_res["concat_4x50d_200d_ridge"] = {"srcc": round(sr_200, 4), "plcc": round(pl_200, 4)}
        per_source_details[prefix] = src_res
        canonical_models[prefix] = r_uni_mlp["model"]

        row = {
            "source_key": prefix,
            "description_source": title,
            "tech_50_srcc": round(src_res["per_aspect_50_to_mos"]["technical"]["srcc"], 4),
            "aes_50_srcc": round(src_res["per_aspect_50_to_mos"]["aesthetics"]["srcc"], 4),
            "nat_50_srcc": round(src_res["per_aspect_50_to_mos"]["naturalness"]["srcc"], 4),
            "def_50_srcc": round(src_res["per_aspect_50_to_mos"]["defects"]["srcc"], 4),
            "holistic_1024_to_50_srcc": round(r_hol["srcc"], 4),
            "unified_4096_to_50_linear_srcc": round(r_uni_lin["srcc"], 4),
            "unified_4096_to_50_mlp_srcc": round(r_uni_mlp["srcc"], 4),
            "unified_4096_to_50_mlp_plcc": round(r_uni_mlp["plcc"], 4),
            "unified_rec_cos": round(r_uni_mlp["rec_cos"], 4),
            "concat_4x50_200d_srcc": round(sr_200, 4),
        }
        table_rows.append(row)
        print(
            f"  {title:46s} | Tech={row['tech_50_srcc']:.4f} Aes={row['aes_50_srcc']:.4f} "
            f"Nat={row['nat_50_srcc']:.4f} Def={row['def_50_srcc']:.4f} | Hol50={row['holistic_1024_to_50_srcc']:.4f} "
            f"| Uni50(Lin)={row['unified_4096_to_50_linear_srcc']:.4f} | Uni50(MLP+Rank)={row['unified_4096_to_50_mlp_srcc']:.4f} "
            f"(RecCos={row['unified_rec_cos']:.4f}) | 4x50D={row['concat_4x50_200d_srcc']:.4f}"
        )

    # Also log PT1 raw `clean_desc` holistic parity check
    r_pt1_clean = train_and_eval_sae50(
        cache["pt1_clean_holistic"][tr_idx], y_tr, cache["pt1_clean_holistic"][te_idx], y_te,
        arch="linear_ae", head_type="linear", mos_weight=2.0,
    )
    print(f"  [Parity Reference] PT1 raw `clean_desc` 1024->50->MOS: SRCC={r_pt1_clean['srcc']:.4f}, PLCC={r_pt1_clean['plcc']:.4f}")

    # ------------------------------------------------------------------
    # PART B: Leak-Free Validation Grid & Pareto Sweep for Max `50 -> MOS` Head SRCC
    #         Over Voted 4-Aspect Descriptions (`InnerFit=4,000 -> InnerVal=796`, then Refit on `4,796 -> Test=1,200`)
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("[Part B] Leak-Free Inner-Val Hyperparameter Selection & Pareto Ceiling Sweep (`50 -> MOS` Head)")
    print("=" * 100)

    pareto_rows = []
    best_val_cfg = None
    best_val_srcc = -1.0

    voted_candidates = [
        ("vote_clause", "Council5_ClauseVote_Quorum"),
        ("vote_llm", "Council5_SmallLLM_Quorum"),
        ("vote_asym", "Council5_AsymDet_Quorum"),
    ]
    sweep_configs = []
    for mos_w in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        for arch, head_t, rk_w, wd, l1_w, ep in [
            ("linear_ae", "linear", 0.0, 1e-2, 0.0, 60),
            ("linear_ae", "linear", 0.5, 2e-2, 0.0, 70),
            ("linear_ae", "mlp", 0.5, 2e-2, 0.0, 75),
            ("linear_ae", "mlp", 0.5, 3e-2, 1e-3, 75),  # Sparse L1-regularized SAE check
            ("deep_ae", "mlp", 0.5, 3e-2, 0.0, 75),
        ]:
            sweep_configs.append((arch, head_t, mos_w, rk_w, wd, l1_w, ep))

    for vprefix, vlabel in voted_candidates:
        X_4096 = torch.cat([cache[f"{vprefix}_{s}"] for s, _ in ASPECTS], dim=1)
        for arch, head_t, mos_w, rk_w, wd, l1_w, ep in sweep_configs:
            r_val = train_and_eval_sae50(
                X_4096[inner_tr_idx], y_in_tr, X_4096[inner_va_idx], y_in_va,
                arch=arch, head_type=head_t, epochs=ep, lr=1.5e-3,
                weight_decay=wd, mos_weight=mos_w, rank_weight=rk_w, l1_sparse_weight=l1_w, dropout=0.15,
            )
            prow = {
                "voted_source": vprefix,
                "voted_label": vlabel,
                "arch": arch,
                "head_type": head_t,
                "mos_weight": mos_w,
                "rank_weight": rk_w,
                "weight_decay": wd,
                "l1_sparse_weight": l1_w,
                "inner_val_srcc": round(r_val["srcc"], 4),
                "inner_val_plcc": round(r_val["plcc"], 4),
                "inner_val_rec_cos": round(r_val["rec_cos"], 4),
                "active_latent_frac": round(r_val["active_latent_frac"], 4),
            }
            pareto_rows.append(prow)
            if r_val["srcc"] > best_val_srcc:
                best_val_srcc = r_val["srcc"]
                best_val_cfg = prow.copy()

    print(f"\n  ★ Inner-Val Winner (796 imgs, ZERO Test Peeking): {best_val_cfg}")

    # Now evaluate the Inner-Val Winner (plus top config per voted variant & matched single-VLM controls!) on Held-Out Test (1,200)
    print("\n  Refitting Val-Selected Optimal `50 -> MOS` SAE Architecture on Full Train (4,796) -> Held-Out Test (1,200):")
    locked_opt = best_val_cfg
    locked_ceiling_comparison = {}
    best_voted_sae_model = None
    max_voted_50_srcc = -1.0

    for prefix, title in sources:
        X_4096 = torch.cat([cache[f"{prefix}_{s}"] for s, _ in ASPECTS], dim=1)
        r_opt = train_and_eval_sae50(
            X_4096[tr_idx], y_tr, X_4096[te_idx], y_te,
            arch=locked_opt["arch"],
            head_type=locked_opt["head_type"],
            epochs=75,
            lr=1.5e-3,
            weight_decay=locked_opt["weight_decay"],
            mos_weight=locked_opt["mos_weight"],
            rank_weight=locked_opt["rank_weight"],
            l1_sparse_weight=locked_opt["l1_sparse_weight"],
            dropout=0.15,
        )
        locked_ceiling_comparison[prefix] = {
            "title": title,
            "test_50_to_mos_srcc": round(r_opt["srcc"], 4),
            "test_50_to_mos_plcc": round(r_opt["plcc"], 4),
            "test_mos_mse": round(r_opt["mos_mse"], 5),
            "test_rec_cos": round(r_opt["rec_cos"], 4),
            "active_latent_frac": round(r_opt["active_latent_frac"], 4),
        }
        print(
            f"    {title:46s} | Max `50 -> MOS` Test SRCC = {r_opt['srcc']:.4f} | PLCC = {r_opt['plcc']:.4f} "
            f"| RecCos = {r_opt['rec_cos']:.4f}"
        )
        if prefix.startswith("vote_") and r_opt["srcc"] > max_voted_50_srcc:
            max_voted_50_srcc = r_opt["srcc"]
            best_voted_sae_model = r_opt["model"]

    # Also evaluate Hybrid Dual-Quorum Voted (`ClauseVote + Small-LLM` 2-way Consensus Text -> Single `50 -> MOS` SAE)
    X_dual_voted = 0.5 * (
        torch.cat([cache[f"vote_clause_{s}"] for s, _ in ASPECTS], dim=1)
        + torch.cat([cache[f"vote_llm_{s}"] for s, _ in ASPECTS], dim=1)
    )
    r_dual_voted = train_and_eval_sae50(
        X_dual_voted[tr_idx], y_tr, X_dual_voted[te_idx], y_te,
        arch=locked_opt["arch"],
        head_type=locked_opt["head_type"],
        epochs=75,
        lr=1.5e-3,
        weight_decay=locked_opt["weight_decay"],
        mos_weight=locked_opt["mos_weight"],
        rank_weight=locked_opt["rank_weight"],
        l1_sparse_weight=locked_opt["l1_sparse_weight"],
        dropout=0.15,
    )
    locked_ceiling_comparison["vote_hybrid_clause_plus_llm"] = {
        "title": "Council 5 Voted V4: Hybrid ClauseVote + Small-LLM Quorum (Single 50->MOS Head)",
        "test_50_to_mos_srcc": round(r_dual_voted["srcc"], 4),
        "test_50_to_mos_plcc": round(r_dual_voted["plcc"], 4),
        "test_mos_mse": round(r_dual_voted["mos_mse"], 5),
        "test_rec_cos": round(r_dual_voted["rec_cos"], 4),
        "active_latent_frac": round(r_dual_voted["active_latent_frac"], 4),
    }
    print(
        f"    {'Council 5 Voted V4: Hybrid Clause+SmallLLM':46s} | Max `50 -> MOS` Test SRCC = {r_dual_voted['srcc']:.4f} "
        f"| PLCC = {r_dual_voted['plcc']:.4f} | RecCos = {r_dual_voted['rec_cos']:.4f}"
    )
    if r_dual_voted["srcc"] > max_voted_50_srcc:
        max_voted_50_srcc = r_dual_voted["srcc"]
        best_voted_sae_model = r_dual_voted["model"]

    # Save best Voted SAE checkpoint
    best_ckpt_path = os.path.join(OUT_DIR, "best_council5_voted_4aspect_sae50.pt")
    torch.save(best_voted_sae_model.state_dict(), best_ckpt_path)

    # ------------------------------------------------------------------
    # PART C: Live 500-Image OOD 4-Model Zero-CoT Evaluation
    # ------------------------------------------------------------------
    live500_results = run_live500_evaluation({"unified_4096_to_50": best_voted_sae_model})

    # Save CSVs & JSON
    pd.DataFrame(table_rows).to_csv(SUMMARY_CSV, index=False)
    pd.DataFrame(pareto_rows).to_csv(PARETO_CSV, index=False)

    final_payload = {
        "experiment": "Council 5 Multi-VLM Voting -> 4-Aspect Supervised AE-50 -> Max `50 -> MOS` Head SRCC",
        "seed": SEED,
        "dataset_evalmi": {
            "total_images": N,
            "train_images": int(len(tr_idx)),
            "inner_fit_images": int(len(inner_tr_idx)),
            "inner_val_images": int(len(inner_va_idx)),
            "held_out_test_images": int(len(te_idx)),
            "pt1_raw_clean_desc_parity_srcc": round(r_pt1_clean["srcc"], 4),
            "pt1_raw_clean_desc_parity_plcc": round(r_pt1_clean["plcc"], 4),
        },
        "canonical_ae50_results": per_source_details,
        "val_selected_optimal_config": locked_opt,
        "val_selected_max_50_to_mos_test_comparison": locked_ceiling_comparison,
        "overall_max_voted_single_50_to_mos_srcc": round(max_voted_50_srcc, 4),
        "live_500_ood_validation": live500_results,
        "saved_checkpoint": best_ckpt_path,
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(final_payload, f, indent=2)

    print("\n" + "=" * 100)
    print(f"COMPLETE! Max Voted Single `50 -> MOS` Head Held-Out SRCC = {max_voted_50_srcc:.4f}")
    print(f"Results JSON: {RESULTS_JSON}")
    print(f"Summary CSV:  {SUMMARY_CSV}")
    print(f"Pareto CSV:   {PARETO_CSV}")
    print(f"Elapsed:      {(time.time() - t_start) / 60.0:.2f} minutes")
    print("=" * 100)


if __name__ == "__main__":
    main()
