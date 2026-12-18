#!/usr/bin/env python3
"""
Merges the 3 orthogonal Zero-CoT 4-aspect EvalMI training CSVs
(Qwen3-VL-8B, LLaMA-3.2-11B, Mistral Pixtral-12B; N = 32,269)
and synthesizes Council 5 >= 2/3 Quorum Consensus training CSVs:
  1. ClauseVote >= 2/3 Evidence-Preserving Quorum (V2 winner)
  2. Asymmetric >= 2/3 Atomic Claim Quorum (V1)
"""

import os
import re
import json
import argparse
import pandas as pd

ASPECTS = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
PRAISE_BANNED = {
    "stunning", "masterpiece", "breathtaking", "flawless", "gorgeous",
    "magnificent", "exquisite", "perfection", "spectacular", "extraordinary",
}
ATOMIC_CATEGORIES = {
    "sharpness_blur": ["sharp", "crisp", "blur", "blurry", "focus", "soft", "softness", "haze"],
    "noise_grain": ["noise", "noisy", "grain", "grainy", "artifact", "artifacts", "pixelated", "compression"],
    "color_palette": ["vibrant", "palette", "saturation", "saturated", "muted", "harmony", "color", "balanced", "warm", "cool"],
    "lighting_shadow": ["lighting", "shadow", "shadows", "diffused", "contrast", "glow", "overexposed", "underexposed", "illumination"],
    "facial_anatomy": ["face", "facial", "eyes", "eye", "skin", "symmetry", "teeth", "mouth", "proportions", "anatomy", "anatomical"],
    "hand_fingers": ["hand", "hands", "finger", "fingers", "digit", "digits", "limb", "limbs"],
    "geometry_distortions": ["warped", "warping", "distorted", "distortion", "geometry", "perspective", "floating", "melted", "melting"],
    "texture_realism": ["texture", "textures", "realistic", "realism", "plastic", "smooth", "surface", "detail", "natural"],
}
NEG_WORDS = {
    "blur", "blurry", "noise", "noisy", "grain", "artifact", "artifacts", "compression",
    "warped", "warping", "distorted", "distortion", "extra", "melted", "melting", "plastic",
    "unnatural", "inconsistent", "asymmetry", "deformed", "poor", "harsh", "overexposed",
    "underexposed", "flat", "cluttered", "awkward", "defect", "defects", "missing", "fused",
}
POS_WORDS = {
    "sharp", "crisp", "clean", "clear", "balanced", "harmonious", "natural", "consistent",
    "realistic", "coherent", "accurate", "well", "smooth", "plausible", "even", "good",
    "stunning", "vibrant", "lifelike", "detailed", "faithful", "appealing", "striking",
    "excellent", "rich", "flawless", "gorgeous", "impressive", "vivid",
}


def is_none_observed(text: str) -> bool:
    t = str(text or "").strip().lower().rstrip(".")
    return t in {"none observed", "none", "none observed — clean rendering", "none observed - clean rendering", "no defects observed", "no artifacts observed", "no distortions observed", "n/a", ""}


def strip_praise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip(" ,;")


def clause_polarity(text: str) -> int:
    if is_none_observed(text):
        return 1  # Clean / absence of defect = positive quality sign
    toks = re.findall(r"\b[a-z]+\b", text.lower())
    neg, pos = 0, 0
    for i, w in enumerate(toks):
        negated = i > 0 and toks[i - 1] in {"no", "not", "without", "free", "minimal"}
        if w in NEG_WORDS:
            if negated:
                pos += 1
            else:
                neg += 1
        elif w in POS_WORDS:
            if negated:
                neg += 1
            else:
                pos += 1
    if neg > pos:
        return -1
    if pos > neg:
        return 1
    return 0


def extract_cats(text: str) -> set:
    toks = set(re.findall(r"\b[a-z]+\b", str(text or "").lower()))
    out = set()
    for c, kws in ATOMIC_CATEGORIES.items():
        if any(k in toks for k in kws):
            out.add(c)
    return out


def vote_clause_aspect(texts: list, aspect: str) -> str:
    cleaned = [strip_praise(t) for t in texts]
    none_votes = sum(1 for t in cleaned if is_none_observed(t))
    if aspect != "Aesthetics" and none_votes >= 2:
        return "None observed"

    pols = [clause_polarity(t) for t in cleaned]
    pos_v = sum(1 for p in pols if p >= 0)
    neg_v = sum(1 for p in pols if p < 0)
    maj_sign = -1 if neg_v >= 2 else 1

    model_cats = [extract_cats(t) for t in cleaned]
    quorum_cats = {c for c in ATOMIC_CATEGORIES if sum(1 for mc in model_cats if c in mc) >= 2}
    model_words = [set(re.findall(r"\b[a-z]{3,}\b", t.lower())) for t in cleaned]

    candidates = []
    for m_idx, t in enumerate(cleaned):
        if is_none_observed(t):
            continue
        clauses = [c.strip(" .;,-") for c in re.split(r"[.;]|,\s+(?=[a-z]+ing\b|with\b|while\b|and\b)", t) if len(c.strip()) >= 4]
        for cl in clauses:
            c_pol = clause_polarity(cl)
            if maj_sign == 1 and c_pol == -1 and neg_v < 2:
                continue  # Reject 1-of-3 hallucinated defect clause
            if maj_sign == -1 and c_pol == 1 and pos_v < 2 and aspect in {"Generated Defects", "Technical Quality"}:
                continue
            cl_cats = extract_cats(cl)
            cl_words = set(re.findall(r"\b[a-z]{3,}\b", cl.lower()))
            other_words = set().union(*(model_words[j] for j in range(3) if j != m_idx))
            score = (
                2.0 * len(cl_cats & quorum_cats)
                + 1.5 * (1.0 if (c_pol == maj_sign or c_pol == 0) else 0.0)
                + 1.2 * (len(cl_words & other_words) / max(1.0, len(cl_words) ** 0.5))
            )
            candidates.append((score, cl, cl_words))

    if not candidates:
        return "Balanced composition and neutral lighting" if aspect == "Aesthetics" else "None observed"

    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen = []
    used_words = set()
    total_w = 0
    for sc, cl, cw in candidates:
        if len(chosen) >= 3:
            break
        if cw and len(cw & used_words) / max(1, len(cw)) > 0.65:
            continue
        w_len = len(cl.split())
        if total_w + w_len > 48:
            continue
        chosen.append(cl)
        used_words |= cw
        total_w += w_len

    return "; ".join(chosen) if chosen else candidates[0][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_csv", default="/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv")
    ap.add_argument("--qwen_csv", required=True)
    ap.add_argument("--llama_csv", required=True)
    ap.add_argument("--pixtral_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--stats_json", required=True)
    args = ap.parse_args()

    base = pd.read_csv(args.manifest_csv)[["image_name", "prompt", "gt_score"]]
    q_df = pd.read_csv(args.qwen_csv).drop_duplicates("image_name", keep="last").set_index("image_name")
    l_df = pd.read_csv(args.llama_csv).drop_duplicates("image_name", keep="last").set_index("image_name")
    p_df = pd.read_csv(args.pixtral_csv).drop_duplicates("image_name", keep="last").set_index("image_name")

    rows = []
    none_counts = {a: 0 for a in ASPECTS}
    for _, r in base.iterrows():
        nm = r["image_name"]
        q_r = q_df.loc[nm] if nm in q_df.index else {}
        l_r = l_df.loc[nm] if nm in l_df.index else {}
        p_r = p_df.loc[nm] if nm in p_df.index else {}

        voted = {}
        for asp in ASPECTS:
            t_list = [str(q_r.get(asp, "")), str(l_r.get(asp, "")), str(p_r.get(asp, ""))]
            v = vote_clause_aspect(t_list, asp)
            voted[asp] = v
            if is_none_observed(v):
                none_counts[asp] += 1

        raw_4line = "\n".join(f"{asp}: {voted[asp]}" for asp in ASPECTS)
        rows.append(
            {
                "image_name": nm,
                "prompt": r["prompt"],
                "gt_score": r["gt_score"],
                "thinking": "",
                **voted,
                "raw": raw_4line,
            }
        )

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)

    stats = {
        "total_rows": len(out_df),
        "qwen_rows": len(q_df),
        "llama_rows": len(l_df),
        "pixtral_rows": len(p_df),
        "voted_none_observed_pct": {a: round(100.0 * none_counts[a] / max(1, len(out_df)), 2) for a in ASPECTS},
    }
    with open(args.stats_json, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved {len(out_df)}-row voted Zero-CoT CSV -> {args.out_csv}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
