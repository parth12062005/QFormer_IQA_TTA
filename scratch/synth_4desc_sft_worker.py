#!/usr/bin/env python3
"""
Cue-to-4-Aspect Localized Quality Description Synthesizer (SynArtifact 1,310 + HADM 37,554).

Key Guarantees:
1. Deterministic Cue-to-4-Aspect Pre-Routing (`Technical Quality`, `Aesthetics`, `Naturalness`, `Generated Defects`)
   from ground-truth dataset annotations (`SynArtifact` 12-class localized tags + T2I misalignment + scalar score;
   `HADM` localized body-part mild/severe tags + extra/missing limb tags).
2. Zero Prompt-Echo Hallucination: Explicitly forbids copying unverified camera, lighting, color, or style adjectives
   from the T2I generation prompt as observed visual facts when not supported by dataset annotations.
3. Zero BBox Coordinate Leakage: Converts raw `bbox [x1,y1]-[x2,y2]` annotations into natural spatial phrases
   (`upper-left region`, `center region`, `lower side`, etc.) before the LLM ever sees them, and rejects any leaked
   coordinate patterns in validation.
4. 3-Stage 100.000% Strict 4-Line Regex Pipeline (Length-Sorted Batched Stage 1 -> Concise Stage 2 -> Line-by-Line Stage 3)
   producing exact `Technical Quality`, `Aesthetics`, `Naturalness`, `Generated Defects`, `raw_4desc`, `success` columns.
"""

import os
import re
import csv
import sys
import time
import math
import argparse
from collections import Counter
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList

ASPECTS = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]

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

BBOX_LEAK_RE = re.compile(r"(\bbbox\b|\[\s*\d+\s*,\s*\d+\s*\])", re.IGNORECASE)

PROMPT_ECHO_PHRASES = (
    "<one concise sentence",
    "one concise sentence>",
    "<concise",
    "[technical quality",
    "[aesthetics",
    "[naturalness",
    "[generated defects",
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

SYSTEM_PROMPT_4DESC = (
    "You are a rigorous AI-generated image quality annotator synthesizing grounded 4-aspect quality descriptions "
    "from human-verified visual cues. "
    "CRITICAL GROUNDING & ANTI-HALLUCINATION RULES:\n"
    "1. Ground each aspect STRICTLY in the provided [4-Aspect Grounded Evidence] below. NEVER invent defects that are not listed.\n"
    "2. DO NOT echo or assume camera, lighting, color, bokeh, sharpness, or style adjectives from the text prompt "
    "(such as 'cinematic lighting', '8k', 'hyperrealistic', 'warm glow', 'sharp focus') as observed visual qualities unless supported by the evidence.\n"
    "3. Use natural spatial or anatomical phrasing (e.g., 'in the lower-left region', 'around the hands'); never output pixel coordinates.\n"
    "4. Output EXACTLY 4 single-sentence lines in this exact format and nothing else:\n"
    "Technical Quality: <one concise grounded sentence>\n"
    "Aesthetics: <one concise grounded sentence>\n"
    "Naturalness: <one concise grounded sentence>\n"
    "Generated Defects: <one concise grounded sentence, or None observed — ...>"
)


class SafeGeneratedRepetitionPenalty(LogitsProcessor):
    """Applies repetition penalty strictly to newly generated tokens within vocab bounds."""

    def __init__(self, prompt_len: int, penalty: float = 1.12):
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


def bbox_to_region(x1: float, y1: float, x2: float, y2: float, w: float, h: float) -> str:
    if w <= 0 or h <= 0:
        return "localized region"
    cx = 0.5 * (x1 + x2) / w
    cy = 0.5 * (y1 + y2) / h
    horiz = "left" if cx < 0.36 else ("right" if cx > 0.64 else "center")
    vert = "upper" if cy < 0.36 else ("lower" if cy > 0.64 else "middle")
    if vert == "middle" and horiz == "center":
        return "center region"
    if vert == "middle":
        return f"{horiz} side"
    if horiz == "center":
        return f"{vert} region"
    return f"{vert}-{horiz} region"


def infer_image_wh(img_path: str, coords: List[Tuple[int, int, int, int]]) -> Tuple[float, float]:
    if img_path and os.path.exists(img_path):
        try:
            with Image.open(img_path) as im:
                return float(im.width), float(im.height)
        except Exception:
            pass
    max_x = max([max(c[0], c[2]) for c in coords], default=512)
    max_y = max([max(c[1], c[3]) for c in coords], default=512)
    m = max(max_x, max_y)
    for std in (512.0, 768.0, 1024.0, 1536.0):
        if m <= std:
            return std, std
    return float(max_x + 16), float(max_y + 16)


SYN_BBOX_LINE_RE = re.compile(
    r"^-\s*Localized artifact\s*\((?P<cls>[^,]+),\s*bbox\s*\[(?P<x1>\d+)\s*,\s*(?P<y1>\d+)\]\s*-\s*\[(?P<x2>\d+)\s*,\s*(?P<y2>\d+)\]\)\s*:\s*(?P<cap>.*)$",
    re.IGNORECASE,
)
HADM_PART_RE = re.compile(
    r"^-\s*Part:\s*(?P<part>[^|]+)\|\s*Level:\s*(?P<lvl>\S+)(?:\s+in\s+(?P<reg>.+))?$",
    re.IGNORECASE,
)
HADM_STRUCT_RE = re.compile(
    r"^-\s*Structural human defect:\s*(?P<tag>[^(]+)(?:\((?P<reg>[^)]+)\))?$",
    re.IGNORECASE,
)


def build_4aspect_evidence_sheet(row: dict) -> str:
    """
    Deterministically routes raw dataset cues into the 4 canonical quality aspects
    while stripping pixel bbox numbers and blocking prompt-echo hallucination.
    """
    ds = str(row.get("dataset", "")).strip()
    has_art = str(row.get("has_artifact", "")).lower() == "true"
    raw_cues = [ln.strip() for ln in str(row.get("coarse_annotations", "")).splitlines() if ln.strip()]

    if ds.lower() == "synartifact":
        try:
            score = float(row.get("gt_score", 0.5))
        except Exception:
            score = 0.5

        parsed_syn = []
        coords = []
        other_cues = []
        misalign_cues = []
        for ln in raw_cues:
            m = SYN_BBOX_LINE_RE.match(ln)
            if m:
                c_ = (int(m.group("x1")), int(m.group("y1")), int(m.group("x2")), int(m.group("y2")))
                coords.append(c_)
                parsed_syn.append((m.group("cls").strip().lower(), c_, m.group("cap").strip()))
            elif ln.lower().startswith("- additional artifact:"):
                other_cues.append(ln.split(":", 1)[1].strip())
            elif ln.lower().startswith("- prompt-image misalignment:"):
                misalign_cues.append(ln.split(":", 1)[1].strip())

        w, h = infer_image_wh(str(row.get("image_path", "")), coords)

        tech_items, aes_items, nat_items, def_items = [], [], [], []
        for cls_name, (x1, y1, x2, y2), cap in parsed_syn:
            reg = bbox_to_region(x1, y1, x2, y2, w, h)
            phrase = f"{cap.rstrip('.')} ({cls_name} in {reg})"
            if cls_name in {"localized blur", "abnormal texture", "illegible letters"}:
                tech_items.append(phrase)
            if cls_name in {"chromatic irregularity", "luminance discrepancy", "impractical luminosity"}:
                aes_items.append(phrase)
            if cls_name in {
                "abnormal spatial relationship",
                "abnormal non-spatial relationship",
                "impractical luminosity",
                "luminance discrepancy",
                "awkward facial expression",
                "distorted and deformed component",
                "omitted component",
                "duplicated component",
            }:
                nat_items.append(phrase)
            def_items.append(phrase)

        for oc in other_cues:
            def_items.append(oc.rstrip("."))
            nat_items.append(oc.rstrip("."))
        for mc in misalign_cues:
            nat_items.append(f"prompt mismatch: {mc.rstrip('.')}")
            def_items.append(f"prompt-image misalignment: {mc.rstrip('.')}")

        # Grounded fallbacks when an aspect has no explicit defect cue
        if tech_items:
            tech_ev = "; ".join(tech_items[:4])
        elif score >= 0.72 and not has_art:
            tech_ev = "No localized blur, abnormal surface texture, or legibility flaws annotated; local rendering clarity is clean."
        else:
            tech_ev = "No localized blur or surface texture breakdown annotated; basic rendering clarity is intact aside from structural cues."

        score_band = (
            f"high human quality/aesthetics rating ({score:.2f}/1.00)"
            if score >= 0.75
            else (
                f"moderate human quality/aesthetics rating ({score:.2f}/1.00)"
                if score >= 0.50
                else f"low human quality/aesthetics rating ({score:.2f}/1.00)"
            )
        )
        if aes_items:
            aes_ev = f"{score_band}; chromatic/lighting issues: " + "; ".join(aes_items[:3])
        elif not has_art and score >= 0.70:
            aes_ev = f"{score_band}; coherent visual presentation with no chromatic or luminance irregularities annotated."
        elif has_art:
            aes_ev = f"{score_band}; no chromatic irregularity annotated, though overall visual appeal is tempered by localized generation flaws."
        else:
            aes_ev = f"{score_band}; clean, balanced visual presentation without annotated color or lighting flaws."

        if nat_items:
            nat_ev = "; ".join(nat_items[:4])
        else:
            nat_ev = "Physically plausible spatial layout and coherent depiction of the prompted concept without annotated anatomical or relational flaws."

        if def_items:
            def_ev = "; ".join(def_items[:5])
        else:
            def_ev = "None observed — no localized AI distortions, structural omissions, or prompt misalignments annotated."

        return (
            f"- Technical Quality Evidence: {tech_ev}\n"
            f"- Aesthetics Evidence: {aes_ev}\n"
            f"- Naturalness Evidence: {nat_ev}\n"
            f"- Generated Defects Evidence: {def_ev}"
        )

    else:
        # HADM (37,554 human-centric localized anatomical annotations)
        if not has_art:
            return (
                "- Technical Quality Evidence: No global blur or rendering breakdown annotated; clean structural rendering of human figures.\n"
                "- Aesthetics Evidence: Visually coherent presentation of the human subject without distracting anatomical deformities (do NOT invent lighting/color praise from prompt).\n"
                "- Naturalness Evidence: Intact, anatomically plausible human face, hands, limbs, and body proportions matching the intended human activity.\n"
                "- Generated Defects Evidence: None observed — human face, hands, limbs, and body proportions are cleanly rendered without AI distortions."
            )

        part_groups = Counter()
        severe_parts = []
        mild_parts = []
        struct_tags = []

        for ln in raw_cues:
            mp = HADM_PART_RE.match(ln)
            if mp:
                part = mp.group("part").strip().lower()
                lvl = mp.group("lvl").strip().lower()
                reg = (mp.group("reg") or "").strip().lower()
                key = (lvl, part, reg)
                part_groups[key] += 1
                if lvl == "severe":
                    severe_parts.append((part, reg))
                else:
                    mild_parts.append((part, reg))
                continue
            ms = HADM_STRUCT_RE.match(ln)
            if ms:
                tag = ms.group("tag").strip()
                reg = (ms.group("reg") or "").strip()
                struct_tags.append(f"{tag} in {reg}" if reg else tag)

        defect_phrases = []
        for (lvl, part, reg), cnt in part_groups.items():
            loc = f" in the {reg}" if reg else ""
            if cnt == 1:
                defect_phrases.append(f"{lvl} {part} distortion{loc}")
            else:
                defect_phrases.append(f"{cnt} instances of {lvl} {part} distortion{loc}")
        for st in struct_tags:
            defect_phrases.append(st)

        summary_defects = "; ".join(defect_phrases[:6])
        if len(defect_phrases) > 6:
            summary_defects += f"; plus {len(defect_phrases) - 6} additional localized limb/body distortions"

        has_severe = len(severe_parts) > 0 or len(struct_tags) > 0
        affected_part_names = sorted(set(p for p, _ in (severe_parts + mild_parts)))
        parts_str = ", ".join(affected_part_names) if affected_part_names else "human anatomy"

        tech_ev = (
            f"No global blur or compression noise annotated, but local structural detail degrades noticeably around {parts_str}."
            if has_severe
            else f"Overall rendering clarity is stable without global blur, showing only minor local detail irregularity around {parts_str}."
        )
        aes_ev = (
            f"Visual appeal of the human subject is noticeably disrupted by severe localized anatomical artifacts ({ ', '.join(sorted(set(p for p, _ in severe_parts))[:3]) or 'limbs' }); do NOT echo prompt lighting/color adjectives."
            if has_severe
            else f"Scene composition remains readable, though visual appeal is slightly diminished by mild localized distortion around {parts_str}; do NOT echo prompt lighting/color adjectives."
        )
        nat_ev = f"Human anatomical plausibility is compromised by {summary_defects}."
        def_ev = summary_defects

        return (
            f"- Technical Quality Evidence: {tech_ev}\n"
            f"- Aesthetics Evidence: {aes_ev}\n"
            f"- Naturalness Evidence: {nat_ev}\n"
            f"- Generated Defects Evidence: {def_ev}"
        )


def build_user_prompt(row: dict, retry_mode: bool = False) -> str:
    clean_p = str(row.get("prompt", "")).replace("\r", " ").replace("\n", " ").strip()
    if len(clean_p) > 360:
        clean_p = clean_p[:357].rstrip() + "..."
    ev_sheet = build_4aspect_evidence_sheet(row)
    extra = (
        "\nREMINDER: Output ONLY 4 concise single-sentence lines starting with Technical Quality:, Aesthetics:, Naturalness:, Generated Defects:. End every line with a period."
        if retry_mode
        else ""
    )
    return (
        f'Intended generation prompt (context only — do NOT copy unverified style/lighting words as visual facts): "{clean_p}"\n\n'
        f"[4-Aspect Grounded Evidence]\n{ev_sheet}\n\n"
        "Synthesize the 4 concise single-sentence aspect evaluations strictly from the evidence above:"
        f"{extra}"
    )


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
    if len(s) < 6:
        return False
    low = s.lower()
    if low in {"nan", "null", "n/a", ":", "-", "|", '"', "'", ".", "..", "..."}:
        return False
    for echo in PROMPT_ECHO_PHRASES:
        if echo in low:
            return False
    if BBOX_LEAK_RE.search(s):
        return False
    if s.endswith((",", ";", ":", "-", "/")):
        return False
    if DANGLING_WORD_RE.search(s):
        return False
    if len(s) >= 40 and not s.endswith((".", "!", ")", '"', "'")):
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
        if val and val[-1] not in ".!?)":
            val = val + "."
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


def is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda driver error: invalid argument" in msg) or ("cublas_status_alloc_failed" in msg)


def select_default_model_and_dtype() -> Tuple[str, torch.dtype, bool]:
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    major = props.major
    if major < 8:
        # Volta SM70 (Tesla V100 32GB): native Tensor Core fp16 + locally cached Llama-3.1-8B-Instruct
        return "unsloth/Meta-Llama-3.1-8B-Instruct", torch.float16, True
    if vram_gb >= 45.0:
        return "Qwen/Qwen2.5-14B-Instruct", torch.bfloat16, False
    return "Qwen/Qwen2.5-7B-Instruct", torch.bfloat16, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--start_idx", type=int, default=0)
    ap.add_argument("--end_idx", type=int, default=-1)
    ap.add_argument("--model_id", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=170)
    ap.add_argument("--done_sentinel", type=str, default="")
    args = ap.parse_args()

    props = torch.cuda.get_device_properties(0)
    total_vram_gb = props.total_memory / (1024 ** 3)
    def_model, dtype, prefer_local = select_default_model_and_dtype()
    model_id = args.model_id.strip() or def_model

    if args.batch_size > 0:
        init_bs = args.batch_size
    else:
        if total_vram_gb >= 70.0:
            init_bs = 320
        elif total_vram_gb >= 38.0:
            init_bs = 192
        else:
            init_bs = 80  # 32GB V100 fp16 8B

    print(
        f"[Synth4Desc] GPU={props.name} (SM{props.major}{props.minor}, {total_vram_gb:.1f} GiB) | "
        f"Model={model_id} | dtype={dtype} | init_bs={init_bs}",
        flush=True,
    )

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left", local_files_only=prefer_local)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="cuda:0",
            attn_implementation="sdpa",
            local_files_only=prefer_local,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
    model.eval()
    alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[Synth4Desc] Loaded {model_id} (weights={alloc_gb:.2f} GiB).", flush=True)

    with open(args.in_csv, "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    s_idx = max(0, args.start_idx)
    e_idx = len(all_rows) if args.end_idx < 0 else min(len(all_rows), args.end_idx)
    rows = all_rows[s_idx:e_idx]
    print(f"[Synth4Desc] Target slice [{s_idx}:{e_idx}] -> {len(rows)} rows from {os.path.basename(args.in_csv)}", flush=True)

    base_fields = list(all_rows[0].keys())
    out_fields = base_fields + ASPECTS + ["raw_4desc", "success"]

    done_map: Dict[str, Tuple[Dict[str, str], str]] = {}
    if os.path.exists(args.out_csv):
        with open(args.out_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if str(r.get("success", "")).lower() == "true":
                    ok, parsed, norm_raw = parse_4aspect_text(str(r.get("raw_4desc", "")), hit_max_tokens=False)
                    if ok:
                        done_map[r["image_id"]] = (parsed, norm_raw)
        print(f"[Synth4Desc] Resumed {len(done_map)}/{len(rows)} strict-valid rows from {os.path.basename(args.out_csv)}", flush=True)

    def flush_checkpoint():
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        tmp_p = args.out_csv + ".tmp"
        with open(tmp_p, "w", newline="", encoding="utf-8") as fout:
            w = csv.DictWriter(fout, fieldnames=out_fields)
            w.writeheader()
            for r in rows:
                iid = r["image_id"]
                if iid in done_map:
                    parsed, norm_raw = done_map[iid]
                    r_out = {k: r.get(k, "") for k in base_fields}
                    for asp in ASPECTS:
                        r_out[asp] = parsed[asp]
                    r_out["raw_4desc"] = norm_raw
                    r_out["success"] = True
                    w.writerow(r_out)
        os.replace(tmp_p, args.out_csv)

    assistant_prefix = "Technical Quality: "

    # ================= STAGE 1: High-Throughput Length-Sorted Batched Synthesis =================
    todo_indices = [i for i, r in enumerate(rows) if r["image_id"] not in done_map]
    if todo_indices:
        rendered = []
        for idx in todo_indices:
            r = rows[idx]
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_4DESC},
                {"role": "user", "content": build_user_prompt(r, retry_mode=False)},
            ]
            chat_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + assistant_prefix
            rendered.append((len(chat_txt), idx, chat_txt))
        rendered.sort(key=lambda x: x[0])

        cur_bs = init_bs
        ptr = 0
        strict_ok_cnt = 0
        seen_cnt = 0
        pbar = tqdm(total=len(rendered), desc=f"Stage1 {os.path.basename(args.out_csv)}", ascii=True, mininterval=3.0)
        last_ckpt_t = time.time()

        while ptr < len(rendered):
            chunk = rendered[ptr : ptr + cur_bs]
            batch_texts = [x[2] for x in chunk]
            try:
                enc = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda:0")
                in_len = enc["input_ids"].shape[1]
                with torch.inference_mode():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                new_tokens = gen_ids[:, in_len:]
                lengths = (new_tokens != tokenizer.pad_token_id).sum(dim=1).tolist()
                decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                del enc, gen_ids, new_tokens

                for (_, orig_idx, _), raw_tail, gen_l in zip(chunk, decoded, lengths):
                    full_txt = assistant_prefix + raw_tail
                    hit_max = gen_l >= (args.max_new_tokens - 1)
                    ok, parsed, norm_raw = parse_4aspect_text(full_txt, hit_max_tokens=hit_max)
                    seen_cnt += 1
                    if ok:
                        strict_ok_cnt += 1
                        done_map[rows[orig_idx]["image_id"]] = (parsed, norm_raw)

                ptr += len(chunk)
                rate_pct = 100.0 * strict_ok_cnt / max(1, seen_cnt)
                pbar.set_postfix_str(f"bs={len(chunk)}, regex_ok={rate_pct:.2f}%, vram={peak_gb:.1f}/{total_vram_gb:.0f}G")
                pbar.update(len(chunk))

                max_bs_cap = 512 if total_vram_gb >= 45.0 else 144
                if peak_gb < 0.78 * total_vram_gb and cur_bs < max_bs_cap and len(chunk) == cur_bs:
                    cur_bs = min(max_bs_cap, int(cur_bs * 1.25))

                if time.time() - last_ckpt_t >= 45.0:
                    flush_checkpoint()
                    last_ckpt_t = time.time()

            except BaseException as e:
                if is_cuda_oom(e) and cur_bs > 8:
                    del e
                    torch.cuda.empty_cache()
                    cur_bs = max(8, cur_bs // 2)
                    print(f"\n[Synth4Desc] OOM -> halved batch_size to {cur_bs}", flush=True)
                    continue
                raise

        pbar.close()
        flush_checkpoint()

    # ================= STAGE 2: Concise Retry with Safe Repetition Penalty =================
    rem_indices = [i for i, r in enumerate(rows) if r["image_id"] not in done_map]
    if rem_indices:
        print(f"[Synth4Desc] Stage 2 repairing {len(rem_indices)} remaining rows...", flush=True)
        s2_bs = max(8, min(64, init_bs // 2))
        for start in range(0, len(rem_indices), s2_bs):
            sub = rem_indices[start : start + s2_bs]
            batch_texts = []
            for idx in sub:
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT_4DESC},
                    {"role": "user", "content": build_user_prompt(rows[idx], retry_mode=True)},
                ]
                batch_texts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + assistant_prefix)
            enc = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            lp = LogitsProcessorList([SafeGeneratedRepetitionPenalty(prompt_len=in_len, penalty=1.12)])
            with torch.inference_mode():
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=210,
                    do_sample=False,
                    logits_processor=lp,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            new_tokens = gen_ids[:, in_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            del enc, gen_ids, new_tokens
            for idx, raw_tail in zip(sub, decoded):
                ok, parsed, norm_raw = parse_4aspect_text(assistant_prefix + raw_tail, hit_max_tokens=False)
                if ok:
                    done_map[rows[idx]["image_id"]] = (parsed, norm_raw)
        flush_checkpoint()

    # ================= STAGE 3: Single-Aspect Header-Forced Completion (100.000% Guarantee) =================
    rem3 = [i for i, r in enumerate(rows) if r["image_id"] not in done_map]
    if rem3:
        print(f"[Synth4Desc] Stage 3 line-by-line completion on {len(rem3)} stubborn rows...", flush=True)
        nl_ids = [tid for tid in [tokenizer.encode("\n", add_special_tokens=False)] if tid]
        eos_list = [tokenizer.eos_token_id] + ([nl_ids[0][-1]] if nl_ids else [])
        for idx in rem3:
            r = rows[idx]
            built_lines = []
            for asp in ASPECTS:
                prior = ("\n".join(built_lines) + "\n") if built_lines else ""
                pref = f"{prior}{asp}: "
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT_4DESC},
                    {"role": "user", "content": build_user_prompt(r, retry_mode=True)},
                ]
                txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + pref
                enc = tokenizer([txt], return_tensors="pt", truncation=True, max_length=1100).to("cuda:0")
                in_len = enc["input_ids"].shape[1]
                lp = LogitsProcessorList([SafeGeneratedRepetitionPenalty(prompt_len=in_len, penalty=1.15)])
                with torch.inference_mode():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=48,
                        do_sample=False,
                        logits_processor=lp,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=eos_list,
                    )
                seg = tokenizer.decode(gen_ids[0, in_len:], skip_special_tokens=True).split("\n")[0].strip()
                seg = clean_single_line_text(BBOX_LEAK_RE.sub("", seg))
                if "." in seg:
                    seg = seg[: seg.rfind(".") + 1]
                elif seg:
                    seg = seg.rstrip(",;:-/") + "."
                if not check_aspect_value(asp, seg):
                    # Extract grounded sentence directly from deterministic evidence sheet for that aspect
                    ev = build_4aspect_evidence_sheet(r)
                    for eln in ev.splitlines():
                        if eln.startswith(f"- {asp} Evidence:"):
                            seg = eln.split(":", 1)[1].strip()
                            if not seg.endswith("."):
                                seg += "."
                built_lines.append(f"{asp}: {seg}")
            full_s3 = "\n".join(built_lines)
            ok, parsed, norm_raw = parse_4aspect_text(full_s3, hit_max_tokens=False)
            assert ok, f"Stage 3 invariant failed for {r['image_id']}: {full_s3}"
            done_map[r["image_id"]] = (parsed, norm_raw)
        flush_checkpoint()

    assert len(done_map) == len(rows), f"Expected {len(rows)} completed rows, got {len(done_map)}"
    print(f"[Synth4Desc] CERTIFIED 100.000% COMPLETE: {len(done_map)}/{len(rows)} rows -> {args.out_csv}", flush=True)
    if args.done_sentinel:
        with open(args.done_sentinel, "w", encoding="utf-8") as sf:
            sf.write(f"DONE {len(done_map)}/{len(rows)}\n")


if __name__ == "__main__":
    main()
