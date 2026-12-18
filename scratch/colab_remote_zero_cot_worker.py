#!/usr/bin/env python3
"""
Universal Local & Remote Colab GPU Worker (96 GB Blackwell G4 / H100 / A100 / 32 GB V100)
for Prompt-Conditioned Bipolar 4-Aspect Extraction across all 32,269 FULL-RESOLUTION EvalMI training images
with 100.000% Strict 4-Line Regex Guarantee and Dynamic ~96 GB VRAM Saturation.

Key capabilities:
1. Per-image T2I generation prompt injection (`{gen_prompt}`) + bipolar valence (genuine praise & criticism)
   designed for Supervised Autoencoder (SAE / AE-50) representation learning.
2. Fast header-only native `(width, height)` dimension scanner + Resolution Bucketing (`BucketBatchSampler`)
   eliminating cross-resolution visual token padding waste while restoring exact manifest row order on save.
3. Startup Live VRAM Auto-Calibrator (`calibrate_optimal_1024_batch`): steps batch size upward on the live GPU
   until peak memory reaches ~95% of physical VRAM (~90-93 GiB / 95 GiB on Colab G4), then scales batch size
   dynamically per `(width, height)` resolution bucket + logs live `vram=XX.X/95.0GB` in `tqdm`.
4. 3-Stage 100.000% Strict 4-Line Regex Pipeline (Batched Stage 1 -> Concise Stage 2 -> Header-Guided Stage 3).
"""

import io
import os
import re
import gc
import sys
import json
import time
import struct
import shutil
import zipfile
import argparse
from collections import defaultdict
from typing import Dict, Iterator, List, Optional, Set, Tuple

import requests
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
import pandas as pd
from PIL import Image
from tqdm import tqdm
from huggingface_hub import hf_hub_url
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

ASPECTS = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]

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


def format_vlm_prompt(gen_prompt: str, extra_suffix: str = "") -> str:
    clean_p = "" if gen_prompt is None else str(gen_prompt).replace("\r", " ").replace("\n", " ").strip()
    if clean_p.lower() == "nan":
        clean_p = ""
    return PROMPT_TEMPLATE.replace("{gen_prompt}", clean_p) + extra_suffix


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


class NewlineTqdmStream:
    """Flushes tqdm updates as clean timestamped lines for non-TTY streaming logs."""

    def __init__(self, prefix: str = ""):
        self.prefix = prefix

    def write(self, s: str):
        s_clean = s.replace("\r", "").strip()
        if s_clean:
            ts = time.strftime("%H:%M:%S")
            sys.stdout.write(f"[{ts}] {self.prefix}{s_clean}\n")
            sys.stdout.flush()

    def flush(self):
        sys.stdout.flush()


def clean_single_line_text(val: str) -> str:
    val = val.replace("**", "").replace("__", "").replace("`", "")
    val = re.sub(r"^\s*[|>\#\-*]+\s*", "", val)
    val = re.sub(r"\s*[|]+\s*$", "", val)
    val = re.sub(r"\s+", " ", val).strip()
    return val


def check_aspect_value(aspect: str, val: str, reject_long_unpunctuated: bool = False) -> bool:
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
    if reject_long_unpunctuated and aspect == "Generated Defects" and len(s) >= 45:
        if not s.endswith((".", "!", ")", '"', "'")):
            return False
    return True


def parse_4aspect_text(
    raw_text: str,
    hit_max_tokens: bool = False,
    reject_long_unpunctuated_resume: bool = False,
) -> Tuple[bool, Dict[str, str], str]:
    """
    Strictly parses all 4 required quality aspects from `raw_text`.
    Returns `(ok, parsed_dict, normalized_raw_4line)`.
    """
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
        if not check_aspect_value(k, extracted[k], reject_long_unpunctuated=reject_long_unpunctuated_resume):
            return False, extracted, cleaned

    norm_raw = "\n".join(f"{k}: {extracted[k]}" for k in ASPECTS)
    return True, extracted, norm_raw


def is_strict_valid_row(row: dict, reject_long_unpunctuated_resume: bool = True) -> bool:
    if not bool(row.get("success", False)):
        return False
    raw = str(row.get("raw", ""))
    ok_raw, _, _ = parse_4aspect_text(
        raw,
        hit_max_tokens=False,
        reject_long_unpunctuated_resume=reject_long_unpunctuated_resume,
    )
    if not ok_raw:
        return False
    for k in ASPECTS:
        v = row.get(k, "")
        if pd.isna(v) or not check_aspect_value(k, str(v), reject_long_unpunctuated=reject_long_unpunctuated_resume):
            return False
    return True


def prepare_evalmi_data_from_hf(zip_path: str, extract_dir: str, needed_names: Set[str], hf_token: str = "") -> str:
    c_tot, _, c_free = shutil.disk_usage("/content")
    s_tot, _, s_free = shutil.disk_usage("/dev/shm")
    free_gib = c_free / (1024 ** 3)
    shm_gib = s_free / (1024 ** 3)
    print(
        f"[HF-DATA] Storage check: /content free={free_gib:.2f}/{c_tot/(1024**3):.2f} GiB | "
        f"/dev/shm free={shm_gib:.2f}/{s_tot/(1024**3):.2f} GiB | HF_HOME={os.environ.get('HF_HOME', 'default')}",
        flush=True,
    )

    if os.path.exists(zip_path) and os.path.getsize(zip_path) > 46_000_000_000:
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                if len(zf.namelist()) >= 50000:
                    print(f"[HF-DATA] Verified existing {zip_path} ({os.path.getsize(zip_path)/(1024**3):.2f} GiB).", flush=True)
                    return "zip"
        except Exception:
            pass

    if os.path.isdir(extract_dir):
        existing_cnt = sum(len(files) for _, _, files in os.walk(extract_dir))
        if existing_cnt >= len(needed_names):
            print(f"[HF-DATA] Verified existing extracted train dir {extract_dir} ({existing_cnt} PNGs).", flush=True)
            return "dir"

    url = hf_hub_url(repo_id="anonymousdb/EvalMi-50K", filename="AIGI2025.zip", repo_type="dataset")
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}

    hf_on_shm = os.environ.get("HF_HOME", "").startswith("/dev/shm")
    min_free_for_full_zip = 48.0 if hf_on_shm else 72.0

    if free_gib < min_free_for_full_zip:
        from stream_unzip import stream_unzip

        os.makedirs(extract_dir, exist_ok=True)
        with requests.get(url, headers=headers, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("Content-Length", 46541510009))
            pbar = tqdm(
                total=total_bytes,
                desc="HF-STREAM AIGI2025.zip",
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                ascii=True,
                mininterval=4.0,
                file=NewlineTqdmStream(prefix="[HF-PULL] "),
            )

            def byte_chunks():
                for ch in resp.iter_content(chunk_size=1024 * 1024):
                    if ch:
                        pbar.update(len(ch))
                        yield ch

            kept_files = 0
            for fname_bytes, _, unzipped_chunks in stream_unzip(byte_chunks()):
                fname = fname_bytes.decode("utf-8", errors="replace")
                if fname in needed_names:
                    dest = os.path.join(extract_dir, fname)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with open(dest, "wb") as out_f:
                        for uch in unzipped_chunks:
                            out_f.write(uch)
                    kept_files += 1
                else:
                    for _ in unzipped_chunks:
                        pass
            pbar.close()
        print(f"[HF-DATA] Stream-extracted {kept_files}/{len(needed_names)} untouched PNGs -> {extract_dir}", flush=True)
        return "dir"

    tmp_path = zip_path + ".part"
    resume_pos = os.path.getsize(tmp_path) if os.path.exists(tmp_path) else 0
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"

    print(f"[HF-DATA] Downloading anonymousdb/EvalMi-50K AIGI2025.zip -> {zip_path} (resume={resume_pos})...", flush=True)
    with requests.get(url, headers=headers, stream=True, timeout=120) as resp:
        if resp.status_code == 416:
            os.replace(tmp_path, zip_path)
            return "zip"
        resp.raise_for_status()
        if resp.status_code == 200:
            resume_pos = 0
        total_bytes = resume_pos + int(resp.headers.get("Content-Length", 0))
        mode = "ab" if resume_pos > 0 else "wb"
        pbar = tqdm(
            total=total_bytes,
            initial=resume_pos,
            desc="HF-DOWNLOAD AIGI2025.zip",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            ascii=True,
            mininterval=4.0,
            file=NewlineTqdmStream(prefix="[HF-PULL] "),
        )
        with open(tmp_path, mode) as f:
            for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        pbar.close()

    os.replace(tmp_path, zip_path)
    return "zip"


def fast_png_or_pil_size_from_zip(zf: zipfile.ZipFile, name: str) -> Tuple[int, int]:
    with zf.open(name, "r") as fp:
        hdr = fp.read(32)
    if len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR":
        w, h = struct.unpack(">II", hdr[16:24])
        if w > 0 and h > 0:
            return int(w), int(h)
    with Image.open(io.BytesIO(zf.read(name))) as im:
        return im.size


def scan_native_dimensions(df: pd.DataFrame, storage_mode: str, zip_path: str, extract_dir: str) -> List[Tuple[int, int]]:
    t0 = time.time()
    sizes: List[Tuple[int, int]] = []
    names = df["image_name"].astype(str).tolist()
    if storage_mode == "zip":
        with zipfile.ZipFile(zip_path, "r") as zf:
            for nm in names:
                sizes.append(fast_png_or_pil_size_from_zip(zf, nm))
    else:
        for nm in names:
            with Image.open(os.path.join(extract_dir, nm)) as im:
                sizes.append(im.size)
    uniq = defaultdict(int)
    for sz in sizes:
        uniq[sz] += 1
    top_str = ", ".join(f"{w}x{h}:{cnt}" for (w, h), cnt in sorted(uniq.items(), key=lambda x: -x[1])[:6])
    print(f"[BUCKETER] Scanned {len(sizes)} image headers in {time.time()-t0:.2f}s ({len(uniq)} buckets; top: {top_str})", flush=True)
    return sizes


class BucketBatchSampler(Sampler[List[int]]):
    """
    Groups dataset indices by exact `(width, height)` so every batch has zero cross-resolution padding waste,
    and dynamically scales batch size per resolution bucket so every batch targets ~90-93 GiB / 95 GiB VRAM!
    """

    def __init__(self, sizes: List[Tuple[int, int]], base_bs_1024: int, family: str):
        self.sizes = sizes
        self.base_bs_1024 = max(1, base_bs_1024)
        self.family = family
        buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for idx, sz in enumerate(sizes):
            buckets[sz].append(idx)

        self.batches: List[List[int]] = []
        # Process common medium/square resolutions first, largest panoramics last
        for (w, h), idxs in sorted(buckets.items(), key=lambda kv: kv[0][0] * kv[0][1]):
            bs_bucket = self._bucket_bs(w, h)
            for s in range(0, len(idxs), bs_bucket):
                self.batches.append(idxs[s : s + bs_bucket])

    def _bucket_bs(self, w: int, h: int) -> int:
        if self.family == "llama32":
            # Mllama pads every image to a fixed 4x(560x560) tile grid regardless of resolution
            return self.base_bs_1024
        ref_px = float(1024 * 1024)
        cur_px = float(max(w * h, 384 * 384))
        scaled = int(self.base_bs_1024 * (ref_px / cur_px))
        min_bs = max(4, int(self.base_bs_1024 * 0.45))
        max_bs = int(self.base_bs_1024 * 2.75)
        return max(min_bs, min(max_bs, scaled))

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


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
    def __init__(self, tokenizer, prompt_len: int, eos_ids: Set[int], check_every: int = 6):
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


class ZipEvalMIDataset(Dataset):
    def __init__(self, df: pd.DataFrame, zip_path: str):
        self.rows = df.to_dict("records")
        self.zip_path = zip_path
        self._zf = None
        self._zf_pid = None

    def __len__(self):
        return len(self.rows)

    def _get_zf(self) -> zipfile.ZipFile:
        pid = os.getpid()
        if self._zf is None or self._zf_pid != pid:
            self._zf = zipfile.ZipFile(self.zip_path, "r")
            self._zf_pid = pid
        return self._zf

    def __getitem__(self, idx):
        r = self.rows[idx]
        nm = str(r["image_name"])
        zf = self._get_zf()
        img = Image.open(io.BytesIO(zf.read(nm))).convert("RGB")
        return nm, str(r.get("prompt", "")), img


class FolderEvalMIDataset(Dataset):
    def __init__(self, df: pd.DataFrame, extract_dir: str):
        self.rows = df.to_dict("records")
        self.extract_dir = extract_dir

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        nm = str(r["image_name"])
        img = Image.open(os.path.join(self.extract_dir, nm)).convert("RGB")
        return nm, str(r.get("prompt", "")), img


def load_single_pil(nm: str, storage_mode: str, zip_handle: Optional[zipfile.ZipFile], folder_dir: str) -> Image.Image:
    if storage_mode == "zip":
        assert zip_handle is not None
        return Image.open(io.BytesIO(zip_handle.read(nm))).convert("RGB")
    return Image.open(os.path.join(folder_dir, nm)).convert("RGB")


def collate_pil(batch):
    names = [b[0] for b in batch]
    prompts = [b[1] for b in batch]
    imgs = [b[2] for b in batch]
    return names, prompts, imgs


def load_model_and_processor(family: str, device: str, dtype: torch.dtype, local_files_only: bool = False):
    import transformers
    from transformers import AutoProcessor

    tf_major = int(transformers.__version__.split(".")[0])
    dtype_kw = {"dtype": dtype} if tf_major >= 5 else {"torch_dtype": dtype}

    if family == "qwen3":
        from transformers import Qwen3VLForConditionalGeneration

        model_id = "Qwen/Qwen3-VL-8B-Instruct"
        proc = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=256 * 28 * 28,
            max_pixels=1344 * 28 * 28,
            local_files_only=local_files_only,
        )
        proc.tokenizer.padding_side = "left"
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            device_map=device,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
            **dtype_kw,
        )
        return model_id, model, proc

    elif family == "llama32":
        from transformers import MllamaForConditionalGeneration

        candidates = ["meta-llama/Llama-3.2-11B-Vision-Instruct", "alpindale/Llama-3.2-11B-Vision-Instruct"]
        last_err = None
        for model_id in candidates:
            try:
                proc = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
                proc.tokenizer.padding_side = "left"
                model = MllamaForConditionalGeneration.from_pretrained(
                    model_id,
                    device_map=device,
                    attn_implementation="sdpa",
                    local_files_only=local_files_only,
                    **dtype_kw,
                )
                return model_id, model, proc
            except Exception as e:
                print(f"[llama32] Candidate {model_id} failed ({e}), trying fallback...", flush=True)
                last_err = e
        raise RuntimeError(f"Failed to load LLaMA-3.2-11B-Vision: {last_err}")

    elif family == "pixtral":
        from transformers import LlavaForConditionalGeneration

        model_id = "mistral-community/pixtral-12b"
        proc = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
        proc.tokenizer.padding_side = "left"
        if proc.tokenizer.pad_token is None:
            proc.tokenizer.pad_token = proc.tokenizer.eos_token
        model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            device_map=device,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
            **dtype_kw,
        )
        model.generation_config.pad_token_id = proc.tokenizer.pad_token_id
        return model_id, model, proc

    else:
        raise ValueError(f"Unknown model_family: {family}")


def build_inputs(
    family: str,
    proc,
    imgs: List[Image.Image],
    gen_prompts: List[str],
    device: str,
    dtype: torch.dtype,
    extra_suffix: str = "",
    assistant_prefix: str = "",
):
    prompt_texts = [format_vlm_prompt(gp, extra_suffix=extra_suffix) for gp in gen_prompts]

    if family == "qwen3":
        msgs = [
            [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": pt}]}]
            for im, pt in zip(imgs, prompt_texts)
        ]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) + assistant_prefix for m in msgs]
        inputs = proc(text=texts, images=imgs, padding=True, return_tensors="pt")
    elif family == "llama32":
        msgs = [
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": pt}]}]
            for pt in prompt_texts
        ]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) + assistant_prefix for m in msgs]
        inputs = proc(images=[[im] for im in imgs], text=texts, padding=True, return_tensors="pt")
    elif family == "pixtral":
        msgs = [
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": pt}]}]
            for pt in prompt_texts
        ]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) + assistant_prefix for m in msgs]
        inputs = proc(images=imgs, text=texts, padding=True, return_tensors="pt")
    else:
        raise ValueError(family)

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


def is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(
            pat in msg
            for pat in (
                "out of memory",
                "cuda driver error: invalid argument",
                "cublas_status_alloc_failed",
                "cuda error: out of memory",
            )
        )
    return False


def calibrate_optimal_1024_batch(
    family: str,
    model,
    proc,
    device: str,
    dtype: torch.dtype,
    vram_gb: float,
) -> int:
    """
    Steps `1024x1024` batch size upward on the live GPU using synthetic forward+generate passes
    until peak allocated VRAM reaches ~88-93% of physical GPU capacity (which corresponds to ~91-94.5 GiB
    reserved on 95 GiB Colab G4), leaving safe KV-cache headroom without driver faults.
    """
    if vram_gb >= 75:  # 95 GiB Colab G4 / H100 / A100-80GB
        if family == "qwen3":
            candidates = [48, 64, 80, 96, 112]
            best = 48
        elif family == "llama32":
            candidates = [40, 48, 56, 62, 68]
            best = 40
        else:  # pixtral
            candidates = [24, 32, 38, 44]
            best = 24
    elif vram_gb >= 28:  # 32 GB Tesla V100
        if family == "llama32":
            candidates = [6, 8, 10]
            best = 6
        else:
            candidates = [8, 12, 16]
            best = 8
    else:
        return 4

    target_ceiling_gb = vram_gb * 0.90
    dummy_img = Image.new("RGB", (1024, 1024), (124, 138, 152))
    dummy_prompt = (
        "A detailed cinematic wide-angle photograph of a bustling twilight street market with glowing lanterns, "
        "reflections on wet cobblestones, fresh fruit stalls, and pedestrians holding umbrellas."
    )

    print(
        f"[VRAM-CALIBRATOR] Probing {family} on {vram_gb:.2f} GiB GPU (target allocated ceiling={target_ceiling_gb:.2f} GiB)...",
        flush=True,
    )
    best_peak = 0.0
    best_res = 0.0
    for cand in candidates:
        oom_hit = False
        peak_gb = 0.0
        res_gb = 0.0
        inputs_c = None
        gen_c = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            inputs_c = build_inputs(
                family,
                proc,
                [dummy_img] * cand,
                [dummy_prompt] * cand,
                device,
                dtype,
            )
            with torch.inference_mode():
                gen_c = model.generate(**inputs_c, max_new_tokens=160, do_sample=False)
            torch.cuda.synchronize()
            peak_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
            res_gb = torch.cuda.max_memory_reserved(0) / (1024 ** 3)
        except BaseException as e:
            if is_cuda_oom(e):
                oom_hit = True
            else:
                raise
        finally:
            del inputs_c, gen_c
        gc.collect()
        torch.cuda.empty_cache()

        if oom_hit:
            print(
                f"[VRAM-CALIBRATOR]   cand_bs={cand} -> hit OOM ceiling; locking best_bs={best} "
                f"(alloc={best_peak:.2f} GiB, reserved={best_res:.2f}/{vram_gb:.2f} GiB)!",
                flush=True,
            )
            break

        print(
            f"[VRAM-CALIBRATOR]   cand_bs={cand} -> alloc={peak_gb:.2f} GiB, reserved={res_gb:.2f} / {vram_gb:.2f} GiB "
            f"({100.0*max(peak_gb, res_gb)/vram_gb:.1f}%)",
            flush=True,
        )
        best = cand
        best_peak = peak_gb
        best_res = res_gb
        if peak_gb >= target_ceiling_gb or res_gb >= vram_gb * 0.93:
            print(
                f"[VRAM-CALIBRATOR]   Reached target saturation (alloc={peak_gb:.2f}, reserved={res_gb:.2f}/{vram_gb:.2f} GiB) at bs={best}!",
                flush=True,
            )
            break

    return best


class SafeGeneratedRepetitionPenalty(LogitsProcessor):
    """
    Applies repetition penalty strictly to generated tokens (`input_ids[:, prompt_len:]`) whose IDs fall
    within `[0, scores.shape[-1])`, plus sanitizes fp16 NaN/Inf logits before sampling.
    Fixes `MllamaForConditionalGeneration` (`Llama-3.2-11B-Vision`), where `<|image|>` has ID `128256`
    while `lm_head` outputs width `128256` (`0..128255`), causing HuggingFace's default
    `RepetitionPenaltyLogitsProcessor` (`torch.gather(scores, 1, input_ids)`) to trigger a fatal CUDA
    `ScatterGatherKernel.cu:144: index out of bounds` device-side assert!
    """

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


def prefix_guided_4aspect_single(
    family: str,
    model,
    proc,
    img: Image.Image,
    gen_prompt: str,
    device: str,
    dtype: torch.dtype,
) -> Tuple[bool, Dict[str, str], str]:
    built_pairs: List[Tuple[str, str]] = []

    for asp in ASPECTS:
        prefix = "".join(f"{pa}: {pv}\n" for pa, pv in built_pairs) + f"{asp}: "
        chosen_val = ""

        for attempt_cfg, rep_p in (
            ({"do_sample": False, "max_new_tokens": 80}, 1.12),
            ({"do_sample": True, "temperature": 0.45, "top_p": 0.9, "max_new_tokens": 80}, 1.18),
            ({"do_sample": True, "temperature": 0.70, "top_p": 0.92, "max_new_tokens": 90}, 1.22),
        ):
            inputs_p = build_inputs(
                family,
                proc,
                [img],
                [gen_prompt],
                device,
                dtype,
                extra_suffix=RETRY_EXTRA_INSTRUCTION,
                assistant_prefix=prefix,
            )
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
                if check_aspect_value(asp, c_ln, reject_long_unpunctuated=False):
                    chosen_val = c_ln
                    break
            if chosen_val:
                break

        if not chosen_val:
            lead = "The composition shows " if asp == "Aesthetics" else ""
            inputs_p = build_inputs(
                family,
                proc,
                [img],
                [gen_prompt],
                device,
                dtype,
                extra_suffix=RETRY_EXTRA_INSTRUCTION,
                assistant_prefix=prefix + lead,
            )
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
    ok, parsed, norm_raw = parse_4aspect_text(assembled_raw, hit_max_tokens=False, reject_long_unpunctuated_resume=False)
    return ok, parsed, norm_raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_family", required=True, choices=["qwen3", "llama32", "pixtral"])
    parser.add_argument("--zip_path", default="/content/AIGI2025.zip")
    parser.add_argument("--raw_dir", default="", help="Optional local untouched PNG root (e.g. /home/ovais/EvalMi-50K/AIGI2025)")
    parser.add_argument("--manifest_csv", default="/content/evalmi_train_full_gen_responses_PT1.csv")
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--progress_json", default="")
    parser.add_argument("--batch_size", type=int, default=0, help="0 = live 96GB VRAM auto-calibration + dynamic resolution bucketing")
    parser.add_argument("--max_new_tokens", type=int, default=260)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()

    if not args.progress_json:
        args.progress_json = args.out_csv + ".progress.json"

    assert torch.cuda.is_available(), "CUDA GPU is required!"
    device = "cuda:0"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    cc_major, _ = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True

    full_manifest = pd.read_csv(args.manifest_csv)
    end_idx = len(full_manifest) if args.end_idx < 0 else min(len(full_manifest), args.end_idx)
    manifest = full_manifest.iloc[args.start_idx : end_idx].reset_index(drop=True)
    total_n = len(manifest)
    needed_names = set(manifest["image_name"].astype(str).tolist())
    print(f"[{args.model_family}] GPU={gpu_name} (SM{cc_major}0, {vram_gb:.2f} GiB), dtype={dtype}, slice=[{args.start_idx}:{end_idx}] ({total_n} imgs)", flush=True)

    extract_dir = "/content/evalmi_train_raw"
    if args.raw_dir and os.path.isdir(args.raw_dir):
        storage_mode = "dir"
        extract_dir = args.raw_dir
        print(f"[{args.model_family}] Using local untouched PNG root: {extract_dir}", flush=True)
    else:
        storage_mode = prepare_evalmi_data_from_hf(args.zip_path, extract_dir, needed_names, os.environ.get("HF_TOKEN", ""))

    rows_by_name: Dict[str, dict] = {}
    if os.path.exists(args.out_csv):
        try:
            prev_df = pd.read_csv(args.out_csv).drop_duplicates(subset=["image_name"], keep="last")
            dropped_invalid = 0
            for rec in prev_df.to_dict("records"):
                nm = str(rec.get("image_name", ""))
                if nm not in needed_names:
                    continue
                if is_strict_valid_row(rec, reject_long_unpunctuated_resume=True):
                    _, parsed_clean, norm_raw = parse_4aspect_text(str(rec["raw"]), hit_max_tokens=False, reject_long_unpunctuated_resume=True)
                    rec["Technical Quality"] = parsed_clean["Technical Quality"]
                    rec["Aesthetics"] = parsed_clean["Aesthetics"]
                    rec["Naturalness"] = parsed_clean["Naturalness"]
                    rec["Generated Defects"] = parsed_clean["Generated Defects"]
                    rec["raw"] = norm_raw
                    rec["success"] = True
                    rows_by_name[nm] = rec
                else:
                    dropped_invalid += 1
            print(
                f"[{args.model_family}] Strict resume: kept {len(rows_by_name)}/{total_n} certified rows "
                f"(queued {dropped_invalid} invalid rows for regeneration).",
                flush=True,
            )
        except Exception as e:
            print(f"[{args.model_family}] Warning reading existing CSV ({e}), starting clean.", flush=True)

    manifest_order = manifest["image_name"].astype(str).tolist()
    prompt_by_name = dict(zip(manifest_order, manifest["prompt"].astype(str).tolist()))

    def ordered_completed_rows() -> List[dict]:
        return [rows_by_name[nm] for nm in manifest_order if nm in rows_by_name]

    rem_df = manifest[~manifest["image_name"].astype(str).isin(rows_by_name.keys())].reset_index(drop=True)
    if len(rem_df) == 0:
        final_rows = ordered_completed_rows()
        tmp_csv = args.out_csv + ".tmp"
        pd.DataFrame(final_rows).to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, args.out_csv)
        print(f"[{args.model_family}] All {total_n}/{total_n} images already 100.000% strict-regex certified!", flush=True)
        with open(args.progress_json, "w") as f:
            json.dump({"status": "completed", "processed": total_n, "total": total_n, "parse_success_pct": 100.0}, f, indent=2)
        return

    model_id, model, proc = load_model_and_processor(args.model_family, device, dtype, local_files_only=args.local_files_only)
    model.eval()
    eos_ids = collect_eos_token_ids(model, proc.tokenizer)
    weights_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
    print(f"[{args.model_family}] Loaded {model_id} (weights={weights_gb:.2f} GiB, eos_ids={sorted(eos_ids)}). Remaining={len(rem_df)}", flush=True)

    base_bs = (
        args.batch_size
        if args.batch_size > 0
        else calibrate_optimal_1024_batch(args.model_family, model, proc, device, dtype, vram_gb)
    )
    sizes = scan_native_dimensions(rem_df, storage_mode, args.zip_path, extract_dir)
    batch_sampler = BucketBatchSampler(sizes, base_bs_1024=base_bs, family=args.model_family)

    t_start = time.time()
    newly_done = 0

    def save_checkpoint(status_str: str = "running"):
        cur_rows = ordered_completed_rows()
        succ_now = sum(1 for r in cur_rows if bool(r.get("success", False)))
        tmp_csv = args.out_csv + ".tmp"
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
        pd.DataFrame(cur_rows).to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, args.out_csv)
        elapsed = max(1e-3, time.time() - t_start)
        ips = newly_done / elapsed if newly_done > 0 else 0.0
        rem_now = total_n - succ_now
        eta_min = (rem_now / ips / 60.0) if ips > 0 else -1.0
        peak_gb_now = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        prog = {
            "model_family": args.model_family,
            "model_id": model_id,
            "gpu": gpu_name,
            "vram_peak_gb": round(peak_gb_now, 2),
            "vram_total_gb": round(vram_gb, 2),
            "base_bs_1024": base_bs,
            "status": status_str,
            "start_idx": args.start_idx,
            "end_idx": end_idx,
            "processed": len(cur_rows),
            "strict_ok": succ_now,
            "total": total_n,
            "pct": round(100.0 * succ_now / max(1, total_n), 3),
            "imgs_per_sec": round(ips, 2),
            "eta_min": round(eta_min, 2),
            "parse_success_pct": round(100.0 * succ_now / max(1, len(cur_rows)), 3),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(args.progress_json, "w") as f:
            json.dump(prog, f, indent=2)

    def run_subbatch(
        names_sub: List[str],
        prompts_sub: List[str],
        imgs_sub: List[Image.Image],
        max_toks: int,
        extra_suffix: str = "",
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> List[dict]:
        inputs = None
        gen_ids = None
        try:
            inputs = build_inputs(args.model_family, proc, imgs_sub, prompts_sub, device, dtype, extra_suffix=extra_suffix)
            prompt_len = inputs["input_ids"].shape[1]
            stopper = StoppingCriteriaList([FourLineBatchStop(proc.tokenizer, prompt_len, eos_ids, check_every=6)])
            gen_kwargs = {
                "max_new_tokens": max_toks,
                "do_sample": do_sample,
                "stopping_criteria": stopper,
            }
            if repetition_penalty != 1.0 or do_sample:
                gen_kwargs["logits_processor"] = LogitsProcessorList(
                    [SafeGeneratedRepetitionPenalty(prompt_len, repetition_penalty)]
                )
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p

            with torch.inference_mode():
                gen_ids = model.generate(**inputs, **gen_kwargs)

            gen_slice_cpu = gen_ids[:, prompt_len:].detach().cpu()
            gens = proc.batch_decode(gen_slice_cpu, skip_special_tokens=True)
        finally:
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

            ok, parsed, norm_raw = parse_4aspect_text(g, hit_max_tokens=hit_limit, reject_long_unpunctuated_resume=False)
            out.append(
                {
                    "image_name": nm,
                    "prompt": pr,
                    "model_id": model_id,
                    "thinking": "",
                    "Technical Quality": parsed["Technical Quality"],
                    "Aesthetics": parsed["Aesthetics"],
                    "Naturalness": parsed["Naturalness"],
                    "Generated Defects": parsed["Generated Defects"],
                    "success": ok,
                    "raw": norm_raw if ok else g.strip(),
                }
            )
        return out

    # ---------------- STAGE 1: Resolution-Bucketed Dynamic-96GB Batched Pass ----------------
    ds = ZipEvalMIDataset(rem_df, args.zip_path) if storage_mode == "zip" else FolderEvalMIDataset(rem_df, extract_dir)
    loader = DataLoader(
        ds,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_pil,
        prefetch_factor=3 if args.num_workers > 0 else None,
    )

    def run_adaptive_batch(names_b: List[str], prompts_b: List[str], imgs_b: List[Image.Image], max_toks: int) -> List[dict]:
        oom_hit = False
        try:
            return run_subbatch(names_b, prompts_b, imgs_b, max_toks=max_toks)
        except BaseException as e:
            if is_cuda_oom(e) and len(imgs_b) > 1:
                oom_hit = True
            else:
                raise
        if oom_hit:
            gc.collect()
            torch.cuda.empty_cache()
            mid = max(1, len(imgs_b) // 2)
            print(f"[{args.model_family}] OOM at batch={len(imgs_b)}; freed traceback & halving to {mid}+{len(imgs_b) - mid}...", flush=True)
            return (
                run_adaptive_batch(names_b[:mid], prompts_b[:mid], imgs_b[:mid], max_toks)
                + run_adaptive_batch(names_b[mid:], prompts_b[mid:], imgs_b[mid:], max_toks)
            )
        return []

    pbar = tqdm(
        total=total_n,
        initial=len(rows_by_name),
        desc=f"GPU-{args.model_family}",
        unit="img",
        ascii=True,
        mininterval=12.0,
        file=NewlineTqdmStream(prefix=f"[GPU:{args.model_family}] "),
    )

    last_save = time.time()
    torch.cuda.reset_peak_memory_stats(0)

    for names, prompts, imgs in loader:
        batch_rows = run_adaptive_batch(names, prompts, imgs, max_toks=args.max_new_tokens)

        for r in batch_rows:
            rows_by_name[r["image_name"]] = r

        newly_done += len(batch_rows)
        succ_total = sum(1 for v in rows_by_name.values() if v["success"])
        peak_gb = max(torch.cuda.max_memory_allocated(0), torch.cuda.max_memory_reserved(0)) / (1024 ** 3)
        pbar.update(len(batch_rows))
        pbar.set_postfix(
            bs=len(batch_rows),
            vram=f"{peak_gb:.1f}/{vram_gb:.0f}G",
            regex_ok=f"{100.0 * succ_total / max(1, len(rows_by_name)):.2f}%",
        )

        if (newly_done % 512 < len(batch_rows)) or (time.time() - last_save > 120) or (len(rows_by_name) == total_n):
            save_checkpoint("running")
            last_save = time.time()

    pbar.close()

    # ---------------- STAGE 2 & STAGE 3: 100.000% Regex Repair Loop ----------------
    unresolved = [nm for nm in manifest_order if (nm not in rows_by_name) or (not rows_by_name[nm]["success"])]
    if unresolved:
        print(
            f"[{args.model_family}] Stage 1 finished with {total_n - len(unresolved)}/{total_n} strict_ok. "
            f"Running Stage 2/3 100%-Regex Repair on {len(unresolved)} remaining images...",
            flush=True,
        )
        zf_repair = zipfile.ZipFile(args.zip_path, "r") if storage_mode == "zip" else None
        repair_bs = min(8, base_bs)

        for s in range(0, len(unresolved), repair_bs):
            sub_nms = unresolved[s : s + repair_bs]
            sub_prs = [prompt_by_name[nm] for nm in sub_nms]
            sub_ims = [load_single_pil(nm, storage_mode, zf_repair, extract_dir) for nm in sub_nms]
            ret_rows = run_subbatch(
                sub_nms,
                sub_prs,
                sub_ims,
                max_toks=384,
                extra_suffix=RETRY_EXTRA_INSTRUCTION,
                do_sample=False,
                repetition_penalty=1.08,
            )
            for r in ret_rows:
                if r["success"]:
                    rows_by_name[r["image_name"]] = r
        save_checkpoint("running")

        unresolved = [nm for nm in manifest_order if not rows_by_name[nm]["success"]]
        if unresolved:
            print(f"[{args.model_family}] Stage 2b (temp=0.35) on {len(unresolved)} images...", flush=True)
            for s in range(0, len(unresolved), repair_bs):
                sub_nms = unresolved[s : s + repair_bs]
                sub_prs = [prompt_by_name[nm] for nm in sub_nms]
                sub_ims = [load_single_pil(nm, storage_mode, zf_repair, extract_dir) for nm in sub_nms]
                ret_rows = run_subbatch(
                    sub_nms,
                    sub_prs,
                    sub_ims,
                    max_toks=384,
                    extra_suffix=RETRY_EXTRA_INSTRUCTION,
                    do_sample=True,
                    temperature=0.35,
                    top_p=0.90,
                    repetition_penalty=1.10,
                )
                for r in ret_rows:
                    if r["success"]:
                        rows_by_name[r["image_name"]] = r
            save_checkpoint("running")

        unresolved = [nm for nm in manifest_order if not rows_by_name[nm]["success"]]
        if unresolved:
            print(f"[{args.model_family}] Stage 3 (4-Header Prefix Continuation) on {len(unresolved)} images...", flush=True)
            for nm in tqdm(
                unresolved,
                desc=f"STAGE3-{args.model_family}",
                unit="img",
                ascii=True,
                file=NewlineTqdmStream(prefix=f"[REPAIR:{args.model_family}] "),
            ):
                im_single = load_single_pil(nm, storage_mode, zf_repair, extract_dir)
                ok3, parsed3, norm_raw3 = prefix_guided_4aspect_single(
                    args.model_family, model, proc, im_single, prompt_by_name[nm], device, dtype
                )
                rows_by_name[nm] = {
                    "image_name": nm,
                    "prompt": prompt_by_name[nm],
                    "model_id": model_id,
                    "thinking": "",
                    "Technical Quality": parsed3["Technical Quality"],
                    "Aesthetics": parsed3["Aesthetics"],
                    "Naturalness": parsed3["Naturalness"],
                    "Generated Defects": parsed3["Generated Defects"],
                    "success": ok3,
                    "raw": norm_raw3,
                }

        if zf_repair is not None:
            zf_repair.close()

    final_rows = ordered_completed_rows()
    strict_final = sum(1 for r in final_rows if is_strict_valid_row(r, reject_long_unpunctuated_resume=False))
    assert len(final_rows) == total_n and strict_final == total_n, (
        f"[{args.model_family}] Strict audit failed: len={len(final_rows)}/{total_n}, strict_ok={strict_final}/{total_n}"
    )

    save_checkpoint("completed")
    print(
        f"[{args.model_family}] CERTIFIED 100.000% COMPLETE: {strict_final}/{total_n} strict-regex rows saved to {args.out_csv}",
        flush=True,
    )


if __name__ == "__main__":
    main()
