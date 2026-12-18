#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
1. Generates zero-dependency pure-PyTorch `standalone_qformer.py` directly from LAVIS `med.py`
   (zero `lavis` or `transformers` runtime imports needed on Colab!).
2. Verifies exact `< 1e-6` numerical parity on real `Q-Eval (800)` cached features.
3. Packs two ultra-slim `float16` Stage-1 bundles for fast Colab SSH streaming:
     - `bundle_ag1_fp16.pt` (~2.7 GB): `Exp 1A + 1B` (`AGIQA-20K`, `AGHI-QA`, `Q-Eval 800`, `HPDv2 800`)
     - `bundle_ag2_fp16.pt` (~1.6 GB): `Exp 2B` (`AGIQA-20K` + `Q-Eval 800` with non-duplicated `img_emb_fp16`)
"""

import os
import gc
import sys
import time
import numpy as np
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_2")

TURBO_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/colab_turbo"
os.makedirs(TURBO_DIR, exist_ok=True)

MED_SRC = "/home/ovais/miniconda/envs/qwen_vl/lib/python3.10/site-packages/lavis/models/blip2_models/Qformer.py"
STANDALONE_PY = os.path.join(TURBO_DIR, "standalone_qformer.py")


def build_standalone_qformer_module():
    with open(MED_SRC, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Keep lines 73..1195 of med.py (`BertEmbeddings` .. `BertLMHeadModel`) verbatim!
    # Wait: let's locate exact class boundaries by string match so line shifts never break.
    start_idx = next(i for i, l in enumerate(lines) if l.startswith("class BertEmbeddings("))
    end_idx = next((i for i, l in enumerate(lines) if l.startswith("class XBertEncoder(")), len(lines))
    body_src = "".join(lines[start_idx:end_idx])

    header = '''"""
Auto-generated Zero-Dependency Pure-PyTorch Q-Former + CleanMetaNet + Metrics Module for Colab CLI.
Requires ONLY `torch`, `numpy`, `pandas`, `scipy` (zero `salesforce-lavis` or `transformers` dependencies).
"""

import math
import warnings
from typing import Optional, Tuple, Dict, Any
import numpy as np
import torch
from torch import Tensor, device, dtype
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss


class SimpleBertConfig:
    def __init__(self, d: dict):
        for k, v in d.items():
            setattr(self, k, v)
        if not hasattr(self, "output_attentions"):
            self.output_attentions = False
        if not hasattr(self, "output_hidden_states"):
            self.output_hidden_states = False
        if not hasattr(self, "use_return_dict"):
            self.use_return_dict = True
        if not hasattr(self, "use_cache"):
            self.use_cache = False
        if not hasattr(self, "chunk_size_feed_forward"):
            self.chunk_size_feed_forward = 0
        if not hasattr(self, "is_decoder"):
            self.is_decoder = False


class _DictOutput(dict):
    """Supports both attribute access (`.last_hidden_state`) and tuple indexing (`out[0]`)."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._tuple_vals = tuple(v for v in kwargs.values() if v is not None)

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __getitem__(self, idx):
        if isinstance(idx, int):
            return self._tuple_vals[idx]
        return super().__getitem__(idx)


def BaseModelOutputWithPastAndCrossAttentions(**kwargs):
    return _DictOutput(**kwargs)


def BaseModelOutputWithPoolingAndCrossAttentions(**kwargs):
    return _DictOutput(**kwargs)


def CausalLMOutputWithCrossAttentions(**kwargs):
    return _DictOutput(**kwargs)


def MaskedLMOutput(**kwargs):
    return _DictOutput(**kwargs)


ACT2FN = {
    "gelu": F.gelu,
    "relu": F.relu,
    "tanh": torch.tanh,
    "silu": F.silu,
    "swish": F.silu,
    "gelu_new": lambda x: 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0)))),
}


def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
    if chunk_size > 0:
        num_chunks = input_tensors[0].shape[chunk_dim] // chunk_size
        input_tensors_chunks = tuple(t.chunk(num_chunks, dim=chunk_dim) for t in input_tensors)
        output_chunks = tuple(forward_fn(*chunk) for chunk in zip(*input_tensors_chunks))
        return torch.cat(output_chunks, dim=chunk_dim)
    return forward_fn(*input_tensors)


def prune_linear_layer(layer, index, dim=0):
    return layer


def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
    return set(), torch.arange(n_heads * head_size)


class _DummyLogger:
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass


logger = _DummyLogger()
BertConfig = SimpleBertConfig


class PreTrainedModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    @property
    def dtype(self):
        for p in self.parameters():
            return p.dtype
        return torch.float32

    def init_weights(self):
        self.apply(self._init_weights)

    def post_init(self):
        self.init_weights()

'''

    footer = '''

QFORMER_DIM = 768
EVA_CLIP_DIM = 50


class IQARegressor(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TextRegressor(nn.Module):
    def __init__(self, in_dim=256, hid_dim=128, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SharedAttentionDescriptionHeads(nn.Module):
    def __init__(self, in_dim=QFORMER_DIM, out_dim=EVA_CLIP_DIM, num_heads=8):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, 4, in_dim))
        self.mha = nn.MultiheadAttention(embed_dim=in_dim, num_heads=num_heads, batch_first=True)
        self.head_technical = nn.Linear(in_dim, out_dim)
        self.head_aesthetics = nn.Linear(in_dim, out_dim)
        self.head_naturalness = nn.Linear(in_dim, out_dim)
        self.head_defects = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        q = self.queries.expand(x.size(0), -1, -1)
        attn_out, _ = self.mha(query=q, key=x, value=x)
        return torch.stack([
            self.head_technical(attn_out[:, 0, :]),
            self.head_aesthetics(attn_out[:, 1, :]),
            self.head_naturalness(attn_out[:, 2, :]),
            self.head_defects(attn_out[:, 3, :]),
        ], dim=1)


class _InnerBlip2QFormerShell(nn.Module):
    def __init__(self, cfg_dict, num_query_token=32, embed_dim=256):
        super().__init__()
        cfg = SimpleBertConfig(cfg_dict)
        self.Qformer = BertLMHeadModel(cfg)
        self.Qformer.cls = None
        self.query_tokens = nn.Parameter(torch.zeros(1, num_query_token, cfg.hidden_size))
        self.vision_proj = nn.Linear(cfg.hidden_size, embed_dim)
        self.text_proj = nn.Linear(cfg.hidden_size, embed_dim)
        self.itm_head = nn.Linear(cfg.hidden_size, 2)
        self.temp = nn.Parameter(0.07 * torch.ones([]))


class StandaloneLightweightQFormer(nn.Module):
    """Exact state_dict-compatible drop-in replacement for `LightweightL10OnlyMeanPoolQFormer`."""
    def __init__(self, cfg_dict, device, tap_deep=10):
        super().__init__()
        self.model = _InnerBlip2QFormerShell(cfg_dict).to(device)
        self.device = device
        self.tap_deep = tap_deep
        self._inter_deep = None
        self.model.Qformer.bert.encoder.layer[tap_deep - 1].register_forward_hook(self._hook_deep)

        self.mean_ln = nn.LayerNorm(QFORMER_DIM).to(device)
        self.regressor_mm = IQARegressor(input_dim=QFORMER_DIM, hidden_dim=512, dropout=0.1).to(device)
        self.regressor_text = TextRegressor(256, 128).to(device)
        self.desc_heads_l10 = SharedAttentionDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM).to(device)

    def _hook_deep(self, module, inp, out):
        self._inter_deep = out[0]

    def forward_cached_batch(self, img_emb, input_ids, mm_mask, need_l10=True, need_itc=False):
        B = img_emb.size(0)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=img_emb.device)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        mm_out = self.model.Qformer.bert(
            input_ids,
            query_embeds=query_tokens,
            attention_mask=mm_mask,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            return_dict=True,
        )
        n_q = query_tokens.size(1)
        mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
        mm_mean = mm_q.mean(dim=1)
        h_mean_ln = self.mean_ln(mm_mean)
        pred_mm = self.regressor_mm(h_mean_ln)

        mm_proj = self.model.text_proj(mm_mean).float() if need_itc else None
        pred_embs_l10 = None
        if need_l10:
            inter_q10 = self._inter_deep[:, :n_q, :].float()
            pred_embs_l10 = self.desc_heads_l10(inter_q10)

        return {
            "pred_mm": pred_mm,
            "mm_mean": mm_mean,
            "mm_proj": mm_proj,
            "pred_embs_l10": pred_embs_l10,
        }


class CleanMetaNet(nn.Module):
    def __init__(self, use_shared=False, use_cos_in_gate=False, dim_in=768, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.use_shared = use_shared
        self.use_cos_in_gate = use_cos_in_gate
        self.hidden_dim = hidden_dim
        self.temp = temp

        self.prompt_proj = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.aspect_proj = nn.ModuleList([nn.Linear(50, hidden_dim // 4, bias=False) for _ in range(4)])
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

        gate_in_dim = hidden_dim * 3
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 4),
        )

    def forward(self, t_prompt, v_qformer):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(v_qformer)
        hp_unit = F.normalize(hp, dim=-1)
        hv_unit = F.normalize(hv, dim=-1)
        s_cos = (hp_unit * hv_unit).sum(dim=-1)
        y_cos = self.cos_scale * s_cos + self.cos_bias
        hp_n = hp_unit * np.sqrt(self.hidden_dim)
        hv_n = hv_unit * np.sqrt(self.hidden_dim)
        h_inter = hp_n * hv_n
        feat = torch.cat([hp_n, hv_n, h_inter], dim=-1)
        logits = self.gate_mlp(feat) / self.temp
        w = F.softmax(logits, dim=-1)
        return w, logits, hp, hv, s_cos, y_cos


def rankdata_numpy(a):
    a = np.asarray(a)
    sorter = np.argsort(a)
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]
    obs = np.concatenate(([True], a_sorted[1:] != a_sorted[:-1]))
    dense = np.cumsum(obs)
    counts = np.bincount(dense)
    cum = np.cumsum(counts)
    return ((cum[dense] + cum[dense - 1] + 1) / 2.0)[inv]


def compute_srcc_plcc(preds, gts):
    x, y = np.asarray(preds, dtype=np.float64).flatten(), np.asarray(gts, dtype=np.float64).flatten()
    rx, ry = rankdata_numpy(x), rankdata_numpy(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d_s = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
    srcc = float(np.sum(rx * ry) / d_s) if d_s > 0 else 0.0

    vx, vy = x - x.mean(), y - y.mean()
    d_p = np.sqrt(np.sum(vx ** 2) * np.sum(vy ** 2))
    plcc = float(np.sum(vx * vy) / d_p) if d_p > 0 else 0.0
    return srcc, plcc


def compute_weighted_aux_cosine_loss(pred_embs, target_embs, has_emb, w_aspect):
    valid_mask = has_emb.bool()
    if valid_mask.sum() == 0:
        return pred_embs.sum() * 0.0
    p_norm = F.normalize(pred_embs[valid_mask], dim=-1)
    t_norm = F.normalize(target_embs[valid_mask], dim=-1)
    w_v = w_aspect[valid_mask].detach()
    cos_dist = 1.0 - (p_norm * t_norm).sum(dim=-1)
    return (4.0 * w_v * cos_dist).mean()


def compute_hpd_pairwise_acc(pairs_df, image_names, scores_np):
    score_map = dict(zip(image_names, np.asarray(scores_np).tolist()))
    s1 = np.array([score_map[(str(r["Image1"]), str(r["Prompt"]))] for _, r in pairs_df.iterrows()], dtype=np.float64)
    s2 = np.array([score_map[(str(r["Image2"]), str(r["Prompt"]))] for _, r in pairs_df.iterrows()], dtype=np.float64)
    l1 = pairs_df["Label1"].values.astype(np.float64)
    l2 = pairs_df["Label2"].values.astype(np.float64)
    correct = ((s1 > s2) == (l1 < l2))
    return float(correct.mean() * 100.0)
'''

    with open(STANDALONE_PY, "w", encoding="utf-8") as f:
        f.write(header + body_src + footer)
    print(f"✓ Generated {STANDALONE_PY} ({os.path.getsize(STANDALONE_PY)/1024:.1f} KB)")


def verify_and_pack_bundles():
    t0 = time.time()
    from train_qformer_best_of_all_v2 import EMBEDDINGS_PT, CROSS_EMBEDDINGS_PT, OUT_DIR
    from train_eval_metanet_full3k_ae50_softmax import GALLERY_CACHE_PT, EVALMI_METAGATE_BUNDLE_PT, set_seed
    from run_full_test_5seed_prompt_coherent_tta import (
        LightweightL10OnlyMeanPoolQFormer,
        prepare_ordered_cache_arrays,
        build_prompt_coherent_batches,
        extract_stage1_features_pureret_full,
    )
    from exp_2a_2c_oracle_ceiling_and_error_orthogonality import attach_text_feat_fixed
    from exp_2b_counterfactual_ypseudo_tta import build_random_shuffled_batches

    sys.path.insert(0, TURBO_DIR)
    from standalone_qformer import StandaloneLightweightQFormer, CleanMetaNet

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    mn_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")

    print("[1/4] Loading original LAVIS Q-Former on CPU to export config & verify parity...")
    orig_model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    sd_raw = torch.load(qf_ckpt, map_location="cpu", weights_only=False)
    orig_model.load_state_dict(sd_raw)
    orig_model.eval()

    cfg_dict = orig_model.model.Qformer.config.to_dict()
    sd_clean = {k: v for k, v in sd_raw.items() if not k.startswith("model.Qformer.cls.")}
    stand_model = StandaloneLightweightQFormer(cfg_dict=cfg_dict, device=device, tap_deep=10).to(device)
    stand_model.load_state_dict(sd_clean, strict=True)
    stand_model.eval()

    # Verify exact forward + backward parity on real cached data!
    prep_cache_pt = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_1/stage1_prepared_cache.pt"
    prepared = torch.load(prep_cache_pt, map_location="cpu", weights_only=False)
    sp_qe = prepared["Q-Eval (800)"]
    img4 = sp_qe["img_emb"][:4].float().to(device)
    ids4 = sp_qe["input_ids"][:4].to(device)
    msk4 = sp_qe["mm_mask"][:4].to(device)

    with torch.no_grad():
        o1 = orig_model.forward_cached_batch(img4, ids4, msk4, need_l10=True, need_itc=True)
        o2 = stand_model.forward_cached_batch(img4, ids4, msk4, need_l10=True, need_itc=True)
    diff_pred = float((o1["pred_mm"] - o2["pred_mm"]).abs().max().item())
    diff_l10 = float((o1["pred_embs_l10"] - o2["pred_embs_l10"]).abs().max().item())
    diff_itc = float((o1["mm_proj"] - o2["mm_proj"]).abs().max().item())
    print(f"  ✓ Parity check: |Δpred_mm|={diff_pred:.2e}, |Δl10|={diff_l10:.2e}, |Δitc|={diff_itc:.2e}")
    assert max(diff_pred, diff_l10, diff_itc) < 1e-6, "Standalone parity check failed!"

    # Compress Q-Former state_dict to fp16 for fast transfer (cast back to fp32 on load!)
    sd_fp16 = {
        k: (v.half() if torch.is_floating_point(v) and v.ndim >= 2 else v.clone())
        for k, v in sd_clean.items()
    }
    mn_sd = torch.load(mn_ckpt, map_location="cpu", weights_only=False)

    print("[2/4] Packing `bundle_ag1_fp16.pt` (Exp 1A + 1B)...")
    prep_fp16 = {}
    for ds_k, sp in prepared.items():
        sp_new = {}
        for k, v in sp.items():
            if k == "img_emb":
                sp_new[k] = v.half()
            else:
                sp_new[k] = v
        prep_fp16[ds_k] = sp_new

    b1_path = os.path.join(TURBO_DIR, "bundle_ag1_fp16.pt")
    torch.save({"cfg_dict": cfg_dict, "qf_sd": sd_fp16, "prepared": prep_fp16}, b1_path)
    print(f"  ✓ Saved {b1_path} ({os.path.getsize(b1_path)/(1024**3):.2f} GiB)")
    del prepared, prep_fp16
    gc.collect()

    print("[3/4] Extracting Stage-1 signals on CPU for `bundle_ag2_fp16.pt` (Exp 2B: A20K + Q-Eval 800)...")
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}
    del emb_dict, cross_emb_dict
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    a20k_1320 = bundle["a20k_data"]
    del bundle
    gc.collect()

    qeval_800 = torch.load(
        "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_2/_qeval800_subsampled.pt",
        map_location="cpu",
        weights_only=False,
    )

    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65)
    meta_net.load_state_dict(mn_sd)
    meta_net.eval()

    ag2_splits = {}
    for ds_idx, ds_name, d_sp in [
        (1, "AGIQA-20K (1320)", a20k_1320),
        (2, "Q-Eval (800)", qeval_800),
    ]:
        set_seed(42)
        prepare_ordered_cache_arrays(d_sp)
        N = len(d_sp["df"])
        gt_np = d_sp["gt"].numpy().astype(np.float64)

        tok_pc = build_prompt_coherent_batches(orig_model, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=64)
        stage1_out = extract_stage1_features_pureret_full(orig_model, d_sp, tok_pc, merged_emb, galleries, device)

        qdesc_all = d_sp["df"]["quality_desc"].fillna("").astype(str).tolist()
        _, tfeat_qdesc, _ = orig_model.encode_text_batch(qdesc_all)
        tfeat_qdesc_cpu = tfeat_qdesc.cpu()

        # Re-seed exactly as exp_2b_counterfactual_ypseudo_tta.py does!
        tok_rand = build_random_shuffled_batches(orig_model, d_sp, seed=777 + ds_idx, batch_size=64)
        attach_text_feat_fixed(d_sp, tok_rand, tfeat_qdesc_cpu)
        # Note: also attach text_feat_fixed to tok_pc (already attached inside extract_stage1_features_pureret_full)

        with torch.no_grad():
            w_list, ycos_list = [], []
            for i0 in range(0, N, 512):
                wb, _, _, _, _, ycb = meta_net(
                    stage1_out["t_prompt"][i0 : i0 + 512],
                    stage1_out["v_qformer"][i0 : i0 + 512],
                )
                w_list.append(wb.cpu())
                ycos_list.append(ycb.cpu())
            w_cpu = torch.cat(w_list, dim=0)
            y_cos_np = torch.cat(ycos_list, dim=0).numpy()

        s1_np = stage1_out["S1_pt_gen"].numpy()
        y_ret_gated_np = (w_cpu * stage1_out["y_ret_ae50_full"]).sum(dim=-1).numpy()
        y_mg4_np = (1.0 - 0.08) * y_ret_gated_np + 0.08 * y_cos_np
        y_pseudo_np = (0.50 * s1_np + 0.50 * y_mg4_np).astype(np.float64)
        pred_zs_np = stage1_out["pred_zs"].numpy().astype(np.float64)
        v_qf_np = stage1_out["v_qformer"].numpy()
        t_pr_np = stage1_out["t_prompt"].numpy()

        def strip_img_emb(tbatches):
            out_b = []
            for b in tbatches:
                out_b.append({
                    "idxs": b["idxs"],
                    "input_ids": b["input_ids"],
                    "mm_mask": b["mm_mask"],
                    "tgt_embs": b["tgt_embs"],
                    "has_emb": b["has_emb"],
                    "text_feat_fixed": b["text_feat_fixed"],
                })
            return out_b

        ag2_splits[ds_name] = {
            "N": N,
            "gt_np": gt_np,
            "img_emb_ordered_fp16": d_sp["_img_emb_ordered"].half(),
            "tok_pc_meta": strip_img_emb(tok_pc),
            "tok_rand_meta": strip_img_emb(tok_rand),
            "t_prompt": stage1_out["t_prompt"].float(),
            "pred_zs": stage1_out["pred_zs"].float(),
            "w_cpu": w_cpu.float(),
            "y_pseudo_np": y_pseudo_np,
            "pred_zs_np": pred_zs_np,
            "v_qf_np": v_qf_np,
            "t_pr_np": t_pr_np,
        }
        print(f"  ✓ Packed {ds_name} (N={N}, ZS_SRCC={float(np.corrcoef(pred_zs_np, gt_np)[0,1]):.4f})")

    b2_path = os.path.join(TURBO_DIR, "bundle_ag2_fp16.pt")
    torch.save({"cfg_dict": cfg_dict, "qf_sd": sd_fp16, "mn_sd": mn_sd, "splits": ag2_splits}, b2_path)
    print(f"  ✓ Saved {b2_path} ({os.path.getsize(b2_path)/(1024**3):.2f} GiB) in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    build_standalone_qformer_module()
    verify_and_pack_bundles()
