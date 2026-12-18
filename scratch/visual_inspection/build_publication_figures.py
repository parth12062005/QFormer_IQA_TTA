#!/usr/bin/env python3
"""
Publication-Grade Visual Case-Study Figure Generator (Standard Sandbox Python3 + FFmpeg)
Generates:
1. /home/ovais/QFormer_IQA_TTA/figures/visual_case_studies_wins.png
2. /home/ovais/QFormer_IQA_TTA/figures/visual_case_studies_problems.png
"""

import os
import subprocess

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/figures"
TMP_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/visual_inspection/tmp"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

# Image paths inside workspace
AGHI_WIN = "/home/ovais/QFormer_IQA_TTA/scratch/visual_inspection/images/aghiqa/pixsigma_302_一张真实的照片，一个女人穿着健身背心，在健身房的跑步机上跑步。.png"
A20K_WIN = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/agiqa-20k/AIGCQA-30K-Image/train/SD1.4_0234.png"
QEVAL_WIN = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/Q-Eval-100K/Images/FLUX.1-dev-en/20240924_083557_0819312623.png"
HPD_WIN = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv2/images/00162.jpg"

AGHI_PROB = "/home/ovais/QFormer_IQA_TTA/scratch/visual_inspection/images/aghiqa/cosmicman_005_一张真实的照片，照片上的男人戴着眼镜，穿着实验服和正装鞋。.png"
A20K_PROB = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/agiqa-20k/AIGCQA-30K-Image/train/SDXL_1680.png"
QEVAL_PROB = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/Q-Eval-100K/Images/pixart_alpha-en/20240923_190352_8856222365.png"
HPD_PROB = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv2/images/03546.jpg"

def render_panel(img_in, title, metrics, caption1, caption2, out_p, border_col="green"):
    border_hex = "0x16a34a" if border_col == "green" else "0xdc2626"
    filter_str = (
        f"[0:v]scale=640:640, "
        f"drawbox=x=0:y=0:w=640:h=640:color={border_hex}@1.0:t=6, "
        f"drawbox=x=6:y=6:w=628:h=68:color=black@0.85:t=fill, "
        f"drawtext=fontfile={FONT_BOLD}:text='{title}':fontcolor=white:fontsize=17:x=14:y=12, "
        f"drawtext=fontfile={FONT_REG}:text='{metrics}':fontcolor={'lightgreen' if border_col=='green' else 'coral'}:fontsize=12.5:x=14:y=38, "
        f"drawbox=x=6:y=556:w=628:h=78:color=black@0.85:t=fill, "
        f"drawtext=fontfile={FONT_BOLD}:text='{caption1}':fontcolor=yellow:fontsize=13.5:x=14:y=564, "
        f"drawtext=fontfile={FONT_REG}:text='{caption2}':fontcolor=white:fontsize=12.0:x=14:y=590[out]"
    )
    cmd = ["ffmpeg", "-y", "-i", img_in, "-filter_complex", filter_str, "-map", "[out]", out_p]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        print(f"Error on {out_p}: {res.stderr.decode()}")
    else:
        print(f"Rendered {out_p}")

def assemble_grid(p1, p2, p3, p4, out_p):
    filter_str = (
        "[0:v][1:v]hstack=inputs=2[top]; "
        "[2:v][3:v]hstack=inputs=2[bot]; "
        "[top][bot]vstack=inputs=2[out]"
    )
    cmd = ["ffmpeg", "-y", "-i", p1, "-i", p2, "-i", p3, "-i", p4, "-filter_complex", filter_str, "-map", "[out]", out_p]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        print(f"Error on {out_p}: {res.stderr.decode()}")
    else:
        print(f"✓ Assembled {out_p}")

def main():
    print("=== BUILDING VISUAL CASE STUDY PANELS ===")

    # WINS
    p_w1 = os.path.join(TMP_DIR, "win_p1.png")
    render_panel(
        AGHI_WIN,
        "Panel A (AGHI-QA Top Win) \\: pixsigma_302",
        "GT MOS\\: 0.408 (38th pct) | ZS\\: 0.676 (93rd) -> TTA\\: 0.623 (72nd) [Δe = +0.2165]",
        "Defect Identified\\: Severely deformed hand, fused thumb & warped abs",
        "Mechanism\\: TTA steers queries to generative defects, eliminating false positive",
        p_w1, border_col="green"
    )

    p_w2 = os.path.join(TMP_DIR, "win_p2.png")
    render_panel(
        A20K_WIN,
        "Panel B (AGIQA-20K Top Win) \\: SD1.4_0234",
        "GT MOS\\: 0.705 (31st pct) | ZS\\: 0.543 (81st) -> TTA\\: 0.483 (64th) [Δe = +0.1706]",
        "Defect Identified\\: Warped pagoda balconies, melted pillars & flying artifact",
        "Mechanism\\: Multi-aspect heads penalize structural collapse overlooked by ZS",
        p_w2, border_col="green"
    )

    p_w3 = os.path.join(TMP_DIR, "win_p3.png")
    render_panel(
        QEVAL_WIN,
        "Panel C (Q-Eval Top Win) \\: FLUX.1-dev Chess",
        "GT MOS\\: 0.583 (54th pct) | ZS\\: 0.678 (93rd) -> TTA\\: 0.627 (75th) [Δe = +0.1809]",
        "Defect Identified\\: Deformed stump chess pieces & clumped fused hands",
        "Mechanism\\: Layer 10 semantic grounding catches physical incoherence behind bokeh",
        p_w3, border_col="green"
    )

    p_w4 = os.path.join(TMP_DIR, "win_p4.png")
    render_panel(
        HPD_WIN,
        "Panel D (HPDv2 Win Flip) \\: Pair #850 Anime Chucky",
        "Pair Preference\\: Human Winner 00162.jpg vs Loser 00169.jpg [Wrong -> Right Flip]",
        "Defect Caught\\: Catches bleeding noise, chaotic lines & melted face in Loser",
        "Mechanism\\: 4-aspect grounding correctly flips preference to clean winner",
        p_w4, border_col="green"
    )

    assemble_grid(p_w1, p_w2, p_w3, p_w4, os.path.join(OUT_DIR, "visual_case_studies_wins.png"))

    # PROBLEMS
    p_f1 = os.path.join(TMP_DIR, "prob_p1.png")
    render_panel(
        AGHI_PROB,
        "Panel A (AGHI-QA Over-Correction) \\: cosmicman_005",
        "GT MOS\\: 0.671 (84th pct) | ZS\\: 0.652 (85th) -> TTA\\: 0.614 (68th) [Δe = -0.1552]",
        "Failure Mechanism 1\\: Over-Correction on Near-Perfect Clean Portrait",
        "Diagnosis\\: Lab background clutter triggers spurious negative defect gradient",
        p_f1, border_col="red"
    )

    p_f2 = os.path.join(TMP_DIR, "prob_p2.png")
    render_panel(
        A20K_PROB,
        "Panel B (AGIQA-20K Style Misinterpretation) \\: SDXL_1680",
        "GT MOS\\: 0.797 (58th pct) | ZS\\: 0.474 (58th) -> TTA\\: 0.430 (48th) [Δe = -0.0948]",
        "Failure Mechanism 2\\: Primitive Stylization Misclassified as Defect",
        "Diagnosis\\: Intentional Lascaux cave petroglyph art penalized as deformed figures",
        p_f2, border_col="red"
    )

    p_f3 = os.path.join(TMP_DIR, "prob_p3.png")
    render_panel(
        QEVAL_PROB,
        "Panel C (Q-Eval Atmospheric Penalty) \\: pixart_alpha Sunbeams",
        "GT MOS\\: 0.750 (87th pct) | ZS\\: 0.650 (84th) -> TTA\\: 0.600 (63rd) [Δe = -0.2107]",
        "Failure Mechanism 3\\: Volumetric Lighting & Mist Mistaken for Blur",
        "Diagnosis\\: Diffuse atmospheric forest fog penalized by Technical Quality head",
        p_f3, border_col="red"
    )

    p_f4 = os.path.join(TMP_DIR, "prob_p4.png")
    render_panel(
        HPD_PROB,
        "Panel D (HPDv2 Prompt-Blind Flip) \\: Pair #440 Apples & Ice Cream",
        "Pair Preference\\: Loser 03546.jpg ranked OVER Winner 03541.jpg [Right -> Wrong Flip]",
        "Failure Mechanism 4\\: VLM Adjective Hallucination Ignores Prompt Constraint",
        "Diagnosis\\: VLM praised vibrant green apples outside bowl, violating prompt",
        p_f4, border_col="red"
    )

    assemble_grid(p_f1, p_f2, p_f3, p_f4, os.path.join(OUT_DIR, "visual_case_studies_problems.png"))

if __name__ == "__main__":
    main()
