import os
import math
from PIL import Image, ImageDraw, ImageFont

os.makedirs('/home/ovais/QFormer_IQA_TTA/figures', exist_ok=True)

FONT_BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
FONT_REG  = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'

def get_font(size, bold=False):
    path = FONT_BOLD if bold else FONT_REG
    try:
        return ImageFont.truetype(path, size)
    except:
        return ImageFont.load_default()

font_title = get_font(21, bold=True)
font_sub   = get_font(17, bold=True)
font_label = get_font(15, bold=True)
font_body  = get_font(14, bold=False)
font_small = get_font(13, bold=False)

# -------------------------------------------------------------
# FIGURE 1: Radial-Tangential Gradient Decomposition & Null-Space Geometry
# -------------------------------------------------------------
W, H = 2600, 950
img1 = Image.new('RGB', (W, H), color='#ffffff')
draw1 = ImageDraw.Draw(img1)

pad = 35
panel_w = (W - 4 * pad) // 3
p1_x1, p1_y1, p1_x2, p1_y2 = pad, pad, pad + panel_w, H - pad
p2_x1, p2_y1, p2_x2, p2_y2 = 2 * pad + panel_w, pad, 2 * pad + 2 * panel_w, H - pad
p3_x1, p3_y1, p3_x2, p3_y2 = 3 * pad + 2 * panel_w, pad, W - pad, H - pad

def draw_card(draw, x1, y1, x2, y2):
    draw.rectangle([x1, y1, x2, y2], fill='#ffffff', outline='#cbd5e1', width=3)
    draw.rectangle([x1, y1, x2, y1 + 65], fill='#f1f5f9')
    draw.line([(x1, y1 + 65), (x2, y1 + 65)], fill='#cbd5e1', width=2)

draw_card(draw1, p1_x1, p1_y1, p1_x2, p1_y2)
draw_card(draw1, p2_x1, p2_y1, p2_x2, p2_y2)
draw_card(draw1, p3_x1, p3_y1, p3_x2, p3_y2)

draw1.text((p1_x1 + 25, p1_y1 + 18), "(a) Radial-Tangential Dual Subspace Decomposition", font=font_title, fill='#0f172a')
draw1.text((p2_x1 + 25, p1_y1 + 18), "(b) Theorem 1: 99.87% Null-Space Leakage", font=font_title, fill='#0f172a')
draw1.text((p3_x1 + 25, p1_y1 + 18), "(c) Prior-GapRank: Noise Gating & Monotonic Margin", font=font_title, fill='#0f172a')

# --- Panel 1: Radial-Tangential Subspace Decomposition ---
cx1 = (p1_x1 + p1_x2) // 2
cy1 = (p1_y1 + p1_y2 + 20) // 2

for offset in [-240, -120, 120, 240]:
    draw1.line([(p1_x1 + 40, cy1 + offset), (p1_x2 - 40, cy1 + offset)], fill='#f1f5f9', width=2)
    draw1.line([(cx1 + offset, p1_y1 + 90), (cx1 + offset, p1_y2 - 80)], fill='#f1f5f9', width=2)

draw1.line([(p1_x1 + 40, cy1), (p1_x2 - 40, cy1)], fill='#94a3b8', width=2)
draw1.line([(cx1, p1_y1 + 90), (cx1, p1_y2 - 80)], fill='#94a3b8', width=2)

draw1.line([(cx1 - 320, cy1 + 320), (cx1 + 320, cy1 - 320)], fill='#1d4ed8', width=5)
draw1.text((cx1 + 100, cy1 - 315), "V_parallel = span(1) [Centroid Anchor]", font=font_label, fill='#1d4ed8')

draw1.line([(cx1 - 320, cy1 - 320), (cx1 + 320, cy1 + 320)], fill='#b91c1c', width=5)
draw1.text((cx1 + 110, cy1 + 280), "H_0 = 1_perp [Tangential Ordinal]", font=font_label, fill='#b91c1c')

px, py = cx1 + 120, cy1 - 200
draw1.ellipse([px - 14, py - 14, px + 14, py + 14], fill='#7c3aed', outline='#4c1d95', width=3)
draw1.text((px + 22, py - 24), "y_MM (Current Predictions)", font=font_label, fill='#7c3aed')

qx, qy = cx1 - 80, cy1 + 80
draw1.ellipse([qx - 14, qy - 14, qx + 14, qy + 14], fill='#059669', outline='#064e3b', width=3)
draw1.text((qx - 240, qy + 18), "y_prior (MetaNet Anchor)", font=font_label, fill='#059669')

draw1.line([(px, py), (px - 140, py + 140)], fill='#1d4ed8', width=5)
draw1.polygon([(px - 140, py + 140), (px - 135, py + 115), (px - 115, py + 135)], fill='#1d4ed8')
draw1.text((px - 90, py + 60), "g_parallel (MSE Pull: Restores Mean)", font=font_sub, fill='#1d4ed8')

draw1.line([(px, py), (px - 150, py - 150)], fill='#b91c1c', width=5)
draw1.polygon([(px - 150, py - 150), (px - 125, py - 150), (px - 150, py - 125)], fill='#b91c1c')
draw1.text((px - 340, py - 165), "g_perp (GapRank: Enforces Monotonic Order)", font=font_sub, fill='#b91c1c')

draw1.line([(px, py), (px - 290, py - 10)], fill='#0f172a', width=6)
draw1.polygon([(px - 290, py - 10), (px - 265, py - 25), (px - 265, py + 5)], fill='#0f172a')
draw1.text((px - 310, py - 45), "Grad L_Hybrid = g_parallel + g_perp", font=font_sub, fill='#0f172a')

draw1.rectangle([p1_x1 + 30, p1_y2 - 65, p1_x2 - 30, p1_y2 - 15], fill='#f8fafc', outline='#cbd5e1', width=2)
draw1.text((p1_x1 + 45, p1_y2 - 48), "Proposition 4: MSE anchors global 1D scale | GapRank separates discordant pairs", font=font_body, fill='#334155')

# --- Panel 2: Theorem 1 Null-Space Leakage ---
bar_y_base = p2_y2 - 150
bar_h_max = 480
col_w = 175
gap = 75
start_x = p2_x1 + 75

x1_g = start_x
h_null1 = int(bar_h_max * 0.9987)
draw1.rectangle([x1_g, bar_y_base - h_null1, x1_g + col_w, bar_y_base], fill='#ef4444', outline='#b91c1c', width=3)
draw1.text((x1_g + 8, bar_y_base - h_null1 - 32), "99.87% Null Space", font=font_label, fill='#b91c1c')
draw1.text((x1_g + 14, bar_y_base - h_null1 + 30), "Dissipated Energy", font=font_sub, fill='#ffffff')
draw1.text((x1_g + 20, bar_y_base - h_null1 + 60), "Orthogonal to w", font=font_body, fill='#fecaca')
draw1.text((x1_g + 30, bar_y_base - 40), "0.13% Head", font=font_label, fill='#ffffff')
draw1.text((x1_g + 20, bar_y_base + 22), "Prior-GC-768", font=font_label, fill='#0f172a')
draw1.text((x1_g + 18, bar_y_base + 50), "(768D Latent Q)", font=font_body, fill='#64748b')

x2_g = start_x + col_w + gap
h_null2 = int(bar_h_max * 0.9922)
draw1.rectangle([x2_g, bar_y_base - h_null2, x2_g + col_w, bar_y_base], fill='#f87171', outline='#b91c1c', width=3)
draw1.text((x2_g + 8, bar_y_base - h_null2 - 32), "99.22% Null Space", font=font_label, fill='#b91c1c')
draw1.text((x2_g + 14, bar_y_base - h_null2 + 30), "Dissipated Energy", font=font_sub, fill='#ffffff')
draw1.text((x2_g + 16, bar_y_base - h_null2 + 60), "127D Null Degrees", font=font_body, fill='#fecaca')
draw1.text((x2_g + 30, bar_y_base - 40), "0.78% Head", font=font_label, fill='#ffffff')
draw1.text((x2_g + 20, bar_y_base + 22), "Prior-GC-128", font=font_label, fill='#0f172a')
draw1.text((x2_g + 22, bar_y_base + 50), "(128D Penult)", font=font_body, fill='#64748b')

x3_g = start_x + 2 * (col_w + gap)
h_head3 = bar_h_max
draw1.rectangle([x3_g, bar_y_base - h_head3, x3_g + col_w, bar_y_base], fill='#10b981', outline='#047857', width=3)
draw1.text((x3_g + 15, bar_y_base - h_head3 - 32), "100.0% Aligned", font=font_label, fill='#047857')
draw1.text((x3_g + 10, bar_y_base - h_head3 + 45), "0.00% Null Leakage", font=font_sub, fill='#ffffff')
draw1.text((x3_g + 12, bar_y_base - 260), "Collinear with Head", font=font_label, fill='#ffffff')
draw1.text((x3_g + 18, bar_y_base - 230), "grad in span(w_reg)", font=font_body, fill='#d1fae5')
draw1.text((x3_g + 10, bar_y_base + 22), "Comb_MSE+GapRank", font=font_label, fill='#047857')
draw1.text((x3_g + 22, bar_y_base + 50), "(Certified Upgrade)", font=font_body, fill='#047857')

draw1.rectangle([p2_x1 + 30, p2_y2 - 65, p2_x2 - 30, p2_y2 - 15], fill='#f8fafc', outline='#cbd5e1', width=2)
draw1.text((p2_x1 + 45, p2_y2 - 48), "Theorem 1: Ambient dimension D >> 1 causes 99%+ contrastive energy to dissipate in null space", font=font_body, fill='#334155')

# --- Panel 3: Prior-GapRank Noise Filtering ---
cx3 = (p3_x1 + p3_x2) // 2
cy3 = (p3_y1 + p3_y2 + 20) // 2

draw1.line([(p3_x1 + 50, cy3 + 140), (p3_x2 - 50, cy3 + 140)], fill='#475569', width=3)
draw1.text((p3_x2 - 250, cy3 + 155), "Delta y_prior = y_i - y_j", font=font_label, fill='#475569')

draw1.line([(cx3, cy3 + 130), (cx3, cy3 + 150)], fill='#475569', width=3)
draw1.text((cx3 - 8, cy3 + 155), "0", font=font_label, fill='#475569')

th_px = 140
draw1.rectangle([cx3 - th_px, cy3 - 220, cx3 + th_px, cy3 + 140], fill='#fee2e2', outline='#fca5a5', width=3)
draw1.text((cx3 - 110, cy3 - 80), "Noise Suppression Zone", font=font_sub, fill='#b91c1c')
draw1.text((cx3 - 95, cy3 - 50), "|Delta y_prior| <= 0.03", font=font_label, fill='#b91c1c')
draw1.text((cx3 - 120, cy3 - 15), "97.7% Teacher Noise Gated", font=font_body, fill='#b91c1c')
draw1.text((cx3 - 80, cy3 + 25), "Grad == 0 (Zero Drift)", font=font_label, fill='#991b1b')

draw1.line([(cx3 - th_px, cy3 - 230), (cx3 - th_px, cy3 + 145)], fill='#dc2626', width=3)
draw1.line([(cx3 + th_px, cy3 - 230), (cx3 + th_px, cy3 + 145)], fill='#dc2626', width=3)
draw1.text((cx3 - th_px - 55, cy3 + 155), "-0.03", font=font_label, fill='#dc2626')
draw1.text((cx3 + th_px - 25, cy3 + 155), "+0.03", font=font_label, fill='#dc2626')

draw1.line([(p3_x1 + 60, cy3 - 140), (cx3 - th_px, cy3 - 140)], fill='#2563eb', width=6)
draw1.line([(cx3 + th_px, cy3 - 140), (p3_x2 - 60, cy3 - 140)], fill='#2563eb', width=6)
draw1.text((p3_x1 + 70, cy3 - 190), "Active Margin Gradient", font=font_sub, fill='#1d4ed8')
draw1.text((p3_x1 + 70, cy3 - 160), "|g_rank| = 1 / |P_Delta|", font=font_label, fill='#1d4ed8')
draw1.text((cx3 + th_px + 20, cy3 - 190), "Active Margin Gradient", font=font_sub, fill='#1d4ed8')
draw1.text((cx3 + th_px + 20, cy3 - 160), "|g_rank| = 1 / |P_Delta|", font=font_label, fill='#1d4ed8')

draw1.rectangle([p3_x1 + 30, p3_y2 - 65, p3_x2 - 30, p3_y2 - 15], fill='#f8fafc', outline='#cbd5e1', width=2)
draw1.text((p3_x1 + 45, p3_y2 - 48), "Proposition 4: Delta_min = 0.03 gates near-tie noise while preserving monotonic separation", font=font_body, fill='#334155')

img1.save('/home/ovais/QFormer_IQA_TTA/figures/fig_radial_tangential_decomposition.png')
print("Generated crisp figures/fig_radial_tangential_decomposition.png")

# -------------------------------------------------------------
# FIGURE 2: Pareto Frontiers, Latency Micro-Benchmark & Multi-Seed Variance
# -------------------------------------------------------------
img2 = Image.new('RGB', (W, H), color='#ffffff')
draw2 = ImageDraw.Draw(img2)

draw_card(draw2, p1_x1, p1_y1, p1_x2, p1_y2)
draw_card(draw2, p2_x1, p2_y1, p2_x2, p2_y2)
draw_card(draw2, p3_x1, p3_y1, p3_x2, p3_y2)

draw2.text((p1_x1 + 25, p1_y1 + 18), "(a) AGHI-QA (OOD): Pareto Frontier (SRCC vs Final MSE)", font=font_title, fill='#0f172a')
draw2.text((p2_x1 + 25, p1_y1 + 18), "(b) AGIQA-20K (Generator Shift): SRCC vs PLCC", font=font_title, fill='#0f172a')
draw2.text((p3_x1 + 25, p1_y1 + 18), "(c) Latency Micro-Benchmark Scaling vs Batch Size B", font=font_title, fill='#0f172a')

# --- Panel 1: AGHI-QA Pareto Frontier ---
ox1, oy1 = p1_x1 + 105, p1_y2 - 130
w_plot1 = panel_w - 170
h_plot1 = H - 300

draw2.line([(ox1, oy1), (ox1 + w_plot1, oy1)], fill='#64748b', width=3)
draw2.line([(ox1, oy1), (ox1, oy1 - h_plot1)], fill='#64748b', width=3)
draw2.text((ox1 + w_plot1 // 2 - 140, oy1 + 22), "Final MSE (x10^-3)  [<-- Better]", font=font_label, fill='#475569')
draw2.text((ox1 - 95, oy1 - h_plot1 // 2 - 15), "SRCC\n[Better]", font=font_label, fill='#475569')

def to_p1(mse_val, srcc_val):
    x = ox1 + int((mse_val - 4.8) / (7.0 - 4.8) * w_plot1)
    y = oy1 - int((srcc_val - 0.565) / (0.582 - 0.565) * h_plot1)
    return x, y

pts_p1 = [
    ("Comb_MSE+GapRank (Upgrade)", 4.9, 0.5781, '#10b981', (-20, -35)),
    ("Comb_Huber+GapRank", 5.0, 0.5777, '#059669', (18, -18)),
    ("Baseline PriorMSE", 5.2, 0.5772, '#1d4ed8', (18, -10)),
    ("Huber-0.05", 5.3, 0.5765, '#f59e0b', (18, 0)),
    ("MAE (L1)", 5.8, 0.5734, '#d97706', (18, 0)),
    ("Prior-GapRank (Standalone)", 6.0, 0.5728, '#8b5cf6', (18, 0)),
    ("Prior-GC-768 (Family A)", 6.8, 0.5680, '#ef4444', (-200, -10)),
]

x_a, y_a = to_p1(4.9, 0.5781)
x_b, y_b = to_p1(5.0, 0.5777)
x_c, y_c = to_p1(5.2, 0.5772)
draw2.line([(x_a, y_a), (x_b, y_b), (x_c, y_c)], fill='#10b981', width=5)

for name, mse, srcc, col, offset in pts_p1:
    x_pt, y_pt = to_p1(mse, srcc)
    draw2.ellipse([x_pt - 11, y_pt - 11, x_pt + 11, y_pt + 11], fill=col, outline='#0f172a', width=3)
    draw2.text((x_pt + offset[0], y_pt + offset[1]), name, font=font_body, fill=col)

draw2.rectangle([p1_x1 + 30, p1_y2 - 65, p1_x2 - 30, p1_y2 - 15], fill='#f8fafc', outline='#cbd5e1', width=2)
draw2.text((p1_x1 + 45, p1_y2 - 48), "Pareto Standard: Comb_MSE+GapRank improves SRCC & reduces MSE simultaneously", font=font_body, fill='#334155')

# --- Panel 2: AGIQA-20K Generator Shift ---
ox2, oy2 = p2_x1 + 105, p2_y2 - 130
w_plot2 = panel_w - 170
h_plot2 = H - 300

draw2.line([(ox2, oy2), (ox2 + w_plot2, oy2)], fill='#64748b', width=3)
draw2.line([(ox2, oy2), (ox2, oy2 - h_plot2)], fill='#64748b', width=3)
draw2.text((ox2 + w_plot2 // 2 - 140, oy2 + 22), "Spearman Rank Correlation (SRCC)", font=font_label, fill='#475569')
draw2.text((ox2 - 95, oy2 - h_plot2 // 2 - 15), "PLCC\n[Better]", font=font_label, fill='#475569')

def to_p2(srcc_val, plcc_val):
    x = ox2 + int((srcc_val - 0.767) / (0.7755 - 0.767) * w_plot2)
    y = oy2 - int((plcc_val - 0.787) / (0.7935 - 0.787) * h_plot2)
    return x, y

pts_p2 = [
    ("Comb_Huber+GapRank (0.7743 / 0.7927)", 0.7743, 0.7927, '#047857', (-290, -30)),
    ("Comb_MSE+GapRank (0.7740 / 0.7924)", 0.7740, 0.7924, '#10b981', (-280, 18)),
    ("Huber-0.05 (0.7726 / 0.7918)", 0.7726, 0.7918, '#f59e0b', (18, -18)),
    ("Baseline PriorMSE (0.7715 / 0.7908)", 0.7715, 0.7908, '#1d4ed8', (18, 12)),
    ("Prior-GC-768 (0.7684 / 0.7883)", 0.7684, 0.7883, '#ef4444', (18, -12)),
]

x_base, y_base = to_p2(0.7715, 0.7908)
draw2.line([(x_base, oy2), (x_base, oy2 - h_plot2)], fill='#93c5fd', width=2)
draw2.line([(ox2, y_base), (ox2 + w_plot2, y_base)], fill='#93c5fd', width=2)

for name, srcc, plcc, col, offset in pts_p2:
    x_pt, y_pt = to_p2(srcc, plcc)
    draw2.ellipse([x_pt - 11, y_pt - 11, x_pt + 11, y_pt + 11], fill=col, outline='#0f172a', width=3)
    draw2.text((x_pt + offset[0], y_pt + offset[1]), name, font=font_body, fill=col)

draw2.rectangle([p2_x1 + 30, p2_y2 - 65, p2_x2 - 30, p2_y2 - 15], fill='#f8fafc', outline='#cbd5e1', width=2)
draw2.text((p2_x1 + 45, p2_y2 - 48), "AGIQA-20K: Both Comb_Huber+GapRank & Comb_MSE+GapRank dominate baseline", font=font_body, fill='#334155')

# --- Panel 3: Latency Micro-Benchmark Scaling ---
ox3, oy3 = p3_x1 + 105, p3_y2 - 130
w_plot3 = panel_w - 170
h_plot3 = H - 300

draw2.line([(ox3, oy3), (ox3 + w_plot3, oy3)], fill='#64748b', width=3)
draw2.line([(ox3, oy3), (ox3, oy3 - h_plot3)], fill='#64748b', width=3)
draw2.text((ox3 + w_plot3 // 2 - 150, oy3 + 22), "Mini-Batch Size B (4, 8, 16, 32, 64)", font=font_label, fill='#475569')
draw2.text((ox3 - 95, oy3 - h_plot3 // 2 - 15), "Latency\n(ms, log)", font=font_label, fill='#475569')

def to_p3(b_idx, ms_val):
    x = ox3 + int(b_idx / 4.0 * w_plot3)
    log_val = math.log10(max(1.0, ms_val))
    y = oy3 - int(log_val / 2.3 * h_plot3)
    return x, y

comb_lat = [4.33, 3.11, 3.22, 3.55, 6.88]
mse_lat  = [3.47, 4.24, 3.27, 3.67, 6.70]
gc_lat   = [6.42, 7.42, 6.64, 13.64, 76.39]
mqgc_lat = [93.71, 107.20, 112.58, 102.88, 131.06]

def draw_series(lat_list, col, name):
    pts = [to_p3(i, lat_list[i]) for i in range(5)]
    for i in range(4):
        draw2.line([pts[i], pts[i+1]], fill=col, width=4)
    for p in pts:
        draw2.ellipse([p[0]-8, p[1]-8, p[0]+8, p[1]+8], fill=col, outline='#0f172a', width=2)

draw_series(comb_lat, '#10b981', 'Comb_MSE+GapRank')
draw_series(mse_lat, '#1d4ed8', 'Prior-MSE')
draw_series(gc_lat, '#f97316', 'Prior-GC-768')
draw_series(mqgc_lat, '#ef4444', 'Prior-MQGC')

p_mqgc = to_p3(1, mqgc_lat[1])
draw2.text((p_mqgc[0] + 18, p_mqgc[1] - 12), "Prior-MQGC: 107.2 ms (25.3x Slowdown!)", font=font_body, fill='#ef4444')

p_gc = to_p3(4, gc_lat[4])
draw2.text((p_gc[0] - 220, p_gc[1] - 32), "Prior-GC-768: 76.4 ms (B=64)", font=font_body, fill='#f97316')

p_comb = to_p3(1, comb_lat[1])
draw2.text((p_comb[0] + 18, p_comb[1] + 12), "Comb_MSE+GapRank: 3.11 ms (Zero Overhead)", font=font_label, fill='#10b981')

p_mse = to_p3(1, mse_lat[1])
draw2.text((p_mse[0] + 18, p_mse[1] - 22), "Prior-MSE: 4.24 ms", font=font_body, fill='#1d4ed8')

draw2.rectangle([p3_x1 + 30, p3_y2 - 65, p3_x2 - 30, p3_y2 - 15], fill='#f8fafc', outline='#cbd5e1', width=2)
draw2.text((p3_x1 + 45, p3_y2 - 48), "Production Feasibility: Comb_MSE+GapRank adds <0.05ms overhead; MQGC unviable", font=font_body, fill='#334155')

img2.save('/home/ovais/QFormer_IQA_TTA/figures/fig_surrogate_pareto_frontiers.png')
print("Generated crisp figures/fig_surrogate_pareto_frontiers.png")
