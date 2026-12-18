#!/usr/bin/env python3
"""
Pure-Python Native Vector PDF Generator for the Unified Comparison Table
(`00_Full_4Loss` vs `09_Desc50_Plus_Cos128` across the 5 Slide-16 Datasets)
Produces a crisp 1-page landscape vector PDF using built-in Type1 Helvetica & Helvetica-Bold.
"""

CHAR_WIDTHS = {
    " ": 278, "+": 584, "-": 333, ".": 278, "/": 278, ":": 278, "(": 333, ")": 333,
    "%": 889, "_": 556, "|": 260, "\xb1": 584,
    "0": 556, "1": 556, "2": 556, "3": 556, "4": 556, "5": 556, "6": 556, "7": 556, "8": 556, "9": 556,
    "@": 975,
    "A": 667, "B": 667, "C": 722, "D": 722, "E": 667, "F": 611, "G": 778, "H": 722, "I": 278,
    "K": 667, "L": 556, "M": 833, "N": 722, "P": 667, "Q": 778, "R": 722, "S": 667, "T": 611,
    "U": 722, "V": 667, "W": 944, "Z": 611,
}

def measure_text_pt(s, size, bold=False):
    s_clean = s.replace("±", "\xb1").replace("−", "-").replace("—", "-").replace("Δ", "Delta ")
    total = 0.0
    scale = 1.04 if bold else 1.00
    for ch in s_clean:
        w = CHAR_WIDTHS.get(ch, 530)
        total += w * scale
    return (total / 1000.0) * size


def pdf_escape(s):
    s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    s = s.replace("±", "\xb1").replace("−", "-").replace("—", "-").replace("Δ", "Delta ")
    return s


def build_pdf_bytes():
    W, H = 1060.0, 460.0

    columns = [
        ("Dataset (Final Step)", 135),
        ("Loss Variant", 114),
        ("Zero-Shot", 60),
        ("Step 0", 60),
        ("Step 5", 60),
        ("Step 10", 60),
        ("Step 15", 60),
        ("Step 20", 60),
        ("Step 25", 60),
        ("Final (S42)", 64),
        ("Gain vs ZS (S42)", 74),
        ("5-Seed Mean±Std", 118),
        ("5-Seed Gain", 74),
        ("Delta (Desc50+Cos128 - Full)", 128),
    ]
    margin_x = 20.0
    total_raw_w = sum(w for _, w in columns)
    usable_w = W - 2 * margin_x
    col_widths = [w * usable_w / total_raw_w for _, w in columns]
    col_names = [c for c, _ in columns]

    rows = [
        ("AGHI-QA (800) (@25)", "00_Full_4Loss", "0.5253/0.5355", "0.5548/0.5706", "0.5598/0.5766", "0.5640/0.5809", "0.5706/0.5858", "0.5766/0.5896", "0.5806/0.5905", "0.5806/0.5905", "+0.0553/+0.0550", "0.5809±.0026 / 0.5915±.0028", "+0.0565/+0.0570", "—"),
        ("AGHI-QA (800) (@25)", "09_Desc50_Plus_Cos128", "0.5253/0.5355", "0.5548/0.5706", "0.5600/0.5769", "0.5648/0.5820", "0.5707/0.5872", "0.5785/0.5921", "0.5819/0.5928", "0.5819/0.5928", "+0.0566/+0.0573", "0.5821±.0026 / 0.5928±.0035", "+0.0577/+0.0583", "+0.0013/+0.0023 (S42) | +0.0012/+0.0013 (5S)"),
        ("Q-Eval-Sub (500) (@25)", "00_Full_4Loss", "0.3972/0.4041", "0.4118/0.4154", "0.4169/0.4205", "0.4214/0.4254", "0.4279/0.4328", "0.4352/0.4423", "0.4445/0.4522", "0.4445/0.4522", "+0.0473/+0.0481", "0.4361±.0038 / 0.4450±.0040", "+0.0419/+0.0428", "—"),
        ("Q-Eval-Sub (500) (@25)", "09_Desc50_Plus_Cos128", "0.3972/0.4041", "0.4118/0.4154", "0.4167/0.4211", "0.4205/0.4271", "0.4285/0.4365", "0.4394/0.4474", "0.4464/0.4554", "0.4464/0.4554", "+0.0492/+0.0513", "0.4380±.0023 / 0.4490±.0027", "+0.0438/+0.0468", "+0.0019/+0.0032 (S42) | +0.0019/+0.0040 (5S)"),
        ("HPDv2 (800 Pairs) (@15)", "00_Full_4Loss", "79.18%", "79.07%", "79.36%", "80.01%", "80.07%", "79.72%", "79.24%", "80.07%", "+0.89%", "79.61% ± 0.18%", "+0.39%", "—"),
        ("HPDv2 (800 Pairs) (@15)", "09_Desc50_Plus_Cos128", "79.18%", "79.07%", "79.78%", "80.19%", "80.25%", "80.31%", "80.07%", "80.25%", "+1.07%", "79.63% ± 0.15%", "+0.41%", "+0.18% (@15) / +0.59% (@20) | +0.02% (5S)"),
        ("AGIQA-3K (800) (@20)", "00_Full_4Loss", "0.8293/0.8382", "0.8415/0.8546", "0.8421/0.8568", "0.8425/0.8587", "0.8434/0.8610", "0.8433/0.8626", "0.8415/0.8617", "0.8433/0.8626", "+0.0140/+0.0244", "0.8419±.0006 / 0.8636±.0012", "+0.0129/+0.0238", "—"),
        ("AGIQA-3K (800) (@20)", "09_Desc50_Plus_Cos128", "0.8293/0.8382", "0.8415/0.8546", "0.8415/0.8562", "0.8419/0.8578", "0.8418/0.8594", "0.8418/0.8611", "0.8416/0.8627", "0.8418/0.8611", "+0.0125/+0.0229", "0.8407±.0009 / 0.8621±.0010", "+0.0116/+0.0223", "-0.0015/-0.0015 (S42) | -0.0012/-0.0015 (5S)"),
        ("AGIQA-20K (1320) (@25)", "00_Full_4Loss", "0.7609/0.7719", "0.7688/0.7851", "0.7707/0.7879", "0.7726/0.7903", "0.7751/0.7931", "0.7772/0.7949", "0.7785/0.7956", "0.7785/0.7956", "+0.0176/+0.0237", "0.7748±.0026 / 0.7928±.0025", "+0.0153/+0.0207", "—"),
        ("AGIQA-20K (1320) (@25)", "09_Desc50_Plus_Cos128", "0.7609/0.7719", "0.7688/0.7851", "0.7692/0.7868", "0.7689/0.7880", "0.7690/0.7893", "0.7692/0.7900", "0.7680/0.7894", "0.7680/0.7894", "+0.0071/+0.0175", "0.7729±.0028 / 0.7911±.0021", "+0.0134/+0.0189", "-0.0105/-0.0062 (S42) | -0.0019/-0.0017 (5S)"),
    ]

    cmds = []

    def draw_rect(x, y, w, h, r, g, b, fill=True, stroke=True):
        cmds.append(f"{r:.3f} {g:.3f} {b:.3f} rg")
        cmds.append("0.78 0.80 0.84 RG 0.5 w")
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def draw_text(x, y, text, font="F1", size=7.0, r=0.1, g=0.1, b=0.1, align="center"):
        raw = pdf_escape(text)
        est_w = measure_text_pt(text, size, bold=(font == "F2"))
        if align == "center":
            tx = x - est_w / 2.0
        elif align == "left":
            tx = x
        else:
            tx = x - est_w
        cmds.append(f"BT /{font} {size:.1f} Tf {r:.3f} {g:.3f} {b:.3f} rg {tx:.2f} {y:.2f} Td ({raw}) Tj ET")

    # Title & Subtitle
    draw_text(W / 2.0, H - 36, "Unified Head-to-Head Comparison: 00_Full_4Loss vs. 09_Desc50_Plus_Cos128", font="F2", size=14.5, r=0.09, g=0.17, b=0.29)
    draw_text(
        W / 2.0,
        H - 54,
        "00_Full_4Loss: 1.00*L_Desc50 + 0.20*L_ITC + 0.40*L_PriorMSE + 0.15*L_Cos128   |   09_Desc50_Plus_Cos128: 1.00*L_Desc50 + 0.15*L_Cos128 (L_ITC=0, L_PriorMSE=0)",
        font="F1",
        size=9.0,
        r=0.25,
        g=0.25,
        b=0.25,
    )

    top_y = H - 74.0
    header_h = 28.0
    row_h = 31.0

    # Header row
    cur_x = margin_x
    for c_idx, cname in enumerate(col_names):
        cw = col_widths[c_idx]
        draw_rect(cur_x, top_y - header_h, cw, header_h, 0.094, 0.169, 0.286, fill=True, stroke=True)
        draw_text(cur_x + cw / 2.0, top_y - header_h / 2.0 - 2.5, cname, font="F2", size=7.4, r=1.0, g=1.0, b=1.0)
        cur_x += cw

    # Data rows
    cur_y = top_y - header_h
    for r_idx, r_vals in enumerate(rows):
        cur_y -= row_h
        is_highlight = (r_idx % 2 == 1)
        bg = (0.922, 0.961, 1.000) if is_highlight else (1.0, 1.0, 1.0)
        cur_x = margin_x
        for c_idx, val in enumerate(r_vals):
            cw = col_widths[c_idx]
            draw_rect(cur_x, cur_y, cw, row_h, bg[0], bg[1], bg[2], fill=True, stroke=True)
            font_use = "F2" if (c_idx == 0 or (is_highlight and c_idx in (1, 9, 10, 11, 12, 13))) else "F1"
            tr, tg, tb = (0.08, 0.08, 0.08)
            if is_highlight and c_idx == 13:
                if val.startswith("+"):
                    tr, tg, tb = (0.0, 0.42, 0.22)
                elif val.startswith("-"):
                    tr, tg, tb = (0.69, 0.12, 0.12)
            if "|" in val and c_idx == 13:
                p1, p2 = [p.strip() for p in val.split("|", 1)]
                draw_text(cur_x + cw / 2.0, cur_y + row_h / 2.0 + 3.6, p1, font=font_use, size=6.8, r=tr, g=tg, b=tb)
                draw_text(cur_x + cw / 2.0, cur_y + row_h / 2.0 - 6.6, p2, font=font_use, size=6.8, r=tr, g=tg, b=tb)
            else:
                fsize = 6.9 if c_idx in (0, 1, 11, 13) else 7.2
                draw_text(cur_x + cw / 2.0, cur_y + row_h / 2.0 - 2.6, val, font=font_use, size=fsize, r=tr, g=tg, b=tb)
            cur_x += cw

        if is_highlight:
            cmds.append(f"0.35 0.42 0.52 RG 1.1 w {margin_x:.2f} {cur_y:.2f} m {W - margin_x:.2f} {cur_y:.2f} l S")

    stream_data = "\n".join(cmds).encode("latin1", errors="replace")

    objs = []
    objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objs.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
    objs.append(
        f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W:.0f} {H:.0f}] "
        f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n".encode("ascii")
    )
    objs.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n")
    objs.append(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>\nendobj\n")
    objs.append(
        f"6 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
        + stream_data
        + b"\nendstream\nendobj\n"
    )

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for o in objs:
        offsets.append(len(out))
        out.extend(o)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


if __name__ == "__main__":
    pdf_bytes = build_pdf_bytes()
    for path in [
        "/home/ovais/QFormer_IQA_TTA/Full4Loss_vs_Desc50_Plus_Cos128_Table.pdf",
        "/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/Full4Loss_vs_Desc50_Plus_Cos128_Table.pdf",
    ]:
        with open(path, "wb") as f:
            f.write(pdf_bytes)
        print(f"Wrote {len(pdf_bytes)} bytes to {path}")
