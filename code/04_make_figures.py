#!/usr/bin/env python3
"""
Stage 2 Publication-Grade Native Vector Figure Generator for Study:
Generates 5 Main Figures (Figure_1..5.pdf) and 2 Supplementary Figures (Figure_S1..S2.pdf),
synced identically across _WORK/04_figures/, figures/pdf/ (main 1..5),
and figures/reach_pdf/ (main 1..5 only), PLUS 300-DPI PNG
previews rendered directly from the final vector PDFs via pdftoppm.

Design Contract:
  - Exact 170.0 mm width (6.6929 inches), 1-page native vector PDF (pdf.fonttype = 42)
  - 100% Times New Roman / STIX math, ZERO Type 3 fonts, ZERO background gridlines
  - Minimum font size >= 6.1 pt everywhere (clears >= 6.0 pt verification gate)
  - 100% consistent British English & accurate clinical toxicology terminology
  - Zero overlapping labels, zero stray ticks beneath annotation columns, zero clipped text
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import NullFormatter, FixedLocator
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
M = json.loads((BASE_DIR / "_WORK/03_results/master_results.json").read_text(encoding="utf-8"))

FIG_SUB_DIR = BASE_DIR / "figures/pdf"
FIG_ARCH_DIR = BASE_DIR / "figures/reach_pdf"
FIG_WORK_DIR = BASE_DIR / "_WORK/04_figures"
PREV_DIR = FIG_WORK_DIR / "previews"
for _d in (FIG_SUB_DIR, FIG_ARCH_DIR, FIG_WORK_DIR, PREV_DIR):
    _d.mkdir(parents=True, exist_ok=True)

W_IN = 170.0 / 25.4  # Exact 170.0 mm

plt.rcParams.update({
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "axes.labelsize": 7.3,
    "axes.titlesize": 7.9,
    "legend.fontsize": 6.3,
})

C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_CRIMSON = "#A61C3C"
C_PURPLE = "#6C4A9B"
C_SLATE = "#5B6770"
C_GRAY = "#D5DCE2"

CLASS_COLORS = {
    "CDK4/6i": C_BLUE,
    "PI3K/AKT": C_CRIMSON,
    "Oral_SERD": C_TEAL,
    "Endocrine_Mono": C_SLATE,
}


def fmt_minus(s: str) -> str:
    return s.replace("-", "\u2212")


def fmt_p_uni(p: float) -> str:
    if p is None:
        return "NA"
    p = float(p)
    if p < 0.0001:
        return "< 0.0001"
    if p < 0.001:
        return f"{p:.5f}"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def save_dual(fig, name: str, is_main: bool = True):
    work_pdf = FIG_WORK_DIR / f"{name}.pdf"
    fig.savefig(work_pdf, format="pdf", dpi=300)
    plt.close(fig)
    # Sync byte-identical PDFs across all submission folders
    if is_main:
        shutil.copy2(work_pdf, FIG_SUB_DIR / f"{name}.pdf")
        shutil.copy2(work_pdf, FIG_ARCH_DIR / f"{name}.pdf")
    # Render 300-DPI PNG directly from final vector PDF so preview matches PDF pixel-for-pixel
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(work_pdf), str(PREV_DIR / name)],
        check=True,
    )
    print(f"  [SAVED] {name}.pdf + previews/{name}.png (300-DPI from PDF)", flush=True)


def matrix_rules(ax, n_rows, n_cols):
    ax.hlines(np.arange(-0.5, n_rows, 1), -0.5, n_cols - 0.5, colors="white", linewidth=0.6)
    ax.vlines(np.arange(-0.5, n_cols, 1), -0.5, n_rows - 0.5, colors="white", linewidth=0.6)
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)


def add_panel_label(ax, letter: str, x=-0.12, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            color="#111111", va="top", ha="left")


# ===========================================================================
# FIGURE 1: Stacked 2-Row Layout — Cohort Flow (A, top) + 7x9 Heatmap (B, bottom)
# ===========================================================================
def make_figure_1():
    fig = plt.figure(figsize=(W_IN, 6.95))

    # --- Panel A: Clean Cohort Assembly, Exclusions & External Validation ---
    axA = fig.add_axes([0.02, 0.585, 0.96, 0.385])
    axA.set_xlim(0, 16)
    axA.set_ylim(0, 6.5)
    axA.axis("off")
    axA.text(0.0, 6.42, "A", fontsize=9.5, fontweight="bold", color="#111111", va="top", ha="left")
    axA.text(0.45, 6.38, "FAERS cohort assembly, pre-specified exclusions, and contextual comparisons",
             fontsize=8.1, fontweight="bold", color=C_NAVY, va="top", ha="left")

    fl = M["cohort_flow"]
    ex = fl["exclusions"]
    nb = fl["n_final_by_group"]
    ext = M["external_rct_uspi"]

    def draw_box(x, y, w, h, title, body_lines, fc="#F5F8FC", ec=C_NAVY, lw=0.85, tc=C_NAVY, fs_t=6.4, fs_b=6.15, align="center"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.16",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        axA.add_patch(p)
        if align == "center":
            axA.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=fs_t, fontweight="bold", color=tc)
            axA.text(x + w / 2, y + h - 0.65, "\n".join(body_lines), ha="center", va="top", fontsize=fs_b, color="#222222", linespacing=1.24)
        else:
            axA.text(x + 0.18, y + h - 0.20, title, ha="left", va="top", fontsize=fs_t, fontweight="bold", color=tc)
            axA.text(x + 0.18, y + h - 0.62, "\n".join(body_lines), ha="left", va="top", fontsize=fs_b, color="#222222", linespacing=1.22)

    def draw_arrow(x1, y1, x2, y2):
        axA.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.26", color=C_SLATE, lw=1.0))

    # Column 1: Raw pull -> Version dedup
    draw_box(0.15, 3.45, 3.55, 2.30,
             "1. Complete FAERS Extraction",
             [f"Cutoff: {fl['openfda_last_updated']}",
              f"Raw records: {fl['raw_total_records']:,}",
              "7 oral HR+/HER2\u2212 agents",
              "+ Endocrine therapy",
              "(2015\u20132026 breast cancer)"],
             fc="#EBF2FA", ec=C_NAVY)

    draw_arrow(1.925, 3.33, 1.925, 2.58)
    draw_box(0.15, 0.25, 3.55, 2.20,
             "2. Version Deduplication",
             [f"Unique reports: {fl['n_unique_srid']:,}",
              f"Removed: {fl['n_srid_duplicates_removed']:,}",
              "(latest safetyreportversion",
              "retained per safetyreportid)"],
             fc="#F7F9FC", ec=C_BLUE)

    # Column 2: Exclusions (top) + External Validation (bottom), well separated horizontally from Col 1
    excl_tot = sum(ex.values())
    draw_box(4.62, 2.65, 5.00, 3.10,
             f"3. Exclusions (n = {excl_tot:,})",
             [f"\u2022 Demographic duplicates: {ex['fuzzy_duplicate_excluded']:,}",
              f"\u2022 More than one targeted agent: {ex['multi_targeted_overlap_excluded']:,}",
              f"\u2022 Non-breast malignancy: {ex['non_breast_malignancy_excluded']:,}",
              f"\u2022 Intravenous antibody\u2013drug conjugate: {ex['iv_adc_firewall']:,}",
              f"\u2022 Medication error without reaction: {ex['med_error_only_firewall']:,}",
              f"\u2022 PROS / Vijoice indication: {ex['pros_vijoice_excluded']:,}"],
             fc="#FDF4F4", ec=C_CRIMSON, tc=C_CRIMSON, align="left")

    draw_box(4.62, 0.25, 5.00, 1.95,
             "5. Trial, Label and Regional Comparisons",
             [f"\u2022 {ext['n_controlled_rcts']} controlled phase III RCTs (N = {ext['total_rct_all_at_risk']:,})",
              "\u2022 9 FDA USPI prescribing-information labels",
              "\u2022 4 FAERS geographic regions (US, EU/UK, CA, JP)"],
             fc="#F6F3FA", ec=C_PURPLE, tc=C_PURPLE, align="left")

    # Clean orthogonal elbow arrow in the dedicated channel x = 4.16 (never touches Box 5!)
    axA.plot([3.82, 4.16, 4.16], [1.35, 1.35, 4.20], color=C_SLATE, lw=1.0, solid_joinstyle="round")
    draw_arrow(4.16, 4.20, 4.50, 4.20)

    # Column 3: Final Analytic Cohort
    draw_arrow(9.74, 4.20, 10.18, 4.20)
    draw_box(10.30, 0.25, 5.52, 5.50,
             f"4. Final Analytic Cohort (N = {fl['n_final_analytic']:,})",
             [f"7 Oral Targeted Agents (n = {fl['n_final_7drugs']:,}):",
              f"  CDK4/6i (n = {nb['Palbociclib']+nb['Ribociclib']+nb['Abemaciclib']:,}):",
              f"    Palbociclib: {nb['Palbociclib']:,}  |  Ribociclib: {nb['Ribociclib']:,}",
              f"    Abemaciclib: {nb['Abemaciclib']:,}",
              f"  PI3K/AKT (n = {nb['Alpelisib']+nb['Capivasertib']+nb['Inavolisib']:,}):",
              f"    Alpelisib: {nb['Alpelisib']:,}  |  Capivasertib: {nb['Capivasertib']:,}",
              f"    Inavolisib: {nb['Inavolisib']:,} ({M['inavolisib_triplet_decomposition']['inavolisib_exact_triplet_n']:,} exact triplets)",
              f"  Oral SERD: Elacestrant ({nb['Elacestrant']:,})",
              f"Endocrine therapy comparator: {nb['Endocrine_Mono']:,}",
              "(Fulvestrant / Letrozole / Anastrozole)",
              "None of the seven study agents listed"],
             fc="#EEF7F4", ec=C_TEAL, tc=C_NAVY, align="left")
    draw_arrow(10.18, 1.22, 9.74, 1.22)

    # --- Panel B: 7 Drugs x 9 Organ Axes Disproportionality Heatmap ---
    axB = fig.add_axes([0.225, 0.145, 0.755, 0.390])
    drugs = ["Palbociclib", "Ribociclib", "Abemaciclib", "Alpelisib", "Capivasertib", "Inavolisib", "Elacestrant"]
    axes_cols = [
        ("QT_Arrhythmia", "QT /\nArrhyth."),
        ("Hepatotoxicity", "Hepato-\ntoxicity"),
        ("ILD_Pneumonitis", "ILD /\nPneum."),
        ("VTE_PE", "VTE /\nPE"),
        ("Hyperglycemia_DKA", "Hyperglyc.\n/ DKA"),
        ("SCAR_Severe_Skin", "Rash /\nCutaneous"),
        ("Colitis_Diarrhea", "Colitis /\nDiarrhoea"),
        ("Stomatitis_Mucositis", "Stomatitis\n/ Mucos."),
        ("Dyslipidemia", "Dyslip-\nidaemia"),
    ]
    mat = np.zeros((len(drugs), len(axes_cols)))
    ann = []
    uspi_flags = M["external_rct_uspi"]["uspi_label_matrix"]

    for i, d in enumerate(drugs):
        row_ann = []
        for j, (ak, _) in enumerate(axes_cols):
            rec = M["primary_vs_endocrine"][d][ak]
            ar = rec["aror"] if rec["aror"] is not None else 1.0
            qc = rec.get("q_bh", rec.get("q_cal"))
            ic025 = rec["ic025"] if rec["ic025"] is not None else -1.0
            mat[i, j] = np.clip(math.log2(max(ar, 0.08)), -2.5, 5.5)
            star = ""
            if rec["n_drug"] == 0:
                label = "0"
            else:
                if ar > 1.0 and qc is not None and qc < 0.001 and ic025 > 0:
                    star = "**"
                elif ar > 1.0 and qc is not None and qc < 0.05 and ic025 > 0:
                    star = "*"
                label = f"{ar:.2f}{star}"
            row_ann.append((label, ar, qc if qc is not None else 1.0, ic025, uspi_flags[d]["warnings_flags"].get(ak, False)))
        ann.append(row_ann)

    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=5.5)
    im = axB.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")
    axB.set_xticks(range(len(axes_cols)))
    axB.set_xticklabels([x[1] for x in axes_cols], fontsize=6.4, ha="center")
    axB.set_yticks(range(len(drugs)))
    axB.set_yticklabels([
        "Palbociclib (CDK4/6i)",
        "Ribociclib (CDK4/6i)",
        "Abemaciclib (CDK4/6i)",
        "Alpelisib (PI3K\u03b1)",
        "Capivasertib (AKT)",
        "Inavolisib (PI3K\u03b1)",
        "Elacestrant (Oral SERD)",
    ], fontsize=6.5)
    axB.axhline(2.5, color="#111111", lw=1.2)
    axB.axhline(5.5, color="#111111", lw=1.2)
    matrix_rules(axB, len(drugs), len(axes_cols))
    for sp in axB.spines.values():
        sp.set_visible(True)
        sp.set_color("#000000")

    for i in range(len(drugs)):
        for j in range(len(axes_cols)):
            txt, ar, qc, ic025, has_uspi = ann[i][j]
            val = mat[i, j]
            rgb = np.asarray(im.cmap(norm(val))[:3])
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            luminance = linear @ np.array([.2126, .7152, .0722])
            tc = "#FFFFFF" if luminance < .179 else "#000000"
            fw = "bold" if (ar >= 1.5 and qc < 0.05 and ic025 > 0) else "normal"
            axB.text(j, i, txt, ha="center", va="center", fontsize=6.2, color=tc, fontweight=fw)
            if has_uspi:
                axB.plot(j + 0.39, i - 0.34, marker="s", markersize=2.8,
                         color="#111111" if tc == "#000000" else "#FFEE88",
                         markeredgewidth=0.35, markeredgecolor="#111111")

    axB.set_title("Multi-Organ Adjusted Disproportionality (aROR vs Endocrine Therapy)",
                  fontsize=7.7, fontweight="bold", color=C_NAVY, pad=7)
    fig.text(0.02, 0.555, "B", fontsize=9.5, fontweight="bold", color="#111111", va="top", ha="left")

    cax = fig.add_axes([0.28, 0.058, 0.56, 0.017])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-2, -1, 0, 1, 2, 3, 4, 5])
    cb.ax.set_xticklabels(["0.25", "0.5", "1.0", "2.0", "4.0", "8.0", "16", "32+"], fontsize=6.2)
    cb.set_label("Adjusted ROR (log2 scale; * BH q < 0.05, ** q < 0.001; square = FDA USPI warning)",
                 fontsize=6.2, labelpad=3.0)

    save_dual(fig, "Figure_1", is_main=True)


# ===========================================================================
# FIGURE 2: CDK4/6i Head-to-Head Trade-Offs (A) + Inavolisib Triplet Decomp (B)
# ===========================================================================
def make_figure_2():
    fig = plt.figure(figsize=(W_IN, 5.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], left=0.145, right=0.975, top=0.785, bottom=0.125, wspace=0.39)

    # --- Panel A ---
    axA = fig.add_subplot(gs[0, 0])
    h2h = M["head_to_head"]
    axes_a = [
        ("QT_Arrhythmia", "QT / Arrhythmia"),
        ("Hepatotoxicity", "Hepatotoxicity"),
        ("ILD_Pneumonitis", "ILD / Pneumonitis"),
        ("VTE_PE", "VTE / PE"),
        ("Colitis_Diarrhea", "Colitis / Diarrhoea"),
        ("Neutropenia_Febrile", "Neutropenia"),
    ]
    y_base = np.arange(len(axes_a))[::-1]
    offsets = [0.22, 0.0, -0.22]
    comps = [
        ("Ribociclib_vs_Palbociclib", "Ribociclib vs Palbociclib", C_CRIMSON, "o"),
        ("Abemaciclib_vs_Palbociclib", "Abemaciclib vs Palbociclib", C_BLUE, "s"),
        ("Ribociclib_vs_Abemaciclib", "Ribociclib vs Abemaciclib", C_TEAL, "^"),
    ]
    axA.axvline(1.0, color="#666666", ls="--", lw=0.8, zorder=1)
    for ci, (ck, clab, col, mk) in enumerate(comps):
        for yi, (ak, _) in enumerate(axes_a):
            r = h2h[ck]["axes"][ak]
            y = y_base[yi] + offsets[ci]
            axA.errorbar(r["aror"], y, xerr=[[r["aror"] - r["ci_lo"]], [r["ci_hi"] - r["aror"]]],
                         fmt=mk, color=col, markersize=4.2, elinewidth=1.05, capsize=2.0, zorder=3,
                         label=clab if yi == 0 else None)
            if r["aror"] >= 1.8:
                axA.text(r["ci_hi"] * 1.12, y, f"{r['aror']:.2f}", va="center", ha="left", fontsize=6.15, color=col, fontweight="bold")
            elif r["aror"] <= 0.55:
                axA.text(r["ci_lo"] * 0.87, y, f"{r['aror']:.2f}", va="center", ha="right", fontsize=6.15, color=col, fontweight="bold")

    axA.set_xscale("log")
    axA.set_xlim(0.075, 36.0)
    axA.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
    axA.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10", "20"], fontsize=6.4)
    axA.set_yticks(y_base)
    axA.set_yticklabels([x[1] for x in axes_a], fontsize=6.65)
    axA.set_xlabel("Within-class adjusted reporting odds ratio (95% CI)", fontsize=7.1)
    axA.set_title("CDK4/6i Head-to-Head Safety Trade-Offs", fontsize=7.8, fontweight="bold", color=C_NAVY, pad=40)
    axA.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=1, frameon=False, fontsize=6.2, handletextpad=0.45, labelspacing=0.25)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    add_panel_label(axA, "A", x=-0.36, y=1.24)

    # --- Panel B ---
    axB = fig.add_subplot(gs[0, 1])
    trip = M["inavolisib_triplet_decomposition"]
    axes_b = [
        ("Hyperglycemia_DKA", "Hyperglycaemia\n/ DKA"),
        ("Stomatitis_Mucositis", "Stomatitis /\nMucositis"),
        ("Colitis_Diarrhea", "Colitis /\nDiarrhoea"),
        ("Neutropenia_Febrile", "Neutropenia /\nfebrile neutrop."),
        ("SCAR_Severe_Skin", "Rash /\nCutaneous"),
    ]
    yb2 = np.arange(len(axes_b))[::-1]
    axB.axvline(1.0, color="#666666", ls="--", lw=0.8, zorder=1)
    axB.axhspan(1 - 0.42, 1 + 0.42, color="#FFF4E5", alpha=0.88, zorder=0)

    for yi, (ak, _) in enumerate(axes_b):
        naive = M["primary_vs_endocrine"]["Inavolisib"][ak]
        dec = trip["triplet_vs_doublet_exact"][ak]
        y = yb2[yi]
        axB.plot([naive["aror"], dec["aror"]], [y + 0.15, y - 0.15], color="#999999", lw=0.8, ls=":", zorder=2)
        axB.errorbar(naive["aror"], y + 0.16,
                     xerr=[[naive["aror"] - naive["ci_lo"]], [naive["ci_hi"] - naive["aror"]]],
                     fmt="o", mfc="white", mec=C_SLATE, color=C_SLATE, markersize=4.6, elinewidth=1.0, capsize=2.0, zorder=3)
        dcol = C_CRIMSON if dec["p"] < 0.05 else C_TEAL
        axB.errorbar(dec["aror"], y - 0.16,
                     xerr=[[dec["aror"] - dec["ci_lo"]], [dec["ci_hi"] - dec["aror"]]],
                     fmt="D", color=dcol, markersize=4.6, elinewidth=1.25, capsize=2.0, zorder=4)
        axB.text(naive["ci_hi"] * 1.12, y + 0.16, f"{naive['aror']:.2f}", va="center", ha="left", fontsize=6.15, color=C_SLATE)
        p_tag = " (NS)" if dec["p"] >= 0.05 else ""
        axB.text(dec["ci_hi"] * 1.12, y - 0.16, f"{dec['aror']:.2f}{p_tag}", va="center", ha="left", fontsize=6.2, color=dcol, fontweight="bold")

    axB.set_xscale("log")
    axB.set_xlim(0.32, 220.0)
    axB.set_xticks([0.5, 1, 2, 5, 10, 25, 50, 100])
    axB.set_xticklabels(["0.5", "1", "2", "5", "10", "25", "50", "100"], fontsize=6.4)
    axB.set_yticks(yb2)
    axB.set_yticklabels([x[1] for x in axes_b], fontsize=6.5)
    axB.set_xlabel("Adjusted ROR (95% CI, log scale)", fontsize=7.1)
    axB.set_title("Inavolisib Triplet Decomposition", fontsize=7.8, fontweight="bold", color=C_NAVY, pad=40)
    leg_handles = [
        plt.Line2D([0], [0], marker="o", color=C_SLATE, mfc="white", ms=4.6, lw=1.0, label="Inavolisib vs endocrine therapy"),
        plt.Line2D([0], [0], marker="D", color=C_CRIMSON, ms=4.6, lw=1.2, label="Exact triplet vs Palbo + Fulv (P < 0.05)"),
        plt.Line2D([0], [0], marker="D", color=C_TEAL, ms=4.6, lw=1.2, label="Exact triplet vs Palbo + Fulv (NS)"),
    ]
    axB.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=1, frameon=False, fontsize=6.15, handletextpad=0.45, labelspacing=0.25)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    add_panel_label(axB, "B", x=-0.36, y=1.24)

    save_dual(fig, "Figure_2", is_main=True)


# ===========================================================================
# FIGURE 3: High-Value Clinical DDIs — SGLT2i x PI3K/AKT (A) & QT x Ribo (B)
# ===========================================================================
def make_figure_3():
    fig = plt.figure(figsize=(W_IN, 4.60))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.14, 1.0], left=0.195, right=0.97, top=0.87, bottom=0.14, wspace=0.33)
    ddi = M["ddi_models"]

    # --- Panel A ---
    axA = fig.add_subplot(gs[0, 0])
    s_dka = ddi["sglt2i_x_pi3k_akt_dka_strict"]
    s_met = ddi["sglt2i_vs_metformin_within_pi3k_akt"]
    s_ag = ddi["sglt2i_by_agent"]

    bars_a = [
        ("Neither PI3K/AKT\nnor SGLT2i", s_dka["cells"]["rate00_pct"], f"{s_dka['cells']['n00_events']}/{s_dka['cells']['n00_total']:,}", C_GRAY),
        ("SGLT2i without\nPI3K/AKT", s_dka["cells"]["rate01_pct"], f"{s_dka['cells']['n01_events']}/{s_dka['cells']['n01_total']:,}", "#9EB6CC"),
        ("PI3K/AKT without\nSGLT2i", s_dka["cells"]["rate10_pct"], f"{s_dka['cells']['n10_events']}/{s_dka['cells']['n10_total']:,}", C_AMBER),
        ("PI3K/AKT + Metformin\n(active DM control)", s_met["dka_metformin_only_pct"], f"{s_met['dka_metformin_only']}/{s_met['n_metformin_only']}", C_TEAL),
        ("PI3K/AKT + SGLT2i\n(Pooled)", s_dka["cells"]["rate11_pct"], f"{s_dka['cells']['n11_events']}/{s_dka['cells']['n11_total']}", C_CRIMSON),
        ("Capivasertib\n+ SGLT2i", s_ag["Capivasertib"]["dka_rate_with_sglt2i_pct"], f"{s_ag['Capivasertib']['dka_with_sglt2i']}/{s_ag['Capivasertib']['n_with_sglt2i']}", "#D95F5F"),
        ("Alpelisib\n+ SGLT2i", s_ag["Alpelisib"]["dka_rate_with_sglt2i_pct"], f"{s_ag['Alpelisib']['dka_with_sglt2i']}/{s_ag['Alpelisib']['n_with_sglt2i']}", "#C0392B"),
        ("Inavolisib\n+ SGLT2i", s_ag["Inavolisib"]["dka_rate_with_sglt2i_pct"], f"{s_ag['Inavolisib']['dka_with_sglt2i']}/{s_ag['Inavolisib']['n_with_sglt2i']}", "#8E162B"),
    ]
    ya = np.arange(len(bars_a))[::-1]
    axA.barh(ya, [b[1] for b in bars_a], height=0.62, color=[b[3] for b in bars_a], edgecolor="#222222", linewidth=0.55)
    for yv, (_, pct, frac, _) in zip(ya, bars_a):
        pct_txt = f"{pct:.2f}%" if pct < 1 else f"{pct:.1f}%"
        axA.text(pct + 1.2, yv, f"{pct_txt} ({frac})", va="center", ha="left", fontsize=6.15,
                 fontweight="bold" if pct >= 12.0 else "normal", color="#111111")

    axA.set_xlim(0, 74.0)
    axA.set_yticks(ya)
    axA.set_yticklabels([b[0] for b in bars_a], fontsize=6.25)
    axA.set_xlabel("Narrow Ketoacidosis / DKA Reporting Share (%)", fontsize=7.0)
    axA.set_title("SGLT2 Inhibitor Co-Reporting & Narrow Ketoacidosis", fontsize=7.3, fontweight="bold", color=C_NAVY, pad=9)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    box_txt_a = (
        f"\u03a9 = {s_dka['omega']:.2f} (lower 95% {s_dka['omega025']:.2f})\n"
        f"Share diff. vs PI3K/AKT alone:\n"
        f"+{s_dka['risk_difference_both_vs_d1_only_pp']:.1f} percentage points\n"
        f"vs metformin: aROR {s_met['adjusted']['aror']:.2f}\n"
        f"({s_met['adjusted']['ci_lo']:.2f}\u2013{s_met['adjusted']['ci_hi']:.2f})"
    )
    axA.text(0.985, 0.98, box_txt_a, transform=axA.transAxes, ha="right", va="top", fontsize=6.15,
             color="#111111", bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF8F8", edgecolor=C_CRIMSON, lw=0.75))
    add_panel_label(axA, "A", x=-0.46, y=1.08)

    # --- Panel B ---
    axB = fig.add_subplot(gs[0, 1])
    q_r = ddi["qt_meds_x_ribociclib"]
    q_p = ddi["qt_meds_x_palbociclib_control"]
    q_a = ddi["qt_meds_x_abemaciclib_control"]

    drugs_q = ["Ribociclib", "Palbociclib\n(Neg. control)", "Abemaciclib\n(Neg. control)"]
    no_qt = [q_r["cells"]["rate10_pct"], q_p["cells"]["rate10_pct"], q_a["cells"]["rate10_pct"]]
    with_qt = [q_r["cells"]["rate11_pct"], q_p["cells"]["rate11_pct"], q_a["cells"]["rate11_pct"]]
    x_q = np.arange(len(drugs_q))
    bw = 0.34
    axB.bar(x_q - 0.19, no_qt, width=bw, color="#7FA8C9", edgecolor="#222222", lw=0.6, label="No QT co-medication")
    axB.bar(x_q + 0.19, with_qt, width=bw, color=C_CRIMSON, edgecolor="#222222", lw=0.6, label="+ Known-risk QT co-med")

    for xi, (v0, v1) in enumerate(zip(no_qt, with_qt)):
        axB.text(xi - 0.21, v0 + 0.35, f"{v0:.2f}%", ha="center", va="bottom", fontsize=6.1, color=C_NAVY)
        axB.text(xi + 0.21, v1 + 0.35, f"{v1:.2f}%", ha="center", va="bottom", fontsize=6.15,
                 fontweight="bold" if xi == 0 else "normal", color=C_CRIMSON if xi == 0 else "#333333")

    # Generous vertical gap above 12.11% bar label
    qi = q_r["multivariable_interaction"]
    axB.text(0.40, 14.3,
             f"\u03a9 = {q_r['omega']:.2f} (lower 95% {q_r['omega025']:.2f})\n"
             f"Interaction aOR {qi['aror']:.2f}\n"
             f"({qi['ci_lo']:.2f}\u2013{qi['ci_hi']:.2f})",
             ha="center", va="bottom", fontsize=6.1, color="#111111",
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF5F5", edgecolor=C_CRIMSON, lw=0.72))
    axB.text(1.0, 3.3, fmt_minus(f"\u03a9 = {q_p['omega']:.2f}\nNo excess"),
             ha="center", va="bottom", fontsize=6.1, color="#111111",
             bbox=dict(boxstyle="round,pad=0.26", facecolor="#F4F6F9", edgecolor=C_SLATE, lw=0.68))
    axB.text(2.0, 3.3, fmt_minus(f"\u03a9 = {q_a['omega']:.2f}\nNo excess"),
             ha="center", va="bottom", fontsize=6.1, color="#111111",
             bbox=dict(boxstyle="round,pad=0.26", facecolor="#F4F6F9", edgecolor=C_SLATE, lw=0.68))

    axB.set_xlim(-0.55, 2.55)
    axB.set_ylim(0, 22.0)
    axB.set_xticks(x_q)
    axB.set_xticklabels(drugs_q, fontsize=6.5)
    axB.set_ylabel("QT Prolongation / Arrhythmia Share (%)", fontsize=7.0)
    axB.set_title("Known-Risk QT Co-Medication & CDK4/6 Inhibitors", fontsize=7.1, fontweight="bold", color=C_NAVY, pad=9)
    axB.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.1)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    add_panel_label(axB, "B", x=-0.22, y=1.08)

    save_dual(fig, "Figure_3", is_main=True)


# ===========================================================================
# FIGURE 4: Stacked 2-Row Layout — 32-Spec Multiverse (A) + Recorded Duration (B)
# ===========================================================================
def make_figure_4():
    fig = plt.figure(figsize=(W_IN, 6.90))

    # --- Panel A: Two-axis split so log x-spine stops cleanly before summary text ---
    axA = fig.add_axes([0.285, 0.575, 0.435, 0.365])
    axA_txt = fig.add_axes([0.728, 0.575, 0.255, 0.365])
    axA_txt.axis("off")

    mv = M["multiverse_32spec"]
    order_mv = [
        ("Inavolisib__Hyperglycemia_DKA", "Inavolisib: Hyperglycaemia / DKA", C_CRIMSON),
        ("Alpelisib__Hyperglycemia_DKA", "Alpelisib: Hyperglycaemia / DKA", C_CRIMSON),
        ("Capivasertib__Hyperglycemia_DKA", "Capivasertib: Hyperglycaemia / DKA", C_CRIMSON),
        ("Alpelisib__SCAR_Severe_Skin", "Alpelisib: Rash / Cutaneous", C_CRIMSON),
        ("Ribociclib__QT_Arrhythmia", "Ribociclib: QT / Arrhythmia", C_BLUE),
        ("Elacestrant__Dyslipidemia", "Elacestrant: Dyslipidaemia", C_TEAL),
        ("Ribociclib__Hepatotoxicity", "Ribociclib: Hepatotoxicity", C_BLUE),
        ("Abemaciclib__ILD_Pneumonitis", "Abemaciclib: ILD / Pneumonitis", C_BLUE),
        ("Abemaciclib__VTE_PE", "Abemaciclib: VTE / PE", C_BLUE),
    ]
    ym = np.arange(len(order_mv))[::-1]
    axA.axvline(1.0, color="#666666", ls="--", lw=0.8)

    rng = np.random.default_rng(42)
    for idx, (k, lab, col) in enumerate(order_mv):
        rec = mv[k]
        y = ym[idx]
        vals = [s["aror"] for s in rec["specs"] if s.get("estimable")]
        sigs = [s["sig_pos"] for s in rec["specs"] if s.get("estimable")]
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        for v, sg, jj in zip(vals, sigs, jit):
            axA.scatter(v, y + jj, s=13, color=col if sg else "#AAAAAA", alpha=0.58 if sg else 0.48, edgecolors="none", zorder=2)
        axA.plot([rec["iqr_lo"], rec["iqr_hi"]], [y, y], color="#111111", lw=2.1, zorder=3)
        axA.scatter([rec["median_aror"]], [y], s=28, marker="D", color="#111111", zorder=4)
        d_nm, ax_nm = k.split("__")
        p_rec = M["primary_vs_endocrine"][d_nm][ax_nm]
        e_tag = "\u221aOR" if p_rec["e_scale"] == "sqrt_OR" else "OR"
        axA_txt.text(0.0, y, f"{rec['n_sig_positive']}/{rec['n_estimable']} | Med {rec['median_aror']:.2f} | E = {p_rec['e_point']:.1f} ({e_tag})",
                     va="center", ha="left", fontsize=6.1, color="#111111", fontweight="bold" if rec["n_sig_positive"] == 32 else "normal")

    axA.set_xscale("log")
    axA.set_xlim(0.75, 420.0)
    axA.set_ylim(-0.65, len(order_mv) - 0.35)
    axA_txt.set_xlim(0, 1)
    axA_txt.set_ylim(-0.65, len(order_mv) - 0.35)
    axA.set_xticks([1, 2, 5, 10, 25, 50, 100, 300])
    axA.set_xticklabels(["1", "2", "5", "10", "25", "50", "100", "300"], fontsize=6.35)
    axA.xaxis.set_minor_formatter(NullFormatter())
    axA.set_yticks(ym)
    axA.set_yticklabels([x[1] for x in order_mv], fontsize=6.3)
    axA.set_xlabel("Adjusted ROR across 32 specifications (log scale; diamond = median, bar = IQR)", fontsize=6.85)
    fig.text(0.625, 0.962, "Multiverse Stability Across 32 Specifications and VanderWeele E-Values",
             ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_NAVY)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    fig.text(0.02, 0.968, "A", fontsize=9.5, fontweight="bold", color="#111111", va="top", ha="left")

    # --- Panel B: Recorded Treatment Duration Among Event-Containing Reports ---
    axB = fig.add_axes([0.285, 0.078, 0.695, 0.405])
    wt = M["weibull_ttd"]["primary_ttd"]
    order_w = [
        ("Capivasertib__Hyperglycemia_DKA", "Capivasertib: Hyperglycaemia / DKA", C_CRIMSON),
        ("Capivasertib__SCAR_Severe_Skin", "Capivasertib: Rash / Cutaneous", C_CRIMSON),
        ("Inavolisib__Hyperglycemia_DKA", "Inavolisib: Hyperglycaemia / DKA", C_CRIMSON),
        ("Alpelisib__SCAR_Severe_Skin", "Alpelisib: Rash / Cutaneous", C_CRIMSON),
        ("Alpelisib__Hyperglycemia_DKA", "Alpelisib: Hyperglycaemia / DKA", C_CRIMSON),
        ("Abemaciclib__Colitis_Diarrhea", "Abemaciclib: Colitis / Diarrhoea", C_BLUE),
        ("Palbociclib__Neutropenia_Febrile", "Palbociclib: Neutropenia", C_BLUE),
        ("Ribociclib__QT_Arrhythmia", "Ribociclib: QT / Arrhythmia", C_BLUE),
        ("Ribociclib__Hepatotoxicity", "Ribociclib: Hepatotoxicity", C_BLUE),
        ("Palbociclib__VTE_PE", "Palbociclib: VTE / PE", C_BLUE),
        ("Abemaciclib__VTE_PE", "Abemaciclib: VTE / PE", C_BLUE),
        ("Palbociclib__ILD_Pneumonitis", "Palbociclib: ILD / Pneumonitis", C_BLUE),
        ("Abemaciclib__ILD_Pneumonitis", "Abemaciclib: ILD / Pneumonitis", C_BLUE),
    ]
    yw = np.arange(len(order_w))[::-1]

    axB.axvspan(0, 28, color="#FDECEC", alpha=0.60, zorder=0)
    axB.axvspan(28, 90, color="#EEF5FC", alpha=0.60, zorder=0)
    axB.axvspan(90, 270, color="#EEF7F2", alpha=0.60, zorder=0)
    axB.text(14, len(order_w) - 0.12, "1\u201328 d", ha="center", va="bottom", fontsize=6.1, color=C_CRIMSON, fontweight="bold")
    axB.text(59, len(order_w) - 0.12, "29\u201390 d", ha="center", va="bottom", fontsize=6.1, color=C_BLUE, fontweight="bold")
    axB.text(180, len(order_w) - 0.12, "91\u2013270 d", ha="center", va="bottom", fontsize=6.1, color=C_TEAL, fontweight="bold")

    for idx, (k, lab, col) in enumerate(order_w):
        w = wt[k]
        y = yw[idx]
        axB.plot([w["iqr_lo"], w["iqr_hi"]], [y, y], color=col, lw=2.3, solid_capstyle="round", zorder=2)
        axB.scatter([w["median_days"]], [y], s=28, color="white", edgecolors=col, linewidths=1.35, zorder=3)
        n_ev = w.get("n_event_reports", w["n"])
        axB.text(w["iqr_hi"] + 5.0, y,
                 f"{w['median_days']:g} d | \u03b2 = {w['beta']:.2f} | {w['n']}/{n_ev}",
                 va="center", ha="left", fontsize=6.1, color="#111111")

    axB.set_xlim(0, 495)
    axB.set_ylim(-0.7, len(order_w) + 0.55)
    axB.set_xticks([0, 30, 60, 90, 120, 180, 240, 300])
    axB.spines["bottom"].set_bounds(0, 300)
    axB.set_yticks(yw)
    axB.set_yticklabels([x[1] for x in order_w], fontsize=6.25)
    axB.set_xlabel("Recorded treatment duration among event-containing reports (days; uncensored)", fontsize=6.9, x=0.36)
    axB.set_title("Recorded Treatment Duration Among Event-Containing Reports (Median, IQR, and Capture Fraction)",
                  fontsize=7.4, fontweight="bold", color=C_NAVY, pad=7)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    fig.text(0.02, 0.502, "B", fontsize=9.5, fontweight="bold", color="#111111", va="top", ha="left")

    save_dual(fig, "Figure_4", is_main=True)


# ===========================================================================
# FIGURE 5: 13-RCT External Calibration (A) + 4-Region Replication (B)
# ===========================================================================
def make_figure_5():
    fig = plt.figure(figsize=(W_IN, 5.00))

    # --- Panel A ---
    axA = fig.add_axes([0.088, 0.125, 0.375, 0.690])
    ext = M["external_rct_uspi"]
    pts = ext["calibration_points_42"]
    uspi_m = ext["uspi_label_matrix"]

    for p in pts:
        d = p["drug"]
        ax_nm = p["axis"]
        cls = M["table1_baseline"][d]["drug_class"]
        col = CLASS_COLORS[cls]
        has_u = uspi_m[d]["warnings_flags"].get(ax_nm, False)
        x = p["rct_sae_pct"]
        y = math.log2(max(p["faers_aror"] or 0.12, 0.12))
        mk = "D" if has_u else "o"
        axA.scatter(x, y, s=30 if has_u else 20, marker=mk, color=col, alpha=0.88 if has_u else 0.55,
                    edgecolors="#111111" if has_u else "none", linewidths=0.55, zorder=3)

    axA.axhline(0.0, color="#666666", ls="--", lw=0.8)

    # Non-crossing data-coordinate label placements
    label_coords = {
        ("Inavolisib", "Hyperglycemia_DKA"): (1.65, 5.95, "Inavolisib: hyperglyc.", "left"),
        ("Alpelisib", "Hyperglycemia_DKA"): (12.85, 4.52, "Alpelisib: hyperglyc.", "right"),
        ("Capivasertib", "Hyperglycemia_DKA"): (1.85, 4.30, "Capivasertib: hyperglyc.", "left"),
        ("Capivasertib", "SCAR_Severe_Skin"): (2.95, 3.45, "Capi: rash/skin", "left"),
        ("Alpelisib", "SCAR_Severe_Skin"): (3.25, 2.75, "Alpel: rash/skin", "left"),
        ("Ribociclib", "QT_Arrhythmia"): (2.15, 2.15, "Ribo: QT", "left"),
        ("Ribociclib", "Hepatotoxicity"): (3.00, 1.50, "Ribo: liver", "left"),
        ("Abemaciclib", "Hepatotoxicity"): (3.45, 0.92, "Abema: liver", "left"),
        ("Abemaciclib", "VTE_PE"): (2.95, 0.28, "Abema: VTE", "left"),
        ("Abemaciclib", "ILD_Pneumonitis"): (2.30, -0.58, "Abema: ILD", "left"),
    }
    for p in pts:
        key = (p["drug"], p["axis"])
        if key in label_coords:
            tx, ty, lbl, ha = label_coords[key]
            x = p["rct_sae_pct"] or 0
            y = math.log2(max(p["faers_aror"] or 0.12, 0.12))
            axA.annotate(lbl, xy=(x, y), xytext=(tx, ty), textcoords="data",
                         fontsize=6.1, color="#111111", ha=ha, va="center",
                         arrowprops=dict(arrowstyle="-", color="#999999", lw=0.55))

    sp = ext["spearman_faers_aror_vs_rct_sae"]
    uc = ext["uspi_concordance_42"]
    n_ctrl_trials = ext["n_controlled_rcts"]
    perm_p = sp["drug_block_permutation_p"]
    stat_txt = (
        f"{n_ctrl_trials} controlled phase III RCTs\n"
        f"(N = {ext['total_rct_all_at_risk']:,})\n"
        f"Spearman \u03c1 = {sp['rho']:.3f} (P = {fmt_p_uni(sp['p'])})\n"
        f"Drug-block permutation P = {perm_p:.4f}\n"
        f"USPI concordance {uc['accuracy_pct']:.1f}%\n"
        f"Specificity {uc['specificity_pct']:.1f}%"
    )
    axA.text(0.97, 0.03, stat_txt, transform=axA.transAxes, ha="right", va="bottom", fontsize=6.1,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#F7F9FC", edgecolor=C_NAVY, lw=0.7))

    leg_a = [
        plt.Line2D([0], [0], marker="D", color="w", mfc=C_BLUE, mec="#111111", ms=4.8, label="CDK4/6i (USPI)"),
        plt.Line2D([0], [0], marker="D", color="w", mfc=C_CRIMSON, mec="#111111", ms=4.8, label="PI3K/AKT (USPI)"),
        plt.Line2D([0], [0], marker="o", color="w", mfc=C_TEAL, ms=4.8, label="SERD / unwarned"),
    ]
    axA.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=6.1, columnspacing=0.8, handletextpad=0.3)
    xs = [p["rct_sae_pct"] or 0 for p in pts]
    axA.set_xlim(-0.4, max(8.0, max(xs) * 1.35))
    axA.set_ylim(-3.4, 6.45)
    axA.set_xlabel("Pooled Pivotal Phase III RCT SAE Incidence (%)", fontsize=6.95)
    axA.set_ylabel("FAERS Adjusted ROR (log2 scale)", fontsize=6.95)
    axA.set_title("External Concordance vs Controlled Phase III Trials", fontsize=7.4, fontweight="bold", color=C_NAVY, pad=30)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    fig.text(0.018, 0.945, "A", fontsize=9.5, fontweight="bold", color="#111111", va="top", ha="left")

    # --- Panel B: Two-axis split so log x-axis stops cleanly at 100 before summary text ---
    axB = fig.add_axes([0.600, 0.125, 0.245, 0.690])
    axB_txt = fig.add_axes([0.852, 0.125, 0.138, 0.690])
    axB_txt.axis("off")

    intl = M["international_4region"]
    meta = intl["meta_4region"]
    order_r = [
        ("Alpelisib__Hyperglycemia_DKA", "Alpelisib:\nHyperglyc./DKA"),
        ("Capivasertib__Hyperglycemia_DKA", "Capivasertib:\nHyperglyc./DKA"),
        ("Palbociclib__Neutropenia_Febrile", "Palbociclib:\nNeutropenia"),
        ("Alpelisib__SCAR_Severe_Skin", "Alpelisib:\nRash / Cutaneous"),
        ("Ribociclib__QT_Arrhythmia", "Ribociclib:\nQT / Arrhyth."),
        ("Ribociclib__Hepatotoxicity", "Ribociclib:\nHepatotox."),
        ("Abemaciclib__ILD_Pneumonitis", "Abemaciclib:\nILD / Pneum."),
        ("Abemaciclib__VTE_PE", "Abemaciclib:\nVTE / PE"),
    ]
    yr = np.arange(len(order_r))[::-1]
    axB.axvline(1.0, color="#666666", ls="--", lw=0.8)

    reg_style = {
        "US": ("o", "#1B365D", 0.20),
        "EU_UK": ("s", "#0072B2", 0.07),
        "CA": ("^", "#009E73", -0.07),
        "JP": ("v", "#D55E00", -0.20),
    }
    for idx, (k, lab) in enumerate(order_r):
        y = yr[idx]
        rec = meta[k]
        for rkey, (mk, rcol, dy) in reg_style.items():
            rv = rec["by_region"].get(rkey, {})
            if rv.get("aror") is not None:
                axB.scatter([rv["aror"]], [y + dy], s=15, marker=mk, color=rcol, alpha=0.82, zorder=2)
        p = rec["random_effects_pooled"]
        axB.errorbar(p["or"], y, xerr=[[p["or"] - p["ci_lo"]], [p["ci_hi"] - p["or"]]],
                     fmt="D", color="#111111", markersize=4.5, elinewidth=1.2, capsize=2.0, zorder=4)
        axB_txt.text(0.0, y, f"{p['or']:.2f} (I\u00b2={p['I2_pct']:.0f}%)",
                     va="center", ha="left", fontsize=6.1, color="#111111", fontweight="bold")

    axB.set_xscale("log")
    axB.set_xlim(0.75, 115.0)
    axB.set_ylim(-0.65, len(order_r) - 0.35)
    axB_txt.set_xlim(0, 1)
    axB_txt.set_ylim(-0.65, len(order_r) - 0.35)
    axB.set_xticks([1, 2, 5, 10, 25, 50, 100])
    axB.set_xticklabels(["1", "2", "5", "10", "25", "50", "100"], fontsize=6.25)
    axB.xaxis.set_minor_formatter(NullFormatter())
    axB.set_yticks(yr)
    axB.set_yticklabels([x[1] for x in order_r], fontsize=6.2)
    axB.set_xlabel("Multi-Region Pooled aROR (log scale)", fontsize=6.95)
    fig.text(0.785, 0.935, "Geographic Replication (FAERS Regions)",
             ha="center", va="top", fontsize=7.5, fontweight="bold", color=C_NAVY)

    leg_b = [
        plt.Line2D([0], [0], marker="o", color="w", mfc="#1B365D", ms=4.5, label="US"),
        plt.Line2D([0], [0], marker="s", color="w", mfc="#0072B2", ms=4.5, label="EU/UK"),
        plt.Line2D([0], [0], marker="^", color="w", mfc="#009E73", ms=4.5, label="CA"),
        plt.Line2D([0], [0], marker="v", color="w", mfc="#D55E00", ms=4.5, label="JP"),
        plt.Line2D([0], [0], marker="D", color="w", mfc="#111111", mec="#111111", ms=4.4, label="Pooled RE"),
    ]
    axB.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.68, 1.01), ncol=3, frameon=False, fontsize=6.1, columnspacing=1.2, handletextpad=0.32, handlelength=1.0)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    fig.text(0.495, 0.945, "B", fontsize=9.5, fontweight="bold", color="#111111", va="top", ha="left")

    save_dual(fig, "Figure_5", is_main=True)


# ===========================================================================
# SUPPLEMENTARY FIGURE S1: Negative Controls (A) + 6-Axis Scorecard (B)
# ===========================================================================
def make_figure_s1():
    fig = plt.figure(figsize=(W_IN, 4.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.12], left=0.115, right=0.975, top=0.88, bottom=0.135, wspace=0.49)

    # --- Panel A ---
    axA = fig.add_subplot(gs[0, 0])
    en = M["empirical_null_30pt"]
    drugs_e = ["Palbociclib", "Ribociclib", "Abemaciclib", "Alpelisib", "Capivasertib", "Inavolisib", "Elacestrant"]
    ye = np.arange(len(drugs_e))[::-1]
    axA.axvline(0.0, color="#666666", ls="--", lw=0.8)

    for idx, dk in enumerate(drugs_e):
        v = en[dk]
        y = ye[idx]
        col = CLASS_COLORS[M["table1_baseline"][dk]["drug_class"]]
        logs = [item["log_or"] for item in v["nc_items"]]
        if logs:
            axA.scatter(logs, [y] * len(logs), s=18, color=col, alpha=0.75, zorder=3, edgecolors="#111111", linewidths=0.3)
        axA.text(1.15, y, f"k = {v['n_informative_nc']}", va="center", ha="left", fontsize=6.1, color="#222222")

    axA.set_xlim(-2.4, 2.6)
    axA.set_xticks([-2, -1, 0, 1])
    axA.set_yticks(ye)
    axA.set_yticklabels(drugs_e, fontsize=6.45)
    axA.set_xlabel("Negative-control log adjusted ROR", fontsize=6.9)
    axA.set_title("Negative Controls (Insufficient for Calibration)", fontsize=7.1, fontweight="bold", color=C_NAVY, pad=9)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    add_panel_label(axA, "A", x=-0.27, y=1.08)

    # --- Panel B ---
    axB = fig.add_subplot(gs[0, 1])
    sc = M["deconfounding_6axis"]
    pairs_s = [
        ("Ribociclib__QT_Arrhythmia", "Ribo: QT"),
        ("Ribociclib__Hepatotoxicity", "Ribo: Hepato."),
        ("Abemaciclib__ILD_Pneumonitis", "Abema: ILD"),
        ("Abemaciclib__VTE_PE", "Abema: VTE"),
        ("Alpelisib__Hyperglycemia_DKA", "Alpel: Hyperg."),
        ("Alpelisib__SCAR_Severe_Skin", "Alpel: Rash/Skin"),
        ("Capivasertib__Hyperglycemia_DKA", "Capi: Hyperg."),
        ("Inavolisib__Hyperglycemia_DKA", "Inavo: Hyperg."),
        ("Elacestrant__Dyslipidemia", "Elac: Dyslip."),
    ]
    ax_cols = [
        ("axis1_explicit_breast", "Explicit\nBreast"),
        ("axis2_weber_24m", "Weber\n0\u201324m"),
        ("axis3_ps_et_adjusted", "PS +\nET Adj."),
        ("axis4_hcp_only", "HCP\nOnly"),
        ("axis5_older_ge65", "Age\n\u226565 yr"),
        ("axis6_demasked", "De-\nmasked"),
    ]
    mat_s = np.zeros((len(pairs_s), len(ax_cols)))
    for i, (pk, _) in enumerate(pairs_s):
        for j, (ak, _) in enumerate(ax_cols):
            val = sc[pk][ak]["aror"] if sc[pk][ak] else 1.0
            mat_s[i, j] = np.clip(math.log2(max(val, 0.5)), 0.0, 6.2)

    axB.imshow(mat_s, cmap="YlOrRd", vmin=0.0, vmax=6.2, aspect="auto")
    axB.set_xticks(range(len(ax_cols)))
    axB.set_xticklabels([x[1] for x in ax_cols], fontsize=6.25)
    axB.set_yticks(range(len(pairs_s)))
    axB.set_yticklabels([x[1] for x in pairs_s], fontsize=6.35)
    matrix_rules(axB, len(pairs_s), len(ax_cols))
    for spn in axB.spines.values():
        spn.set_visible(True)
        spn.set_color("#000000")

    for i, (pk, _) in enumerate(pairs_s):
        for j, (ak, _) in enumerate(ax_cols):
            val = sc[pk][ak]["aror"] if sc[pk][ak] else None
            txt = f"{val:.2f}" if val is not None else "NE"
            tc = "white" if mat_s[i, j] > 3.5 else "#111111"
            axB.text(j, i, txt, ha="center", va="center", fontsize=6.15, color=tc, fontweight="bold")

    axB.set_title("6-Axis De-Confounding Scorecard (aROR)", fontsize=7.4, fontweight="bold", color=C_NAVY, pad=9)
    add_panel_label(axB, "B", x=-0.30, y=1.08)

    save_dual(fig, "Figure_S1", is_main=False)


# ===========================================================================
# SUPPLEMENTARY FIGURE S2: Adjuvant Era Shift (A) + Fatality Predictors (B)
# ===========================================================================
def make_figure_s2():
    fig = plt.figure(figsize=(W_IN, 4.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.06], left=0.145, right=0.97, top=0.805, bottom=0.13, wspace=0.40)

    # --- Panel A ---
    axA = fig.add_subplot(gs[0, 0])
    adj = M["adjuvant_era_shift"]
    axes_sh = [
        ("Hepatotoxicity", "Hepatotoxicity"),
        ("VTE_PE", "VTE / PE"),
        ("Colitis_Diarrhea", "Colitis / Diarrhoea"),
        ("QT_Arrhythmia", "QT / Arrhythmia"),
        ("ILD_Pneumonitis", "ILD / Pneumonitis"),
    ]
    ys = np.arange(len(axes_sh))[::-1]
    axA.axvline(1.0, color="#666666", ls="--", lw=0.8)

    for idx, (ak, lab) in enumerate(axes_sh):
        y = ys[idx]
        ab = adj["monarchE_Oct2021"]["axes"][ak]
        rb = adj["NATALEE_Sep2024"]["axes"][ak]
        axA.errorbar(ab["post_vs_pre_ror"], y + 0.14,
                     xerr=[[ab["post_vs_pre_ror"] - ab["ror_lo"]], [ab["ror_hi"] - ab["post_vs_pre_ror"]]],
                     fmt="s", color=C_BLUE, markersize=4.5, elinewidth=1.1, capsize=2.0,
                     label="Abemaciclib: Post- vs Pre-monarchE (Oct 2021)" if idx == 0 else None)
        axA.errorbar(rb["post_vs_pre_ror"], y - 0.14,
                     xerr=[[rb["post_vs_pre_ror"] - rb["ror_lo"]], [rb["ror_hi"] - rb["post_vs_pre_ror"]]],
                     fmt="o", color=C_CRIMSON, markersize=4.5, elinewidth=1.1, capsize=2.0,
                     label="Ribociclib: Post- vs Pre-NATALEE (Sep 2024)" if idx == 0 else None)
        axA.text(ab["ror_hi"] + 0.06, y + 0.14, f"{ab['post_vs_pre_ror']:.2f}", va="center", ha="left", fontsize=6.15, color=C_BLUE,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.92))
        if rb["ror_hi"] < 1.0:
            axA.text(rb["ror_lo"] - 0.05, y - 0.14, f"{rb['post_vs_pre_ror']:.2f}", va="center", ha="right", fontsize=6.15, color=C_CRIMSON)
        else:
            axA.text(rb["ror_hi"] + 0.06, y - 0.14, f"{rb['post_vs_pre_ror']:.2f}", va="center", ha="left", fontsize=6.15, color=C_CRIMSON,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.92))

    axA.set_xlim(0.45, 3.45)
    axA.set_yticks(ys)
    axA.set_yticklabels([x[1] for x in axes_sh], fontsize=6.5)
    axA.set_xlabel("Post- vs Pre-Adjuvant Approval ROR (95% CI)", fontsize=7.0)
    axA.set_title("Adjuvant-Era Toxicity Reporting Shift", fontsize=7.6, fontweight="bold", color=C_NAVY, pad=30)
    axA.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=1, frameon=False, fontsize=6.1, labelspacing=0.25)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    add_panel_label(axA, "A", x=-0.35, y=1.19)

    # --- Panel B ---
    axB = fig.add_subplot(gs[0, 1])
    fp = M["international_4region"]["global_fatality_predictors"]["nonprog_death"]
    preds = [
        ("Male", "Male Sex (vs Female)"),
        ("age_>=75", "Age \u226575 yr (vs 50\u201364)"),
        ("ILD_Pneumonitis", "ILD / Pneumonitis"),
        ("age_65-74", "Age 65\u201374 yr (vs 50\u201364)"),
        ("QT_Arrhythmia", "QT / Arrhythmia"),
        ("DKA_Strict", "Narrow DKA / Ketosis"),
        ("Hepatotoxicity", "Hepatotoxicity"),
        ("VTE_PE", "VTE / PE"),
        ("reg_JP", "Japan (vs United States)"),
    ]
    yp = np.arange(len(preds))[::-1]
    axB.axvline(1.0, color="#666666", ls="--", lw=0.8)

    for idx, (pk, lab) in enumerate(preds):
        y = yp[idx]
        r = fp[pk]
        col = C_CRIMSON if (r["ci_lo"] > 1.0) else (C_TEAL if r["ci_hi"] < 1.0 else C_SLATE)
        axB.errorbar(r["aror"], y, xerr=[[r["aror"] - r["ci_lo"]], [r["ci_hi"] - r["aror"]]],
                     fmt="o", color=col, markersize=4.6, elinewidth=1.2, capsize=2.0)
        axB.text(r["ci_hi"] * 1.07, y, f"{r['aror']:.2f} ({r['ci_lo']:.2f}\u2013{r['ci_hi']:.2f})",
                 va="center", ha="left", fontsize=6.15, color=col, fontweight="bold" if r["ci_lo"] > 1.0 else "normal",
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88))

    axB.set_xscale("log")
    axB.set_xlim(0.28, 5.8)
    axB.set_xticks([0.3, 0.5, 1.0, 1.5, 2.0, 3.0])
    axB.set_xticklabels(["0.3", "0.5", "1.0", "1.5", "2.0", "3.0"], fontsize=6.4)
    axB.set_yticks(yp)
    axB.set_yticklabels([x[1] for x in preds], fontsize=6.35)
    axB.set_xlabel("Adjusted OR for Non-Progression Death (95% CI)", fontsize=6.9)
    axB.set_title(f"Fatality Predictors (HCP Serious, n = {M['international_4region']['n_hcp_serious_7drugs']:,})",
                  fontsize=7.4, fontweight="bold", color=C_NAVY, pad=30)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    add_panel_label(axB, "B", x=-0.39, y=1.19)

    save_dual(fig, "Figure_S2", is_main=False)


def main():
    print("Rendering all 7 publication-grade vector PDFs (170.0 mm) + 300-DPI PNG previews...", flush=True)
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_4()
    make_figure_5()
    make_figure_s1()
    make_figure_s2()
    print("[ALL 7 FIGURES RENDERED]", flush=True)


if __name__ == "__main__":
    main()
