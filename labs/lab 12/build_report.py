#!/usr/bin/env python3
"""
Standalone report builder for CS-316L ANN & Deep Learning Lab 12 (Inception V1).

Rebuilds the 300-dpi figures from saved CSV/JSON results, cross-checks all derived
metrics with assertions, and compiles Muhammad_Arsalan_24PWAI0015_ANN_Lab_12.pdf.

Usage:
    python build_report.py
"""

from __future__ import annotations

import csv
import html
import json
import keyword
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.graphics.shapes import Drawing, Line, Rect

# ---------------------------------------------------------------------------
# Paths & Metadata
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "lab12_inception_v1_results"
CSV_PATH = RESULTS_DIR / "inception_results.csv"
META_PATH = RESULTS_DIR / "run_metadata.json"
NB_PATH = BASE_DIR / "Lab_12_InceptionV1.ipynb"
PDF_PATH = BASE_DIR / "Muhammad_Arsalan_24PWAI0015_ANN_Lab_12.pdf"

LOGO_CANDIDATES = [
    Path(r"D:\5th sem\data mining\labs\labs_8_to_15_assets\uet_logo_color.png"),
    BASE_DIR / "uet_logo_color.png",
]
LOGO_PATH = next((p for p in LOGO_CANDIDATES if p.exists()), None)
if LOGO_PATH is None:
    raise FileNotFoundError("Full-color UET Peshawar logo not found.")

LAB_NUMBER = 12
LAB_TITLE = "Inception V1 (GoogLeNet): The Inception Module and 1\u00d71 Reduction"
SHORT_TITLE = "Inception V1 (GoogLeNet)"
COURSE_NAME = "CS-316L Artificial Neural Networks & Deep Learning Lab"
SEMESTER = "Fall 2026"
STUDENT_NAME = "Muhammad Arsalan"
REG_NO = "24PWAI0015"
SECTION = "AI"
INSTRUCTOR = "Lecturer Hasib Shamshad"
REPORT_DATE = "December 20, 2026"
DEGREE = "Bachelor of Science in Artificial Intelligence"
COLAB_URL = (
    "https://colab.research.google.com/github/24pwai0015-max/"
    "ann-and-deep-learning/blob/main/labs/lab%2012/Lab_12_InceptionV1.ipynb"
)

# ---------------------------------------------------------------------------
# Global Color System (fixed across every figure and table)
# ---------------------------------------------------------------------------
NAVY_HEX = "#1B2A4A"
TEAL_HEX = "#0E7C86"
RED_HEX = "#D62728"
BLUE_HEX = "#1F77B4"
GREEN_HEX = "#2CA02C"

NAVY = colors.HexColor(NAVY_HEX)
TEAL = colors.HexColor(TEAL_HEX)
ICE_ROW = colors.HexColor("#F4F7FA")
CALLOUT_BG = colors.HexColor("#F0F8F9")
CODE_BG = colors.HexColor("#F7F8FA")
OUTPUT_BG = colors.HexColor("#F2F5F8")
RULE_GRAY = colors.HexColor("#C8D3DF")
CHARCOAL = colors.HexColor("#1D2430")
MUTED = colors.HexColor("#4B5565")

RUN_STYLE = {
    "PlainCNN":       {"color": RED_HEX,   "marker": "s", "ls": "--", "short": "PlainCNN"},
    "NaiveInception": {"color": BLUE_HEX,  "marker": "^", "ls": "-.", "short": "Naive\nInception"},
    "InceptionV1":    {"color": GREEN_HEX, "marker": "o", "ls": "-",  "short": "Inception\nV1"},
}

# ---------------------------------------------------------------------------
# Embedded TrueType Fonts (Serif + Monospace)
# ---------------------------------------------------------------------------
FONTS_DIR = Path(r"C:\Windows\Fonts")
pdfmetrics.registerFont(TTFont("ReportSerif", str(FONTS_DIR / "times.ttf")))
pdfmetrics.registerFont(TTFont("ReportSerif-Bold", str(FONTS_DIR / "timesbd.ttf")))
pdfmetrics.registerFont(TTFont("ReportSerif-Italic", str(FONTS_DIR / "timesi.ttf")))
pdfmetrics.registerFont(TTFont("ReportSerif-BoldItalic", str(FONTS_DIR / "timesbi.ttf")))
pdfmetrics.registerFontFamily(
    "ReportSerif",
    normal="ReportSerif",
    bold="ReportSerif-Bold",
    italic="ReportSerif-Italic",
    boldItalic="ReportSerif-BoldItalic",
)

pdfmetrics.registerFont(TTFont("ReportMono", str(FONTS_DIR / "consola.ttf")))
pdfmetrics.registerFont(TTFont("ReportMono-Bold", str(FONTS_DIR / "consolab.ttf")))
pdfmetrics.registerFont(TTFont("ReportMono-Italic", str(FONTS_DIR / "consolai.ttf")))
pdfmetrics.registerFontFamily(
    "ReportMono",
    normal="ReportMono",
    bold="ReportMono-Bold",
    italic="ReportMono-Italic",
    boldItalic="ReportMono-Bold",
)


# ---------------------------------------------------------------------------
# Load & Cross-Check Real Results
# ---------------------------------------------------------------------------
def load_and_verify_data() -> tuple[list[dict], dict, dict]:
    with CSV_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))

    assert len(rows) == 3, f"Expected 3 model rows in CSV, got {len(rows)}"
    by_name = {r["model"]: r for r in rows}
    assert set(by_name.keys()) == {"PlainCNN", "NaiveInception", "InceptionV1"}

    # Verify numeric types & derived ratios
    plain = by_name["PlainCNN"]
    naive = by_name["NaiveInception"]
    v1 = by_name["InceptionV1"]

    p_plain, p_naive, p_v1 = int(plain["parameters"]), int(naive["parameters"]), int(v1["parameters"])
    m_plain, m_naive, m_v1 = int(plain["multiply_adds"]), int(naive["multiply_adds"]), int(v1["multiply_adds"])
    t_plain, t_naive, t_v1 = float(plain["train_seconds"]), float(naive["train_seconds"]), float(v1["train_seconds"])

    # Module 3a analytical invariants from Table 1 of Szegedy et al. (2015)
    m3a_n = meta["module_3a_demo"]["naive"]
    m3a_r = meta["module_3a_demo"]["reduced"]
    assert m3a_n["out_channels"] == 416 and m3a_r["out_channels"] == 256
    assert m3a_n["parameters"] == 387296 and m3a_r["parameters"] == 163696
    assert abs((m3a_n["parameters"] / m3a_r["parameters"]) - 2.3659) < 0.01
    assert abs((m3a_n["multiply_adds"] / m3a_r["multiply_adds"]) - 2.3699) < 0.01

    # Compact 4-module invariants
    assert p_v1 < p_plain < p_naive, "Expected InceptionV1 < PlainCNN < NaiveInception parameters"
    assert m_v1 < m_plain < m_naive, "Expected InceptionV1 < PlainCNN < NaiveInception MACs"
    assert abs((p_naive / p_v1) - 6.23) < 0.05
    assert abs((m_naive / m_v1) - 4.38) < 0.05
    assert abs((m_plain / m_v1) - 2.07) < 0.05

    # Verify validation history peaks agree with CSV best_val_accuracy
    for r in rows:
        name = r["model"]
        peak_hist = round(max(meta["val_accuracy_histories"][name]), 4)
        csv_val = round(float(r["best_val_accuracy"]), 4)
        assert abs(peak_hist - csv_val) < 1e-4, f"Mismatch in {name} best_val_accuracy: {peak_hist} vs {csv_val}"

    # Verify full GoogLeNet topology size
    assert meta["full_googlenet"]["num_modules"] == 9
    assert meta["full_googlenet"]["parameters"] == 6998552

    derived = {
        "by_name": by_name,
        "m3a_param_ratio": m3a_n["parameters"] / m3a_r["parameters"],
        "m3a_mac_ratio": m3a_n["multiply_adds"] / m3a_r["multiply_adds"],
        "m3a_ch_diff": m3a_n["out_channels"] - m3a_r["out_channels"],
        "v1_vs_naive_param_ratio": p_naive / p_v1,
        "v1_vs_plain_param_ratio": p_plain / p_v1,
        "v1_vs_naive_mac_ratio": m_naive / m_v1,
        "v1_vs_plain_mac_ratio": m_plain / m_v1,
        "v1_vs_plain_time_diff": t_v1 - t_plain,
        "v1_vs_naive_time_diff": t_naive - t_v1,
        "chance_pct": 100.0 / meta["config"]["num_classes"],
        "chance_loss": float(np.log(meta["config"]["num_classes"])),
        "steps_per_epoch": int(np.ceil(meta["config"]["train_n"] / meta["config"]["batch_size"])),
        "total_steps": int(np.ceil(meta["config"]["train_n"] / meta["config"]["batch_size"])) * meta["config"]["epochs"],
    }
    derived["bn_residual_bias_pct"] = (0.99 ** derived["total_steps"]) * 100.0
    assert derived["total_steps"] == 160
    assert 19.0 < derived["bn_residual_bias_pct"] < 21.0

    return rows, meta, {"nb": nb, **derived}


# ---------------------------------------------------------------------------
# Regenerate 300-dpi Publication-Quality Figures from Saved Results
# ---------------------------------------------------------------------------
def build_figures(rows: list[dict], meta: dict) -> tuple[Path, Path]:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Georgia", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.8,
    })

    # Figure 1: Validation vs Training Accuracy
    fig1_path = RESULTS_DIR / "validation_accuracy_curves.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.15))
    epochs_x = list(range(1, meta["config"]["epochs"] + 1))

    for name in ["PlainCNN", "NaiveInception", "InceptionV1"]:
        st = RUN_STYLE[name]
        val_pct = [v * 100.0 for v in meta["val_accuracy_histories"][name]]
        tr_pct = [v * 100.0 for v in meta["train_accuracy_histories"][name]]
        ax1.plot(epochs_x, val_pct, color=st["color"], marker=st["marker"], linestyle=st["ls"],
                 linewidth=1.9, markersize=6.0, label=name)
        ax2.plot(epochs_x, tr_pct, color=st["color"], marker=st["marker"], linestyle=st["ls"],
                 linewidth=1.9, markersize=6.0, label=name)

    ax1.axhline(10.0, color="#555555", linestyle=":", linewidth=1.1, label="Chance (10.0%)")
    ax1.annotate(
        "Near-chance collapse\n(BN moving-stats lag)",
        xy=(4, 9.3), xytext=(2.05, 16.2), fontsize=8.2, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
    )
    ax1.set_title("(a) Validation Accuracy (Inference Mode)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(epochs_x)
    ax1.set_ylim(0, 24)
    ax1.grid(alpha=0.28)

    ax2.axhline(10.0, color="#555555", linestyle=":", linewidth=1.1)
    ax2.set_title("(b) Training Accuracy (Batch Statistics)", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_xticks(epochs_x)
    ax2.set_ylim(0, 62)
    ax2.grid(alpha=0.28)

    h, lab = ax1.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=4, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)

    # Figure 2: Parameters vs Test Accuracy & MACs vs CPU Time
    fig2_path = RESULTS_DIR / "accuracy_vs_parameters.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.35))
    names = [r["model"] for r in rows]
    short_names = [RUN_STYLE[m]["short"] for m in names]
    bar_colors = [RUN_STYLE[m]["color"] for m in names]
    x_pos = np.arange(len(names))

    params_k = [int(r["parameters"]) / 1e3 for r in rows]
    accs_pct = [float(r["test_accuracy"]) * 100.0 for r in rows]
    macs_m = [int(r["multiply_adds"]) / 1e6 for r in rows]
    secs = [float(r["train_seconds"]) for r in rows]

    b1 = ax1.bar(x_pos, params_k, width=0.50, color=bar_colors, alpha=0.88, edgecolor=NAVY_HEX, linewidth=0.8)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(short_names)
    ax1.set_ylabel("Parameters (thousands)")
    ax1.set_ylim(0, 860)
    ax1.grid(axis="y", alpha=0.25)
    ax1.set_title("(a) Model Parameters vs. Test Accuracy", fontweight="bold")
    for bar, pk in zip(b1, params_k):
        ax1.text(bar.get_x() + bar.get_width() / 2, pk + 18, f"{pk:.0f}K",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1D2430")

    ax1_r = ax1.twinx()
    ax1_r.plot(x_pos, accs_pct, color=NAVY_HEX, marker="D", linewidth=1.8, markersize=5.8, label="Test Acc (%)")
    ax1_r.axhline(10.0, color="#666666", linestyle=":", linewidth=1.0, label="Chance (10.0%)")
    ax1_r.set_ylabel("Test Accuracy (%)", color=NAVY_HEX)
    ax1_r.tick_params(axis="y", labelcolor=NAVY_HEX)
    ax1_r.set_ylim(0, 20)
    for xi, ap in zip(x_pos, accs_pct):
        oy = -14 if xi == 1 else 7
        ax1_r.annotate(f"{ap:.1f}%", (xi, ap), textcoords="offset points", xytext=(0, oy),
                       ha="center", fontsize=8.3, color=NAVY_HEX, fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88))

    b2 = ax2.bar(x_pos, macs_m, width=0.50, color=bar_colors, alpha=0.88, edgecolor=NAVY_HEX, linewidth=0.8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_names)
    ax2.set_ylabel("Multiply-Adds per Image (M)")
    ax2.set_ylim(0, 108)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("(b) Compute Cost (MACs) vs. CPU Time", fontweight="bold")
    for idx, (bar, mv) in enumerate(zip(b2, macs_m)):
        if idx == 1:
            ax2.text(bar.get_x() + bar.get_width() / 2, mv - 8.5, f"{mv:.1f}M",
                     ha="center", va="top", fontsize=8.5, fontweight="bold", color="white")
        else:
            ax2.text(bar.get_x() + bar.get_width() / 2, mv + 2.5, f"{mv:.1f}M",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1D2430")

    ax2_r = ax2.twinx()
    ax2_r.plot(x_pos, secs, color=TEAL_HEX, marker="o", linestyle="--", linewidth=1.8, markersize=5.8, label="CPU Time (s)")
    ax2_r.set_ylabel("CPU Training Time (s)", color=TEAL_HEX)
    ax2_r.tick_params(axis="y", labelcolor=TEAL_HEX)
    ax2_r.set_ylim(0, 148)
    for xi, sc in zip(x_pos, secs):
        ax2_r.annotate(f"{sc:.1f}\u2009s", (xi, sc), textcoords="offset points", xytext=(0, 8),
                       ha="center", fontsize=8.3, color=TEAL_HEX, fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88))

    h1, l1 = ax1_r.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=3, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)

    return fig1_path, fig2_path


# ---------------------------------------------------------------------------
# Numbered Canvas: Identical Double Border + Running Header/Footer (Pages 2+)
# ---------------------------------------------------------------------------
class LabReportCanvas(pdf_canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int):
        w, h = A4
        page_num = self._pageNumber
        self.saveState()

        # Identical double-line border on EVERY page (outer 10 mm, inner 12.5 mm => 2.5 mm gap)
        outer = 10.0 * mm
        inner = 12.5 * mm
        self.setStrokeColor(NAVY)
        self.setLineWidth(1.2)
        self.rect(outer, outer, w - 2 * outer, h - 2 * outer)

        self.setStrokeColor(TEAL)
        self.setLineWidth(0.6)
        self.rect(inner, inner, w - 2 * inner, h - 2 * inner)

        # Running header & footer on pages 2+
        if page_num >= 2:
            left_x = 22.0 * mm
            right_x = w - 22.0 * mm

            # Header (top margin is 24 mm, inner border is 12.5 mm from top)
            hdr_y = h - 18.2 * mm
            self.setFont("ReportSerif-Italic", 8.5)
            self.setFillColor(MUTED)
            self.drawString(left_x, hdr_y, f"Lab {LAB_NUMBER} \u2013 {SHORT_TITLE}  |  {COURSE_NAME}")
            self.setStrokeColor(RULE_GRAY)
            self.setLineWidth(0.5)
            self.line(left_x, hdr_y - 2.0 * mm, right_x, hdr_y - 2.0 * mm)

            # Footer (bottom margin is 22 mm, inner border is 12.5 mm from bottom)
            ftr_rule_y = 19.2 * mm
            ftr_y = 15.6 * mm
            self.setStrokeColor(RULE_GRAY)
            self.setLineWidth(0.5)
            self.line(left_x, ftr_rule_y, right_x, ftr_rule_y)
            self.setFont("ReportSerif", 8.5)
            self.setFillColor(MUTED)
            self.drawString(left_x, ftr_y, f"{STUDENT_NAME} \u2013 {REG_NO}")
            self.drawRightString(right_x, ftr_y, f"Page {page_num} of {total_pages}")

        self.restoreState()


# ---------------------------------------------------------------------------
# Syntax Highlighter for Section 6 (Monospace 8 pt, Hard-Wrapped, Never Clipped)
# ---------------------------------------------------------------------------
PY_KEYWORDS = set(keyword.kwlist)
TOKEN_RE = re.compile(
    r'(?P<comment>#.*$)'
    r'|(?P<string>f?"(?:\\.|[^"\\])*"|f?\'(?:\\.|[^\'\\])*\')'
    r'|(?P<number>\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)'
    r'|(?P<ident>\b[A-Za-z_][A-Za-z0-9_]*\b)'
)


def _esc_mono(s: str) -> str:
    return html.escape(s).replace(" ", "&nbsp;")


def highlight_python_line(line: str) -> str:
    out = []
    pos = 0
    for m in TOKEN_RE.finditer(line):
        if m.start() > pos:
            out.append(_esc_mono(line[pos:m.start()]))
        tok = m.group(0)
        esc = _esc_mono(tok)
        kind = m.lastgroup
        if kind == "comment":
            out.append(f'<font color="#5B6B7C"><i>{esc}</i></font>')
        elif kind == "string":
            out.append(f'<font color="#0E7C86">{esc}</font>')
        elif kind == "number":
            out.append(f'<font color="#A63A14">{esc}</font>')
        elif kind == "ident" and tok in PY_KEYWORDS:
            out.append(f'<font color="#1B2A4A"><b>{esc}</b></font>')
        else:
            out.append(esc)
        pos = m.end()
    if pos < len(line):
        out.append(_esc_mono(line[pos:]))
    return "".join(out)


def wrap_code_lines(lines: list[str], width: int = 96) -> list[str]:
    wrapped = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            wrapped.append("")
            continue
        if len(line) <= width:
            wrapped.append(line)
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.lstrip(" ")
        is_comment = stripped.startswith("#")
        cont_indent = (" " * indent + "# ") if is_comment else (" " * min(indent + 4, 16))
        chunks = textwrap.wrap(
            line,
            width=width,
            subsequent_indent=cont_indent,
            break_long_words=True,
            break_on_hyphens=False,
            drop_whitespace=False,
        )
        wrapped.extend(chunks if chunks else [line])
    return wrapped


def make_chip(hex_color: str) -> Drawing:
    d = Drawing(8, 8)
    d.add(Rect(0, 1, 7, 7, fillColor=colors.HexColor(hex_color), strokeColor=NAVY, strokeWidth=0.4))
    return d


def make_signature_line(width_mm: float = 55.0) -> Drawing:
    w = width_mm * mm
    d = Drawing(w, 10)
    d.add(Line(0, 2, w, 2, strokeColor=CHARCOAL, strokeWidth=0.8))
    return d


# ---------------------------------------------------------------------------
# Build ReportLab PDF
# ---------------------------------------------------------------------------
def build_pdf(rows: list[dict], meta: dict, info: dict, fig1: Path, fig2: Path) -> None:
    text_w = A4[0] - 44.0 * mm  # 166 mm exact text width

    # Styles (Strict hierarchy: Title 20 > Section 14 > Subsection 11.5 > Body 10.5 left-aligned)
    st_inst_top = ParagraphStyle(
        "InstTop", fontName="ReportSerif-Bold", fontSize=13.0, leading=16.5,
        alignment=TA_CENTER, textColor=NAVY, spaceAfter=10,
    )
    st_tp_lab = ParagraphStyle(
        "TPLab", fontName="ReportSerif-Bold", fontSize=13.5, leading=17.0,
        alignment=TA_CENTER, textColor=TEAL, spaceAfter=5,
    )
    st_tp_title = ParagraphStyle(
        "TPTitle", fontName="ReportSerif-Bold", fontSize=20.0, leading=25.0,
        alignment=TA_CENTER, textColor=NAVY, spaceAfter=14,
    )
    st_dept = ParagraphStyle(
        "Dept", fontName="ReportSerif-Bold", fontSize=11.5, leading=15.0,
        alignment=TA_CENTER, textColor=TEAL, spaceBefore=6, spaceAfter=14,
    )
    st_tp_course = ParagraphStyle(
        "TPCourse", fontName="ReportSerif-Bold", fontSize=12.0, leading=16.0,
        alignment=TA_CENTER, textColor=NAVY, spaceAfter=2,
    )
    st_tp_sem = ParagraphStyle(
        "TPSem", fontName="ReportSerif-Bold", fontSize=11.5, leading=15.0,
        alignment=TA_CENTER, textColor=TEAL, spaceAfter=14,
    )
    st_tp_meta = ParagraphStyle(
        "TPMeta", fontName="ReportSerif", fontSize=11.0, leading=16.5,
        alignment=TA_CENTER, textColor=CHARCOAL,
    )
    st_pledge = ParagraphStyle(
        "Pledge", fontName="ReportSerif-Italic", fontSize=10.5, leading=15.0,
        alignment=TA_CENTER, textColor=CHARCOAL, leftIndent=18 * mm, rightIndent=18 * mm,
    )
    st_degree = ParagraphStyle(
        "Degree", fontName="ReportSerif-Bold", fontSize=13.5, leading=17.5,
        alignment=TA_CENTER, textColor=NAVY,
    )

    st_h1 = ParagraphStyle(
        "H1", fontName="ReportSerif-Bold", fontSize=14.0, leading=17.5,
        alignment=TA_LEFT, textColor=NAVY, spaceBefore=7, spaceAfter=2, keepWithNext=True,
    )
    st_h2 = ParagraphStyle(
        "H2", fontName="ReportSerif-Bold", fontSize=11.5, leading=14.5,
        alignment=TA_LEFT, textColor=NAVY, spaceBefore=5.5, spaceAfter=1.5, keepWithNext=True,
    )
    st_body = ParagraphStyle(
        "Body", fontName="ReportSerif", fontSize=10.5, leading=14.2,
        alignment=TA_LEFT, textColor=CHARCOAL, spaceAfter=4.0,
        allowWidows=0, allowOrphans=0,
    )
    st_bullet = ParagraphStyle(
        "Bullet", fontName="ReportSerif", fontSize=10.5, leading=14.0,
        alignment=TA_LEFT, textColor=CHARCOAL, leftIndent=14, firstLineIndent=-10, spaceAfter=3.0,
        allowWidows=0, allowOrphans=0,
    )
    st_footnote = ParagraphStyle(
        "Footnote", fontName="ReportSerif", fontSize=8.5, leading=11.5,
        alignment=TA_LEFT, textColor=MUTED, spaceAfter=6,
    )
    st_tbl_cap = ParagraphStyle(
        "TableCap", fontName="ReportSerif-Bold", fontSize=9.5, leading=12.5,
        alignment=TA_LEFT, textColor=NAVY, spaceBefore=6, spaceAfter=4, keepWithNext=True,
    )
    st_fig_cap = ParagraphStyle(
        "FigCap", fontName="ReportSerif-Italic", fontSize=9.0, leading=12.0,
        alignment=TA_CENTER, textColor=CHARCOAL, spaceBefore=4, spaceAfter=8,
    )
    st_takeaway_inline = ParagraphStyle(
        "TakeawayInline", fontName="ReportSerif-Italic", fontSize=9.8, leading=13.5,
        alignment=TA_LEFT, textColor=CHARCOAL, spaceBefore=5, spaceAfter=6,
    )
    st_callout_hdr = ParagraphStyle(
        "CalloutHdr", fontName="ReportSerif-Bold", fontSize=11.0, leading=14.5,
        alignment=TA_LEFT, textColor=TEAL, spaceAfter=3,
    )
    st_callout_body = ParagraphStyle(
        "CalloutBody", fontName="ReportSerif", fontSize=10.3, leading=14.2,
        alignment=TA_LEFT, textColor=CHARCOAL,
    )
    st_th_l = ParagraphStyle("THL", fontName="ReportSerif-Bold", fontSize=9.0, leading=11.2, alignment=TA_LEFT, textColor=colors.white)
    st_th_r = ParagraphStyle("THR", fontName="ReportSerif-Bold", fontSize=9.0, leading=11.2, alignment=TA_RIGHT, textColor=colors.white)
    st_td_l = ParagraphStyle("TDL", fontName="ReportSerif", fontSize=9.0, leading=11.2, alignment=TA_LEFT, textColor=CHARCOAL)
    st_td_lb = ParagraphStyle("TDLB", fontName="ReportSerif-Bold", fontSize=9.0, leading=11.2, alignment=TA_LEFT, textColor=NAVY)
    st_td_r = ParagraphStyle("TDR", fontName="ReportSerif", fontSize=9.0, leading=11.2, alignment=TA_RIGHT, textColor=CHARCOAL)
    st_td_rb = ParagraphStyle("TDRB", fontName="ReportSerif-Bold", fontSize=9.0, leading=11.2, alignment=TA_RIGHT, textColor=NAVY)

    st_code_hdr = ParagraphStyle(
        "CodeHdr", fontName="ReportSerif-Bold", fontSize=9.5, leading=12.5,
        alignment=TA_LEFT, textColor=TEAL, spaceBefore=6, spaceAfter=2, keepWithNext=True,
    )
    st_code = ParagraphStyle(
        "CodeLine", fontName="ReportMono", fontSize=7.8, leading=9.8,
        alignment=TA_LEFT, textColor=CHARCOAL,
    )
    st_out_lbl = ParagraphStyle(
        "OutLbl", fontName="ReportSerif-Bold", fontSize=8.5, leading=10.8,
        alignment=TA_LEFT, textColor=NAVY, spaceBefore=2.5, spaceAfter=1, keepWithNext=True,
    )
    st_out = ParagraphStyle(
        "OutLine", fontName="ReportMono", fontSize=7.6, leading=9.6,
        alignment=TA_LEFT, textColor=CHARCOAL,
    )
    st_ref = ParagraphStyle(
        "Ref", fontName="ReportSerif", fontSize=9.8, leading=13.5,
        alignment=TA_LEFT, textColor=CHARCOAL, leftIndent=18, firstLineIndent=-18, spaceAfter=4,
    )

    def sec_hdr(title_text: str):
        return KeepTogether([
            Paragraph(title_text, st_h1),
            HRFlowable(width="100%", thickness=1.0, color=TEAL, spaceBefore=0, spaceAfter=6),
        ])

    story = []

    # =========================================================================
    # 0. TITLE PAGE (Optically centered, even rhythm, real drawn signature line)
    # =========================================================================
    story.append(Spacer(1, 10 * mm))
    story.append(Paragraph("University of Engineering &amp; Technology, Peshawar", st_inst_top))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(f"Lab {LAB_NUMBER}", st_tp_lab))
    story.append(Paragraph(LAB_TITLE, st_tp_title))
    story.append(Spacer(1, 3 * mm))
    story.append(Image(str(LOGO_PATH), width=40 * mm, height=39 * mm))
    story.append(Paragraph("Department of Artificial Intelligence", st_dept))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(COURSE_NAME, st_tp_course))
    story.append(Paragraph(SEMESTER, st_tp_sem))

    story.append(Paragraph(f'Submitted by: <b><font color="{NAVY_HEX}">{STUDENT_NAME}</font></b>', st_tp_meta))
    story.append(Paragraph(f'Registration No: <b><font color="{NAVY_HEX}">{REG_NO}</font></b>', st_tp_meta))
    story.append(Paragraph(f'Class Section: <b><font color="{NAVY_HEX}">{SECTION}</font></b>', st_tp_meta))
    story.append(Spacer(1, 10 * mm))

    story.append(Paragraph(
        "\u201cOn my honor, as student of University of Engineering and Technology, "
        "I have neither given nor received unauthorized assistance on this academic work.\u201d",
        st_pledge,
    ))
    story.append(Spacer(1, 10 * mm))

    # Real drawn vector signature line (never underscores), optically centered
    sig_tbl = Table(
        [[Paragraph("Student Signature:", ParagraphStyle("SigL", fontName="ReportSerif", fontSize=11.0, alignment=TA_RIGHT, textColor=CHARCOAL)),
          make_signature_line(52.0)]],
        colWidths=[36 * mm, 54 * mm],
    )
    sig_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(sig_tbl)
    story.append(Spacer(1, 11 * mm))

    story.append(Paragraph("Submitted to:", st_tp_meta))
    story.append(Paragraph(f'<b><font color="{TEAL_HEX}">{INSTRUCTOR}</font></b>', st_tp_meta))
    story.append(Paragraph(REPORT_DATE, st_tp_meta))
    story.append(Spacer(1, 9 * mm))
    story.append(Paragraph(DEGREE, st_degree))
    story.append(PageBreak())

    # =========================================================================
    # 1. OBJECTIVE & SETUP
    # =========================================================================
    cfg = meta["config"]
    env = meta["environment"]
    full_g = meta["full_googlenet"]
    m3a_n = meta["module_3a_demo"]["naive"]
    m3a_r = meta["module_3a_demo"]["reduced"]

    story.append(sec_hdr("1. Objective &amp; Setup"))
    story.append(Paragraph(
        "This lab implements the Inception V1 (GoogLeNet) module from scratch in Keras, inspects the full "
        "nine-module GoogLeNet topology, and evaluates how 1\u00d71 dimension-reduction convolutions govern "
        "parameter count, multiply-add operations (MACs), training time, and predictive performance. "
        "Using a controlled CIFAR-10 subset, we benchmark a plain stacked 3\u00d73 CNN baseline against a "
        "naive four-branch Inception network and an Inception V1 network equipped with 1\u00d71 bottlenecks.",
        st_body,
    ))

    # Clickable "Open in Colab" pill button + unbroken footnote URL below
    btn_para = Paragraph(
        f'<a href="{COLAB_URL}" color="#FFFFFF"><b>Open Executed Notebook in Google Colab \u2192</b></a>',
        ParagraphStyle("BtnTxt", fontName="ReportSerif-Bold", fontSize=9.8, leading=12.0, alignment=TA_CENTER, textColor=colors.white),
    )
    btn_tbl = Table([[btn_para]], colWidths=[78 * mm])
    btn_tbl.hAlign = "LEFT"
    btn_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), TEAL),
        ("BOX", (0, 0), (-1, -1), 0.8, NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(Spacer(1, 2 * mm))
    story.append(btn_tbl)
    story.append(Spacer(1, 1.5 * mm))
    story.append(Paragraph(
        f'Notebook URL: <a href="{COLAB_URL}" color="#0B5CAD"><u>{COLAB_URL}</u></a>',
        ParagraphStyle("URLFoot", fontName="ReportSerif", fontSize=7.9, leading=10.5, alignment=TA_LEFT, textColor=MUTED, spaceAfter=6),
    ))

    # Table 1: Configuration Table
    cfg_rows = [
        [Paragraph("Parameter", st_th_l), Paragraph("Specification", st_th_l)],
        [Paragraph("Dataset &amp; Input Shape", st_td_lb), Paragraph(f"CIFAR-10 RGB images, native 32\u00d732\u00d73 resolution, scaled to [0, 1] ({cfg['num_classes']} classes)", st_td_l)],
        [Paragraph("Split Sizes &amp; Seed", st_td_lb), Paragraph(f"Train: {cfg['train_n']:,} | Validation: {cfg['val_n']:,} | Test: {cfg['test_n']:,} (fixed permutation, seed = {cfg['seed']})", st_td_l)],
        [Paragraph("Compared Architectures", st_td_lb), Paragraph("PlainCNN (baseline), NaiveInception (3a\u20134b, no 1\u00d71), InceptionV1 (3a\u20134b, with 1\u00d71); width = 0.25", st_td_l)],
        [Paragraph("Shared Stem &amp; Head", st_td_lb), Paragraph("Stem: Conv 3\u00d73/1 (32) \u2192 Conv 3\u00d73/2 (64) + BatchNorm + ReLU; Head: GAP \u2192 Dropout(0.4) \u2192 Dense(10)", st_td_l)],
        [Paragraph("Optimization Schedule", st_td_lb), Paragraph(f"Adam (lr = 10<super>\u22123</super>), sparse categorical cross-entropy, batch size = {cfg['batch_size']}, epochs = {cfg['epochs']} ({info['total_steps']} steps)", st_td_l)],
        [Paragraph("Runtime Environment", st_td_lb), Paragraph(f"Python {env['python']}, TensorFlow {env['tensorflow']}, Keras {env['keras']}, NumPy {env['numpy']} ({env['device']})", st_td_l)],
    ]
    t_cfg = Table(cfg_rows, colWidths=[44 * mm, text_w - 44 * mm])
    t_cfg_style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.45, RULE_GRAY),
        ("BOX", (0, 0), (-1, -1), 0.9, NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for i in range(1, len(cfg_rows)):
        if i % 2 == 0:
            t_cfg_style.append(("BACKGROUND", (0, i), (-1, i), ICE_ROW))
    t_cfg.setStyle(TableStyle(t_cfg_style))
    story.append(KeepTogether([
        Paragraph("Table 1: Experimental configuration shared identically across all three CIFAR-10 runs.", st_tbl_cap),
        t_cfg,
    ]))

    # =========================================================================
    # 2. EXPERIMENTAL RESULTS
    # =========================================================================
    story.append(Spacer(1, 3 * mm))
    story.append(sec_hdr("2. Experimental Results"))
    story.append(Paragraph(
        f"Before training compact CIFAR-10 networks, the full ImageNet-scale GoogLeNet topology "
        f"(224\u00d7224\u00d73 input, 1,000 classes, without auxiliary classifiers) was instantiated for inspection "
        f"and verified at <b>{full_g['parameters']:,}</b> parameters and <b>{full_g['multiply_adds']/1e6:,.1f}\u2009M</b> "
        f"Conv2D MACs across {full_g['num_modules']} Inception modules. Table 2 isolates the 1\u00d71 bottleneck effect "
        f"on a single full-width Module 3a (28\u00d728\u00d7192 input), and Table 3 summarizes the trained CIFAR-10 runs.",
        st_body,
    ))

    # Table 2: Single Module 3a analytical comparison
    t_m3a_rows = [
        [Paragraph("Module 3a Design", st_th_l), Paragraph("Output Channels", st_th_r), Paragraph("Params", st_th_r), Paragraph("MACs (M)", st_th_r), Paragraph("Reduction", st_th_r)],
        [Paragraph("Naive (no 1\u00d71 reduction)", st_td_l), Paragraph(f"{m3a_n['out_channels']}", st_td_r), Paragraph(f"{m3a_n['parameters']:,}", st_td_r), Paragraph(f"{m3a_n['multiply_adds']/1e6:.1f}", st_td_r), Paragraph("1.0\u00d7 (ref)", st_td_r)],
        [Paragraph("Inception V1 (with 1\u00d71)", st_td_lb), Paragraph(f"{m3a_r['out_channels']}", st_td_rb), Paragraph(f"{m3a_r['parameters']:,}", st_td_rb), Paragraph(f"{m3a_r['multiply_adds']/1e6:.1f}", st_td_rb), Paragraph(f"{info['m3a_param_ratio']:.1f}\u00d7", st_td_rb)],
    ]
    t_m3a = Table(t_m3a_rows, colWidths=[52 * mm, 29 * mm, 29 * mm, 28 * mm, 28 * mm])
    t_m3a.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("BACKGROUND", (0, 2), (-1, 2), ICE_ROW),
        ("GRID", (0, 0), (-1, -1), 0.45, RULE_GRAY),
        ("BOX", (0, 0), (-1, -1), 0.9, NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(KeepTogether([
        Paragraph("Table 2: Single Inception Module 3a complexity at paper width (28\u00d728\u00d7192 input, no BatchNorm).", st_tbl_cap),
        t_m3a,
    ]))
    story.append(Spacer(1, 3 * mm))

    # Table 3: Main CIFAR-10 comparison table with color chips, right-aligned numbers, best bolded
    best_params = min(int(r["parameters"]) for r in rows)
    best_macs = min(int(r["multiply_adds"]) for r in rows)
    best_val = max(float(r["best_val_accuracy"]) for r in rows)
    best_test = max(float(r["test_accuracy"]) for r in rows)
    best_loss = min(float(r["test_loss"]) for r in rows)
    best_time = min(float(r["train_seconds"]) for r in rows)

    t_res_rows = [[
        Paragraph("Model", st_th_l),
        Paragraph("Params", st_th_r),
        Paragraph("MACs (M)", st_th_r),
        Paragraph("Best Val (%)", st_th_r),
        Paragraph("Test Acc (%)", st_th_r),
        Paragraph("Test Loss", st_th_r),
        Paragraph("Time (s)", st_th_r),
    ]]
    for r in rows:
        name = r["model"]
        p_val = int(r["parameters"])
        m_val = int(r["multiply_adds"])
        bv = float(r["best_val_accuracy"])
        ta = float(r["test_accuracy"])
        tl = float(r["test_loss"])
        ts = float(r["train_seconds"])
        chip_hex = RUN_STYLE[name]["color"]
        t_res_rows.append([
            Paragraph(f'<font color="{chip_hex}">\u25a0</font>&nbsp;&nbsp;<b>{name}</b>', st_td_l),
            Paragraph(f"{p_val:,}", st_td_rb if p_val == best_params else st_td_r),
            Paragraph(f"{m_val/1e6:.1f}", st_td_rb if m_val == best_macs else st_td_r),
            Paragraph(f"{bv*100:.1f}%", st_td_rb if bv == best_val else st_td_r),
            Paragraph(f"{ta*100:.1f}%", st_td_rb if ta == best_test else st_td_r),
            Paragraph(f"{tl:.4f}", st_td_rb if tl == best_loss else st_td_r),
            Paragraph(f"{ts:.1f}", st_td_rb if ts == best_time else st_td_r),
        ])

    t_res = Table(
        t_res_rows,
        colWidths=[37 * mm, 22 * mm, 21 * mm, 22 * mm, 22 * mm, 22 * mm, 20 * mm],
    )
    t_res_style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.45, RULE_GRAY),
        ("BOX", (0, 0), (-1, -1), 0.9, NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for i in range(1, len(t_res_rows)):
        if i % 2 == 0:
            t_res_style.append(("BACKGROUND", (0, i), (-1, i), ICE_ROW))
    t_res.setStyle(TableStyle(t_res_style))

    by = info["by_name"]
    story.append(KeepTogether([
        Paragraph("Table 3: Full-model (stem + body + head) CIFAR-10 benchmark results (bold marks best value per metric).", st_tbl_cap),
        t_res,
        Paragraph(
            f"Takeaway: Adding 1\u00d71 bottlenecks cuts full-model parameters by {info['v1_vs_naive_param_ratio']:.1f}\u00d7 "
            f"and MACs by {info['v1_vs_naive_mac_ratio']:.1f}\u00d7 relative to NaiveInception (and lowers test loss to "
            f"{float(by['InceptionV1']['test_loss']):.4f}), while all three 5-epoch models remain below the 10.0% "
            f"10-class chance level on held-out test accuracy.",
            st_takeaway_inline,
        ),
    ]))
    story.append(PageBreak())

    # =========================================================================
    # 3. VISUALIZATIONS (Identical full text width, captions below in 9 pt italic)
    # =========================================================================
    story.append(sec_hdr("3. Visualizations"))

    fig1_h = text_w * (3.15 / 7.0)
    fig2_h = text_w * (3.35 / 7.0)

    story.append(KeepTogether([
        Image(str(fig1), width=text_w, height=fig1_h),
        Paragraph(
            "Figure 1: (a) Validation accuracy in inference mode versus the 10.0% 10-class chance baseline and "
            "(b) training accuracy using batch statistics across 5 epochs on the 2,000-image CIFAR-10 subset.",
            st_fig_cap,
        ),
    ]))
    story.append(Spacer(1, 3 * mm))
    story.append(KeepTogether([
        Image(str(fig2), width=text_w, height=fig2_h),
        Paragraph(
            "Figure 2: (a) Full-model parameter counts alongside held-out test accuracy and "
            "(b) per-image multiply-add cost (MACs) versus wall-clock CPU training time over 5 epochs.",
            st_fig_cap,
        ),
    ]))

    # =========================================================================
    # 4. ANALYSIS (One subsection per lab manual question; bold 1-line answer first)
    # =========================================================================
    story.append(Spacer(1, 2 * mm))
    story.append(sec_hdr("4. Analysis"))

    p_tr_end = meta["train_accuracy_histories"]["PlainCNN"][-1] * 100.0
    n_tr_end = meta["train_accuracy_histories"]["NaiveInception"][-1] * 100.0
    v_tr_end = meta["train_accuracy_histories"]["InceptionV1"][-1] * 100.0

    qa_items = [
        (
            "4.1 What does the Inception module do?",
            "An Inception module processes its input through four parallel branches (1\u00d71, 3\u00d73, 5\u00d75 convolutions, and 3\u00d73 max-pooling) and concatenates their feature maps along the channel axis.",
            "Rather than committing a layer to a single receptive field, the module extracts fine point-wise correlations, medium 3\u00d73 edges, wider 5\u00d75 context, and pooled local maxima simultaneously. Because every branch preserves spatial dimensions (stride\u20091, same padding), channel concatenation lets subsequent layers weight whichever spatial scale is most informative at each location.",
        ),
        (
            "4.2 Why are 1\u00d71 convolutions used?",
            f"1\u00d71 bottlenecks compress channel depth before expensive 3\u00d73 and 5\u00d75 kernels and project pooled channels, cutting parameters by {info['m3a_param_ratio']:.1f}\u00d7 in Module 3a and {info['v1_vs_naive_param_ratio']:.1f}\u00d7 across the four-module CIFAR-10 network.",
            f"In the single-module 3a test (Table 2), adding 1\u00d71 reductions drops parameters from {m3a_n['parameters']:,} to {m3a_r['parameters']:,} ({info['m3a_param_ratio']:.1f}\u00d7), MACs from {m3a_n['multiply_adds']/1e6:.1f}\u2009M to {m3a_r['multiply_adds']/1e6:.1f}\u2009M ({info['m3a_mac_ratio']:.1f}\u00d7), and output depth from {m3a_n['out_channels']} to {m3a_r['out_channels']} channels. Compounded across modules 3a\u20134b (Table 3), full-model size falls from {int(by['NaiveInception']['parameters']):,} to {int(by['InceptionV1']['parameters']):,} parameters and MACs from {int(by['NaiveInception']['multiply_adds'])/1e6:.1f}\u2009M to {int(by['InceptionV1']['multiply_adds'])/1e6:.1f}\u2009M ({info['v1_vs_naive_mac_ratio']:.1f}\u00d7).",
        ),
        (
            "4.3 Which architecture is fastest?",
            f"PlainCNN finished fastest on CPU at {float(by['PlainCNN']['train_seconds']):.1f}\u2009s, beating InceptionV1 ({float(by['InceptionV1']['train_seconds']):.1f}\u2009s) and NaiveInception ({float(by['NaiveInception']['train_seconds']):.1f}\u2009s) despite performing {info['v1_vs_plain_mac_ratio']:.1f}\u00d7 more MACs than InceptionV1.",
            f"Although InceptionV1 requires only {int(by['InceptionV1']['multiply_adds'])/1e6:.1f}\u2009M MACs versus PlainCNN's {int(by['PlainCNN']['multiply_adds'])/1e6:.1f}\u2009M MACs (Figure 2b), it executes {info['v1_vs_plain_time_diff']:.1f}\u2009s slower on CPU. Splitting computation into four parallel branches with extra 1\u00d71 layers, BatchNorm ops, and channel concatenations increases memory traffic and kernel-dispatch overhead; compared to NaiveInception ({int(by['NaiveInception']['multiply_adds'])/1e6:.1f}\u2009M MACs, {float(by['NaiveInception']['train_seconds']):.1f}\u2009s), 1\u00d71 reductions still saved {info['v1_vs_naive_time_diff']:.1f}\u2009s.",
        ),
        (
            "4.4 How should accuracy be interpreted?",
            f"Held-out test accuracy sits below the {info['chance_pct']:.1f}% 10-class chance level for all three models ({float(by['InceptionV1']['test_accuracy'])*100:.1f}%\u2013{float(by['PlainCNN']['test_accuracy'])*100:.1f}%), so accuracy gaps are pure single-seed noise and cost efficiency is the valid signal.",
            f"Every architecture learned on training mini-batches (epoch-5 training accuracy reached {p_tr_end:.1f}% for PlainCNN, {v_tr_end:.1f}% for InceptionV1, and {n_tr_end:.1f}% for NaiveInception; Figure 1b), yet validation collapsed to 9.2% (single-class prediction) with test losses of {float(by['InceptionV1']['test_loss']):.4f}\u2013{float(by['NaiveInception']['test_loss']):.4f} (above random-guessing loss ln\u200910 = {info['chance_loss']:.4f}). With only {info['total_steps']} steps and Keras BatchNorm momentum = 0.99, ~{info['bn_residual_bias_pct']:.1f}% of initial (0, 1) statistics remain at inference; per parameter, InceptionV1 matches PlainCNN's held-out performance using {info['v1_vs_plain_param_ratio']:.1f}\u00d7 fewer weights.",
        ),
        (
            "4.5 What is a stronger follow-up experiment?",
            "Scale training data, epochs, and model width while correcting BatchNorm momentum, adding data augmentation, and evaluating across multiple seeds.",
            "Concretely, raise WIDTH from 0.25 to 0.5 or 1.0, expand training from 2,000 to 10,000\u201350,000 CIFAR-10 images for 20+ epochs (or lower BatchNorm momentum to 0.9 for short runs), enable random crop/flip augmentation, add GoogLeNet's two auxiliary classifiers, and report mean \u00b1 std over at least three random seeds.",
        ),
    ]

    for sub_hdr, lead_ans, evidence in qa_items:
        story.append(KeepTogether([
            Paragraph(sub_hdr, st_h2),
            Paragraph(f"<b>{lead_ans}</b> {evidence}", st_body),
        ]))

    # =========================================================================
    # 5. CONCLUSION (Key Takeaway callout box + 3 limitation/next-step bullets)
    # =========================================================================
    story.append(Spacer(1, 2 * mm))
    story.append(sec_hdr("5. Conclusion"))

    callout_content = [
        Paragraph("Key Takeaway", st_callout_hdr),
        Paragraph(
            f"1\u00d71 dimension-reduction convolutions make multi-scale Inception blocks dramatically more efficient: "
            f"they cut single-module 3a cost by {info['m3a_param_ratio']:.1f}\u00d7 and shrink the four-module CIFAR-10 "
            f"network by {info['v1_vs_naive_param_ratio']:.1f}\u00d7 in parameters ({int(by['NaiveInception']['parameters']):,} "
            f"\u2192 {int(by['InceptionV1']['parameters']):,}) and {info['v1_vs_naive_mac_ratio']:.1f}\u00d7 in MACs "
            f"({int(by['NaiveInception']['multiply_adds'])/1e6:.1f}\u2009M \u2192 {int(by['InceptionV1']['multiply_adds'])/1e6:.1f}\u2009M). "
            f"However, theoretical MAC reductions do not guarantee faster CPU wall-clock time due to branch memory overhead, "
            f"and 5-epoch runs with BatchNorm cannot sustain meaningful accuracy comparisons.",
            st_callout_body,
        ),
    ]
    callout_tbl = Table([[callout_content]], colWidths=[text_w])
    callout_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CALLOUT_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, TEAL),
        ("BOX", (0, 0), (-1, -1), 0.4, RULE_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(KeepTogether([callout_tbl, Spacer(1, 2.5 * mm)]))

    lims = [
        "<b>Full GoogLeNet inspected only:</b> The 6,998,552-parameter ImageNet topology was verified structurally without training because ImageNet-scale data and GPU compute exceed a short classroom run.",
        "<b>Architectural deviations from 2014 paper:</b> Compact CIFAR-10 models add BatchNormalization (which lags in 160-step runs) and omit the original paper's two intermediate auxiliary classifiers.",
        "<b>Next steps for accuracy benchmarking:</b> Train on full CIFAR-10 (50,000 images) for 25+ epochs with cosine learning-rate decay, data augmentation, BatchNorm momentum\u2009=\u20090.9, and multi-seed averaging on GPU.",
    ]
    for lim in lims:
        story.append(Paragraph(f"\u2022 {lim}", st_bullet))

    # =========================================================================
    # 6. EXECUTED CODE & OUTPUTS (Full notebook cells, syntax-highlighted 8 pt)
    # =========================================================================
    story.append(PageBreak())
    story.append(sec_hdr("6. Executed Code &amp; Outputs"))
    story.append(Paragraph(
        "Below is the complete executed code from <i>Lab_12_InceptionV1.ipynb</i> (all four code cells), "
        "followed immediately by each cell's captured standard output. Plots rendered by Cell 4 are presented "
        "at 300\u2009dpi in Section 3.",
        st_body,
    ))

    code_cells = [c for c in info["nb"]["cells"] if c.get("cell_type") == "code"]
    cell_titles = [
        "Cell 1 \u2014 Imports, Hyperparameters &amp; CIFAR-10 Subset Setup",
        "Cell 2 \u2014 Inception Module, Full GoogLeNet Topology &amp; Module 3a Demo",
        "Cell 3 \u2014 Compact CIFAR-10 Model Definitions &amp; Training Loop",
        "Cell 4 \u2014 Figures &amp; CSV Export",
    ]

    for idx, cell in enumerate(code_cells):
        title = cell_titles[idx] if idx < len(cell_titles) else f"Cell {idx + 1}"
        story.append(Paragraph(title, st_code_hdr))

        wrapped_src = wrap_code_lines(cell.get("source", []), width=96)
        chunk_size = 28
        for start_i in range(0, len(wrapped_src), chunk_size):
            chunk = wrapped_src[start_i:start_i + chunk_size]
            html_lines = [highlight_python_line(ln) if ln else "&nbsp;" for ln in chunk]
            p_code = Paragraph("<br/>".join(html_lines), st_code)
            code_box = Table([[p_code]], colWidths=[text_w])
            code_box.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 2.0, NAVY),
                ("BOX", (0, 0), (-1, -1), 0.35, RULE_GRAY),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
            ]))
            story.append(code_box)

        # Captured stdout for this cell
        stream_lines = []
        has_figs = False
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                stream_lines.extend(out.get("text", []))
            elif out.get("output_type") == "display_data":
                has_figs = True

        if stream_lines or has_figs:
            wrapped_out = wrap_code_lines(stream_lines, width=100)
            if has_figs:
                wrapped_out.append("[Rendered 2 figures: validation_accuracy_curves.png & accuracy_vs_parameters.png (see Section 3)]")
            out_html = "<br/>".join(html.escape(ln).replace(" ", "&nbsp;") if ln else "&nbsp;" for ln in wrapped_out)
            out_box = Table([[Paragraph(out_html, st_out)]], colWidths=[text_w])
            out_box.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), OUTPUT_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 2.0, TEAL),
                ("BOX", (0, 0), (-1, -1), 0.35, RULE_GRAY),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
            ]))
            story.append(KeepTogether([
                Paragraph(f"Output (Cell {idx + 1}):", st_out_lbl),
                out_box,
            ]))
        story.append(Spacer(1, 2.0 * mm))

    # =========================================================================
    # 7. REFERENCES
    # =========================================================================
    refs = [
        "[1] Szegedy, C., Liu, W., Jia, Y., Sermanet, P., Reed, S., Anguelov, D., Erhan, D., Vanhoucke, V., &amp; Rabinovich, A. (2015). <i>Going deeper with convolutions</i>. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 1\u20139.",
        "[2] Lin, M., Chen, Q., &amp; Yan, S. (2014). <i>Network in network</i>. International Conference on Learning Representations (ICLR).",
        "[3] Ioffe, S., &amp; Szegedy, C. (2015). <i>Batch normalization: Accelerating deep network training by reducing internal covariate shift</i>. Proceedings of the 32nd International Conference on Machine Learning (ICML), 448\u2013456.",
        "[4] Krizhevsky, A. (2009). <i>Learning multiple layers of features from tiny images</i>. Technical Report, University of Toronto.",
    ]
    story.append(Spacer(1, 2.5 * mm))
    story.append(sec_hdr("7. References"))
    for r in refs:
        story.append(Paragraph(r, st_ref))

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=22.0 * mm,
        rightMargin=22.0 * mm,
        topMargin=24.0 * mm,
        bottomMargin=22.0 * mm,
        title=f"CS-316L Lab {LAB_NUMBER} - {SHORT_TITLE}",
        author=f"{STUDENT_NAME} ({REG_NO})",
        subject=COURSE_NAME,
        creator="ReportLab (build_report.py)",
    )
    doc.build(story, canvasmaker=LabReportCanvas)


def main() -> None:
    rows, meta, info = load_and_verify_data()
    fig1, fig2 = build_figures(rows, meta)
    build_pdf(rows, meta, info, fig1, fig2)
    print(f"Verified CSV/JSON assertions and built: {PDF_PATH.name} ({PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
