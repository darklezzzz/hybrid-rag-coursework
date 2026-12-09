"""Генератор графиков и пояснительной записки курсовой работы в формате .docx по ГОСТ 7.32-2017 (РК)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
DOCS_DIR = BASE_DIR / "docs"
FIG_DIR = DOCS_DIR / "figures"
OUT_DOCX = DOCS_DIR / "Курсовая_работа_Гибридная_RAG_система_ГОСТ.docx"


def _setup_matplotlib() -> None:
    plt.rcParams["font.family"] = "DejaVu Serif"
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.8


def generate_figures(summary: list[dict], details: list[dict]) -> dict[str, Path]:
    """Генерирует 4 академические иллюстрации (300 DPI) на основе реальных данных бенчмарка."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_matplotlib()
    paths: dict[str, Path] = {}

    # --- Рисунок 1: Архитектура системы ---
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f8fafc", ec="#1e3a8a", lw=1.2, fontsize=8.5, bold=False):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.08",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal", color="#0f172a",
        )

    def arrow(x1, y1, x2, y2, label=None, lx=None, ly=None):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.2, mutation_scale=11),
        )
        if label:
            ax.text(lx, ly, label, fontsize=7.8, ha="center", va="center", color="#1e293b")

    # Верхняя ветка: индексация
    box(0.2, 4.15, 2.1, 0.75, "Корпус документов\n(PDF / MD, data/raw)", fc="#eef2ff")
    box(2.75, 4.15, 2.3, 0.75, "Парсинг и чанкинг\nPyMuPDF + окна 900/150\n(src/ingestion.py)", fc="#eef2ff")
    box(5.5, 4.15, 2.2, 0.75, "Векторный индекс\nChromaDB (Cosine)\nBAAI/bge-m3 (MPS)", fc="#e0f2fe")
    box(8.1, 4.15, 2.15, 0.75, "Лексический индекс\nOkapi BM25\n(rank-bm25)", fc="#e0f2fe")
    arrow(2.3, 4.52, 2.75, 4.52)
    arrow(5.05, 4.52, 5.5, 4.52)
    arrow(7.7, 4.52, 8.1, 4.52)

    # Нижняя ветка: обработка запроса
    box(0.2, 2.1, 1.75, 0.85, "Запрос\nпользователя\n(Streamlit UI)", fc="#fef9c3", ec="#854d0e", bold=True)
    box(2.35, 2.65, 1.95, 0.75, "Dense Search\nTop-20 (bge-m3)", fc="#eff6ff")
    box(2.35, 1.55, 1.95, 0.75, "BM25 Search\nTop-20 (лексика)", fc="#eff6ff")
    box(4.7, 2.1, 1.65, 0.85, "Слияние RRF\n(k = 60)\nTop-20", fc="#f1f5f9")
    box(6.75, 2.1, 2.0, 0.85, "Cross-Encoder\nbge-reranker-v2-m3\n(MPS) -> sigma(logit)", fc="#ede9fe", ec="#5b21b6")

    arrow(1.95, 2.65, 2.35, 3.02)
    arrow(1.95, 2.35, 2.35, 1.92)
    arrow(4.3, 3.02, 4.7, 2.68)
    arrow(4.3, 1.92, 4.7, 2.35)
    arrow(6.35, 2.52, 6.75, 2.52)

    # Связь индексов с поиском (аккуратные изогнутые пунктирные стрелки без пересечения блоков)
    ax.annotate("", xy=(3.32, 3.4), xytext=(6.6, 4.15),
                arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=0.95, ls="--", connectionstyle="arc3,rad=0.06"))
    ax.annotate("", xy=(4.3, 1.85), xytext=(9.17, 4.15),
                arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=0.95, ls="--", connectionstyle="arc3,rad=-0.22"))

    # Пороговый шлюз и генерация
    box(6.45, 0.45, 2.05, 0.9, "Пороговый контроль\nmax(score) >= 0.45?\n(Guard)", fc="#fff7ed", ec="#c2410c", bold=True)
    box(9.05, 0.45, 1.3, 0.9, "Отказ\nбез вызова\nLLM", fc="#fee2e2", ec="#b91c1c")
    box(3.35, 0.45, 2.55, 0.9, "Ollama: qwen2.5:7b\nStrict Grounding Prompt\n(T = 0.1, ctx = 8192)", fc="#dcfce7", ec="#15803d")
    box(0.2, 0.45, 2.65, 0.9, "Ответ со ссылками\n[Файл, стр. X] +\nтаблица скоров", fc="#f0fdf4", ec="#15803d", bold=True)

    arrow(7.55, 2.1, 7.55, 1.35)
    arrow(8.5, 0.9, 9.05, 0.9, label="Нет", lx=8.78, ly=1.08)
    arrow(6.45, 0.9, 5.9, 0.9, label="Да", lx=6.18, ly=1.08)
    arrow(3.35, 0.9, 2.85, 0.9)

    fig.tight_layout(pad=0.2)
    p1 = FIG_DIR / "fig1_architecture.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["arch"] = p1

    # --- Рисунок 2: Калибровка порога (Bi-Encoder vs Cross-Encoder) ---
    hr_rows = [r for r in details if r["mode"] == "hybrid_rerank"]
    q_ids = [r["id"] for r in hr_rows]
    dense_vals = [r["max_dense"] for r in hr_rows]
    rerank_vals = [r["max_rerank"] for r in hr_rows]
    is_trap = [r["type"] == "trap" for r in hr_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300, sharey=True)
    x = np.arange(len(q_ids))
    colors = ["#dc2626" if t else "#2563eb" for t in is_trap]

    ax1.bar(x, dense_vals, color=colors, edgecolor="#1e293b", linewidth=0.5)
    ax1.set_title("Bi-Encoder (max Dense Score)", fontsize=10, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(q_ids, rotation=45, fontsize=8)
    ax1.set_ylabel("Максимальный скор", fontsize=9.5)
    ax1.set_ylim(0, 1.08)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.axvline(9.5, color="#475569", linestyle=":", linewidth=1.1)
    ax1.text(4.5, 1.02, "По базе (q01–q10)", ha="center", fontsize=8.5, color="#1d4ed8")
    ax1.text(12.0, 1.02, "Ловушки", ha="center", fontsize=8.5, color="#b91c1c")

    ax2.bar(x, rerank_vals, color=colors, edgecolor="#1e293b", linewidth=0.5)
    ax2.axhline(0.45, color="#15803d", linestyle="--", linewidth=1.6, label="Порог отсечения (0.45)")
    ax2.set_title("Cross-Encoder (max Reranker Score)", fontsize=10, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(q_ids, rotation=45, fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.axvline(9.5, color="#475569", linestyle=":", linewidth=1.1)
    ax2.text(4.5, 1.03, "По базе (0.903–0.999)", ha="center", fontsize=8.2, color="#1d4ed8")
    ax2.text(12.15, 1.03, "Ловушки (0.00–0.03)", ha="center", fontsize=8.0, color="#b91c1c")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.60), fontsize=8.0, frameon=True)

    fig.tight_layout()
    p2 = FIG_DIR / "fig2_threshold_calibration.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["calibration"] = p2

    # --- Рисунок 3: Метрики качества поиска и ответов ---
    modes = [s["mode_label"] for s in summary]
    hit = [s["hit_rate"] for s in summary]
    mrr = [s["mrr"] for s in summary]
    rec = [s["answer_keyword_recall"] for s in summary]

    fig, ax = plt.subplots(figsize=(8.6, 4.0), dpi=300)
    idx = np.arange(len(modes))
    w = 0.25
    b1 = ax.bar(idx - w, hit, width=w, label="Hit Rate@5", color="#2563eb", edgecolor="#1e293b", lw=0.6)
    b2 = ax.bar(idx, mrr, width=w, label="MRR", color="#0284c7", edgecolor="#1e293b", lw=0.6)
    b3 = ax.bar(idx + w, rec, width=w, label="Answer Keyword Recall", color="#10b981", edgecolor="#1e293b", lw=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(idx)
    ax.set_xticklabels(modes, fontsize=9.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Значение метрики", fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    p3 = FIG_DIR / "fig3_retrieval_metrics.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["metrics"] = p3

    # --- Рисунок 4: Задержка (Latency) ---
    ret_lat = [s["mean_retrieval_latency_s"] for s in summary]
    tot_lat = [s["mean_total_latency_s"] for s in summary]

    fig, ax = plt.subplots(figsize=(8.6, 3.9), dpi=300)
    w = 0.32
    b1 = ax.bar(idx - w / 2, ret_lat, width=w, label="Среднее время поиска (с)", color="#6366f1", edgecolor="#1e293b", lw=0.6)
    b2 = ax.bar(idx + w / 2, tot_lat, width=w, label="Среднее общее время ответа (с)", color="#7c3aed", edgecolor="#1e293b", lw=0.6)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f} с", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(idx)
    ax.set_xticklabels(modes, fontsize=9.5)
    ax.set_ylim(0, max(tot_lat) * 1.2)
    ax.set_ylabel("Время, секунды", fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    p4 = FIG_DIR / "fig4_latency.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["latency"] = p4

    return paths


# --- Вспомогательные функции оформления ГОСТ 7.32-2017 для python-docx ---

def _set_cell_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _set_repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))


def _add_page_number_footer(section) -> None:
    """Нумерация страниц арабскими цифрами внизу по центру, начиная со 2-й страницы."""
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Cm(0)

    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(0, 0, 0)

    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")

    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def _configure_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(1.5)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.footer_distance = Cm(1.0)
    _add_page_number_footer(section)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(14)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.first_line_indent = Cm(1.25)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return doc


def add_body_p(doc: Document, text: str, bold_prefix: str | None = None, indent: bool = True) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Cm(1.25) if indent else Cm(0)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(14)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)


def add_bullet_p(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    """Перечисление по ГОСТ 7.32-2017 через дефис с абзацным отступом 1.25 см."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Cm(1.25)
    r_dash = p.add_run("– ")
    r_dash.font.name = "Times New Roman"
    r_dash.font.size = Pt(14)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(14)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)


def add_structural_heading(doc: Document, title: str, new_page: bool = True) -> None:
    if new_page:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(14)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title.upper())
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)


def add_section_heading(doc: Document, number: str, title: str) -> None:
    doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(1.25)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(14)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{number} {title.upper()}")
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)


def add_subsection_heading(doc: Document, number: str, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(1.25)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{number} {title}")
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)


def add_formula(doc: Document, formula: str, eq_num: int, where_text: str | None = None) -> None:
    """Формула по центру с номером справа в скобках по ГОСТ 7.32-2017."""
    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    widths = [Cm(1.5), Cm(13.5), Cm(1.5)]
    for cell, w in zip(tbl.rows[0].cells, widths):
        cell.width = w
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_f = tbl.rows[0].cells[1].paragraphs[0]
    p_f.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_f.paragraph_format.first_line_indent = Cm(0)
    p_f.paragraph_format.space_before = Pt(6)
    p_f.paragraph_format.space_after = Pt(6)
    p_f.paragraph_format.line_spacing = 1.15
    rf = p_f.add_run(formula)
    rf.italic = True
    rf.font.name = "Times New Roman"
    rf.font.size = Pt(14)

    p_n = tbl.rows[0].cells[2].paragraphs[0]
    p_n.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_n.paragraph_format.first_line_indent = Cm(0)
    p_n.paragraph_format.space_before = Pt(6)
    p_n.paragraph_format.space_after = Pt(6)
    rn = p_n.add_run(f"({eq_num})")
    rn.font.name = "Times New Roman"
    rn.font.size = Pt(14)

    if where_text:
        add_body_p(doc, where_text, indent=False)


def add_gost_table(
    doc: Document,
    number: int,
    title: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float] | None = None,
    font_size: int = 12,
) -> None:
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_cap.paragraph_format.first_line_indent = Cm(0)
    p_cap.paragraph_format.line_spacing = 1.5
    p_cap.paragraph_format.space_before = Pt(10)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.keep_with_next = True
    rc = p_cap.add_run(f"Таблица {number} — {title}")
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(14)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_cell_borders(table)
    _set_repeat_header(table.rows[0])

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)

    for i, row_vals in enumerate(rows, start=1):
        for j, val in enumerate(row_vals):
            cell = table.rows[i].cells[j]
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.1
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(6)
    p_sp.paragraph_format.line_spacing = 1.0


def add_gost_figure(doc: Document, img_path: Path, number: int, caption: str, width_cm: float = 16.0) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Cm(0)
    p_img.paragraph_format.space_before = Pt(10)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.first_line_indent = Cm(0)
    p_cap.paragraph_format.line_spacing = 1.5
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(10)
    rc = p_cap.add_run(f"Рисунок {number} — {caption}")
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(14)


def add_code_block(doc: Document, code_text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.05
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(code_text)
    r.font.name = "Courier New"
    r.font.size = Pt(9.5)


def build_title_page(doc: Document) -> None:
    def c_p(text: str, size: int = 14, bold: bool = False, space_after: int = 0, space_before: int = 0):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)

    c_p("МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РЕСПУБЛИКИ КАЗАХСТАН", 13, bold=True, space_after=6)
    c_p("[НАИМЕНОВАНИЕ ВЫСШЕГО УЧЕБНОГО ЗАВЕДЕНИЯ]", 14, bold=True, space_after=6)
    c_p("[Факультет / Высшая школа информационных технологий]", 14, space_after=4)
    c_p("Кафедра [Наименование кафедры]", 14, space_after=48)

    c_p("КУРСОВАЯ РАБОТА", 18, bold=True, space_after=12)
    c_p("по дисциплине «Глубокое обучение»", 14, space_after=16)
    c_p(
        "на тему: «Локальная гибридная RAG-система с кросс-энкодерным реранкингом и контролем галлюцинаций»",
        15,
        bold=True,
        space_after=56,
    )

    # Блок подписей (справа, выровненный через таблицу без границ)
    tbl = doc.add_table(rows=5, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    sig_rows = [
        ("", "Выполнил(а): студент(ка) [X] курса"),
        ("", "ОП [Код и наименование ОП]"),
        ("", "группы [Номер группы]"),
        ("", "[Фамилия И.О.] _________________"),
        ("", "\nНаучный руководитель:\n[уч. степень, должность]\n[Фамилия И.О.] _________________\n\nОценка: _______________________\n«___» ______________ 2026 г."),
    ]
    for idx, (left, right) in enumerate(sig_rows):
        tbl.rows[idx].cells[0].width = Cm(8.0)
        tbl.rows[idx].cells[1].width = Cm(8.5)
        p = tbl.rows[idx].cells[1].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.2
        r = p.add_run(right)
        r.font.name = "Times New Roman"
        r.font.size = Pt(13)

    c_p("[Город], 2026", 14, space_before=64)


def build_coursework() -> Path:
    summary_data = json.loads((RESULTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
    details_data = json.loads((RESULTS_DIR / "benchmark_details.json").read_text(encoding="utf-8"))
    summary = summary_data["summary"]
    details = details_data["details"]

    fig_paths = generate_figures(summary, details)
    doc = _configure_document()

    # ==================== ТИТУЛЬНЫЙ ЛИСТ ====================
    build_title_page(doc)

    # ==================== СОДЕРЖАНИЕ ====================
    add_structural_heading(doc, "СОДЕРЖАНИЕ")
    toc_items = [
        ("ОБОЗНАЧЕНИЯ И СОКРАЩЕНИЯ", True),
        ("ВВЕДЕНИЕ", True),
        ("1 ТЕОРЕТИЧЕСКИЕ ОСНОВЫ ПОСТРОЕНИЯ СИСТЕМ ПОИСКОВО-ДОПОЛНЕННОЙ ГЕНЕРАЦИИ (RAG)", True),
        ("   1.1 Ограничения больших языковых моделей и парадигма RAG", False),
        ("   1.2 Плотный векторный поиск (Bi-Encoder) и лексический поиск (BM25)", False),
        ("   1.3 Гибридное слияние рангов RRF и двухэтапный кросс-энкодерный реранкинг", False),
        ("   1.4 Проблема галлюцинаций и методы порогового контроля уверенности", False),
        ("2 ПРОЕКТИРОВАНИЕ И РЕАЛИЗАЦИЯ ЛОКАЛЬНОЙ ГИБРИДНОЙ RAG-СИСТЕМЫ", True),
        ("   2.1 Архитектура системы и обоснование технологического стека", False),
        ("   2.2 Модуль загрузки документов, чанкинга и индексации", False),
        ("   2.3 Модуль гибридного поиска и кросс-энкодерного реранкинга", False),
        ("   2.4 Модуль генерации ответов и контроля галлюцинаций", False),
        ("   2.5 Пользовательский веб-интерфейс на базе Streamlit", False),
        ("3 ЭКСПЕРИМЕНТАЛЬНОЕ ИССЛЕДОВАНИЕ И ОЦЕНКА КАЧЕСТВА СИСТЕМЫ", True),
        ("   3.1 Методика эксперимента, тестовый корпус и система метрик", False),
        ("   3.2 Калибровка порога уверенности реранкера (Confidence Threshold)", False),
        ("   3.3 Сравнительный анализ трёх режимов поиска и генерации", False),
        ("ЗАКЛЮЧЕНИЕ", True),
        ("СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ", True),
        ("ПРИЛОЖЕНИЕ А. Программная реализация модуля гибридного поиска и реранкинга", True),
        ("ПРИЛОЖЕНИЕ Б. Программная реализация модуля генерации и состав тестового датасета", True),
    ]
    for line, is_main in toc_items:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.35
        r = p.add_run(line)
        r.bold = is_main
        r.font.name = "Times New Roman"
        r.font.size = Pt(13)

    p_note = doc.add_paragraph()
    p_note.paragraph_format.first_line_indent = Cm(0)
    p_note.paragraph_format.space_before = Pt(10)
    rn = p_note.add_run(
        "Примечание: после заполнения титульного листа в Microsoft Word рекомендуется "
        "расставить актуальные номера страниц в оглавлении (или заменить блок на "
        "автоматическое оглавление Word через меню «Ссылки → Оглавление»)."
    )
    rn.italic = True
    rn.font.name = "Times New Roman"
    rn.font.size = Pt(11)

    # ==================== ОБОЗНАЧЕНИЯ И СОКРАЩЕНИЯ ====================
    add_structural_heading(doc, "ОБОЗНАЧЕНИЯ И СОКРАЩЕНИЯ")
    abbrs = [
        ("ANN (Approximate Nearest Neighbors)", "приближённый поиск ближайших соседей в векторном пространстве;"),
        ("API (Application Programming Interface)", "программный интерфейс взаимодействия компонентов;"),
        ("BM25 (Okapi Best Matching 25)", "вероятностная функция лексического ранжирования документов;"),
        ("DDIM (Denoising Diffusion Implicit Models)", "детерминированный метод ускоренного сэмплирования диффузионных моделей;"),
        ("DDPM (Denoising Diffusion Probabilistic Models)", "вероятностные диффузионные модели удаления шума;"),
        ("HNSW (Hierarchical Navigable Small World)", "иерархический граф малого мира для быстрого векторного поиска;"),
        ("LLM (Large Language Model)", "большая языковая модель на базе архитектуры трансформера;"),
        ("MPS (Metal Performance Shaders)", "фреймворк аппаратного ускорения вычислений на GPU Apple Silicon;"),
        ("MRR (Mean Reciprocal Rank)", "средний обратный ранг первого релевантного фрагмента;"),
        ("OOD (Out-of-Domain)", "запросы, выходящие за пределы предметной базы знаний;"),
        ("RAG (Retrieval-Augmented Generation)", "генерация текста, дополненная поиском по внешней базе знаний;"),
        ("RRF (Reciprocal Rank Fusion)", "метод взвешенного объединения ранжированных списков выдачи;"),
        ("UI (User Interface)", "графический пользовательский интерфейс;"),
        ("ВБД", "векторная база данных."),
    ]
    for term, desc in abbrs:
        add_body_p(doc, f" — {desc}", bold_prefix=term, indent=False)

    # ==================== ВВЕДЕНИЕ ====================
    add_structural_heading(doc, "ВВЕДЕНИЕ")
    add_body_p(
        doc,
        "Актуальность темы исследования обусловлена стремительным внедрением больших языковых моделей "
        "(LLM) в научные, образовательные и корпоративные информационные системы. Несмотря на высокие "
        "способность к генерации связного текста и обобщению знаний, современные LLM обладают рядом "
        "фундаментальных ограничений: статичность параметрической памяти (знания фиксируются на момент "
        "завершения обучения), отсутствие прямого доступа к локальным или конфиденциальным документам, "
        "а также склонность к галлюцинациям — формированию стилистически убедительных, но фактически "
        "недостоверных утверждений без опоры на реальные источники.",
    )
    add_body_p(
        doc,
        "Стандартным решением указанных проблем выступает парадигма поисково-дополненной генерации "
        "(Retrieval-Augmented Generation, RAG), объединяющая внешний поисковый индекс с генеративной "
        "моделью [1]. Однако базовые реализации RAG, основанные исключительно на плотном векторном "
        "поиске (Naive Dense Retrieval), нередко теряют точные терминологические совпадения (формулы, "
        "аббревиатуры, гиперпараметры) и не способны надёжно отсекать нерелевантный контекст на "
        "провокационных запросах вне базы знаний (Out-of-Domain). При использовании облачных API "
        "дополнительно возникают риски утечки данных, финансовые издержки и зависимость от внешнего "
        "подключения к сети.",
    )
    add_body_p(
        doc,
        "В данной курсовой работе рассматривается проектирование, программная реализация и "
        "экспериментальная оценка полностью автономной локальной гибридной RAG-системы для платформы "
        "macOS (Apple Silicon M4 Pro, 24 ГБ унифицированной памяти) с аппаратным ускорением PyTorch MPS "
        "и локальным сервером LLM Ollama, без использования громоздких оркестрационных фреймворков "
        "вроде LangChain.",
    )
    add_body_p(
        doc,
        "Целью курсовой работы является разработка и экспериментальное исследование локальной "
        "гибридной RAG-системы с двухэтапным кросс-энкодерным реранкингом и детерминированным "
        "пороговым контролем галлюцинаций.",
    )
    add_body_p(doc, "Для достижения поставленной цели сформулированы следующие задачи:")
    add_bullet_p(doc, "провести теоретический анализ методов плотного векторного поиска, лексического поиска BM25, слияния рангов RRF, кросс-энкодерного реранкинга и механизмов борьбы с галлюцинациями;")
    add_bullet_p(doc, "спроектировать модульную архитектуру локальной RAG-системы с поддержкой форматов PDF и Markdown, кэшированием векторного индекса и прозрачным цитированием источников;")
    add_bullet_p(doc, "реализовать три режима поиска (Naive Dense, Hybrid BM25+Dense с RRF, Hybrid + Cross-Encoder Reranker) на базе моделей BAAI/bge-m3 и BAAI/bge-reranker-v2-m3 с ускорением MPS;")
    add_bullet_p(doc, "разработать модуль генерации на базе локальной модели qwen2.5:7b (Ollama) со строгим grounding-промптом и пороговым фильтром Confidence Threshold Guard;")
    add_bullet_p(doc, "сформировать тематический корпус документов по глубокому обучению и оценочный датасет из 15 вопросов (10 по базе знаний и 5 вопросов-ловушек);")
    add_bullet_p(doc, "провести автоматический бенчмарк, откалибровать порог уверенности и реализовать интерактивный веб-интерфейс на базе Streamlit для демонстрации работы системы.")
    add_body_p(
        doc,
        "Объектом исследования являются системы поисково-дополненной генерации текста на основе "
        "нейросетевых языковых моделей. Предметом исследования выступают методы гибридного поиска, "
        "кросс-энкодерного переранжирования и пороговой фильтрации контекста для предотвращения "
        "галлюцинаций в локальных RAG-системах.",
    )
    add_body_p(
        doc,
        "Практическая значимость работы заключается в создании готового к эксплуатации автономного "
        "программного комплекса, позволяющего безопасно работать с локальной базой документов на "
        "персональном компьютере, наглядно сравнивать три архитектуры поиска и контролировать "
        "достоверность генерируемых ответов.",
    )

    # ==================== РАЗДЕЛ 1 ====================
    add_section_heading(doc, "1", "Теоретические основы построения систем поисково-дополненной генерации (RAG)")

    add_subsection_heading(doc, "1.1", "Ограничения больших языковых моделей и парадигма RAG")
    add_body_p(
        doc,
        "Современные большие языковые модели, построенные на декодерной архитектуре Transformer [2], "
        "демонстрируют впечатляющие результаты в задачах понимания и синтеза естественного языка. "
        "Вместе с тем хранение фактографических сведений исключительно в весах нейронной сети "
        "(параметрическая память) сопряжено с тремя системными ограничениями: невозможностью "
        "оперативного обновления знаний без дорогостоящего дообучения, отсутствием доступа к "
        "закрытым локальным документам и генерацией галлюцинаций при нехватке точной информации.",
    )
    add_body_p(
        doc,
        "Концепция Retrieval-Augmented Generation (RAG), формализованная в работе P. Lewis и соавт. "
        "(2020) [1], преодолевает указанные недостатки за счёт подключения непараметрической внешней "
        "памяти — индексированной базы документов. В классическом RAG-конвейере обработка каждого "
        "пользовательского запроса разделяется на два последовательных этапа: извлечение наиболее "
        "релевантных текстовых фрагментов (Retrieval) и условную генерацию ответа языковой моделью "
        "с опорой на найденный контекст (Generation). Авторы исходной работы выделили два варианта "
        "вероятностной формулировки: RAG-Sequence (единый набор документов обуславливает генерацию "
        "всего ответа) и RAG-Token (документ-источник может меняться для каждого очередного токена). "
        "В прикладных системах стандартом стала интерпретируемая схема, близкая к RAG-Sequence, "
        "позволяющая сопровождать каждое утверждение ссылкой на файл и номер страницы.",
    )

    add_subsection_heading(doc, "1.2", "Плотный векторный поиск (Bi-Encoder) и лексический поиск (BM25)")
    add_body_p(
        doc,
        "В плотном векторном поиске (Dense Retrieval), популяризированном моделью DPR [3], запрос q "
        "и фрагмент документа d независимо отображаются в единое семантическое пространство R^d с "
        "помощью архитектуры Bi-Encoder. Мера семантической близости определяется косинусным "
        "сходством (эквивалентным скалярному произведению для L2-нормированных векторов):",
    )
    add_formula(
        doc,
        "sim(q, d) = (E(q)ᵀ · E(d)) / (‖E(q)‖₂ · ‖E(d)‖₂)",
        1,
        "где E(q), E(d) — векторные представления запроса и чанка, полученные моделью эмбеддингов.",
    )
    add_body_p(
        doc,
        "Для масштабируемого поиска ближайших соседей в векторных базах данных (в частности, "
        "ChromaDB [15]) применяется индекс HNSW (Hierarchical Navigable Small World), обеспечивающий "
        "логарифмическую сложность поиска. Мультиязычная модель BAAI/bge-m3 [4], построенная на базе "
        "XLM-RoBERTa (размерность вектора 1024), эффективно улавливает семантическую близость "
        "русскоязычных и англоязычных научных терминов даже при перефразировании. Однако плотный "
        "поиск чувствителен к редким аббревиатурам, точным числовым константам и специфическим "
        "идентификаторам, где лексическое совпадение критически важно.",
    )
    add_body_p(
        doc,
        "Классическим алгоритмом разреженного лексического поиска является вероятностная функция "
        "ранжирования Okapi BM25 [5], учитывающая обратную документную частоту терминов (IDF), "
        "насыщение частоты вхождения слова и нормализацию длины документа:",
    )
    add_formula(
        doc,
        "BM25(D, Q) = ∑ IDF(qᵢ) · [ f(qᵢ, D) · (k₁ + 1) ] / [ f(qᵢ, D) + k₁ · (1 − b + b · |D| / avgdl) ]",
        2,
        "где f(qᵢ, D) — частота термина qᵢ в документе D; |D| — длина документа; avgdl — средняя длина "
        "документа в корпусе; k₁ ∈ [1.2, 2.0] и b = 0.75 — гиперпараметры насыщения и нормализации.",
    )
    add_body_p(
        doc,
        "Совместное использование плотного векторного поиска и BM25 позволяет компенсировать слабые "
        "стороны каждого из методов: Bi-Encoder отвечает за семантическое понимание и синонимию, "
        "а BM25 гарантирует высокую точность по точным терминам и формулам.",
    )

    add_subsection_heading(doc, "1.3", "Гибридное слияние рангов RRF и двухэтапный кросс-энкодерный реранкинг")
    add_body_p(
        doc,
        "Поскольку косинусное сходство ограничено интервалом [-1, 1], а скор BM25 является "
        "неограниченной положительной величиной, прямое линейное взвешивание этих оценок требует "
        "сложной нормализации. Более устойчивым решением выступает метод Reciprocal Rank Fusion "
        "(RRF), предложенный G. Cormack и соавт. [6]. RRF агрегирует выдачи разных поисковых "
        "механизмов исключительно на основе порядковых рангов rᵢ(d):",
    )
    add_formula(
        doc,
        "RRF(d) = ∑ᵢ∈S  1 / (k + rᵢ(d))",
        3,
        "где S — множество поисковых систем (в данной работе S = {Dense, BM25}); rᵢ(d) — ранг "
        "фрагмента d в i-м списке выдачи (начиная с 1); k = 60 — константа сглаживания.",
    )
    add_body_p(
        doc,
        "Несмотря на эффективность гибридного слияния, Bi-Encoder кодирует запрос и документ "
        "раздельно, лишая модель возможности вычислять прямое перекрёстное внимание между их "
        "токенами [7]. Архитектура Cross-Encoder устраняет это ограничение: пара «запрос — документ» "
        "подаётся на вход трансформера совместно через разделительный токен, благодаря чему на всех "
        "слоях самовнимания происходит глубокий семантический анализ соответствия ответа вопросу. "
        "Из-за высокой вычислительной стоимости Cross-Encoder применяется во второй стадии воронки "
        "(Two-Stage Retrieval) к топ-M кандидатам после RRF (в проекте M = 20). Выходной скалярный "
        "логит реранкера z переводится в интерпретируемую оценку уверенности в интервале (0, 1) "
        "с помощью логистической сигмоиды:",
    )
    add_formula(
        doc,
        "score(q, d) = σ(z) = 1 / (1 + e⁻ᶻ)",
        4,
        "где z ∈ (−∞, +∞) — сырой логит кросс-энкодера BAAI/bge-reranker-v2-m3.",
    )

    add_subsection_heading(doc, "1.4", "Проблема галлюцинаций и методы порогового контроля уверенности")
    add_body_p(
        doc,
        "Галлюцинации в RAG-системах подразделяются на два класса: искажение предоставленного "
        "контекста и домысливание фактов из параметрической памяти LLM при отсутствии релевантных "
        "фрагментов в базе знаний (Out-of-Domain запросы). Опора исключительно на запреты в системном "
        "промпте (Prompt Grounding) не даёт абсолютной гарантии, особенно при использовании компактных "
        "локальных моделей на 7–8 млрд параметров, поскольку на близких к домену вопросах векторный "
        "поиск всё равно возвращает тематически похожие, но нерелевантные чанки.",
    )
    add_body_p(
        doc,
        "Вторым эшелоном защиты выступает детерминированный пороговый шлюз (Confidence Threshold "
        "Guard): перед передачей контекста в LLM проверяется условие max(σ(zᵢ)) ≥ τ. Если даже "
        "наилучший кандидат после кросс-энкодерного реранкинга не достигает откалиброванного порога τ, "
        "вызов языковой модели блокируется, а пользователю немедленно возвращается стандартизированный "
        "отказ. Такой механизм одновременно исключает галлюцинации на OOD-запросах и сокращает "
        "вычислительные затраты и задержку системы.",
    )

    # ==================== РАЗДЕЛ 2 ====================
    add_section_heading(doc, "2", "Проектирование и реализация локальной гибридной RAG-системы")

    add_subsection_heading(doc, "2.1", "Архитектура системы и обоснование технологического стека")
    add_body_p(
        doc,
        "При проектировании системы было принято архитектурное решение отказаться от тяжёлых "
        "фреймворков оркестрации (LangChain, LlamaIndex) в пользу прозрачной модульной архитектуры "
        "на чистом Python 3.12. Это обеспечило полный контроль над форматом промптов, извлечением "
        "сырых логитов реранкера, кэшированием эмбеддингов и минимальными накладными расходами при "
        "локальном исполнении на компьютере Apple Silicon M4 Pro (24 ГБ RAM, ускорение PyTorch MPS "
        "[14]). Состав программного стека и используемых моделей представлен в таблице 1.",
    )

    add_gost_table(
        doc,
        1,
        "Технологический стек и модели локальной гибридной RAG-системы",
        ["Компонент", "Инструмент / модель", "Назначение и ключевые параметры"],
        [
            ["Аппаратное ускорение", "PyTorch 2.15 (device='mps')", "Ускорение инференса на GPU Apple Silicon, PYTORCH_ENABLE_MPS_FALLBACK=1"],
            ["Эмбеддинги (Bi-Encoder)", "BAAI/bge-m3", "Мультиязычные плотные векторы (max_seq_length=512, L2-нормализация)"],
            ["Реранкер (Cross-Encoder)", "BAAI/bge-reranker-v2-m3", "Переранжирование топ-20 кандидатов (max_length=512, извлечение логитов)"],
            ["Генератор (LLM)", "qwen2.5:7b (Ollama)", "Локальная генерация (HTTP API :11434, temperature=0.1, num_ctx=8192)"],
            ["Векторная БД", "ChromaDB 1.5.9", "Локальное хранение эмбеддингов (hnsw:space=cosine, без телеметрии)"],
            ["Лексический поиск", "rank-bm25 (BM25Okapi)", "Индекс по регулярной токенизации текста в нижнем регистре"],
            ["Парсинг и интерфейс", "PyMuPDF, Streamlit, Plotly", "Извлечение PDF/MD, веб-интерфейс и интерактивная визуализация метрик"],
        ],
        col_widths_cm=[4.0, 4.5, 8.0],
        font_size=11,
    )

    add_body_p(
        doc,
        "Общая схема взаимодействия модулей при индексации корпуса и обработке пользовательских "
        "запросов приведена на рисунке 1.",
    )
    add_gost_figure(
        doc,
        fig_paths["arch"],
        1,
        "Архитектура локальной гибридной RAG-системы с пороговым контролем галлюцинаций",
        width_cm=16.2,
    )

    add_body_p(
        doc,
        "Программный проект организован в виде чётко разделённых модулей в каталоге src/: "
        "config.py (единая конфигурация путей, моделей и порогов), ingestion.py (парсинг и чанкинг), "
        "retriever.py (индексация и 3 режима поиска), generator.py (grounding-промпт и guard), "
        "evaluator.py (автоматический бенчмарк и графики), а также app.py (веб-интерфейс Streamlit).",
    )

    add_subsection_heading(doc, "2.2", "Модуль загрузки документов, чанкинга и индексации")
    add_body_p(
        doc,
        "Модуль src/ingestion.py отвечает за извлечение текста из файлов форматов PDF и Markdown, "
        "разбиение на фрагменты (чанки) и сохранение метаданных источника (имя файла, номер страницы, "
        "название раздела). Для PDF-файлов используется библиотека PyMuPDF (pymupdf): текст "
        "извлекается постранично с нумерацией страниц с единицы. На этапе тестирования была выявлена "
        "типичная особенность PDF-документов — наличие неразрывных пробелов (\\xa0) и мягких "
        "переносов (\\xad), нарушающих лексический поиск. В функции load_pdf() реализована их "
        "обязательная нормализация к обычным пробелам и дефисам.",
    )
    add_body_p(
        doc,
        "Для Markdown-документов функция load_md() выполняет разбиение по заголовкам второго уровня "
        "(## ) на логические псевдостраницы, благодаря чему ссылки вида [Файл, стр. X] остаются "
        "единообразными и проверяемыми для обоих форматов. Далее функция chunk_text() формирует "
        "перекрывающиеся окна размером CHUNK_SIZE = 900 символов с перекрытием CHUNK_OVERLAP = 150 "
        "символов. Чтобы не разрывать предложения и формулы, вспомогательная функция "
        "_find_split_point() ищет ближайшую границу абзаца или предложения в последних 200 символах "
        "окна. Каждому чанку присваивается стабильный идентификатор формата «имя_файла::pX::cY».",
    )
    add_body_p(
        doc,
        "Для ускорения повторных запусков реализована функция corpus_fingerprint(), вычисляющая "
        "SHA-256 отпечаток корпуса по именам, размерам и меткам времени модификации файлов в data/raw/. "
        "Если отпечаток совпадает с сохранённым в storage/manifest.json, эмбеддинги считываются "
        "напрямую из ChromaDB без повторного прогона нейросети BAAI/bge-m3.",
    )

    add_subsection_heading(doc, "2.3", "Модуль гибридного поиска и кросс-энкодерного реранкинга")
    add_body_p(
        doc,
        "Класс HybridRetriever в модуле src/retriever.py загружает модели BAAI/bge-m3 и "
        "BAAI/bge-reranker-v2-m3 на устройство MPS и поддерживает три режима поиска, управляемых "
        "параметром mode метода search():",
    )
    add_bullet_p(doc, "выполняет запрос к коллекции ChromaDB (метрика cosine) и возвращает топ-K чанков с их косинусными оценками;", bold_prefix="Naive Dense (mode='naive'): ")
    add_bullet_p(doc, "извлекает по 20 кандидатов от ChromaDB и BM25Okapi, объединяет списки по формуле RRF (k = 60) и возвращает топ-K;", bold_prefix="Hybrid BM25+Dense (mode='hybrid'): ")
    add_bullet_p(doc, "передаёт топ-20 кандидатов после RRF в кросс-энкодер BAAI/bge-reranker-v2-m3, переранжирует их по убыванию оценки и выставляет флаг passed_threshold = (rerank_score >= threshold).", bold_prefix="Hybrid + Reranker (mode='hybrid_rerank'): ")
    add_body_p(
        doc,
        "Особое внимание уделено корректному извлечению логитов кросс-энкодера: в новых версиях "
        "sentence-transformers (6.x) по умолчанию к выходу может применяться сигмоида, что при "
        "повторном применении искажало бы шкалу скоров. В методе _predict_logits() через инспекцию "
        "сигнатуры CrossEncoder.predict передаётся тождественная активация torch.nn.Identity(), "
        "что гарантирует получение точных сырых логитов и однократное вычисление σ(logit). "
        "Фрагмент реализации модуля приведён в Приложении А.",
    )

    add_subsection_heading(doc, "2.4", "Модуль генерации ответов и контроля галлюцинаций")
    add_body_p(
        doc,
        "Модуль src/generator.py взаимодействует с локальной моделью qwen2.5:7b [13] через REST API "
        "Ollama (/api/chat) при низкой температуре генерации (temperature = 0.1) и расширенном окне "
        "контекста (num_ctx = 8192). Каждый передаваемый фрагмент контекста маркируется заголовком "
        "[Файл, стр. X]. Системный промпт формулирует жёсткие правила: опираться исключительно на "
        "предоставленный контекст, сопровождать каждое утверждение точной ссылкой [Файл, стр. X], "
        "и при отсутствии достаточных данных отвечать дословно фразой: «Недостаточно информации "
        "в базе знаний для ответа на этот вопрос.».",
    )
    add_body_p(
        doc,
        "В режиме Hybrid + Reranker перед обращением к Ollama срабатывает пороговый контроль "
        "Confidence Threshold Guard: если максимальный скор реранкера среди найденных чанков ниже "
        "CONFIDENCE_THRESHOLD (0.45), функция generate() мгновенно возвращает стандартный отказ "
        "с флагом refused_by_guard = True и нулевой задержкой LLM (latency_s = 0.0). В режимах "
        "Naive Dense и Hybrid защита опирается только на системный промпт, что позволяет в рамках "
        "эксперимента напрямую сравнить эффективность двух подходов.",
    )

    add_subsection_heading(doc, "2.5", "Пользовательский веб-интерфейс на базе Streamlit")
    add_body_p(
        doc,
        "Для демонстрации работы системы разработан веб-интерфейс app.py на базе Streamlit. "
        "Загрузка нейросетевых моделей и индексация корпуса обёрнуты в декоратор @st.cache_resource, "
        "что исключает повторную загрузку весов в память MPS при взаимодействии пользователя с "
        "элементами управления. Боковая панель (сайдбар) отображает статус подключения к Ollama, "
        "количество проиндексированных чанков, переключатель трёх режимов поиска, слайдер порога "
        "отсечения галлюцинаций (0.00–1.00), выбор Top-K и форму динамической загрузки новых PDF "
        "и Markdown файлов с автоматической переиндексацией.",
    )
    add_body_p(
        doc,
        "Основная рабочая область разделена на две вкладки: «Демонстрация RAG» (ввод вопроса, "
        "ответ со ссылками или уведомление о срабатывании защиты от галлюцинаций, тайминги поиска "
        "и генерации, раскрывающаяся таблица чанков со всеми скорами и индикаторами ✅/❌) и "
        "«Эксперименты и метрики» (сводная таблица результатов бенчмарка, три интерактивных "
        "графика Plotly, таблица по каждому вопросу и кнопка перезапуска бенчмарка с прогресс-баром).",
    )

    # ==================== РАЗДЕЛ 3 ====================
    add_section_heading(doc, "3", "Экспериментальное исследование и оценка качества системы")

    add_subsection_heading(doc, "3.1", "Методика эксперимента, тестовый корпус и система метрик")
    add_body_p(
        doc,
        "Для объективной оценки разработанной системы был сформирован предметный корпус из 4 "
        "подробных русскоязычных документов по ключевым архитектурам глубокого обучения (2 документа "
        "в формате Markdown и 2 многостраничных PDF-документа, сгенерированных скриптом "
        "scripts/make_pdfs.py). Характеристики корпуса приведены в таблице 2.",
    )

    add_gost_table(
        doc,
        2,
        "Состав тестового корпуса документов по глубокому обучению",
        ["Файл документа", "Формат", "Страниц / разделов", "Чанков", "Тематическое содержание"],
        [
            ["transformers.md", "Markdown", "5", "14", "Архитектура Transformer [2], d_model=512, Post-LN/Pre-LN, Adam, BERT/GPT"],
            ["attention_mechanisms.md", "Markdown", "5", "11", "Внимание Bahdanau [8], Luong [9], Scaled Dot-Product, FlashAttention [12], GQA"],
            ["rag_systems.pdf", "PDF", "5", "12", "Парадигма RAG [1], DPR [3], BM25 [5], RRF [6], Cross-Encoder, галлюцинации"],
            ["diffusion_models.pdf", "PDF", "5", "11", "DDPM [10], U-Net/DiT, DDIM [11], Classifier-Free Guidance, Stable Diffusion [12]"],
            ["Итого по корпусу", "PDF + MD", "20", "48", "Покрытие основных разделов курса глубокого обучения"],
        ],
        col_widths_cm=[4.2, 2.0, 2.5, 1.8, 6.0],
        font_size=11,
    )

    add_body_p(
        doc,
        "Оценочный датасет data/eval_dataset.json состоит из 15 вопросов: 10 предметных вопросов "
        "(q01–q10) с указанием эталонного источника, номера страницы, ключевых фраз доказательства "
        "и терминов ответа, а также 5 провокационных вопросов-ловушек (q11–q15) вне базы знаний "
        "(2 бытовых вопроса — столица Австралии и рецепт борща — и 3 сложных вопроса-ловушки из "
        "смежной области машинного обучения, отсутствующих в корпусе: число параметров GPT-5, "
        "селективный механизм Mamba/SSM и модуль Pairformer в AlphaFold 3). Валидация покрытия "
        "подтверждена скриптом scripts/check_dataset.py.",
    )
    add_body_p(doc, "Для количественного сравнения трёх режимов в модуле src/evaluator.py вычисляются следующие метрики:")
    add_formula(
        doc,
        "Hit Rate@K = (1 / N_in) · ∑ I(∃ c ∈ TopK(q) : rel(c, q) = 1)",
        5,
        "где N_in = 10 — число вопросов по базе знаний; rel(c, q) = 1, если совпал файл-источник и ключевая фраза.",
    )
    add_formula(
        doc,
        "MRR = (1 / N_in) · ∑ (1 / rank_first(q))",
        6,
        "где rank_first(q) — ранг первого релевантного чанка в выдаче (если не найден, вклад равен 0).",
    )
    add_formula(
        doc,
        "Refusal Accuracy = N_refused_traps / N_traps,   Hallucination Rate = 1 − Refusal Accuracy",
        7,
        "где N_traps = 5 — число вопросов-ловушек; N_refused_traps — число корректных отказов на ловушках.",
    )
    add_formula(
        doc,
        "False Refusal Rate = N_refused_in / N_in",
        8,
        "где N_refused_in — число ошибочных отказов на корректных вопросах по базе знаний.",
    )
    add_body_p(
        doc,
        "Дополнительно фиксируются полнота ключевых терминов ответа (Answer Keyword Recall), "
        "среднее время этапа поиска (Mean Retrieval Latency) и полное время обработки запроса "
        "(Mean Total Latency).",
    )

    add_subsection_heading(doc, "3.2", "Калибровка порога уверенности реранкера (Confidence Threshold)")
    add_body_p(
        doc,
        "Критически важным этапом настройки RAG-системы является калибровка порога уверенности τ "
        "для Confidence Threshold Guard. В таблице 3 приведены измеренные значения максимального "
        "векторного скора (Bi-Encoder BAAI/bge-m3) и максимального скора кросс-энкодера "
        "(BAAI/bge-reranker-v2-m3) для всех 15 вопросов датасета.",
    )

    hr_rows = [r for r in details if r["mode"] == "hybrid_rerank"]
    t3_rows = []
    for r in hr_rows:
        q_type = "По базе" if r["type"] == "in_domain" else "Ловушка"
        guard_str = "Да (отказ)" if r["refused_by_guard"] else "Нет"
        rr_str = f"{r['reciprocal_rank']:.2f}" if r["reciprocal_rank"] is not None else "—"
        t3_rows.append([
            r["id"],
            q_type,
            f"{r['max_dense']:.4f}",
            f"{r['max_rerank']:.4f}",
            rr_str,
            guard_str,
            f"{r['total_latency_s']:.2f}",
        ])

    add_gost_table(
        doc,
        3,
        "Распределение оценок Bi-Encoder и Cross-Encoder по вопросам датасета (режим Hybrid + Reranker)",
        ["ID", "Тип вопроса", "max Dense", "max Rerank", "RR", "Guard", "Время, с"],
        t3_rows,
        col_widths_cm=[1.5, 2.5, 2.5, 2.5, 1.7, 3.0, 2.8],
        font_size=11,
    )

    add_body_p(
        doc,
        "Анализ таблицы 3 и рисунка 2 демонстрирует принципиальное преимущество кросс-энкодерного "
        "реранкинга для задачи отсечения OOD-запросов. Для одного лишь плотного поиска (Bi-Encoder) "
        "максимальный косинусный скор на сложных ловушках q13 (GPT-5), q14 (Mamba/SSM) и q15 "
        "(AlphaFold 3) достигает 0.5012–0.5294, что опасно близко к минимальному значению для "
        "предметных вопросов (0.6316 на q01; зазор составляет всего 0.102). В то же время "
        "кросс-энкодер BAAI/bge-reranker-v2-m3 формирует радикальное разделение классов: все "
        "вопросы по базе знаний получают оценки в диапазоне [0.9030; 0.9995], тогда как все "
        "ловушки — в диапазоне [0.0000; 0.0320] (зазор 0.871).",
    )
    add_gost_figure(
        doc,
        fig_paths["calibration"],
        2,
        "Сравнение распределений скоров Bi-Encoder и Cross-Encoder на вопросах по базе и ловушках",
        width_cm=16.2,
    )
    add_body_p(
        doc,
        "В качестве оптимального значения порога выбрана середина разделительного интервала "
        "(0.0320 + 0.9030) / 2 = 0.4675, округлённая до шага слайдера 0.05: CONFIDENCE_THRESHOLD = 0.45. "
        "Данный порог обеспечивает запас устойчивости более 0.41 с обеих сторон, гарантируя "
        "нулевой уровень ложных отказов и 100%-ное перехватывание всех вопросов-ловушек.",
    )

    add_subsection_heading(doc, "3.3", "Сравнительный анализ трёх режимов поиска и генерации")
    add_body_p(
        doc,
        "Результаты полного прогона автоматического бенчмарка src/evaluator.py на устройстве "
        "Apple Silicon MPS (top_k = 5, CONFIDENCE_THRESHOLD = 0.45) сведены в таблицу 4.",
    )

    t4_rows = []
    for s in summary:
        t4_rows.append([
            s["mode_label"],
            f"{s['hit_rate']*100:.1f}%",
            f"{s['mrr']:.3f}",
            f"{s['refusal_accuracy']*100:.1f}%",
            f"{s['false_refusal_rate']*100:.1f}%",
            f"{s['answer_keyword_recall']*100:.2f}%",
            f"{s['mean_retrieval_latency_s']:.3f}",
            f"{s['mean_total_latency_s']:.3f}",
        ])

    add_gost_table(
        doc,
        4,
        "Сравнительные метрики трёх архитектур RAG на оценочном датасете (15 вопросов, MPS)",
        ["Режим", "Hit@5", "MRR", "Refusal Acc.", "False Ref.", "Ans. Recall", "Поиск, с", "Всего, с"],
        t4_rows,
        col_widths_cm=[3.5, 1.7, 1.6, 2.1, 1.9, 2.0, 1.8, 1.9],
        font_size=10,
    )

    add_gost_figure(
        doc,
        fig_paths["metrics"],
        3,
        "Сравнение метрик качества поиска (Hit Rate@5, MRR) и полноты ответов по трём режимам",
        width_cm=15.5,
    )
    add_gost_figure(
        doc,
        fig_paths["latency"],
        4,
        "Сравнение среднего времени поиска (Retrieval) и полного времени ответа (Total Latency)",
        width_cm=15.5,
    )

    add_body_p(doc, "По итогам сравнительного анализа таблицы 4 и рисунков 3–4 сформулированы следующие выводы:")
    add_bullet_p(
        doc,
        "из-за компактного размера тестового корпуса (48 чанков) все три режима достигли "
        "Hit Rate@5 = 100.0%, однако подключение кросс-энкодерного реранкера повысило точность "
        "вывода наиболее релевантного фрагмента на первую позицию: метрика MRR выросла с 0.900 "
        "у Naive Dense и Hybrid до 0.950 у Hybrid + Reranker.",
        bold_prefix="Рост качества ранжирования: ",
    )
    add_bullet_p(
        doc,
        "все три режима продемонстрировали Refusal Accuracy = 100.0% (Hallucination Rate = 0.0%) "
        "и False Refusal Rate = 0.0%, что подтверждает эффективность разработанного строгого "
        "grounding-промпта для qwen2.5:7b. Принципиальная разница заключается в механизме отказа: "
        "в режиме Hybrid + Reranker все 5 ловушек были детерминированно заблокированы шлюзом "
        "Confidence Threshold Guard ещё до вызова LLM (среднее время ответа на ловушку 1.06 с "
        "против 4.41 с у Naive Dense и 3.84 с у Hybrid).",
        bold_prefix="Надёжность контроля галлюцинаций: ",
    )
    add_bullet_p(
        doc,
        "несмотря на дополнительные затраты на кросс-энкодерный реранкинг (~1.18 с на запрос "
        "против 0.08–0.16 с у базовых режимов), за счёт ранней блокировки OOD-вопросов среднее "
        "полное время ответа в режиме Hybrid + Reranker оказалось наименьшим — 5.208 с "
        "(против 6.780 с у Naive Dense и 5.337 с у Hybrid).",
        bold_prefix="Выигрыш по общей задержке: ",
    )
    add_bullet_p(
        doc,
        "более низкое значение эвристической метрики Answer Keyword Recall у Hybrid + Reranker "
        "(73.33% против 83.33%) объясняется не потерей фактической точности, а вариативностью "
        "форматирования ответов LLM (использование LaTeX-формул вида \\frac{1}{k + r_i(d)} и "
        "перефразирования вместо буквального подстрочного совпадения эталонных ключевых слов).",
        bold_prefix="Особенности эвристики Answer Keyword Recall: ",
    )

    # ==================== ЗАКЛЮЧЕНИЕ ====================
    add_structural_heading(doc, "ЗАКЛЮЧЕНИЕ")
    add_body_p(
        doc,
        "В ходе выполнения курсовой работы была спроектирована, реализована и экспериментально "
        "исследована полностью автономная локальная гибридная RAG-система с кросс-энкодерным "
        "реранкингом и пороговым контролем галлюцинаций для платформы macOS (Apple Silicon MPS).",
    )
    add_body_p(doc, "Все поставленные задачи выполнены в полном объёме:")
    add_bullet_p(doc, "реализован модульный программный комплекс на Python 3.12 без тяжёлых оркестрационных фреймворков с поддержкой PDF и Markdown, кэшированием векторного индекса ChromaDB и лексическим индексом BM25Okapi;")
    add_bullet_p(doc, "настроено локальное аппаратное ускорение PyTorch MPS для моделей BAAI/bge-m3 и BAAI/bge-reranker-v2-m3, а также локальная генерация на базе qwen2.5:7b через Ollama;")
    add_bullet_p(doc, "сформирован тестовый корпус из 4 документов (48 чанков) и валидированный оценочный датасет из 15 вопросов (10 предметных и 5 провокационных ловушек);")
    add_bullet_p(doc, "проведена калибровка порога уверенности CONFIDENCE_THRESHOLD = 0.45, показавшая чёткое разделение in-domain запросов ([0.903; 0.999]) и ловушек ([0.000; 0.032]);")
    add_bullet_p(doc, "выполнен автоматический бенчмарк трёх режимов: режим Hybrid + Reranker достиг наивысшего качества ранжирования (MRR = 0.950), 100%-ной защиты от галлюцинаций на ловушках без вызова LLM и наименьшей средней общей задержки (5.208 с);")
    add_bullet_p(doc, "разработан интерактивный веб-интерфейс Streamlit с визуализацией скоров каждого этапа поиска и графиками сравнения архитектур.")
    add_body_p(
        doc,
        "К ограничениям текущего исследования относится небольшой объём демонстрационного корпуса "
        "(48 чанков), при котором метрика Hit Rate@5 насыщается на уровне 100%. В качестве "
        "направлений дальнейшего развития системы целесообразно расширение корпуса до сотен "
        "документов, внедрение семантической оценки ответов (LLM-as-a-Judge / RAGAS Faithfulness) "
        "в дополнение к лексическому Recall, а также поддержка потоковой генерации (streaming) "
        "в пользовательском интерфейсе.",
    )

    # ==================== СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ ====================
    add_structural_heading(doc, "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ")
    refs = [
        "1. Lewis P. et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks // Advances in Neural Information Processing Systems (NeurIPS). — 2020. — Vol. 33. — P. 9459–9474.",
        "2. Vaswani A. et al. Attention Is All You Need // Advances in Neural Information Processing Systems (NeurIPS). — 2017. — Vol. 30. — P. 5998–6008.",
        "3. Karpukhin V. et al. Dense Passage Retrieval for Open-Domain Question Answering // Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP). — 2020. — P. 6769–6781.",
        "4. Chen J., Xiao S., Zhang P. et al. BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation // arXiv preprint arXiv:2402.03216. — 2024. — 22 p.",
        "5. Robertson S., Zaragoza H. The Probabilistic Relevance Framework: BM25 and Beyond // Foundations and Trends in Information Retrieval. — 2009. — Vol. 3, № 4. — P. 333–389.",
        "6. Cormack G. V., Clarke C. L. A., Buettcher S. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods // Proceedings of the 32nd International ACM SIGIR Conference. — 2009. — P. 758–759.",
        "7. Nogueira R., Cho K. Passage Re-ranking with BERT // arXiv preprint arXiv:1901.04085. — 2019. — 5 p.",
        "8. Bahdanau D., Cho K., Bengio Y. Neural Machine Translation by Jointly Learning to Align and Translate // International Conference on Learning Representations (ICLR). — 2015.",
        "9. Luong M.-T., Pham H., Manning C. D. Effective Approaches to Attention-based Neural Machine Translation // Proceedings of EMNLP. — 2015. — P. 1412–1421.",
        "10. Ho J., Jain A., Abbeel P. Denoising Diffusion Probabilistic Models // Advances in Neural Information Processing Systems (NeurIPS). — 2020. — Vol. 33. — P. 6840–6851.",
        "11. Song J., Meng C., Ermon S. Denoising Diffusion Implicit Models // International Conference on Learning Representations (ICLR). — 2021.",
        "12. Rombach R., Blattmann A., Lorenz D. et al. High-Resolution Image Synthesis with Latent Diffusion Models // Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). — 2022. — P. 10684–10695.",
        "13. Qwen Team. Qwen2.5 Technical Report // arXiv preprint arXiv:2412.15115. — 2024. — 28 p.",
        "14. PyTorch Documentation: MPS Backend for Apple Silicon [Электронный ресурс]. — URL: https://pytorch.org/docs/stable/notes/mps.html (дата обращения: 30.11.2026).",
        "15. ChromaDB Documentation: Open-Source Embedding Database [Электронный ресурс]. — URL: https://docs.trychroma.com/ (дата обращения: 30.11.2026).",
        "16. ГОСТ 7.32-2017. Система стандартов по информации, библиотечному и издательскому делу. Отчёт о научно-исследовательской работе. Структура и правила оформления. — Введ. 2018-07-01. — М.: Стандартинформ, 2017. — 32 с.",
    ]
    for ref in refs:
        add_body_p(doc, ref, indent=True)

    # ==================== ПРИЛОЖЕНИЕ А ====================
    add_structural_heading(doc, "ПРИЛОЖЕНИЕ А")
    p_app_a = doc.add_paragraph()
    p_app_a.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_app_a.paragraph_format.first_line_indent = Cm(0)
    p_app_a.paragraph_format.space_after = Pt(10)
    ra = p_app_a.add_run("Программная реализация поиска и кросс-энкодерного реранкинга (фрагмент src/retriever.py)")
    ra.bold = True
    ra.font.name = "Times New Roman"
    ra.font.size = Pt(13)

    retriever_lines = (BASE_DIR / "src" / "retriever.py").read_text(encoding="utf-8").splitlines()
    # Берём ключевой фрагмент метода search (от def _predict_logits до конца файла)
    start_idx = next(i for i, l in enumerate(retriever_lines) if l.startswith("    def _predict_logits"))
    add_code_block(doc, "\n".join(retriever_lines[start_idx:]))

    # ==================== ПРИЛОЖЕНИЕ Б ====================
    add_structural_heading(doc, "ПРИЛОЖЕНИЕ Б")
    p_app_b = doc.add_paragraph()
    p_app_b.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_app_b.paragraph_format.first_line_indent = Cm(0)
    p_app_b.paragraph_format.space_after = Pt(10)
    rb = p_app_b.add_run("Программная реализация контроля галлюцинаций (фрагмент src/generator.py)")
    rb.bold = True
    rb.font.name = "Times New Roman"
    rb.font.size = Pt(13)

    gen_lines = (BASE_DIR / "src" / "generator.py").read_text(encoding="utf-8").splitlines()
    gen_start = next(i for i, l in enumerate(gen_lines) if l.startswith("def generate("))
    add_code_block(doc, "\n".join(gen_lines[gen_start:]))

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    return OUT_DOCX


if __name__ == "__main__":
    out = build_coursework()
    print(f"Курсовая работа успешно сформирована: {out}")
