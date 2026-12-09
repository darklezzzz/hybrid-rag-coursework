"""Генерирует PDF-документы в data/raw из Markdown-исходников в scripts/corpus_src."""

import html
from pathlib import Path
import re
import sys

import pymupdf

BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "scripts" / "corpus_src"
OUT_DIR = BASE_DIR / "data" / "raw"

FONT_ARCHIVE_DIR = "/System/Library/Fonts/Supplemental"


def _inline_html(text: str) -> str:
    escaped = html.escape(text)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)


def _md_block_to_html(block: str) -> str:
    """Преобразует простой Markdown-раздел (заголовки, списки, формулы) в чистый HTML."""
    lines = block.strip().splitlines()
    parts: list[str] = []
    in_list = False

    def _close_list() -> None:
        nonlocal in_list
        if in_list:
            parts.append("</ul>")
            in_list = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            _close_list()
            continue
        if line.startswith("# "):
            _close_list()
            parts.append(f"<h1>{_inline_html(line[2:].strip())}</h1>")
        elif line.startswith("## "):
            _close_list()
            parts.append(f"<h2>{_inline_html(line[3:].strip())}</h2>")
        elif line.startswith("### "):
            _close_list()
            parts.append(f"<h3>{_inline_html(line[4:].strip())}</h3>")
        elif re.match(r"^(\-|\*|\d+\.)\s+", line):
            if not in_list:
                parts.append("<ul>")
                in_list = True
            item = re.sub(r"^(\-|\*|\d+\.)\s+", "", line)
            parts.append(f"<li>{_inline_html(item)}</li>")
        elif line.startswith("$$") and line.endswith("$$"):
            _close_list()
            parts.append(f"<p class='formula'>{html.escape(line)}</p>")
        else:
            _close_list()
            parts.append(f"<p>{_inline_html(line)}</p>")

    _close_list()
    return "\n".join(parts)


def _split_sections(md_text: str) -> list[str]:
    """Разбивает Markdown по заголовкам ## на отдельные страницы."""
    pattern = re.compile(r"^##\s+.+$", flags=re.MULTILINE)
    matches = list(pattern.finditer(md_text))
    if not matches:
        return [md_text]

    preamble = md_text[: matches[0].start()].strip()
    sections: list[str] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md_text)
        block = md_text[start:end].strip()
        if i == 0 and preamble:
            block = f"{preamble}\n\n{block}"
        sections.append(block)
    return sections


def render_pdf(md_path: Path, pdf_path: Path) -> int:
    """Рендерит один Markdown-файл в многостраничный PDF (один раздел = одна страница A4)."""
    md_text = md_path.read_text(encoding="utf-8")
    sections = _split_sections(md_text)

    css = """
    @font-face {
        font-family: "CorpusSans";
        src: url("Arial.ttf");
    }
    body {
        font-family: "CorpusSans", sans-serif;
        font-size: 10.5pt;
        line-height: 1.42;
        color: #111827;
    }
    h1 { font-size: 16pt; margin: 0 0 10pt 0; color: #0f172a; }
    h2 { font-size: 13pt; margin: 0 0 8pt 0; color: #1e3a8a; border-bottom: 1px solid #cbd5e1; padding-bottom: 3pt; }
    h3 { font-size: 11pt; margin: 8pt 0 4pt 0; }
    p { margin: 0 0 7pt 0; text-align: left; }
    p.formula { font-family: monospace; background: #f8fafc; padding: 4pt 6pt; text-align: left; }
    ul { margin: 2pt 0 8pt 14pt; padding: 0; }
    li { margin-bottom: 4pt; }
    """

    archive = pymupdf.Archive(FONT_ARCHIVE_DIR)
    doc = pymupdf.open()
    for sec in sections:
        page = doc.new_page(width=595, height=842)  # A4
        rect = pymupdf.Rect(42, 42, 553, 800)
        body_html = f"<body>{_md_block_to_html(sec)}</body>"
        spare, scale = page.insert_htmlbox(rect, body_html, css=css, archive=archive)
        if spare < 0:
            raise RuntimeError(
                f"Текст не поместился на страницу в {md_path.name}: spare={spare}, scale={scale}"
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(pdf_path)
    num_pages = len(doc)
    doc.close()
    return num_pages


def main() -> None:
    md_files = sorted(SRC_DIR.glob("*.md"))
    if not md_files:
        print("Нет файлов в scripts/corpus_src/", file=sys.stderr)
        sys.exit(1)

    for md_path in md_files:
        pdf_path = OUT_DIR / f"{md_path.stem}.pdf"
        pages = render_pdf(md_path, pdf_path)
        with pymupdf.open(pdf_path) as check_doc:
            first_text = check_doc[0].get_text("text").strip()
            if not any("\u0400" <= ch <= "\u04ff" for ch in first_text):
                raise RuntimeError(f"Кириллица не распознана в {pdf_path.name}!")
        print(f"Создан {pdf_path.name}: {pages} стр., кириллица проверена.")


if __name__ == "__main__":
    main()
