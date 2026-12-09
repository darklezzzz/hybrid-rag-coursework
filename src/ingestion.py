"""Загрузка PDF и Markdown документов, чанкинг с перекрытием и метаданными."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import pymupdf

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, RAW_DIR

SUPPORTED_EXTENSIONS = {".pdf", ".md"}


@dataclass(slots=True)
class Chunk:
    """Фрагмент документа с метаданными источника."""

    id: str
    text: str
    source: str
    page: int
    section: str


def load_pdf(path: Path) -> list[dict]:
    """Извлекает текст PDF постранично (нумерация страниц с 1)."""
    pages: list[dict] = []
    with pymupdf.open(path) as doc:
        for idx, page in enumerate(doc):
            raw_text = page.get_text("text")
            # Нормализуем неразрывные пробелы и мягкие переносы из PDF
            text = (
                raw_text.replace("\xa0", " ")
                .replace("\xad", "-")
                .replace("\u2011", "-")
                .strip()
            )
            if not text:
                continue
            pages.append(
                {
                    "page": idx + 1,
                    "section": f"Страница {idx + 1}",
                    "text": text,
                }
            )
    return pages


def load_md(path: Path) -> list[dict]:
    """Разбивает Markdown на псевдостраницы по заголовкам второго уровня (## )."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    heading_pattern = re.compile(r"^##\s+(.+)$", flags=re.MULTILINE)
    matches = list(heading_pattern.finditer(raw))
    if not matches:
        return [{"page": 1, "section": path.stem, "text": raw}]

    sections: list[dict] = []
    preamble = raw[: matches[0].start()].strip()
    # Если до первого ## есть только заголовок # ..., переносим его в первый раздел,
    # чтобы нумерация псевдостраниц соответствовала разделам ## (1..N).
    preamble_lines = [line.strip() for line in preamble.splitlines() if line.strip()]
    has_preamble_body = any(not line.startswith("# ") for line in preamble_lines)

    if has_preamble_body:
        sections.append({"page": 1, "section": "Введение", "text": preamble})

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        block = raw[start:end].strip()
        if i == 0 and preamble and not has_preamble_body:
            block = f"{preamble}\n\n{block}"
        if block:
            sections.append(
                {
                    "page": len(sections) + 1,
                    "section": match.group(1).strip(),
                    "text": block,
                }
            )
    return sections


def _find_split_point(text: str, start: int, end: int) -> int:
    """Подбирает границу разбиения по абзацу или предложению в конце окна."""
    window_start = max(start + 1, end - 200)
    tail = text[window_start:end]
    for sep in ("\n\n", ".\n", ". ", "! ", "? ", "\n", " "):
        pos = tail.rfind(sep)
        if pos != -1:
            candidate = window_start + pos + len(sep)
            if candidate > start:
                return candidate
    return end


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Разбивает текст на перекрывающиеся чанки по символам."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        raw_end = min(start + chunk_size, n)
        end = raw_end if raw_end == n else _find_split_point(cleaned, start, raw_end)
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return chunks


def list_raw_files(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Возвращает отсортированный список поддерживаемых файлов корпуса."""
    if not raw_dir.exists():
        return []
    return sorted(
        p
        for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def corpus_fingerprint(raw_dir: Path = RAW_DIR) -> str:
    """Вычисляет отпечаток корпуса по имени, размеру и времени модификации файлов."""
    hasher = hashlib.sha256()
    for path in list_raw_files(raw_dir):
        stat = path.stat()
        hasher.update(f"{path.name}|{stat.st_size}|{stat.st_mtime_ns}\n".encode("utf-8"))
    return hasher.hexdigest()


def load_corpus(
    raw_dir: Path = RAW_DIR,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Загружает все PDF/MD файлы из директории и формирует список чанков."""
    all_chunks: list[Chunk] = []
    for path in list_raw_files(raw_dir):
        suffix = path.suffix.lower()
        records = load_pdf(path) if suffix == ".pdf" else load_md(path)
        for rec in records:
            pieces = chunk_text(rec["text"], chunk_size=chunk_size, overlap=overlap)
            for idx, piece in enumerate(pieces):
                chunk_id = f"{path.name}::p{rec['page']}::c{idx}"
                all_chunks.append(
                    Chunk(
                        id=chunk_id,
                        text=piece,
                        source=path.name,
                        page=int(rec["page"]),
                        section=str(rec["section"]),
                    )
                )
    return all_chunks
