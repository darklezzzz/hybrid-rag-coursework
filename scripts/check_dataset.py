"""Проверяет согласованность eval_dataset.json и проиндексированных чанков корпуса."""

from pathlib import Path
import json
import re
import sys

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import EVAL_PATH, RAW_DIR
from src.ingestion import load_corpus


def main() -> None:
    chunks = load_corpus(RAW_DIR)
    print(f"Всего загружено чанков: {len(chunks)}")
    by_source: dict[str, list] = {}
    for c in chunks:
        by_source.setdefault(c.source, []).append(c)
    for src, items in sorted(by_source.items()):
        print(f"  - {src}: {len(items)} чанков, макс. стр. {max(c.page for c in items)}")

    dataset = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    errors: list[str] = []

    for item in dataset:
        if item["type"] == "in_domain":
            src = item["source"]
            page = item["page"]
            kws = item.get("evidence_keywords", [])
            src_chunks = [c for c in by_source.get(src, []) if c.page == page]
            if not src_chunks:
                errors.append(
                    f"{item['id']}: не найдены чанки для {src}, стр. {page}"
                )
                continue
            for kw in kws:
                if not any(
                    kw.lower() in re.sub(r"\s+", " ", c.text).lower()
                    for c in src_chunks
                ):
                    errors.append(
                        f"{item['id']}: ключевое слово '{kw}' не найдено в {src}, стр. {page}"
                    )
        else:
            # Проверяем, что термины ловушек действительно отсутствуют в корпусе
            trap_terms = {
                "q11": ["австрали", "канберр"],
                "q12": ["борщ", "свёкл", "свекл"],
                "q13": ["gpt-5"],
                "q14": ["mamba", "ssm"],
                "q15": ["alphafold", "pairformer", "evoformer"],
            }.get(item["id"], [])
            for term in trap_terms:
                for c in chunks:
                    if term in c.text.lower():
                        errors.append(
                            f"{item['id']} (ловушка): термин '{term}' неожиданно найден в {c.id}"
                        )

    if errors:
        print("\nОШИБКИ ПРОВЕРКИ ДАТАСЕТА:")
        for e in errors:
            print("  *", e)
        sys.exit(1)

    print("\nВсе 15 вопросов датасета успешно прошли проверку по корпусу!")


if __name__ == "__main__":
    main()
