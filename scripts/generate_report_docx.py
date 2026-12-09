"""Генератор краткого отчёта по курсовой работе в формате .docx (ГОСТ 7.32-2017)."""

import json
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from scripts.generate_coursework_docx import (
    _configure_document,
    add_body_p,
    add_bullet_p,
    add_gost_figure,
    add_gost_table,
    add_structural_heading,
    add_subsection_heading,
)

RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "docs" / "figures"
OUT_REPORT = BASE_DIR / "docs" / "Отчет_по_курсовой_работе.docx"


def build_report() -> Path:
    summary_data = json.loads((RESULTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
    summary = summary_data["summary"]
    meta = summary_data["meta"]

    doc = _configure_document()

    # Заголовочный блок отчёта
    p0 = doc.add_paragraph()
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.first_line_indent = Cm(0)
    p0.paragraph_format.space_after = Pt(6)
    r0 = p0.add_run("ОТЧЁТ О ВЫПОЛНЕНИИ КУРСОВОЙ РАБОТЫ")
    r0.bold = True
    r0.font.name = "Times New Roman"
    r0.font.size = Pt(16)

    p1 = doc.add_paragraph()
    p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p1.paragraph_format.first_line_indent = Cm(0)
    p1.paragraph_format.space_after = Pt(18)
    r1 = p1.add_run(
        "Тема: «Локальная гибридная RAG-система с кросс-энкодерным реранкингом и контролем галлюцинаций»"
    )
    r1.bold = True
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(14)

    add_body_p(doc, "по дисциплине «Глубокое обучение» | Выполнил(а): [Фамилия И.О.], группа [Номер группы] | 2026 г.", indent=False)

    # 1. Цель и архитектура
    add_subsection_heading(doc, "1", "Цель работы и реализованная архитектура")
    add_body_p(
        doc,
        "Целью работы являлась разработка и экспериментальная оценка полностью автономной локальной "
        "RAG-системы под macOS (Apple Silicon M4 Pro, 24 GB RAM) с аппаратным ускорением PyTorch MPS "
        "и локальной LLM Ollama без использования тяжёлых фреймворков оркестрации (LangChain).",
    )
    add_body_p(doc, "Ключевые реализованные компоненты проекта:")
    add_bullet_p(doc, "парсинг PDF (PyMuPDF с нормализацией мягких переносов) и Markdown (разбиение по ## на псевдостраницы), скользящее окно 900/150 символов и кэш эмбеддингов в ChromaDB;", bold_prefix="Загрузка и индексация (src/ingestion.py): ")
    add_bullet_p(doc, "три режима поиска — Naive Dense (BAAI/bge-m3), Hybrid (BM25 + Dense через RRF с k=60) и Hybrid + Reranker (BAAI/bge-reranker-v2-m3 на MPS с извлечением логитов через torch.nn.Identity());", bold_prefix="Гибридный поиск и реранкинг (src/retriever.py): ")
    add_bullet_p(doc, "строгий grounding-промпт для модели qwen2.5:7b (Ollama, T=0.1, num_ctx=8192) с цитированием [Файл, стр. X] и детерминированный шлюз Confidence Threshold Guard (порог 0.45);", bold_prefix="Генерация и защита (src/generator.py): ")
    add_bullet_p(doc, "автоматический бенчмарк по 15 вопросам с сохранением метрик в CSV/JSON и интерактивных графиков Plotly;", bold_prefix="Бенчмарк (src/evaluator.py): ")
    add_bullet_p(doc, "веб-приложение с вкладками «Демонстрация RAG» и «Эксперименты и метрики».", bold_prefix="Интерфейс (app.py): ")

    if (FIG_DIR / "fig1_architecture.png").exists():
        add_gost_figure(doc, FIG_DIR / "fig1_architecture.png", 1, "Схема локальной гибридной RAG-системы", width_cm=15.8)

    # 2. Результаты экспериментов
    add_subsection_heading(doc, "2", "Калибровка порога и результаты тестирования")
    add_body_p(
        doc,
        f"Тестирование проведено на корпусе из 4 документов по глубокому обучению (48 чанков) "
        f"и оценочном датасете из {meta['num_questions']} вопросов ({meta['num_in_domain']} по базе знаний "
        f"и {meta['num_traps']} провокационных ловушек, включая темы GPT-5, Mamba/SSM и AlphaFold 3). "
        f"Максимальный скор кросс-энкодера составил [0.9030; 0.9995] на предметных вопросах и "
        f"[0.0000; 0.0320] на ловушках, что позволило откалибровать порог CONFIDENCE_THRESHOLD = {meta['confidence_threshold']}.",
    )

    rows = [
        [
            s["mode_label"],
            f"{s['hit_rate']*100:.1f}%",
            f"{s['mrr']:.3f}",
            f"{s['refusal_accuracy']*100:.1f}%",
            f"{s['false_refusal_rate']*100:.1f}%",
            f"{s['answer_keyword_recall']*100:.2f}%",
            f"{s['mean_retrieval_latency_s']:.3f}",
            f"{s['mean_total_latency_s']:.3f}",
        ]
        for s in summary
    ]
    add_gost_table(
        doc,
        1,
        "Сводные результаты бенчмарка трёх архитектур RAG (MPS, top_k=5)",
        ["Режим", "Hit@5", "MRR", "Refusal", "False Ref.", "Ans. Recall", "Поиск, с", "Всего, с"],
        rows,
        col_widths_cm=[3.5, 1.7, 1.6, 2.0, 2.0, 2.1, 1.8, 1.8],
        font_size=10,
    )

    if (FIG_DIR / "fig2_threshold_calibration.png").exists():
        add_gost_figure(doc, FIG_DIR / "fig2_threshold_calibration.png", 2, "Разделение вопросов по базе и ловушек по скорам Bi-Encoder и Cross-Encoder", width_cm=15.8)

    # 3. Выводы и артефакты
    add_subsection_heading(doc, "3", "Основные выводы и итоговые материалы")
    add_bullet_p(doc, "Подключение кросс-энкодера BAAI/bge-reranker-v2-m3 повысило точность ранжирования (MRR) с 0.900 до 0.950.")
    add_bullet_p(doc, "Пороговый фильтр Confidence Threshold Guard (0.45) обеспечил 100% защиту от галлюцинаций и 0% ложных отказов, снизив среднюю общую задержку до 5.208 с за счёт блокировки ловушек до вызова LLM.")
    add_bullet_p(doc, "Полная пояснительная записка (ГОСТ 7.32-2017) сохранена в docs/Курсовая_работа_Гибридная_RAG_система_ГОСТ.docx, презентация для защиты — в docs/Презентация_Гибридная_RAG_система.pptx.")

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_REPORT)
    return OUT_REPORT


if __name__ == "__main__":
    p = build_report()
    print(f"Отчёт сформирован: {p}")
