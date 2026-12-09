"""Streamlit-интерфейс локальной гибридной RAG-системы для демонстрации."""

import json
from pathlib import Path
import sys
import tempfile

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd
import streamlit as st

from src.config import (
    CONFIDENCE_THRESHOLD,
    DEVICE,
    EMBED_MODEL,
    LLM_MODEL,
    MODES,
    RAW_DIR,
    RERANK_MODEL,
    RESULTS_DIR,
    TOP_K,
)
from src.evaluator import make_figures, run_benchmark
from src.generator import check_ollama, generate
from src.retriever import HybridRetriever

st.set_page_config(
    page_title="Локальная гибридная RAG-система",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource(show_spinner="Загрузка моделей bge-m3 и bge-reranker-v2-m3 на MPS...")
def get_retriever() -> HybridRetriever:
    """Загружает модели один раз и индексирует корпус."""
    retriever = HybridRetriever(device=DEVICE)
    retriever.build_index()
    return retriever


def _load_saved_results() -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict | None]:
    summary_json = RESULTS_DIR / "benchmark_summary.json"
    details_json = RESULTS_DIR / "benchmark_details.json"
    if not summary_json.exists() or not details_json.exists():
        return None, None, None
    s_data = json.loads(summary_json.read_text(encoding="utf-8"))
    d_data = json.loads(details_json.read_text(encoding="utf-8"))
    return (
        pd.DataFrame(s_data.get("summary", [])),
        pd.DataFrame(d_data.get("details", [])),
        s_data.get("meta"),
    )


def main() -> None:
    st.title("Локальная гибридная RAG-система с кросс-энкодерным реранкингом")
    st.caption(
        f"Устройство: `{DEVICE}` | Эмбеддинги: `{EMBED_MODEL}` | "
        f"Реранкер: `{RERANK_MODEL}` | LLM: `{LLM_MODEL}`"
    )

    retriever = get_retriever()
    ollama_status = check_ollama()

    with st.sidebar:
        st.header("Настройки системы")
        if ollama_status["ok"] and ollama_status["model_available"]:
            st.success(f"Ollama активна, модель `{LLM_MODEL}` готова")
        elif ollama_status["ok"]:
            st.warning(f"Ollama активна, но модель `{LLM_MODEL}` не найдена")
        else:
            st.error(f"Ollama недоступна: {ollama_status['error']}")

        st.metric("Чанков в индексе", len(retriever.chunks))

        mode_label = st.radio(
            "Режим поиска",
            options=list(MODES.values()),
            index=2,
        )
        mode_key = next(k for k, v in MODES.items() if v == mode_label)

        threshold = st.slider(
            "Порог отсечения галлюцинаций (Confidence Threshold)",
            min_value=0.0,
            max_value=1.0,
            value=float(CONFIDENCE_THRESHOLD),
            step=0.01,
            help="Применяется к максимальному скору реранкера в режиме Hybrid + Reranker.",
        )

        top_k = st.slider(
            "Количество чанков в контексте (Top-K)",
            min_value=1,
            max_value=10,
            value=int(TOP_K),
            step=1,
        )

        st.divider()
        st.subheader("База знаний")
        uploaded_files = st.file_uploader(
            "Загрузить PDF или MD документы",
            type=["pdf", "md"],
            accept_multiple_files=True,
        )
        if st.button("Добавить в базу", disabled=not uploaded_files):
            RAW_DIR.mkdir(parents=True, exist_ok=True)
            saved_paths: list[Path] = []
            with tempfile.TemporaryDirectory() as tmp_dir:
                for uf in uploaded_files:
                    tmp_path = Path(tmp_dir) / uf.name
                    tmp_path.write_bytes(uf.getvalue())
                    saved_paths.append(tmp_path)
                with st.spinner("Переиндексация корпуса..."):
                    total = retriever.add_files(saved_paths)
            st.success(f"Корпус обновлён. Всего чанков: {total}")
            st.rerun()

    tab_demo, tab_eval = st.tabs(
        ["Демонстрация RAG", "Эксперименты и метрики"]
    )

    with tab_demo:
        st.subheader("Задайте вопрос по базе знаний")
        question = st.text_input(
            "Вопрос",
            placeholder="Например: Почему в Scaled Dot-Product Attention выполняют деление на корень из d_k?",
        )

        if st.button("Получить ответ", type="primary"):
            if not question.strip():
                st.warning("Введите вопрос.")
            else:
                with st.spinner("Выполняется поиск и генерация ответа..."):
                    chunks, timings = retriever.search(
                        question.strip(),
                        mode=mode_key,
                        top_k=top_k,
                        threshold=threshold,
                    )
                    try:
                        gen_res = generate(
                            question=question.strip(),
                            chunks=chunks,
                            mode=mode_key,
                            threshold=threshold,
                        )
                    except RuntimeError as exc:
                        st.error(str(exc))
                        gen_res = None

                if gen_res is not None:
                    if gen_res["refused_by_guard"]:
                        max_s = gen_res["max_rerank_score"]
                        score_str = f"{max_s:.4f}" if max_s is not None else "N/A"
                        st.warning(
                            f"Сработала защита от галлюцинаций: max rerank score "
                            f"{score_str} < порог {threshold:.2f}.\n\n"
                            f"**Ответ системы:** {gen_res['answer']}"
                        )
                    elif gen_res["refused"]:
                        st.warning(f"**Отказ модели:** {gen_res['answer']}")
                    else:
                        st.success(gen_res["answer"])

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Поиск (Retrieval)", f"{timings['retrieval_s']:.3f} с")
                    c2.metric("Генерация (LLM)", f"{gen_res['latency_s']:.3f} с")
                    total_s = timings["retrieval_s"] + gen_res["latency_s"]
                    c3.metric("Общее время", f"{total_s:.3f} с")

                    if gen_res["sources"]:
                        src_badges = ", ".join(
                            f"`{s['source']}, стр. {s['page']}`"
                            for s in gen_res["sources"]
                        )
                        st.markdown(f"**Источники:** {src_badges}")

                    with st.expander("Найденные чанки и скоры", expanded=True):
                        if not chunks:
                            st.info("Фрагменты не найдены.")
                        else:
                            table_rows = []
                            for c in chunks:
                                if c.passed_threshold is True:
                                    status = "✅ Прошёл"
                                elif c.passed_threshold is False:
                                    status = "❌ Отклонён"
                                else:
                                    status = "—"
                                table_rows.append(
                                    {
                                        "Ранг": c.rank,
                                        "Файл": c.source,
                                        "Стр.": c.page,
                                        "Vector Score": round(c.dense_score, 4),
                                        "BM25 Score": (
                                            round(c.bm25_score, 4)
                                            if c.bm25_score is not None
                                            else "—"
                                        ),
                                        "RRF Score": (
                                            round(c.rrf_score, 5)
                                            if c.rrf_score is not None
                                            else "—"
                                        ),
                                        "Reranker Logit": (
                                            round(c.rerank_logit, 4)
                                            if c.rerank_logit is not None
                                            else "—"
                                        ),
                                        "Reranker Score": (
                                            round(c.rerank_score, 4)
                                            if c.rerank_score is not None
                                            else "—"
                                        ),
                                        "Порог уверенности": status,
                                    }
                                )
                            st.dataframe(
                                pd.DataFrame(table_rows),
                                width="stretch",
                                hide_index=True,
                            )

                            for c in chunks:
                                header = (
                                    f"#{c.rank} — [{c.source}, стр. {c.page}] "
                                    f"({c.section}) | Dense: {c.dense_score:.4f}"
                                )
                                if c.rerank_score is not None:
                                    mark = "✅" if c.passed_threshold else "❌"
                                    header += (
                                        f" | Rerank: {c.rerank_score:.4f} "
                                        f"(logit {c.rerank_logit:.3f}) {mark}"
                                    )
                                st.markdown(f"**{header}**")
                                st.text(c.text)

    with tab_eval:
        st.subheader("Сравнение 3 архитектур RAG на оценочном датасете")
        if st.button("Перезапустить бенчмарк"):
            if not ollama_status["ok"] or not ollama_status["model_available"]:
                st.error(
                    f"Для запуска бенчмарка необходима активная Ollama с моделью {LLM_MODEL}."
                )
            else:
                progress_bar = st.progress(0.0, text="Запуск бенчмарка...")

                def _cb(frac: float, msg: str) -> None:
                    progress_bar.progress(min(max(frac, 0.0), 1.0), text=msg)

                run_benchmark(
                    retriever=retriever,
                    threshold=threshold,
                    top_k=top_k,
                    progress_cb=_cb,
                )
                progress_bar.empty()
                st.success("Бенчмарк успешно завершён!")
                st.rerun()

        summary_df, details_df, meta = _load_saved_results()
        if summary_df is None or summary_df.empty:
            st.info(
                "Результаты бенчмарка ещё не сохранены. Запустите `python src/evaluator.py` "
                "или нажмите «Перезапустить бенчмарк»."
            )
        else:
            if meta:
                st.caption(
                    f"Последний прогон: `{meta.get('timestamp_utc')}` | "
                    f"Порог: `{meta.get('confidence_threshold')}` | "
                    f"Top-K: `{meta.get('top_k')}` | "
                    f"Вопросов: `{meta.get('num_questions')}` "
                    f"({meta.get('num_in_domain')} по базе + {meta.get('num_traps')} ловушек)"
                )

            display_df = summary_df.rename(
                columns={
                    "mode_label": "Режим",
                    "hit_rate": "Hit Rate@K",
                    "mrr": "MRR",
                    "refusal_accuracy": "Refusal Accuracy",
                    "hallucination_rate": "Hallucination Rate",
                    "false_refusal_rate": "False Refusal Rate",
                    "answer_keyword_recall": "Answer Recall",
                    "mean_retrieval_latency_s": "Поиск (с)",
                    "mean_total_latency_s": "Всего (с)",
                }
            ).drop(columns=["mode"], errors="ignore")
            st.dataframe(display_df, width="stretch", hide_index=True)

            figs = make_figures(summary_df)
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(figs["retrieval_quality"], width="stretch")
            with col2:
                st.plotly_chart(figs["hallucination_control"], width="stretch")
            st.plotly_chart(figs["latency"], width="stretch")

            with st.expander("Детальные результаты по каждому вопросу"):
                st.dataframe(details_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
