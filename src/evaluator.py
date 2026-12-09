"""Автоматический бенчмарк 3 режимов поиска, расчёт метрик и построение графиков."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.graph_objects as go

from src.config import (
    CONFIDENCE_THRESHOLD,
    DEVICE,
    EMBED_MODEL,
    EVAL_PATH,
    FIGURES_DIR,
    LLM_MODEL,
    MODES,
    RERANK_MODEL,
    RESULTS_DIR,
    TOP_K,
)
from src.generator import generate
from src.retriever import HybridRetriever


def _is_chunk_relevant(chunk, item: dict) -> bool:
    """Чанк релевантен, если совпал источник и хотя бы одно ключевое слово."""
    expected_source = item.get("source")
    if not expected_source or chunk.source != expected_source:
        return False
    text_norm = re.sub(r"\s+", " ", chunk.text).lower()
    keywords = item.get("evidence_keywords") or []
    return any(kw.lower() in text_norm for kw in keywords)


def _answer_keyword_recall(answer: str, keywords: list[str], refused: bool) -> float:
    """Доля ожидаемых ключевых терминов ответа, присутствующих в ответе LLM."""
    if refused or not keywords:
        return 0.0
    ans_norm = re.sub(r"\s+", " ", answer).lower()
    hits = sum(1 for kw in keywords if kw.lower() in ans_norm)
    return hits / len(keywords)


def make_figures(summary_df: pd.DataFrame) -> dict[str, go.Figure]:
    """Строит три интерактивных графика Plotly для сравнения архитектур RAG."""
    labels = summary_df["mode_label"].tolist()

    fig_retrieval = go.Figure(
        data=[
            go.Bar(
                name="Hit Rate@K",
                x=labels,
                y=summary_df["hit_rate"].tolist(),
                text=[f"{v:.2%}" for v in summary_df["hit_rate"]],
                textposition="auto",
                marker_color="#2563eb",
            ),
            go.Bar(
                name="MRR",
                x=labels,
                y=summary_df["mrr"].tolist(),
                text=[f"{v:.3f}" for v in summary_df["mrr"]],
                textposition="auto",
                marker_color="#0ea5e9",
            ),
            go.Bar(
                name="Answer Keyword Recall",
                x=labels,
                y=summary_df["answer_keyword_recall"].tolist(),
                text=[f"{v:.2%}" for v in summary_df["answer_keyword_recall"]],
                textposition="auto",
                marker_color="#10b981",
            ),
        ]
    )
    fig_retrieval.update_layout(
        title="Качество поиска и полнота ответов (In-Domain)",
        barmode="group",
        yaxis=dict(title="Значение метрики", range=[0, 1.1]),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )

    fig_guard = go.Figure(
        data=[
            go.Bar(
                name="Refusal Accuracy (ловушки)",
                x=labels,
                y=summary_df["refusal_accuracy"].tolist(),
                text=[f"{v:.2%}" for v in summary_df["refusal_accuracy"]],
                textposition="auto",
                marker_color="#16a34a",
            ),
            go.Bar(
                name="Hallucination Rate (ловушки)",
                x=labels,
                y=summary_df["hallucination_rate"].tolist(),
                text=[f"{v:.2%}" for v in summary_df["hallucination_rate"]],
                textposition="auto",
                marker_color="#ef4444",
            ),
            go.Bar(
                name="False Refusal Rate (in-domain)",
                x=labels,
                y=summary_df["false_refusal_rate"].tolist(),
                text=[f"{v:.2%}" for v in summary_df["false_refusal_rate"]],
                textposition="auto",
                marker_color="#f59e0b",
            ),
        ]
    )
    fig_guard.update_layout(
        title="Контроль галлюцинаций и ложных отказов",
        barmode="group",
        yaxis=dict(title="Доля вопросов", range=[0, 1.1]),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )

    fig_latency = go.Figure(
        data=[
            go.Bar(
                name="Среднее время поиска (с)",
                x=labels,
                y=summary_df["mean_retrieval_latency_s"].tolist(),
                text=[f"{v:.2f} с" for v in summary_df["mean_retrieval_latency_s"]],
                textposition="auto",
                marker_color="#6366f1",
            ),
            go.Bar(
                name="Среднее общее время (с)",
                x=labels,
                y=summary_df["mean_total_latency_s"].tolist(),
                text=[f"{v:.2f} с" for v in summary_df["mean_total_latency_s"]],
                textposition="auto",
                marker_color="#8b5cf6",
            ),
        ]
    )
    fig_latency.update_layout(
        title="Средняя задержка обработки запроса (Latency)",
        barmode="group",
        yaxis=dict(title="Секунды"),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )

    return {
        "retrieval_quality": fig_retrieval,
        "hallucination_control": fig_guard,
        "latency": fig_latency,
    }


def run_benchmark(
    retriever: HybridRetriever | None = None,
    threshold: float = CONFIDENCE_THRESHOLD,
    top_k: int = TOP_K,
    progress_cb=None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Прогоняет все 3 режима поиска на eval_dataset.json и сохраняет метрики."""
    if retriever is None:
        retriever = HybridRetriever(device=DEVICE)
        retriever.build_index()

    dataset = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    modes_order = list(MODES.keys())
    total_steps = len(modes_order) * len(dataset)
    step = 0
    rows: list[dict] = []

    for mode_key in modes_order:
        mode_label = MODES[mode_key]
        for item in dataset:
            step += 1
            if progress_cb is not None:
                progress_cb(
                    step / total_steps,
                    f"{mode_label}: вопрос {item['id']} ({step}/{total_steps})",
                )

            t_total0 = time.perf_counter()
            chunks, timings = retriever.search(
                item["question"],
                mode=mode_key,
                top_k=top_k,
                threshold=threshold,
            )
            gen_res = generate(
                question=item["question"],
                chunks=chunks,
                mode=mode_key,
                threshold=threshold,
            )
            total_latency = time.perf_counter() - t_total0

            hit = False
            rr = 0.0
            if item["type"] == "in_domain":
                for c in chunks:
                    if _is_chunk_relevant(c, item):
                        hit = True
                        rr = 1.0 / c.rank
                        break

            max_dense = max((c.dense_score for c in chunks), default=0.0)
            max_rerank = gen_res["max_rerank_score"]
            kw_recall = (
                _answer_keyword_recall(
                    gen_res["answer"],
                    item.get("answer_keywords") or [],
                    gen_res["refused"],
                )
                if item["type"] == "in_domain"
                else None
            )

            rows.append(
                {
                    "mode": mode_key,
                    "mode_label": mode_label,
                    "id": item["id"],
                    "type": item["type"],
                    "question": item["question"],
                    "expected_source": item.get("source"),
                    "hit": hit if item["type"] == "in_domain" else None,
                    "reciprocal_rank": rr if item["type"] == "in_domain" else None,
                    "max_dense": round(float(max_dense), 4),
                    "max_rerank": (
                        round(float(max_rerank), 4) if max_rerank is not None else None
                    ),
                    "refused": bool(gen_res["refused"]),
                    "refused_by_guard": bool(gen_res["refused_by_guard"]),
                    "answer_keyword_recall": (
                        round(float(kw_recall), 4) if kw_recall is not None else None
                    ),
                    "retrieval_latency_s": round(float(timings["retrieval_s"]), 4),
                    "total_latency_s": round(float(total_latency), 4),
                    "answer": gen_res["answer"],
                }
            )

    details_df = pd.DataFrame(rows)
    summary_rows: list[dict] = []
    for mode_key in modes_order:
        sub = details_df[details_df["mode"] == mode_key]
        in_dom = sub[sub["type"] == "in_domain"]
        traps = sub[sub["type"] == "trap"]

        hit_rate = float(in_dom["hit"].astype(bool).mean()) if len(in_dom) else 0.0
        mrr = float(in_dom["reciprocal_rank"].astype(float).mean()) if len(in_dom) else 0.0
        refusal_acc = float(traps["refused"].astype(bool).mean()) if len(traps) else 0.0
        false_refusal = float(in_dom["refused"].astype(bool).mean()) if len(in_dom) else 0.0
        kw_recall_mean = (
            float(in_dom["answer_keyword_recall"].astype(float).mean())
            if len(in_dom)
            else 0.0
        )

        summary_rows.append(
            {
                "mode": mode_key,
                "mode_label": MODES[mode_key],
                "hit_rate": round(hit_rate, 4),
                "mrr": round(mrr, 4),
                "refusal_accuracy": round(refusal_acc, 4),
                "hallucination_rate": round(1.0 - refusal_acc, 4),
                "false_refusal_rate": round(false_refusal, 4),
                "answer_keyword_recall": round(kw_recall_mean, 4),
                "mean_retrieval_latency_s": round(
                    float(sub["retrieval_latency_s"].mean()), 4
                ),
                "mean_total_latency_s": round(float(sub["total_latency_s"].mean()), 4),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": DEVICE,
        "embed_model": EMBED_MODEL,
        "rerank_model": RERANK_MODEL,
        "llm_model": LLM_MODEL,
        "top_k": top_k,
        "confidence_threshold": threshold,
        "num_questions": len(dataset),
        "num_in_domain": int((details_df["type"] == "in_domain").sum() // len(modes_order)),
        "num_traps": int((details_df["type"] == "trap").sum() // len(modes_order)),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(RESULTS_DIR / "benchmark_summary.csv", index=False)
    details_df.to_csv(RESULTS_DIR / "benchmark_details.csv", index=False)

    (RESULTS_DIR / "benchmark_summary.json").write_text(
        json.dumps(
            {"meta": meta, "summary": summary_rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (RESULTS_DIR / "benchmark_details.json").write_text(
        json.dumps(
            {"meta": meta, "details": rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    figs = make_figures(summary_df)
    for name, fig in figs.items():
        fig.write_html(FIGURES_DIR / f"{name}.html")

    return summary_df, details_df, meta


if __name__ == "__main__":
    summary_df, _, meta = run_benchmark()
    print(
        f"\nБенчмарк завершён (device={meta['device']}, "
        f"threshold={meta['confidence_threshold']}, top_k={meta['top_k']}):\n"
    )
    print(summary_df.to_string(index=False))
