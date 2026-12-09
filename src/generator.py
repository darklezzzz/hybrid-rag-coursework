"""Генерация ответов через Ollama со строгим grounding и защитой от галлюцинаций."""

import time
import requests

from src.config import (
    CONFIDENCE_THRESHOLD,
    LLM_MODEL,
    LLM_TEMPERATURE,
    NUM_CTX,
    OLLAMA_URL,
    REFUSAL_TEXT,
)

SYSTEM_PROMPT = f"""Ты — строгий научный ассистент по глубокому обучению.
Отвечай на русском языке, опираясь ИСКЛЮЧИТЕЛЬНО на предоставленный контекст.

Жёсткие правила:
1. Используй только факты из приведённых фрагментов контекста. Запрещено добавлять внешние знания, догадки или факты, которых нет в тексте.
2. Каждое утверждение в ответе должно сопровождаться точной ссылкой на источник в формате [Файл, стр. X], точно как указано в заголовке фрагмента.
3. Если в предоставленном контексте нет прямого и достаточного ответа на вопрос, НЕ пытайся угадать и ответь дословно одной фразой:
{REFUSAL_TEXT}
4. Отвечай чётко, лаконично и по существу."""


def check_ollama(
    url: str = OLLAMA_URL,
    model: str = LLM_MODEL,
    timeout: float = 5.0,
) -> dict:
    """Проверяет доступность сервиса Ollama и наличие целевой модели."""
    try:
        resp = requests.get(f"{url.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        model_available = any(
            name == model or name.startswith(f"{model}:") for name in models
        )
        return {
            "ok": True,
            "model_available": model_available,
            "models": models,
            "error": None,
        }
    except requests.RequestException as exc:
        return {
            "ok": False,
            "model_available": False,
            "models": [],
            "error": str(exc),
        }


def is_refusal(text: str) -> bool:
    """Определяет, содержит ли ответ модели отказ от ответа из-за нехватки данных."""
    return "недостаточно информации" in (text or "").lower()


def build_prompt(question: str, chunks: list) -> tuple[str, str]:
    """Формирует системный и пользовательский промпты с промаркированными источниками."""
    context_blocks = []
    for chunk in chunks:
        label = f"[{chunk.source}, стр. {chunk.page}]"
        context_blocks.append(f"{label}\n{chunk.text}")
    context_str = "\n\n---\n\n".join(context_blocks)
    user_prompt = (
        f"Контекст из базы знаний:\n\n{context_str}\n\n"
        f"Вопрос пользователя: {question}\n\n"
        f"Дай точный ответ со ссылками [Файл, стр. X] или ответь отказом."
    )
    return SYSTEM_PROMPT, user_prompt


def generate(
    question: str,
    chunks: list,
    mode: str,
    threshold: float = CONFIDENCE_THRESHOLD,
    url: str = OLLAMA_URL,
    model: str = LLM_MODEL,
) -> dict:
    """Генерирует ответ с предварительным пороговым контролем реранкера."""
    rerank_scores = [c.rerank_score for c in chunks if c.rerank_score is not None]
    max_rerank_score = max(rerank_scores) if rerank_scores else None

    # Пороговая защита от галлюцинаций активна в режиме Hybrid + Reranker
    if mode == "hybrid_rerank" and (
        not chunks or max_rerank_score is None or max_rerank_score < threshold
    ):
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "refused_by_guard": True,
            "max_rerank_score": max_rerank_score,
            "latency_s": 0.0,
            "sources": [],
        }

    if not chunks:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "refused_by_guard": False,
            "max_rerank_score": max_rerank_score,
            "latency_s": 0.0,
            "sources": [],
        }

    sys_prompt, user_prompt = build_prompt(question, chunks)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": LLM_TEMPERATURE,
            "num_ctx": NUM_CTX,
        },
    }

    t0 = time.perf_counter()
    try:
        resp = requests.post(
            f"{url.rstrip('/')}/api/chat",
            json=payload,
            timeout=180,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Не удалось обратиться к Ollama ({url}) для модели {model}: {exc}"
        ) from exc
    elapsed = time.perf_counter() - t0

    answer = (data.get("message", {}).get("content") or "").strip()
    refused = is_refusal(answer)
    seen: set[tuple[str, int]] = set()
    sources: list[dict] = []
    if not refused:
        for chunk in chunks:
            key = (chunk.source, chunk.page)
            if key not in seen:
                seen.add(key)
                sources.append({"source": chunk.source, "page": chunk.page})

    return {
        "answer": answer,
        "refused": refused,
        "refused_by_guard": False,
        "max_rerank_score": max_rerank_score,
        "latency_s": elapsed,
        "sources": sources,
    }
