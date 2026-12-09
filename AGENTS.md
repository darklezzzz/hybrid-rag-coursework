# AGENTS.md — hybrid-rag-coursework

Локальная гибридная RAG-система с кросс-энкодерным реранкингом и контролем галлюцинаций (macOS Apple Silicon MPS + Ollama).

## Стек
- Python 3.12 (`uv` + `.venv`), PyTorch MPS (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`), ChromaDB, BM25 (`rank-bm25`), PyMuPDF (`fitz`), Ollama (`qwen2.5:7b`), Streamlit + Plotly.

## Команды
Все команды запускать из корня `hybrid-rag-coursework/`:
- Установка: `uv venv .venv --python 3.12 && uv pip install -r requirements.txt --python .venv/bin/python`
- Генерация PDF-корпуса: `.venv/bin/python scripts/make_pdfs.py`
- Проверка датасета: `.venv/bin/python scripts/check_dataset.py`
- Бенчмарк: `.venv/bin/python src/evaluator.py`
- Приложение: `.venv/bin/streamlit run app.py`

## Важные детали и грабли
- `PYTORCH_ENABLE_MPS_FALLBACK=1` и `TOKENIZERS_PARALLELISM=false` выставляются в `src/config.py` до импорта `torch`.
- ChromaDB работает с `anonymized_telemetry=False`, коллекция с `hnsw:space: cosine` и внешними эмбеддингами (без встроенного ONNX/embedder).
- Для `CrossEncoder.predict` передаётся identity activation (`torch.nn.Identity()`), чтобы получать сырые логиты, а вероятность вычисляется через `sigmoid(logit)` однократно.
- В Streamlit модели загружаются строго через `@st.cache_resource`.
