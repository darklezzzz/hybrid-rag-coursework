# Локальная гибридная RAG-система с кросс-энкодерным реранкингом и контролем галлюцинаций

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch MPS](https://img.shields.io/badge/PyTorch-MPS%20Apple%20Silicon-EE4C2C?logo=pytorch&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-qwen2.5%3A7b-000000)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)

Курсовой проект по глубокому обучению, разработанный под macOS (Apple Silicon M4 Pro, 24 GB RAM) с локальным ускорением PyTorch **MPS** (`device="mps"`) и локальной LLM через **Ollama**.

## Цель работы

Построить полностью автономную локальную RAG-систему (Retrieval-Augmented Generation) без тяжёлых оркестрационных фреймворков и сравнить три стратегии поиска и защиты от галлюцинаций:
1. **Naive Dense** — плотный векторный поиск по косинусному сходству (`BAAI/bge-m3` + ChromaDB).
2. **Hybrid (BM25+Dense)** — объединение плотного поиска и лексического поиска `Okapi BM25` через **Reciprocal Rank Fusion (RRF)**.
3. **Hybrid + Reranker** — двухэтапный поиск с кросс-энкодерным переранжированием (`BAAI/bge-reranker-v2-m3`) и детерминированным пороговым барьером (**Confidence Threshold Guard**) для принудительного отказа от ответа при отсутствии релевантных данных в базе знаний.

## Архитектура системы

```mermaid
flowchart LR
    Q["Вопрос пользователя"] --> E["Bi-Encoder (BAAI/bge-m3, MPS)"]
    Q --> T["Токенизатор (BM25Okapi)"]
    E --> D["ChromaDB (Cosine Top-20)"]
    T --> B["BM25 (Top-20)"]
    D --> RRF["Reciprocal Rank Fusion (k=60)"]
    B --> RRF
    RRF --> CE["Cross-Encoder (BAAI/bge-reranker-v2-m3, MPS)"]
    CE --> G{"max(sigmoid(logit)) >= 0.45?"}
    G -- "Нет (Ловушка / OOD)" --> REF["Принудительный отказ (без вызова LLM)"]
    G -- "Да" --> LLM["Ollama qwen2.5:7b (Strict Grounding Prompt)"]
    LLM --> ANS["Ответ со ссылками [Файл, стр. X]"]
```

## Стек и модели

- **Аппаратное ускорение:** PyTorch `mps` (Apple Silicon), `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- **Эмбеддинги:** `BAAI/bge-m3` (`max_seq_length=512`, `normalize_embeddings=True`).
- **Реранкер (Cross-Encoder):** `BAAI/bge-reranker-v2-m3` (`max_length=512`; извлекаются сырые логиты через `torch.nn.Identity()`, после чего применяется $\sigma(z)$).
- **Генератор:** `qwen2.5:7b` через локальный сервер Ollama (`http://localhost:11434`, `temperature=0.1`, `num_ctx=8192`).
- **Векторное хранилище и лексический поиск:** `chromadb` (метрика `cosine`, без встроенной загрузки сторонних embedder-моделей) и `rank-bm25`.
- **Парсинг и интерфейс:** `pymupdf`, `streamlit`, `plotly`, `pandas`, `numpy`, `requests`.

## Детали реализации

### Индексация и чанкинг (`src/ingestion.py`)
- **PDF-документы:** извлекаются постранично через `pymupdf` (нумерация страниц с `1`), с нормализацией неразрывных пробелов и мягких переносов.
- **Markdown-документы:** разбиваются на логические псевдостраницы по заголовкам второго уровня (`## `), где порядковый номер раздела используется как номер страницы для цитирования `[Файл, стр. X]`.
- **Чанкинг:** скользящее окно длиной `CHUNK_SIZE = 900` символов с перекрытием `CHUNK_OVERLAP = 150` символов и приоритетом разрыва по границам абзацев и предложений.
- **Кэширование индекса:** в `storage/manifest.json` сохраняется SHA-256 отпечаток корпуса; при совпадении отпечатка эмбеддинги переиспользуются из ChromaDB без повторного прогона нейросети.

### Три режима поиска (`src/retriever.py`)
1. `Naive Dense` — извлекает `Top-K` чанков из ChromaDB по косинусному сходству.
2. `Hybrid (BM25+Dense)` — собирает по `20` кандидатов от Dense и BM25 и объединяет их по формуле Reciprocal Rank Fusion:
   $$\text{RRF}(d) = \sum_{i \in \{\text{Dense}, \text{BM25}\}} \frac{1}{k + r_i(d)}, \quad k = 60$$
3. `Hybrid + Reranker` — передаёт `Top-20` кандидатов после RRF в кросс-энкодер `BAAI/bge-reranker-v2-m3`, вычисляет скор $\sigma(\text{logit})$ и отбирает `Top-K`.

### Контроль галлюцинаций (`src/generator.py`)
- В режимах `Naive Dense` и `Hybrid (BM25+Dense)` контроль галлюцинаций опирается только на строгий системный промпт (`qwen2.5:7b` обязана отвечать исключительно по контексту и цитировать `[Файл, стр. X]`).
- В режиме `Hybrid + Reranker` перед вызовом LLM срабатывает **Confidence Threshold Guard**: если максимальный скор реранкера $\max(\sigma(z)) < \text{CONFIDENCE\_THRESHOLD}$ (`0.45`), система немедленно возвращает стандартный отказ *«Недостаточно информации в базе знаний для ответа на этот вопрос.»* без обращения к LLM.

### Метрики оценки (`src/evaluator.py`)
- **Hit Rate@K** — доля in-domain вопросов, для которых хотя бы один релевантный чанк (совпал источник и ключевые фразы доказательства) попал в `Top-K`.
- **MRR (Mean Reciprocal Rank)** — среднее значение $1 / \text{rank}$ первого релевантного чанка на in-domain вопросах.
- **Refusal Accuracy / Hallucination Rate** — доля вопросов-ловушек вне базы знаний, на которых система корректно отказалась от ответа (и обратная ей доля галлюцинаций `1 - Refusal Accuracy`).
- **False Refusal Rate** — доля ложных отказов на корректных вопросах по базе знаний.
- **Answer Keyword Recall** — средняя доля ожидаемых ключевых терминов эталона, присутствующих в сгенерированном ответе.
- **Latency** — среднее время этапа поиска и полное время ответа (поиск + LLM).

## Результаты бенчмарка

Тестирование проведено на `Apple Silicon (mps)`, `top_k = 5`, откалиброванный порог `CONFIDENCE_THRESHOLD = 0.45` на датасете `data/eval_dataset.json` (10 вопросов по корпусу из 4 документов / 48 чанков + 5 провокационных вопросов-ловушек, включая близкие к домену ML темы вроде Mamba/SSM, GPT-5 и AlphaFold 3).

| Режим | Hit Rate@5 | MRR | Refusal Accuracy (ловушки) | Hallucination Rate | False Refusal Rate | Answer Keyword Recall | Поиск (с) | Всего (с) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Dense | 100.0% | 0.900 | 100.0% | 0.0% | 0.0% | 83.33% | 0.158 | 6.780 |
| Hybrid (BM25+Dense) | 100.0% | 0.900 | 100.0% | 0.0% | 0.0% | 83.33% | 0.082 | 5.337 |
| Hybrid + Reranker | 100.0% | **0.950** | **100.0%** | **0.0%** | **0.0%** | 73.33% | 1.180 | **5.208** |

### Калибровка порога и анализ результатов
- **Рост качества ранжирования:** кросс-энкодерный реранкер повысил **MRR** с `0.900` до `0.950`, выводя наиболее точный чанк на первую позицию.
- **Калибровка Confidence Threshold (`0.45`):** на in-domain вопросах максимальный скор реранкера лежал в диапазоне `[0.9030, 0.9995]`, тогда как на всех 5 вопросах-ловушках (включая близкие по тематике вопросы про GPT-5, Mamba и AlphaFold 3) — в диапазоне `[0.0000, 0.0320]`. Выбранный порог `0.45` обеспечивает запас надёжности более `0.41` с обеих сторон (при этом для одного только плотного поиска косинусное сходство давало до `0.5294` на ловушке `q13`, что делало простую векторную отсечку ненадёжной).
- **Ускорение на ловушках:** благодаря ранней блокировке вызова LLM на всех 5 вопросах-ловушках (`refused_by_guard = True`, задержка ~1.06 с вместо ~4.0–4.5 с генерации) среднее общее время работы режима `Hybrid + Reranker` (`5.21 с`) оказалось даже ниже, чем у `Naive Dense` (`6.78 с`) и `Hybrid` (`5.34 с`).

## Структура проекта

```text
hybrid-rag-coursework/
├── data/
│   ├── raw/                  # 4 документа: transformers.md, attention_mechanisms.md, rag_systems.pdf, diffusion_models.pdf
│   └── eval_dataset.json     # 15 тестовых вопросов (10 in-domain + 5 ловушек)
├── docs/
│   ├── Курсовая_работа_Гибридная_RAG_система_ГОСТ.docx  # Полная пояснительная записка (ГОСТ 7.32-2017)
│   ├── Отчет_по_курсовой_работе.docx                    # Краткий отчёт по проекту и метрикам
│   ├── Презентация_Гибридная_RAG_система.pptx           # Презентация для защиты (11 слайдов)
│   └── figures/                                         # Иллюстрации и графики (300 DPI)
├── results/                  # Результаты бенчмарка (CSV/JSON) и интерактивные графики Plotly (HTML)
├── scripts/
│   ├── corpus_src/           # Исходники Markdown для генерации PDF
│   ├── make_pdfs.py          # Генератор многостраничных PDF через PyMuPDF
│   └── check_dataset.py      # Проверка покрытия eval_dataset.json по чанкам корпуса
├── src/
│   ├── __init__.py
│   ├── config.py             # Параметры моделей, путей, чанкинга и CONFIDENCE_THRESHOLD
│   ├── ingestion.py          # Парсинг PDF/MD, чанкинг и отпечаток корпуса
│   ├── retriever.py          # Naive Dense, Hybrid (BM25+Dense RRF), Hybrid + Cross-Encoder Reranker
│   ├── generator.py          # Строгий Grounding-промпт для Ollama и Confidence Threshold Guard
│   └── evaluator.py          # Автоматический бенчмарк 3 режимов и генерация графиков Plotly
├── storage/                  # Локальная база ChromaDB и manifest.json (генерируется автоматически)
├── app.py                    # Streamlit-приложение (вкладки «Демонстрация RAG» и «Эксперименты и метрики»)
├── requirements.txt
└── README.md
```

## Установка и запуск

```bash
# 1. Перейти в корень проекта и создать виртуальное окружение (uv)
cd hybrid-rag-coursework
uv venv .venv --python 3.12
uv pip install -r requirements.txt --python .venv/bin/python

# 2. Убедиться, что Ollama запущена и модель qwen2.5:7b загружена
ollama pull qwen2.5:7b

# 3. (Опционально) Перегенерировать PDF-корпус и проверить датасет
.venv/bin/python scripts/make_pdfs.py
.venv/bin/python scripts/check_dataset.py

# 4. Запустить автоматический бенчмарк всех 3 режимов
.venv/bin/python src/evaluator.py

# 5. Запустить веб-интерфейс Streamlit
.venv/bin/streamlit run app.py
```
