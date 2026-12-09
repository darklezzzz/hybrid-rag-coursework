"""Конфигурация моделей, путей, параметров чанкинга и порогов отсечения."""

import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
EVAL_PATH = DATA_DIR / "eval_dataset.json"
STORAGE_DIR = BASE_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"
MANIFEST_PATH = STORAGE_DIR / "manifest.json"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

EMBED_MODEL = "BAAI/bge-m3"
EMBED_MAX_SEQ = 512
EMBED_BATCH_SIZE = 16

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_MAX_LEN = 512

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

TOP_K = 5
CANDIDATES = 20
RRF_K = 60

CONFIDENCE_THRESHOLD = 0.45

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:7b"
LLM_TEMPERATURE = 0.1
NUM_CTX = 8192

REFUSAL_TEXT = "Недостаточно информации в базе знаний для ответа на этот вопрос."

MODES = {
    "naive": "Naive Dense",
    "hybrid": "Hybrid (BM25+Dense)",
    "hybrid_rerank": "Hybrid + Reranker",
}
