"""Модуль гибридного поиска (Dense, BM25+RRF) и кросс-энкодерного реранкинга на MPS."""

from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import re
import shutil
import time

import chromadb
from chromadb.config import Settings
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
import torch

from src.config import (
    CANDIDATES,
    CHROMA_DIR,
    CONFIDENCE_THRESHOLD,
    DEVICE,
    EMBED_BATCH_SIZE,
    EMBED_MAX_SEQ,
    EMBED_MODEL,
    MANIFEST_PATH,
    RAW_DIR,
    RERANK_MAX_LEN,
    RERANK_MODEL,
    RRF_K,
    STORAGE_DIR,
    TOP_K,
)
from src.ingestion import Chunk, corpus_fingerprint, load_corpus


def _tokenize(text: str) -> list[str]:
    """Токенизация текста для лексического поиска BM25."""
    return re.findall(r"\w+", text.lower())


def _sigmoid(x: float) -> float:
    """Численно устойчивая сигмоида для перевода логита реранкера в [0, 1]."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(slots=True)
class RetrievedChunk:
    """Найденный фрагмент со всеми скорами этапов поиска и реранкинга."""

    id: str
    text: str
    source: str
    page: int
    section: str
    rank: int
    dense_score: float
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_logit: float | None = None
    rerank_score: float | None = None
    passed_threshold: bool | None = None


class HybridRetriever:
    """Три режима поиска: Naive Dense, Hybrid (BM25+Dense RRF), Hybrid + Reranker."""

    def __init__(self, device: str = DEVICE) -> None:
        self.device = device
        self.embed_model = SentenceTransformer(EMBED_MODEL, device=self.device)
        self.embed_model.max_seq_length = EMBED_MAX_SEQ

        self.rerank_model = CrossEncoder(
            RERANK_MODEL,
            device=self.device,
            max_length=RERANK_MAX_LEN,
        )
        # Определяем имя параметра функции активации в установленной версии sentence-transformers
        sig = inspect.signature(self.rerank_model.predict)
        if "activation_fn" in sig.parameters:
            self._act_kwarg = "activation_fn"
        elif "activation_fct" in sig.parameters:
            self._act_kwarg = "activation_fct"
        else:
            self._act_kwarg = None

        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.bm25: BM25Okapi | None = None
        self._id_to_idx: dict[str, int] = {}
        self._collection = None

    def _get_client(self) -> chromadb.PersistentClient:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )

    def build_index(self, force: bool = False) -> int:
        """Строит или переиспользует векторный и BM25-индексы для текущего корпуса."""
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        chunks = load_corpus(RAW_DIR)
        fp = corpus_fingerprint(RAW_DIR)
        client = self._get_client()

        reused = False
        if not force and MANIFEST_PATH.exists() and chunks:
            try:
                manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
                existing_names = {c.name for c in client.list_collections()}
                if (
                    manifest.get("fingerprint") == fp
                    and manifest.get("count") == len(chunks)
                    and manifest.get("embed_model") == EMBED_MODEL
                    and "corpus" in existing_names
                ):
                    col = client.get_collection("corpus")
                    if col.count() == len(chunks):
                        data = col.get(include=["embeddings"])
                        id_to_emb = dict(zip(data["ids"], data["embeddings"]))
                        if all(c.id in id_to_emb for c in chunks):
                            self.embeddings = np.asarray(
                                [id_to_emb[c.id] for c in chunks], dtype=np.float32
                            )
                            self._collection = col
                            reused = True
            except Exception:
                reused = False

        if not reused:
            existing_names = {c.name for c in client.list_collections()}
            if "corpus" in existing_names:
                client.delete_collection("corpus")
            col = client.create_collection(
                name="corpus",
                metadata={"hnsw:space": "cosine"},
            )
            if chunks:
                texts = [c.text for c in chunks]
                embs = self.embed_model.encode(
                    texts,
                    batch_size=EMBED_BATCH_SIZE,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                self.embeddings = np.asarray(embs, dtype=np.float32)

                batch = 100
                for start in range(0, len(chunks), batch):
                    end = min(start + batch, len(chunks))
                    sub = chunks[start:end]
                    col.add(
                        ids=[c.id for c in sub],
                        embeddings=self.embeddings[start:end].tolist(),
                        documents=[c.text for c in sub],
                        metadatas=[
                            {
                                "source": c.source,
                                "page": c.page,
                                "section": c.section,
                            }
                            for c in sub
                        ],
                    )
            else:
                self.embeddings = np.empty((0, 0), dtype=np.float32)

            self._collection = col
            MANIFEST_PATH.write_text(
                json.dumps(
                    {
                        "fingerprint": fp,
                        "count": len(chunks),
                        "embed_model": EMBED_MODEL,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        self.chunks = chunks
        self._id_to_idx = {c.id: i for i, c in enumerate(chunks)}
        tokenized = [_tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized) if chunks else None
        return len(chunks)

    def add_files(self, paths: list[Path]) -> int:
        """Копирует новые файлы в data/raw и пересобирает индекс."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        for src_path in paths:
            dst_path = RAW_DIR / src_path.name
            if src_path.resolve() != dst_path.resolve():
                shutil.copy2(src_path, dst_path)
        return self.build_index(force=True)

    def _dense_score(self, idx: int, q_emb: np.ndarray) -> float:
        return float(np.dot(self.embeddings[idx], q_emb))

    def _predict_logits(self, pairs: list[tuple[str, str]]) -> list[float]:
        kwargs = {"show_progress_bar": False}
        if self._act_kwarg is not None:
            kwargs[self._act_kwarg] = torch.nn.Identity()
            raw = self.rerank_model.predict(pairs, **kwargs)
            return [float(v) for v in np.asarray(raw).reshape(-1)]

        # Fallback: если сигнатура не поддерживает identity-активацию, преобразуем вероятность в логит
        probs = self.rerank_model.predict(pairs, **kwargs)
        logits: list[float] = []
        for p in np.asarray(probs).reshape(-1):
            clipped = min(max(float(p), 1e-6), 1.0 - 1e-6)
            logits.append(math.log(clipped / (1.0 - clipped)))
        return logits

    def search(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        top_k: int = TOP_K,
        threshold: float = CONFIDENCE_THRESHOLD,
    ) -> tuple[list[RetrievedChunk], dict]:
        """Выполняет поиск по корпусу в выбранном режиме и возвращает чанки и тайминги."""
        if not self.chunks or self._collection is None:
            return [], {"retrieval_s": 0.0}

        t0 = time.perf_counter()
        q_emb = np.asarray(
            self.embed_model.encode(
                [query], normalize_embeddings=True, show_progress_bar=False
            )[0],
            dtype=np.float32,
        )

        if mode == "naive":
            n_res = min(top_k, len(self.chunks))
            res = self._collection.query(
                query_embeddings=[q_emb.tolist()],
                n_results=n_res,
            )
            ids = res["ids"][0] if res.get("ids") else []
            results: list[RetrievedChunk] = []
            for rank, cid in enumerate(ids, start=1):
                idx = self._id_to_idx[cid]
                c = self.chunks[idx]
                results.append(
                    RetrievedChunk(
                        id=c.id,
                        text=c.text,
                        source=c.source,
                        page=c.page,
                        section=c.section,
                        rank=rank,
                        dense_score=self._dense_score(idx, q_emb),
                    )
                )
            return results, {"retrieval_s": time.perf_counter() - t0}

        if mode not in ("hybrid", "hybrid_rerank"):
            raise ValueError(f"Неизвестный режим поиска: {mode}")

        n_cand = min(CANDIDATES, len(self.chunks))
        dense_res = self._collection.query(
            query_embeddings=[q_emb.tolist()],
            n_results=n_cand,
        )
        dense_ids = dense_res["ids"][0] if dense_res.get("ids") else []
        dense_indices = [self._id_to_idx[cid] for cid in dense_ids]

        bm25_scores = (
            self.bm25.get_scores(_tokenize(query))
            if self.bm25 is not None
            else np.zeros(len(self.chunks), dtype=np.float32)
        )
        bm25_indices = np.argsort(bm25_scores)[::-1][:n_cand].tolist()

        rrf_map: dict[int, float] = {}
        for rank, idx in enumerate(dense_indices, start=1):
            rrf_map[idx] = rrf_map.get(idx, 0.0) + 1.0 / (RRF_K + rank)
        for rank, idx in enumerate(bm25_indices, start=1):
            rrf_map[idx] = rrf_map.get(idx, 0.0) + 1.0 / (RRF_K + rank)

        rrf_sorted = sorted(rrf_map.items(), key=lambda kv: kv[1], reverse=True)

        if mode == "hybrid":
            results = []
            for rank, (idx, rrf_val) in enumerate(rrf_sorted[:top_k], start=1):
                c = self.chunks[idx]
                results.append(
                    RetrievedChunk(
                        id=c.id,
                        text=c.text,
                        source=c.source,
                        page=c.page,
                        section=c.section,
                        rank=rank,
                        dense_score=self._dense_score(idx, q_emb),
                        bm25_score=float(bm25_scores[idx]),
                        rrf_score=float(rrf_val),
                    )
                )
            return results, {"retrieval_s": time.perf_counter() - t0}

        # Режим hybrid_rerank: переранжируем топ кандидатов кросс-энкодером
        cand_items = rrf_sorted[:n_cand]
        pairs = [(query, self.chunks[idx].text) for idx, _ in cand_items]
        logits = self._predict_logits(pairs)
        reranked = []
        for (idx, rrf_val), logit in zip(cand_items, logits):
            score = _sigmoid(logit)
            reranked.append((idx, rrf_val, logit, score))

        reranked.sort(key=lambda item: item[3], reverse=True)
        results = []
        for rank, (idx, rrf_val, logit, score) in enumerate(
            reranked[:top_k], start=1
        ):
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    id=c.id,
                    text=c.text,
                    source=c.source,
                    page=c.page,
                    section=c.section,
                    rank=rank,
                    dense_score=self._dense_score(idx, q_emb),
                    bm25_score=float(bm25_scores[idx]),
                    rrf_score=float(rrf_val),
                    rerank_logit=float(logit),
                    rerank_score=float(score),
                    passed_threshold=bool(score >= threshold),
                )
            )
        return results, {"retrieval_s": time.perf_counter() - t0}
