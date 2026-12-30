"""Embedding-based semantic duplicate merger for cross-translation book quotes.

Empirical calibration across 3 Minerva books (204 real quote pairs) using
`gemini-embedding-001` (`SEMANTIC_SIMILARITY`):
- Hardest negative (distinct quotes in same book): 0.8846
- True cross-translation duplicate (Walden 2nd round): 0.9294
- Default auto-merge threshold: 0.91 (0 false merges across all 3 books)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

from minerva_ops.models import ReviewQuoteItem
from minerva_ops.postprocess import normalize_for_compare, sanitize_quote_body


DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_SEMANTIC_THRESHOLD = 0.91


class EmbeddingProvider(Protocol):
    """Pluggable embedding backend (Gemini API, local ONNX, or test mock)."""

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]: ...


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two dense vectors using stdlib math."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


class GeminiEmbeddingProvider:
    """Gemini Embedding API client with SHA-256 local disk cache.

    Privacy note: Only sanitized public book quotes are sent; member names
    and filenames are never passed to the embedding API.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: Optional[Path] = None,
    ) -> None:
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY가 설정되지 않았습니다. 의미 기반 중복 병합(--semantic-dedup)에는 API 키가 필요합니다."
            )
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.cache_path: Optional[Path] = None
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            safe_model = model_name.replace("/", "_")
            self.cache_path = cache_dir / f"embeddings_{safe_model}.json"

    def _load_cache(self) -> Dict[str, List[float]]:
        if self.cache_path and self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache(self, cache: Dict[str, List[float]]) -> None:
        if self.cache_path:
            self.cache_path.write_text(
                json.dumps(cache, ensure_ascii=False),
                encoding="utf-8",
            )

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Batch-embed texts with transparent local SHA-256 vector caching."""
        if not texts:
            return []

        cache = self._load_cache()
        keys = [_text_hash(t) for t in texts]
        missing_indices = [i for i, k in enumerate(keys) if k not in cache]

        if missing_indices:
            from google.genai import types

            missing_texts = [texts[i] for i in missing_indices]
            response = self.client.models.embed_content(
                model=self.model_name,
                contents=missing_texts,
                config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
            )
            for idx, emb in zip(missing_indices, response.embeddings):
                cache[keys[idx]] = [round(float(v), 6) for v in emb.values]
            self._save_cache(cache)

        return [cache[k] for k in keys]


def merge_semantic_duplicates(
    items: List[ReviewQuoteItem],
    provider: EmbeddingProvider,
    threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
) -> Tuple[List[ReviewQuoteItem], int]:
    """Merge semantically equivalent approved quotes whose cosine similarity >= threshold.

    Quarantined quotes are untouched. When two approved quotes merge, the longer
    (more complete) quote is preserved as primary and the merged variant + cosine
    score are recorded for transparency in the 30-second Review Console.
    """
    approved = [q for q in items if q.status == "approved"]
    quarantined = [q for q in items if q.status != "approved"]

    if len(approved) < 2:
        return items, 0

    clean_bodies = [sanitize_quote_body(q.text) for q in approved]
    vectors = provider.embed_texts(clean_bodies)

    merged_approved: List[ReviewQuoteItem] = []
    merged_vectors: List[List[float]] = []
    semantic_merged_count = 0

    for candidate, vec in zip(approved, vectors):
        best_idx: Optional[int] = None
        best_sim = 0.0
        for idx, existing_vec in enumerate(merged_vectors):
            sim = cosine_similarity(vec, existing_vec)
            if sim >= threshold and sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx is not None:
            semantic_merged_count += 1
            target = merged_approved[best_idx]
            for m in candidate.members:
                if m not in target.members:
                    target.members.append(m)

            cand_len = len(normalize_for_compare(candidate.text))
            target_len = len(normalize_for_compare(target.text))
            if cand_len > target_len:
                target.merged_variants.append(f"[의미 유사도 {best_sim:.2f}] {target.text}")
                target.text = candidate.text
                merged_vectors[best_idx] = vec
            else:
                target.merged_variants.append(f"[의미 유사도 {best_sim:.2f}] {candidate.text}")
        else:
            merged_approved.append(candidate)
            merged_vectors.append(vec)

    return merged_approved + quarantined, semantic_merged_count
