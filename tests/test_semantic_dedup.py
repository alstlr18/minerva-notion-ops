"""Offline unit tests for embedding-based semantic quote deduplication."""

from __future__ import annotations

from typing import List, Sequence

from minerva_ops.models import ReviewQuoteItem
from minerva_ops.semantic_dedup import cosine_similarity, merge_semantic_duplicates


class FakeEmbeddingProvider:
    """Deterministic offline embedding provider for unit tests."""

    def __init__(self, mapping: dict[str, List[float]]) -> None:
        self.mapping = mapping
        self.received_texts: List[str] = []

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        self.received_texts.extend(texts)
        return [self.mapping[t] for t in texts]


def test_cosine_similarity_basic() -> None:
    assert round(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 6) == 1.0
    assert round(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 6) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_merge_semantic_duplicates_merges_above_threshold_and_keeps_distinct() -> None:
    q_long = "비록 돈은 없었지만 햇빛 찬란하게 빛나는 시간과 여름날을 마음껏 누리고 아낌없이 썼다는 점에서 나는 부자였다."
    q_short = "나는 부자였다. 돈은 없었지만, 햇살 좋은 시간과 여름날이야 얼마든지 있었기에 원하는 대로 흥청망청 쓸 수 있었다."
    q_distinct = "호수는 대지의 눈이다. 사람들은 그 눈을 들여다보며 자기 본성이 지닌 깊이를 헤아린다."
    q_quarantined = "외부 작품 인용 문장"

    items = [
        ReviewQuoteItem(id="q-1", text=f"“{q_long}”", members=["회원A"], status="approved", selected=True),
        ReviewQuoteItem(id="q-2", text=f"“{q_short}”", members=["게스트A"], status="approved", selected=True),
        ReviewQuoteItem(id="q-3", text=f"“{q_distinct}”", members=["회원B"], status="approved", selected=True),
        ReviewQuoteItem(
            id="q-4",
            text=f"“{q_quarantined}”",
            members=["회원C"],
            status="quarantined",
            quarantine_reason="외부 작품 인용",
            selected=False,
        ),
    ]

    # Vectors calibrated to mirror real cosine behavior:
    # cos(q_long, q_short) ≈ 0.99 (> 0.91 -> merge)
    # cos(q_long, q_distinct) ≈ 0.85 (< 0.91 -> keep separate)
    provider = FakeEmbeddingProvider(
        {
            q_long: [1.0, 0.0, 0.0],
            q_short: [0.99, 0.14, 0.0],
            q_distinct: [0.85, 0.0, 0.527],
        }
    )

    merged, sem_count = merge_semantic_duplicates(items, provider=provider, threshold=0.91)
    approved = [q for q in merged if q.status == "approved"]
    quarantined = [q for q in merged if q.status == "quarantined"]

    assert sem_count == 1
    assert len(approved) == 2
    assert approved[0].members == ["회원A", "게스트A"]
    assert approved[0].text == f"“{q_long}”"
    assert len(approved[0].merged_variants) == 1
    assert "의미 유사도" in approved[0].merged_variants[0]
    assert len(quarantined) == 1
    # Verify quarantined text and member names were NEVER passed to embedding API
    assert all("회원" not in t and "게스트" not in t for t in provider.received_texts)
    assert q_quarantined not in provider.received_texts
