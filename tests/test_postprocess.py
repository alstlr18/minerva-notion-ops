"""Unit tests for Stage 2B guardrails, quote sanitizer, and duplicate merger."""

from __future__ import annotations

from minerva_ops.models import ExtractedQuote, MemberSubmission
from minerva_ops.postprocess import (
    are_duplicate_quotes,
    format_notion_quote,
    postprocess_submissions,
    sanitize_topic,
)


def test_sanitize_topic_strips_common_member_prefixes() -> None:
    assert sanitize_topic("[주제] : 여러분에게 ‘떠남’은 회피인가요 용기인가요") == "여러분에게 ‘떠남’은 회피인가요 용기인가요"
    assert sanitize_topic("토론 주제 1. 내가 줄일 수 있는 불필요한 일은 무엇인가?") == "내가 줄일 수 있는 불필요한 일은 무엇인가?"
    assert sanitize_topic("질문)자연 속에서 가장 좋아하는 것?") == "자연 속에서 가장 좋아하는 것?"
    assert sanitize_topic("Q. 나이가 들면서 얻는 것보다 잃는 것이 더 많기 때문이다.") == "나이가 들면서 얻는 것보다 잃는 것이 더 많기 때문이다."


def test_format_notion_quote_cleans_citations_and_quotes() -> None:
    assert (
        format_notion_quote('“논리정연한 기록은 강한 설득력을 갖는다.” (92쪽)')
        == "“논리정연한 기록은 강한 설득력을 갖는다.”"
    )
    assert (
        format_notion_quote("하지만 그런 은혜가 거꾸로 미움을 낳는다는 것을 나는 압니다. -p.395-396")
        == "“하지만 그런 은혜가 거꾸로 미움을 낳는다는 것을 나는 압니다.”"
    )


def test_duplicate_detection_partial_and_cross_translation() -> None:
    # Partial-quote overlap (short excerpt inside longer passage)
    short_q = "그 과정에서 가장 먼저 선택받는 기업은, 시도할 수 있는 자유, 즉 부담 없이 경험을 시작하게 만드는 힘을 제공하는 기업일 것이다."
    long_q = "소비자는 이제 제품을 고르는 것이 아니라 나의 취향, 나의 생활, 나의 세계를 구성해주는 도구를 선택한다. 그 과정에서 가장 먼저 선택받는 기업은, 시도할 수 있는 자유, 즉 부담 없이 경험을 시작하게 만드는 힘을 제공하는 기업일 것이다."
    assert are_duplicate_quotes(short_q, long_q) is True

    # Cross-translation overlap sharing core stems
    tr1 = "수심을 측정해보려고도 하지 않은 채 오랫동안 호수에 바닥이 없다고 믿는 걸 보면 그저 놀랍다."
    tr2 = "수심을 재어볼 수고도 하지 않고 호수에 바닥이 없다고 오랫동안 믿는다는 사실은 놀라운 일이다."
    assert are_duplicate_quotes(tr1, tr2) is True

    # Short excerpt inside multi-sentence quote with 1-syllable variant
    short_walden = "순결하고 싶다면 절제할 줄 알아야 한다."
    long_walden = "순결하고 싶으면 절제할 줄 알아야 한다. 순결하지 못한 사람은 십중팔구 게으른 사람이고, 난롯가를 떠날 줄 모르는 사람이다."
    assert are_duplicate_quotes(short_walden, long_walden) is True

    # Distinct quotes from the same book must NOT merge
    distinct_a = "호수는 대지의 눈이다. 사람들은 그 눈을 들여다보며 자기 본성이 지닌 깊이를 헤아린다."
    distinct_b = "집의 문틀과 문지방은 사라졌지만, 그들이 심어두고 간 라일락만큼은 한 세대가 지난 뒤에도 해마다 봄이면 향기로운 꽃을 피운다."
    assert are_duplicate_quotes(distinct_a, distinct_b) is False


def test_guardrail_quarantines_non_book_and_merges_duplicates() -> None:
    subs = [
        MemberSubmission(
            member_name="회원A",
            discussion_topics=["토론주제: 다양성을 어떻게 반영해야 매출로 이어질까?"],
            raw_quotes=[
                ExtractedQuote(
                    text="불가능한 것을 모두 제외하고 남는 것이 아무리 믿기 어려워도 진실이다.",
                    member_name="회원A",
                    source_type="other_work",
                    confidence=0.95,
                    reason="외부 작품 대사 인용",
                )
            ],
        ),
        MemberSubmission(
            member_name="회원B",
            discussion_topics=[],
            raw_quotes=[
                ExtractedQuote(
                    text="글을 쓰는 재능이 진실을 왜곡하는 재능이 될 때, 독자는 무엇을 믿어야 하는가.",
                    member_name="회원B",
                    source_type="essay_heading",
                    confidence=0.9,
                    reason="독후감 소제목",
                ),
                ExtractedQuote(
                    text="유동적 자아",
                    member_name="회원B",
                    source_type="book_direct",
                    confidence=0.95,
                    reason="책 속 짧은 키워드",
                ),
            ],
        ),
        MemberSubmission(
            member_name="회원C",
            discussion_topics=[],
            raw_quotes=[
                ExtractedQuote(
                    text="아무튼 마음에 안 든다, 아무튼 마음에 안 든다.",
                    member_name="회원C",
                    source_type="book_direct",
                    confidence=0.98,
                    reason="책 본문 직접 인용",
                )
            ],
        ),
        MemberSubmission(
            member_name="회원D",
            discussion_topics=[],
            raw_quotes=[
                ExtractedQuote(
                    text="아무튼 마음에 안 든다. 아무튼 마음에 안 든다..... p.346",
                    member_name="회원D",
                    source_type="book_direct",
                    confidence=0.96,
                    reason="책 본문 직접 인용",
                )
            ],
        ),
    ]

    items, merged_count = postprocess_submissions(subs, mode="v2_guardrail")
    approved = [q for q in items if q.status == "approved"]
    quarantined = [q for q in items if q.status == "quarantined"]

    assert subs[0].discussion_topics == ["다양성을 어떻게 반영해야 매출로 이어질까?"]
    assert len(approved) == 1
    assert approved[0].members == ["회원C", "회원D"]
    assert merged_count == 1
    assert len(quarantined) == 3
    assert all(q.selected is False for q in quarantined)
