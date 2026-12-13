"""Stage 2B: Deterministic guardrails, quote sanitizer, and duplicate merger.

All logic here is pure Python and offline-replayable on cached Vision outputs
with zero LLM API calls — allowing exact before/after guardrail evaluation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import List, Set, Tuple

from minerva_ops.models import (
    ExtractedQuote,
    ExtractionMode,
    MemberSubmission,
    ReviewQuoteItem,
)


# Leading label prefixes commonly written by club members before their discussion topic
_TOPIC_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"[-•*▪▶]\s*|"
    r"\[\s*(?:토론\s*주제|토의\s*주제|주제|발제|질문)\s*\d*\s*\]\s*[:\-)]?\s*|"
    r"(?:토론\s*주제|토의\s*주제|발제\s*주제|발제문|발제|주제|질문)\s*\d*\s*[:.\-)]+\s*|"
    r"(?:Q|q)\s*\d*\s*[.):\-]\s*|"
    r"\d+\s*[.)]\s*"
    r")+"
)

# Trailing page / chapter citations such as "(92쪽)", "(166p)", "-p.395-396", "(p.419)", "(2장 「...」)"
_TRAILING_CITATION_RE = re.compile(
    r"\s*(?:"
    r"\(\s*(?:p\.?\s*\d+(?:\s*[-~]\s*\d+)?|\d+\s*[p쪽]|[0-9]+장[^)]*)\s*\)|"
    r"[-–—]\s*p\.?\s*\d+(?:\s*[-~]\s*\d+)?|"
    r"p\.?\s*\d+(?:\s*[-~]\s*\d+)?|"
    r"\d+\s*쪽"
    r")\s*$",
    re.IGNORECASE,
)

_SURROUNDING_QUOTES = "\"'“”‘’「」『』"
_PUNCT_SPACE_RE = re.compile(r"[^\w가-힣]+")
_KOREAN_WORD_RE = re.compile(r"[가-힣]{2,}")


@dataclass(frozen=True)
class GuardrailConfig:
    """Configurable thresholds for deterministic quote guardrails."""

    min_confidence: float = 0.75
    min_char_length: int = 12
    seq_similarity_threshold: float = 0.68
    bigram_jaccard_threshold: float = 0.55
    stem_overlap_threshold: float = 0.45
    stem_seq_floor: float = 0.44


def sanitize_topic(raw: str) -> str:
    """Strip common bullet/label prefixes while preserving the member's original question."""
    text = unicodedata.normalize("NFC", raw).strip()
    text = re.sub(r"\s+", " ", text)
    cleaned = _TOPIC_PREFIX_RE.sub("", text).strip()
    return cleaned or text


def sanitize_quote_body(raw: str) -> str:
    """Normalize whitespace, strip trailing page hints and surrounding quotes."""
    text = unicodedata.normalize("NFC", raw).strip()
    text = re.sub(r"\s+", " ", text)
    # Remove leading bullet marker if present
    text = re.sub(r"^[-•*]\s*", "", text).strip()
    # Strip trailing page/chapter citation (may appear outside or inside quotes)
    text = _TRAILING_CITATION_RE.sub("", text).strip()
    # Strip outer quotes repeatedly if balanced or hanging
    while len(text) >= 2 and text[0] in _SURROUNDING_QUOTES and text[-1] in _SURROUNDING_QUOTES:
        text = text[1:-1].strip()
    text = text.strip("\"“”").strip()
    text = _TRAILING_CITATION_RE.sub("", text).strip()
    return text


def format_notion_quote(raw: str) -> str:
    """Format a sanitized quote in Minerva Notion standard style: “...”."""
    body = sanitize_quote_body(raw)
    if not body:
        return ""
    return f"“{body}”"


def normalize_for_compare(text: str) -> str:
    """Lowercase and remove punctuation/whitespace for robust duplicate detection."""
    body = sanitize_quote_body(text).lower()
    return _PUNCT_SPACE_RE.sub("", body)


def _char_bigrams(s: str) -> Set[str]:
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _korean_content_stems(text: str) -> Set[str]:
    """Extract 2-char Korean word prefixes to catch cross-translator near-duplicates."""
    words = _KOREAN_WORD_RE.findall(sanitize_quote_body(text))
    return {w[:2] for w in words if len(w) >= 2}


def are_duplicate_quotes(a: str, b: str, cfg: GuardrailConfig = GuardrailConfig()) -> bool:
    """Determine if two quote strings represent the same book passage.

    Handles:
    1. Exact or normalized match
    2. Partial/substring quotation (one member quoted 1 sentence, another quoted 2)
    3. Near-duplicate punctuation/typo differences (SequenceMatcher / bigram Jaccard)
    4. Cross-translator equivalents sharing core Korean content stems
    """
    na = normalize_for_compare(a)
    nb = normalize_for_compare(b)
    if not na or not nb:
        return False
    if na == nb:
        return True

    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    if len(shorter) >= 10 and shorter in longer:
        return True

    seq_ratio = SequenceMatcher(None, na, nb).ratio()
    if seq_ratio >= cfg.seq_similarity_threshold:
        return True

    bg_a, bg_b = _char_bigrams(na), _char_bigrams(nb)
    jaccard = len(bg_a & bg_b) / max(1, len(bg_a | bg_b))
    if jaccard >= cfg.bigram_jaccard_threshold:
        return True

    stems_a, stems_b = _korean_content_stems(a), _korean_content_stems(b)
    if stems_a and stems_b:
        min_stems = min(len(stems_a), len(stems_b))
        overlap = len(stems_a & stems_b) / max(1, min_stems)
        if min_stems >= 4 and overlap >= cfg.stem_overlap_threshold and seq_ratio >= cfg.stem_seq_floor:
            return True

    # Sentence-level local matching when one quote is a short excerpt of a multi-sentence quote
    longer_raw, shorter_raw = (a, b) if len(na) >= len(nb) else (b, a)
    if len(longer) > len(shorter) * 1.4:
        sentences = [
            s.strip()
            for s in re.split(r"[.?!~]+", sanitize_quote_body(longer_raw))
            if len(normalize_for_compare(s)) >= 10
        ]
        s_norm = normalize_for_compare(shorter_raw)
        s_stems = _korean_content_stems(shorter_raw)
        for sent in sentences:
            sent_norm = normalize_for_compare(sent)
            local_seq = SequenceMatcher(None, s_norm, sent_norm).ratio()
            if local_seq >= cfg.seq_similarity_threshold:
                return True
            sent_stems = _korean_content_stems(sent)
            if s_stems and sent_stems:
                min_s = min(len(s_stems), len(sent_stems))
                local_overlap = len(s_stems & sent_stems) / max(1, min_s)
                if min_s >= 4 and local_overlap >= 0.55:
                    return True

    return False


def _quarantine_check(
    quote: ExtractedQuote,
    cleaned_body: str,
    cfg: GuardrailConfig,
) -> str | None:
    """Return a Korean quarantine reason if a quote should be held for human check, else None."""
    if quote.source_type == "other_work":
        return f"외부 작품/타인 발언 인용 ({quote.reason or '책 원문 아님'})"
    if quote.source_type == "essay_heading":
        return f"독후감 소제목/자체 질문 ({quote.reason or '책 원문 아님'})"
    if quote.source_type == "paraphrase_or_uncertain":
        return f"요약/불확실 인용 ({quote.reason or '직접 인용 불확실'})"
    if len(normalize_for_compare(cleaned_body)) < cfg.min_char_length:
        return f"단문/키워드 수준 ({cfg.min_char_length}자 미만)"
    if quote.confidence < cfg.min_confidence:
        return f"신뢰도 낮음 ({quote.confidence:.2f} < {cfg.min_confidence:.2f})"
    return None


def postprocess_submissions(
    submissions: List[MemberSubmission],
    mode: ExtractionMode = "v2_guardrail",
    cfg: GuardrailConfig = GuardrailConfig(),
) -> Tuple[List[ReviewQuoteItem], int]:
    """Sanitize topics in-place, apply guardrails, and merge duplicate quotes.

    In `v1_baseline` mode, guardrails and deduplication are intentionally bypassed
    so evaluation scripts can measure exact Baseline vs V2 improvements.

    Returns (review_quote_items, merged_duplicate_count).
    """
    # 1. Sanitize discussion topics per member (deduping exact duplicates within same member)
    for sub in submissions:
        seen_topics: List[str] = []
        for raw_topic in sub.discussion_topics:
            cleaned = sanitize_topic(raw_topic)
            if cleaned and cleaned not in seen_topics:
                seen_topics.append(cleaned)
        sub.discussion_topics = seen_topics

    # 2. Collect raw quotes from all included members
    approved_items: List[ReviewQuoteItem] = []
    quarantined_items: List[ReviewQuoteItem] = []
    merged_count = 0
    seq_id = 0

    for sub in submissions:
        if not sub.include_in_publish:
            continue
        for raw_q in sub.raw_quotes:
            formatted = format_notion_quote(raw_q.text)
            body = sanitize_quote_body(raw_q.text)
            if not body:
                continue

            member = raw_q.member_name or sub.member_name

            if mode == "v1_baseline":
                seq_id += 1
                approved_items.append(
                    ReviewQuoteItem(
                        id=f"q-{seq_id:03d}",
                        text=formatted,
                        members=[member],
                        source_type="book_direct",
                        confidence=raw_q.confidence,
                        reason=raw_q.reason,
                        status="approved",
                        selected=True,
                    )
                )
                continue

            # V2 Guardrail check
            q_reason = _quarantine_check(raw_q, body, cfg)
            if q_reason is not None:
                seq_id += 1
                quarantined_items.append(
                    ReviewQuoteItem(
                        id=f"q-{seq_id:03d}",
                        text=formatted,
                        members=[member],
                        source_type=raw_q.source_type,
                        confidence=raw_q.confidence,
                        reason=raw_q.reason,
                        status="quarantined",
                        quarantine_reason=q_reason,
                        selected=False,
                    )
                )
                continue

            # V2 Duplicate / partial-quote merger against existing approved items
            matched_existing: ReviewQuoteItem | None = None
            for existing in approved_items:
                if are_duplicate_quotes(existing.text, formatted, cfg):
                    matched_existing = existing
                    break

            if matched_existing is not None:
                merged_count += 1
                if member not in matched_existing.members:
                    matched_existing.members.append(member)
                # Keep the fuller (longer) passage as primary text
                if len(normalize_for_compare(formatted)) > len(
                    normalize_for_compare(matched_existing.text)
                ):
                    matched_existing.merged_variants.append(matched_existing.text)
                    matched_existing.text = formatted
                elif formatted != matched_existing.text:
                    matched_existing.merged_variants.append(formatted)
                continue

            seq_id += 1
            approved_items.append(
                ReviewQuoteItem(
                    id=f"q-{seq_id:03d}",
                    text=formatted,
                    members=[member],
                    source_type=raw_q.source_type,
                    confidence=raw_q.confidence,
                    reason=raw_q.reason,
                    status="approved",
                    selected=True,
                )
            )

    return approved_items + quarantined_items, merged_count
