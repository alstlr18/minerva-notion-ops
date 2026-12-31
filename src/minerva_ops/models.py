"""Pydantic data models shared across scan, extract, review, publish, and eval stages."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


QuoteSourceType = Literal[
    "book_direct",
    "other_work",
    "essay_heading",
    "paraphrase_or_uncertain",
]

QuoteStatus = Literal["approved", "quarantined", "merged_duplicate"]
ExtractionMode = Literal["v2_guardrail", "v1_baseline"]


class EssayImage(BaseModel):
    """Single normalized essay image belonging to a member."""

    path: str
    filename: str
    member_name: str
    page_index: int = Field(ge=1, description="1-based page order parsed from filename")
    extension: str


class ExtractedQuote(BaseModel):
    """Raw quote candidate returned by Vision LLM for one member."""

    text: str
    member_name: str = ""
    source_type: QuoteSourceType = "book_direct"
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    reason: str = ""
    page_hint: Optional[str] = None


class MemberExtractionSchema(BaseModel):
    """Structured Output schema enforced on Gemini Vision responses."""

    discussion_topics: List[str] = Field(
        default_factory=list,
        description="발제문/토론 주제 질문만 원문 그대로 추출 (배경 부연설명·본인 답변·접두어 '토론주제:' 제외)",
    )
    quotes: List[ExtractedQuote] = Field(
        default_factory=list,
        description="독후감 내 인용 후보 문구 목록과 출처 분류(책 직접 인용/외부 작품/독후감 소제목/불확실)",
    )
    extraction_notes: str = Field(
        default="",
        description="흐림·잘림·특이사항 등 검수자가 참고할 짧은 메모",
    )


class BaselineExtractionSchema(BaseModel):
    """Minimal Baseline schema (V1) without guardrail classification, used for eval comparison."""

    discussion_topics: List[str] = Field(default_factory=list)
    quotes: List[str] = Field(default_factory=list)


class MemberSubmission(BaseModel):
    """Member entry in fixed roster order (or detected guest)."""

    member_name: str
    is_roster_member: bool = True
    include_in_publish: bool = True
    images: List[EssayImage] = Field(default_factory=list)
    discussion_topics: List[str] = Field(default_factory=list)
    raw_quotes: List[ExtractedQuote] = Field(default_factory=list)
    extraction_notes: str = ""
    extracted_from_cache: bool = False


class ReviewQuoteItem(BaseModel):
    """Post-processed quote item presented in the 30-second Human-in-the-Loop review UI."""

    id: str
    text: str
    members: List[str] = Field(default_factory=list)
    source_type: QuoteSourceType = "book_direct"
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    reason: str = ""
    status: QuoteStatus = "approved"
    quarantine_reason: Optional[str] = None
    merged_variants: List[str] = Field(default_factory=list)
    selected: bool = True


class RunMetrics(BaseModel):
    """Telemetry recorded on every run to provide auditable benchmark numbers."""

    mode: ExtractionMode = "v2_guardrail"
    model_name: str = "gemini-3.5-flash-lite"
    total_images: int = 0
    submitted_members: int = 0
    guest_members: List[str] = Field(default_factory=list)
    extraction_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    raw_quote_count: int = 0
    approved_quote_count: int = 0
    quarantined_quote_count: int = 0
    merged_duplicate_count: int = 0
    semantic_merged_count: int = 0
    publish_seconds: Optional[float] = None
    uploaded_images: int = 0
    failed_uploads: int = 0


class RunState(BaseModel):
    """Complete serializable state for one book discussion archiving run."""

    run_id: str
    book_title: str
    folder_path: str
    created_at: str
    mode: ExtractionMode = "v2_guardrail"
    target_page_id: Optional[str] = None
    target_toggle_title: Optional[str] = None
    submissions: List[MemberSubmission] = Field(default_factory=list)
    quotes: List[ReviewQuoteItem] = Field(default_factory=list)
    unmatched_files: List[str] = Field(default_factory=list)
    metrics: RunMetrics = Field(default_factory=RunMetrics)
