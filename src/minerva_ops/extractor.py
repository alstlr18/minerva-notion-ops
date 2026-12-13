"""Stage 2: Gemini Vision structured extractor with content-addressed local cache."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import time
from pathlib import Path
from typing import List, Optional, Tuple

from minerva_ops.models import (
    BaselineExtractionSchema,
    EssayImage,
    ExtractedQuote,
    ExtractionMode,
    MemberExtractionSchema,
    MemberSubmission,
)


# Gemini 2.5 Flash published pricing reference (USD per 1M tokens) for telemetry estimation
GEMINI_25_FLASH_INPUT_USD_PER_1M = 0.30
GEMINI_25_FLASH_OUTPUT_USD_PER_1M = 2.50

V2_SYSTEM_PROMPT = """당신은 대학 독서토론 동아리 '미네르바'의 독후감 아카이브 정리 담당자입니다.
주어진 독후감 이미지(1~4장, 한 명의 부원이 작성)를 꼼꼼히 읽고 아래 두 가지를 정확히 JSON으로 추출하세요.

[규칙 1: 토론 주제 (discussion_topics)]
- 작성자가 토론을 위해 제시한 질문/발제문만 원문 그대로 추출합니다.
- '토론주제:', '토론 주제 1.', '주제:', 'Q.', '[주제] :' 같은 앞부분 라벨과, 질문 아래의 긴 배경 설명·예시 키워드·작성자 본인 답변은 제외합니다.
- 주제가 2개 이상이면 배열에 각각 분리해 넣습니다. 주제가 없으면 빈 배열 []을 반환합니다.

[규칙 2: 책 직접 인용 문구 (quotes)]
- 이미지에 등장하는 인용구 후보를 추출하되, 반드시 출처 유형(source_type)을 엄격히 구분하세요.
  1. "book_direct": 대상 도서 본문에서 직접 인용한 문장/구절 (따옴표, 인용 블록, 쪽수 표기 등)
  2. "other_work": 대상 도서가 아닌 다른 책·영화·유튜브·명언·인물 발언 인용 (예: 셜록 홈즈 대사, 외부 인터뷰 발언)
  3. "essay_heading": 작성자가 독후감 구성상 직접 붙인 소제목·핵심 질문 (따옴표나 기울임체여도 책 원문이 아니면 여기로 분류)
  4. "paraphrase_or_uncertain": 책의 짧은 키워드 단어(예: '유동적 자아')나 작성자가 자기 말로 요약한 문장, 원문 여부가 불확실한 구절
- 절대로 내용을 지어내거나 요약하지 말고 이미지에 적힌 원문 그대로 옮기세요.
- 각 인용구마다 confidence(0.0~1.0)와 분류 이유(reason)를 한국어 한 줄로 적으세요.
"""

V1_BASELINE_PROMPT = """대상 도서 '{book_title}'에 대한 독후감 이미지입니다.
이미지에서 (1) 작성자가 제시한 토론 주제와 (2) 책에서 인용한 문구를 JSON으로 추출하세요.
"""


def _compute_cache_key(
    book_title: str,
    images: List[EssayImage],
    mode: ExtractionMode,
    model_name: str,
) -> str:
    """Hash image bytes + extraction settings without embedding real member names."""
    hasher = hashlib.sha256()
    hasher.update(f"{mode}|{model_name}|{book_title}".encode("utf-8"))
    for idx, img in enumerate(images, start=1):
        p = Path(img.path)
        hasher.update(f"page_{idx}{img.extension}".encode("utf-8"))
        if p.exists():
            hasher.update(p.read_bytes())
    return hasher.hexdigest()[:20]


def build_pseudonymized_prompt(
    book_title: str,
    anon_id: str,
    page_count: int,
    mode: ExtractionMode = "v2_guardrail",
) -> str:
    """Build outgoing LLM prompt using only an anonymous ID and page indices (zero real names)."""
    if mode == "v1_baseline":
        return V1_BASELINE_PROMPT.format(book_title=book_title)
    page_labels = ", ".join(f"page_{i}" for i in range(1, page_count + 1))
    return (
        f"대상 도서: 《{book_title}》\n"
        f"작성자 ID: {anon_id}\n"
        f"첨부 이미지({page_count}장, 페이지 순서대로): {page_labels}\n\n"
        "위 이미지를 모두 읽고 스키마에 맞춰 토론 주제와 인용구 후보를 추출하세요."
    )


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimate Gemini 2.5 Flash API cost in USD."""
    in_cost = (input_tokens / 1_000_000) * GEMINI_25_FLASH_INPUT_USD_PER_1M
    out_cost = (output_tokens / 1_000_000) * GEMINI_25_FLASH_OUTPUT_USD_PER_1M
    return round(in_cost + out_cost, 6)


class GeminiVisionExtractor:
    """Calls Gemini Vision API with Structured Outputs and transparent token/cost tracking."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        cache_dir: Optional[Path] = None,
        max_retries: int = 3,
        fallback_models: Optional[List[str]] = None,
    ) -> None:
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY가 설정되지 않았습니다. .env 파일에 GEMINI_API_KEY를 입력해 주세요."
            )
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.fallback_models = [
            m.strip()
            for m in (fallback_models or [])
            if m.strip() and m.strip() != model_name
        ]
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _load_image_parts(self, images: List[EssayImage]) -> list:
        from google.genai import types

        parts = []
        for img in images:
            p = Path(img.path)
            mime_type, _ = mimetypes.guess_type(str(p))
            if not mime_type:
                mime_type = "image/jpeg" if img.extension in {".jpg", ".jpeg"} else "image/png"
            parts.append(
                types.Part.from_bytes(
                    data=p.read_bytes(),
                    mime_type=mime_type,
                )
            )
        return parts

    def extract_member(
        self,
        book_title: str,
        submission: MemberSubmission,
        mode: ExtractionMode = "v2_guardrail",
        use_cache: bool = True,
        anon_id: str = "member_anon",
    ) -> Tuple[MemberExtractionSchema, int, int, bool]:
        """Extract discussion topics and quotes for one member's images.

        Privacy guardrail: Real member names and original filenames are NEVER sent
        in LLM prompts or cache filenames; only pseudonymized IDs (`anon_id`, `page_N`)
        are sent externally, and real names are re-attached locally.

        Returns (result, input_tokens, output_tokens, from_cache).
        """
        if not submission.images:
            return MemberExtractionSchema(), 0, 0, True

        cache_path: Optional[Path] = None
        if self.cache_dir:
            key = _compute_cache_key(book_title, submission.images, mode, self.model_name)
            cache_path = self.cache_dir / f"{mode}_{key}.json"
            if use_cache and cache_path.exists():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                parsed = MemberExtractionSchema.model_validate(cached["result"])
                for q in parsed.quotes:
                    q.member_name = submission.member_name
                return (
                    parsed,
                    int(cached.get("input_tokens", 0)),
                    int(cached.get("output_tokens", 0)),
                    True,
                )

        from google.genai import types

        image_parts = self._load_image_parts(submission.images)
        prompt_text = build_pseudonymized_prompt(
            book_title=book_title,
            anon_id=anon_id,
            page_count=len(submission.images),
            mode=mode,
        )
        if mode == "v1_baseline":
            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=BaselineExtractionSchema,
                temperature=0.0,
            )
        else:
            config = types.GenerateContentConfig(
                system_instruction=V2_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=MemberExtractionSchema,
                temperature=0.0,
            )

        candidate_models = [self.model_name, *self.fallback_models]
        last_error: Optional[Exception] = None

        for model_idx, active_model in enumerate(candidate_models):
            for attempt in range(1, self.max_retries + 1):
                try:
                    response = self.client.models.generate_content(
                        model=active_model,
                        contents=[prompt_text, *image_parts],
                        config=config,
                    )
                    usage = getattr(response, "usage_metadata", None)
                    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
                    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)

                    raw_text = response.text or "{}"
                    if mode == "v1_baseline":
                        base = BaselineExtractionSchema.model_validate_json(raw_text)
                        parsed = MemberExtractionSchema(
                            discussion_topics=base.discussion_topics,
                            quotes=[
                                ExtractedQuote(
                                    text=q,
                                    member_name=anon_id,
                                    source_type="book_direct",
                                    confidence=1.0,
                                    reason="baseline_unfiltered",
                                )
                                for q in base.quotes
                            ],
                            extraction_notes="",
                        )
                    else:
                        parsed = MemberExtractionSchema.model_validate_json(raw_text)
                        for q in parsed.quotes:
                            q.member_name = anon_id

                    if active_model != self.model_name:
                        note = f"503/과부하로 폴백 모델({active_model}) 자동 전환 처리"
                        parsed.extraction_notes = (
                            f"{parsed.extraction_notes} / {note}".strip(" /")
                            if parsed.extraction_notes
                            else note
                        )

                    if cache_path:
                        # Cache stores only pseudonymized anon_id (never real member names)
                        cache_path.write_text(
                            json.dumps(
                                {
                                    "book_title": book_title,
                                    "anon_id": anon_id,
                                    "mode": mode,
                                    "model_name": active_model,
                                    "input_tokens": input_tokens,
                                    "output_tokens": output_tokens,
                                    "result": parsed.model_dump(),
                                },
                                ensure_ascii=False,
                                indent=2,
                            ),
                            encoding="utf-8",
                        )

                    # Re-attach real member name strictly locally
                    for q in parsed.quotes:
                        q.member_name = submission.member_name
                    return parsed, input_tokens, output_tokens, False

                except Exception as exc:  # pragma: no cover - transient API retry/fallback path
                    last_error = exc
                    status_code = getattr(exc, "code", None)
                    err_str = str(exc)
                    is_transient = (
                        status_code in {429, 500, 502, 503, 504}
                        or "503" in err_str
                        or "429" in err_str
                        or "UNAVAILABLE" in err_str
                        or "RESOURCE_EXHAUSTED" in err_str
                    )
                    if status_code in {400, 401, 403} and not is_transient:
                        raise RuntimeError(f"Gemini API client error ({status_code}): {exc}") from exc
                    if status_code == 404 or "NOT_FOUND" in err_str:
                        # Skip directly to next fallback model
                        break
                    if attempt < self.max_retries and is_transient:
                        time.sleep(min(8.0, 2.0 ** attempt))
                        continue
                    # Retries exhausted on this model -> try next fallback model if available
                    if model_idx < len(candidate_models) - 1:
                        break
                    raise RuntimeError(
                        f"Gemini extraction failed for {anon_id} across models "
                        f"{candidate_models}: {exc}"
                    ) from exc

        raise RuntimeError(f"Extraction failed for {anon_id}: {last_error}")
