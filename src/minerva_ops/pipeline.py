"""End-to-end pipeline orchestrator & RunState JSON persistence."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from minerva_ops.config import Settings, load_member_roster
from minerva_ops.extractor import GeminiVisionExtractor, estimate_cost_usd
from minerva_ops.models import ExtractionMode, RunMetrics, RunState
from minerva_ops.postprocess import GuardrailConfig, postprocess_submissions
from minerva_ops.scanner import scan_book_folder
from minerva_ops.semantic_dedup import (
    DEFAULT_SEMANTIC_THRESHOLD,
    GeminiEmbeddingProvider,
    merge_semantic_duplicates,
)


def make_run_id(book_title: str, mode: ExtractionMode) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_book = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in book_title).strip("_")
    return f"{ts}_{safe_book}_{mode}"


def save_run_state(state: RunState, runs_dir: Path) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{state.run_id}.json"
    path.write_text(
        json.dumps(state.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def load_run_state(path: Path) -> RunState:
    return RunState.model_validate_json(path.read_text(encoding="utf-8"))


def run_extract_pipeline(
    folder_path: Path,
    book_title: str,
    settings: Settings,
    mode: ExtractionMode = "v2_guardrail",
    use_cache: bool = True,
    target_page_id: Optional[str] = None,
    target_toggle_title: Optional[str] = None,
    guardrail_cfg: GuardrailConfig = GuardrailConfig(),
    semantic_dedup: bool = True,
) -> TupleRunOutput:
    """Execute Stage 1 (scan) -> Stage 2 (Vision extract) -> Stage 2B (guardrail & hybrid dedup)."""
    roster = load_member_roster(settings.members_file)
    scan = scan_book_folder(folder_path, roster)

    fallback_list = [
        m.strip()
        for m in settings.gemini_fallback_models.split(",")
        if m.strip()
    ]
    extractor = GeminiVisionExtractor(
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_model,
        cache_dir=settings.runs_dir / "cache",
        fallback_models=fallback_list,
    )

    started = time.perf_counter()
    total_in = 0
    total_out = 0
    for idx, sub in enumerate(scan.submissions, start=1):
        if not sub.images:
            continue
        extracted, in_tok, out_tok, from_cache = extractor.extract_member(
            book_title=book_title,
            submission=sub,
            mode=mode,
            use_cache=use_cache,
            anon_id=f"member_{idx:02d}",
        )
        sub.discussion_topics = extracted.discussion_topics
        sub.raw_quotes = extracted.quotes
        sub.extraction_notes = extracted.extraction_notes
        sub.extracted_from_cache = from_cache
        total_in += in_tok
        total_out += out_tok

    extraction_seconds = round(time.perf_counter() - started, 3)

    quotes, merged_count = postprocess_submissions(
        scan.submissions,
        mode=mode,
        cfg=guardrail_cfg,
    )

    semantic_merged = 0
    if semantic_dedup and mode == "v2_guardrail" and settings.gemini_api_key:
        emb_provider = GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_embedding_model,
            cache_dir=settings.runs_dir / "cache",
        )
        quotes, semantic_merged = merge_semantic_duplicates(
            quotes,
            provider=emb_provider,
            threshold=settings.semantic_dedup_threshold,
        )

    approved_count = sum(1 for q in quotes if q.status == "approved")
    quarantined_count = sum(1 for q in quotes if q.status == "quarantined")
    raw_quote_count = sum(len(s.raw_quotes) for s in scan.submissions)

    metrics = RunMetrics(
        mode=mode,
        model_name=settings.gemini_model,
        total_images=scan.total_images,
        submitted_members=scan.submitted_members,
        guest_members=scan.guest_members,
        extraction_seconds=extraction_seconds,
        input_tokens=total_in,
        output_tokens=total_out,
        estimated_cost_usd=estimate_cost_usd(total_in, total_out),
        raw_quote_count=raw_quote_count,
        approved_quote_count=approved_count,
        quarantined_quote_count=quarantined_count,
        merged_duplicate_count=merged_count + semantic_merged,
        semantic_merged_count=semantic_merged,
    )

    state = RunState(
        run_id=make_run_id(book_title, mode),
        book_title=book_title,
        folder_path=str(scan.folder_path),
        created_at=datetime.now(timezone.utc).isoformat(),
        mode=mode,
        target_page_id=target_page_id,
        target_toggle_title=target_toggle_title,
        submissions=scan.submissions,
        quotes=quotes,
        unmatched_files=scan.unmatched_files,
        metrics=metrics,
    )
    saved_path = save_run_state(state, settings.runs_dir)
    return state, saved_path


TupleRunOutput = tuple[RunState, Path]


def replay_postprocess(
    run_path: Path,
    mode: Optional[ExtractionMode] = None,
    guardrail_cfg: GuardrailConfig = GuardrailConfig(),
    semantic_dedup: bool = False,
    settings: Optional[Settings] = None,
    semantic_threshold: Optional[float] = None,
) -> RunState:
    """Replay guardrails & lexical/semantic dedup on a saved RunState without Vision re-calls."""
    state = load_run_state(run_path)
    effective_mode = mode or state.mode
    quotes, merged_count = postprocess_submissions(
        state.submissions,
        mode=effective_mode,
        cfg=guardrail_cfg,
    )

    semantic_merged = 0
    if semantic_dedup and effective_mode == "v2_guardrail":
        cfg = settings
        if cfg is None:
            from minerva_ops.config import get_settings

            cfg = get_settings()
        emb_provider = GeminiEmbeddingProvider(
            api_key=cfg.gemini_api_key,
            model_name=cfg.gemini_embedding_model,
            cache_dir=cfg.runs_dir / "cache",
        )
        threshold = (
            semantic_threshold
            if semantic_threshold is not None
            else getattr(cfg, "semantic_dedup_threshold", DEFAULT_SEMANTIC_THRESHOLD)
        )
        quotes, semantic_merged = merge_semantic_duplicates(
            quotes,
            provider=emb_provider,
            threshold=threshold,
        )

    state.mode = effective_mode
    state.quotes = quotes
    state.metrics.mode = effective_mode
    state.metrics.approved_quote_count = sum(1 for q in quotes if q.status == "approved")
    state.metrics.quarantined_quote_count = sum(1 for q in quotes if q.status == "quarantined")
    state.metrics.merged_duplicate_count = merged_count + semantic_merged
    state.metrics.semantic_merged_count = semantic_merged
    save_run_state(state, run_path.parent)
    return state
