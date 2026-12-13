"""Stage 3: FastAPI one-stop AX operations console (Scan -> Extract -> 30s Review -> Publish)."""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from minerva_ops.config import PROJECT_ROOT, Settings, get_settings
from minerva_ops.models import ExtractionMode, RunState
from minerva_ops.notion_publisher import NotionPublisher
from minerva_ops.pipeline import load_run_state, run_extract_pipeline, save_run_state
from minerva_ops.scanner import SUPPORTED_EXTENSIONS


STATIC_DIR = Path(__file__).resolve().parent / "static"
DEMO_RUN_PATH = PROJECT_ROOT / "demo" / "sample_run.json"
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9가-힣_\-]+$")


class ExtractRequestPayload(BaseModel):
    folder_name: str
    book_title: str
    mode: ExtractionMode = "v2_guardrail"
    use_cache: bool = True


class MemberEditPayload(BaseModel):
    member_name: str
    include_in_publish: bool
    discussion_topics: List[str]


class QuoteEditPayload(BaseModel):
    id: str
    text: str
    selected: bool


class SaveReviewPayload(BaseModel):
    run_id: Optional[str] = None
    target_page_id: Optional[str] = None
    target_toggle_title: Optional[str] = None
    members: List[MemberEditPayload]
    quotes: List[QuoteEditPayload]


class PublishRequestPayload(BaseModel):
    run_id: Optional[str] = None
    page_id_or_url: str
    target_toggle_title: Optional[str] = None
    upload_images: bool = True
    dry_run: bool = False


def create_console_app(
    initial_run_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> FastAPI:
    """Create the full one-stop FastAPI operations console.

    Supports both:
    - Full one-stop mode (folder listing -> Gemini extract -> 30s review -> Notion publish)
    - Single-run mode when `initial_run_path` is provided (backward compatible with `review <file>`)
    """
    cfg = settings or get_settings()
    app = FastAPI(title="Minerva Notion Ops — AX 운영 콘솔", version="0.2.0")

    def _resolve_run_path(run_id: Optional[str]) -> Path:
        if not run_id:
            if initial_run_path and initial_run_path.exists():
                return initial_run_path
            if DEMO_RUN_PATH.exists():
                return DEMO_RUN_PATH
            raise HTTPException(status_code=404, detail="불러올 실행 기록이 없습니다.")

        if run_id == "demo_sample":
            if DEMO_RUN_PATH.exists():
                return DEMO_RUN_PATH
            raise HTTPException(status_code=404, detail="샘플 데모 파일이 없습니다.")

        if initial_run_path and initial_run_path.stem == run_id and initial_run_path.exists():
            return initial_run_path

        if not _SAFE_RUN_ID_RE.match(run_id):
            raise HTTPException(status_code=400, detail="유효하지 않은 run_id 형식입니다.")

        candidate = (cfg.runs_dir / f"{run_id}.json").resolve()
        try:
            candidate.relative_to(cfg.runs_dir.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="허용되지 않은 경로입니다.") from exc

        if not candidate.exists():
            raise HTTPException(status_code=404, detail=f"실행 파일을 찾을 수 없습니다: {run_id}")
        return candidate

    def _load_state(run_id: Optional[str] = None) -> tuple[RunState, Path]:
        path = _resolve_run_path(run_id)
        return load_run_state(path), path

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "review.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/api/meta")
    def get_meta() -> dict:
        """Return safe UI bootstrap metadata (never exposing raw secrets)."""
        folders = []
        root = cfg.essays_root_dir
        if root.exists() and root.is_dir():
            for entry in sorted(root.iterdir(), key=lambda p: p.name):
                if not entry.is_dir() or entry.name == "표지":
                    continue
                img_count = sum(
                    1
                    for f in entry.iterdir()
                    if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
                )
                if img_count > 0:
                    folders.append({"name": entry.name, "image_count": img_count})

        runs = []
        if DEMO_RUN_PATH.exists():
            demo_st = load_run_state(DEMO_RUN_PATH)
            runs.append(
                {
                    "run_id": "demo_sample",
                    "book_title": f"[비식별 데모] {demo_st.book_title}",
                    "mode": demo_st.mode,
                    "is_demo": True,
                }
            )
        if initial_run_path and initial_run_path.exists():
            init_st = load_run_state(initial_run_path)
            if init_st.run_id != "demo_sample":
                runs.append(
                    {
                        "run_id": init_st.run_id,
                        "book_title": init_st.book_title,
                        "mode": init_st.mode,
                        "is_demo": False,
                    }
                )
        if cfg.runs_dir.exists():
            seen = {r["run_id"] for r in runs}
            for rp in sorted(cfg.runs_dir.glob("*.json"), reverse=True):
                try:
                    st = load_run_state(rp)
                except Exception:
                    continue
                if st.run_id in seen:
                    continue
                seen.add(st.run_id)
                runs.append(
                    {
                        "run_id": st.run_id,
                        "book_title": st.book_title,
                        "mode": st.mode,
                        "is_demo": False,
                    }
                )

        default_run_id = (
            initial_run_path.stem
            if (initial_run_path and initial_run_path.exists())
            else ("demo_sample" if DEMO_RUN_PATH.exists() else (runs[0]["run_id"] if runs else None))
        )

        return {
            "folders": folders,
            "runs": runs,
            "default_run_id": default_run_id,
            "has_gemini_key": bool(cfg.gemini_api_key and "your_" not in cfg.gemini_api_key),
            "has_notion_token": bool(cfg.notion_token and "your_" not in cfg.notion_token),
            "gemini_model": cfg.gemini_model,
        }

    @app.get("/api/run")
    def get_run(run_id: Optional[str] = Query(default=None)) -> dict:
        state, _ = _load_state(run_id)
        return state.model_dump()

    @app.post("/api/extract")
    def extract_folder(payload: ExtractRequestPayload) -> dict:
        if not cfg.gemini_api_key or "your_" in cfg.gemini_api_key:
            raise HTTPException(
                status_code=400,
                detail="GEMINI_API_KEY가 .env에 설정되어 있지 않습니다.",
            )

        root = cfg.essays_root_dir.resolve()
        target_dir = (root / payload.folder_name).resolve()
        try:
            target_dir.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="허용된 도서 루트 외부 폴더입니다.") from exc

        if not target_dir.exists() or not target_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"도서 폴더를 찾을 수 없습니다: {payload.folder_name}")

        book_title = payload.book_title.strip() or payload.folder_name
        try:
            state, _ = run_extract_pipeline(
                folder_path=target_dir,
                book_title=book_title,
                settings=cfg,
                mode=payload.mode,
                use_cache=payload.use_cache,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"추출 중 오류가 발생했습니다: {exc}") from exc

        return state.model_dump()

    @app.get("/api/image")
    def get_image(
        member: str = Query(...),
        filename: str = Query(...),
        run_id: Optional[str] = Query(default=None),
    ) -> FileResponse:
        state, _ = _load_state(run_id)
        allowed_root = Path(state.folder_path).resolve()
        for sub in state.submissions:
            if sub.member_name == member:
                for img in sub.images:
                    if img.filename == filename:
                        p = Path(img.path).resolve()
                        try:
                            p.relative_to(allowed_root)
                        except ValueError as exc:
                            raise HTTPException(
                                status_code=403,
                                detail="허용된 도서 폴더 외부 경로 접근이 차단되었습니다.",
                            ) from exc
                        if p.is_file():
                            return FileResponse(path=str(p))
        raise HTTPException(status_code=404, detail="Image not found in run state")

    @app.post("/api/run/save")
    def save_review(payload: SaveReviewPayload) -> dict:
        if payload.run_id == "demo_sample":
            return {"status": "demo_readonly", "run_id": "demo_sample"}

        state, run_path = _load_state(payload.run_id)
        state.target_page_id = (payload.target_page_id or "").strip() or None
        state.target_toggle_title = (payload.target_toggle_title or "").strip() or None

        member_map = {m.member_name: m for m in payload.members}
        for sub in state.submissions:
            if sub.member_name in member_map:
                edit = member_map[sub.member_name]
                sub.include_in_publish = edit.include_in_publish
                sub.discussion_topics = [t.strip() for t in edit.discussion_topics if t.strip()]

        quote_map = {q.id: q for q in payload.quotes}
        for q in state.quotes:
            if q.id in quote_map:
                q.text = quote_map[q.id].text.strip()
                q.selected = quote_map[q.id].selected

        save_run_state(state, run_path.parent)
        return {"status": "saved", "run_id": state.run_id}

    @app.post("/api/run/publish")
    def publish_review(payload: PublishRequestPayload) -> dict:
        state, run_path = _load_state(payload.run_id)
        state.target_page_id = payload.page_id_or_url.strip()
        state.target_toggle_title = (payload.target_toggle_title or "").strip() or None

        if payload.dry_run:
            publisher = NotionPublisher(token="dry-run-placeholder")
            try:
                report = publisher.publish_run(
                    run_state=state,
                    page_id_or_url=payload.page_id_or_url,
                    target_toggle_title=state.target_toggle_title,
                    upload_images=payload.upload_images,
                    dry_run=True,
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            finally:
                publisher.close()
            return asdict(report)

        if payload.run_id == "demo_sample":
            raise HTTPException(
                status_code=400,
                detail="비식별 데모 데이터는 Dry-Run 검증만 지원합니다. 실제 도서를 추출해 발행해 주세요.",
            )

        if not cfg.notion_token or "your_" in cfg.notion_token:
            raise HTTPException(
                status_code=400,
                detail="NOTION_TOKEN이 .env에 설정되어 있지 않습니다.",
            )

        try:
            with NotionPublisher(
                token=cfg.notion_token,
                notion_version=cfg.notion_api_version,
            ) as publisher:
                report = publisher.publish_run(
                    run_state=state,
                    page_id_or_url=payload.page_id_or_url,
                    target_toggle_title=state.target_toggle_title,
                    upload_images=payload.upload_images,
                    dry_run=False,
                )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        state.metrics.publish_seconds = report.elapsed_seconds
        state.metrics.uploaded_images = report.uploaded_images
        state.metrics.failed_uploads = len(report.failed_uploads)
        save_run_state(state, run_path.parent)
        return asdict(report)

    return app


def create_review_app(run_path: Path, settings: Optional[Settings] = None) -> FastAPI:
    """Backward-compatible helper bound to a specific RunState JSON file."""
    return create_console_app(initial_run_path=run_path, settings=settings)
