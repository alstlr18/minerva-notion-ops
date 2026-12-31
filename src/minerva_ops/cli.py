"""Command-line interface for Minerva Notion Archive Automation Pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from minerva_ops.config import get_settings, load_member_roster
from minerva_ops.models import ExtractionMode
from minerva_ops.notion_publisher import NotionPublisher
from minerva_ops.pipeline import load_run_state, replay_postprocess, run_extract_pipeline
from minerva_ops.scanner import scan_book_folder


app = typer.Typer(help="Minerva 독서토론 동아리 AI 업무 자동화 파이프라인 CLI")
console = Console()


@app.command()
def scan(
    folder: Path = typer.Argument(..., help="독후감 이미지가 들어 있는 도서 폴더 경로"),
    members_file: Optional[Path] = typer.Option(None, "--members", help="members.yaml 경로"),
) -> None:
    """Stage 1: API 호출 없이 규칙 기반 파일 스캔 및 14명 명단 매칭 결과를 확인합니다."""
    settings = get_settings()
    roster = load_member_roster(members_file or settings.members_file)
    result = scan_book_folder(folder, roster)

    table = Table(title=f"스캔 결과: {result.folder_path.name}")
    table.add_column("#", justify="right", style="dim")
    table.add_column("이름", style="bold")
    table.add_column("구분")
    table.add_column("이미지 수", justify="right")
    table.add_column("파일 목록 (순서 정렬)")

    for idx, sub in enumerate(result.submissions, start=1):
        role = "고정 명단" if sub.is_roster_member else "[yellow]게스트/신규[/yellow]"
        files = ", ".join(img.filename for img in sub.images) if sub.images else "[dim]빈 토글[/dim]"
        table.add_row(str(idx), sub.member_name, role, str(len(sub.images)), files)

    console.print(table)
    console.print(
        f"총 이미지: [bold]{result.total_images}장[/bold] | "
        f"제출 인원: [bold]{result.submitted_members}명[/bold] | "
        f"게스트 감지: [bold]{', '.join(result.guest_members) or '없음'}[/bold] | "
        f"미매칭 파일: [bold]{len(result.unmatched_files)}건[/bold]"
    )
    if result.unmatched_files:
        console.print(f"[yellow]미매칭 파일 목록:[/yellow] {', '.join(result.unmatched_files)}")


@app.command()
def extract(
    folder: Path = typer.Argument(..., help="독후감 이미지 폴더 경로"),
    book: str = typer.Option(..., "--book", "-b", help="도서 제목 (예: 월든)"),
    mode: ExtractionMode = typer.Option(
        "v2_guardrail", "--mode", help="추출 모드: v2_guardrail 또는 v1_baseline"
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="로컬 추출 캐시 무시"),
    semantic_dedup: bool = typer.Option(
        True, "--semantic-dedup/--no-semantic-dedup", help="임베딩 코사인 유사도 기반 번역본 중복 병합 사용"
    ),
    page: Optional[str] = typer.Option(None, "--page", help="대상 Notion 페이지 URL 또는 ID"),
    toggle: Optional[str] = typer.Option(None, "--toggle", help="대상 하위 토글명 (예: 2차 토론)"),
) -> None:
    """Stage 1+2: 폴더 스캔 → Gemini Vision 구조화 추출 → 가드레일·중복 병합 후 Run JSON 저장."""
    settings = get_settings()
    console.print(f"[cyan]《{book}》 추출 시작[/cyan] (mode={mode}, model={settings.gemini_model})")
    state, saved_path = run_extract_pipeline(
        folder_path=folder,
        book_title=book,
        settings=settings,
        mode=mode,
        use_cache=not no_cache,
        target_page_id=page,
        target_toggle_title=toggle,
        semantic_dedup=semantic_dedup,
    )
    m = state.metrics
    console.print(f"[green]추출 완료![/green] 저장 경로: {saved_path}")
    console.print(
        f"이미지 {m.total_images}장 ({m.submitted_members}명) | 소요 {m.extraction_seconds}s | "
        f"승인 인용구 {m.approved_quote_count}건 | 자동 격리 {m.quarantined_quote_count}건 | "
        f"중복 병합 {m.merged_duplicate_count}건 (의미 병합 {m.semantic_merged_count}건) | "
        f"추정 비용 ${m.estimated_cost_usd:.4f}"
    )
    console.print(f"다음 단계 (30초 검수 UI): [bold]minerva-ops review \"{saved_path}\"[/bold]")


@app.command()
def replay(
    run_file: Path = typer.Argument(..., help="저장된 Run JSON 파일 경로"),
    mode: Optional[ExtractionMode] = typer.Option(None, "--mode", help="재적용할 모드"),
    semantic_dedup: bool = typer.Option(
        False, "--semantic-dedup", help="임베딩 코사인 유사도 기반 번역본 중복 병합 함께 실행"
    ),
    threshold: Optional[float] = typer.Option(
        None, "--threshold", help="의미 중복 병합 코사인 유사도 임계값 (기본 0.91)"
    ),
) -> None:
    """Replay: Vision API 재호출 없이 가드레일·문자열/임베딩 중복 병합 로직만 재실행합니다."""
    state = replay_postprocess(
        run_file,
        mode=mode,
        semantic_dedup=semantic_dedup,
        semantic_threshold=threshold,
    )
    m = state.metrics
    console.print(
        f"[green]Replay 완료[/green] (mode={state.mode}, semantic={semantic_dedup}): "
        f"승인 {m.approved_quote_count}건 | 자동 격리 {m.quarantined_quote_count}건 | "
        f"중복 병합 {m.merged_duplicate_count}건 (의미 병합 {m.semantic_merged_count}건)"
    )


@app.command()
def console_ui(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    open_browser: bool = typer.Option(False, "--open", help="실행 시 기본 브라우저 자동 열기"),
) -> None:
    """원스톱 AX 운영 콘솔 실행 (폴더 선택 → AI 추출 → 30초 검수 → Notion 발행)."""
    import threading
    import webbrowser
    from minerva_ops.web_review import create_console_app

    url = f"http://{host}:{port}"
    console.print(f"[green]Minerva AX 운영 콘솔 실행:[/green] {url}")
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    web_app = create_console_app()
    uvicorn.run(web_app, host=host, port=port)


@app.command()
def review(
    run_file: Path = typer.Argument(..., help="저장된 Run JSON 파일 경로"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Stage 3: 30초 Human-in-the-Loop 로컬 웹 검수 콘솔을 실행합니다."""
    from minerva_ops.web_review import create_review_app

    console.print(f"[green]검수 콘솔 실행:[/green] http://{host}:{port}")
    web_app = create_review_app(run_file)
    uvicorn.run(web_app, host=host, port=port)


@app.command()
def publish(
    run_file: Path = typer.Argument(..., help="검수 완료된 Run JSON 파일 경로"),
    page: str = typer.Option(..., "--page", "-p", help="Notion 페이지 URL 또는 ID"),
    toggle: Optional[str] = typer.Option(None, "--toggle", "-t", help="대상 하위 토글명 (예: 2차 토론)"),
    no_images: bool = typer.Option(False, "--no-images", help="이미지 업로드 생략 (텍스트만 반영)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="실제 Notion 수정 없이 발행 계획만 검증"),
) -> None:
    """Stage 4: 검수된 결과를 Notion API(+File Upload API)로 안전하게 일괄 반영합니다."""
    settings = get_settings()
    state = load_run_state(run_file)

    token = "dry-run-placeholder" if dry_run else settings.notion_token
    with NotionPublisher(token=token, notion_version=settings.notion_api_version) as publisher:
        report = publisher.publish_run(
            run_state=state,
            page_id_or_url=page,
            target_toggle_title=toggle,
            upload_images=not no_images,
            dry_run=dry_run,
        )

    prefix = "[DRY-RUN]" if report.dry_run else "[발행 완료]"
    console.print(f"[bold green]{prefix}[/bold green] 페이지 {report.target_page_id} ({report.elapsed_seconds}s)")
    console.print(
        f"대상 토글: {report.target_toggle_title or '페이지 본문'} | "
        f"추가 멤버: {len(report.planned_members)}명 | "
        f"기존 존재 스킵: {len(report.skipped_existing_members)}명 | "
        f"인용구: {report.quote_count}건 | "
        f"이미지 업로드: {report.uploaded_images}장 | "
        f"총 블록: {report.total_blocks_appended}개"
    )
    if report.failed_uploads:
        console.print("[red]업로드 실패 목록:[/red]")
        for err in report.failed_uploads:
            console.print(f" - {err}")


if __name__ == "__main__":
    app()
