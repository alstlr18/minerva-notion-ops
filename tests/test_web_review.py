"""Integration tests for Stage 3 FastAPI 30-second Human-in-the-Loop review console."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from minerva_ops.models import MemberSubmission, ReviewQuoteItem, RunState
from minerva_ops.pipeline import save_run_state
from minerva_ops.web_review import create_review_app


DUMMY_PAGE_HEX = "11111111222233334444555555555555"
DUMMY_PAGE_UUID = "11111111-2222-3333-4444-555555555555"


def test_review_ui_get_save_and_dry_run(tmp_path: Path) -> None:
    state = RunState(
        run_id="demo_run",
        book_title="샘플도서",
        folder_path=str(tmp_path),
        created_at="2026-12-03T00:00:00Z",
        submissions=[
            MemberSubmission(member_name="회원A", discussion_topics=["초기 질문"]),
            MemberSubmission(member_name="게스트A", is_roster_member=False, discussion_topics=["게스트 질문"]),
        ],
        quotes=[
            ReviewQuoteItem(id="q-001", text="“원문 인용구”", members=["회원A"], selected=True),
            ReviewQuoteItem(
                id="q-002",
                text="“독후감 소제목”",
                members=["회원B"],
                status="quarantined",
                quarantine_reason="독후감 소제목",
                selected=False,
            ),
        ],
    )
    run_path = save_run_state(state, tmp_path)
    client = TestClient(create_review_app(run_path))

    # 1. HTML loads
    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "Minerva Notion Ops" in res_html.text

    # 2. Meta & Run JSON load without exposing secrets
    res_meta = client.get("/api/meta")
    assert res_meta.status_code == 200
    meta = res_meta.json()
    assert "gemini_api_key" not in meta
    assert "notion_token" not in meta
    assert any(r["run_id"] == "demo_sample" for r in meta["runs"])

    res_run = client.get("/api/run")
    assert res_run.status_code == 200
    assert res_run.json()["book_title"] == "샘플도서"

    # 3. Save edits (exclude guest, update topic)
    res_save = client.post(
        "/api/run/save",
        json={
            "target_page_id": DUMMY_PAGE_UUID,
            "target_toggle_title": "2차 토론",
            "members": [
                {"member_name": "회원A", "include_in_publish": True, "discussion_topics": ["수정된 질문"]},
                {"member_name": "게스트A", "include_in_publish": False, "discussion_topics": ["게스트 질문"]},
            ],
            "quotes": [
                {"id": "q-001", "text": "“원문 인용구”", "selected": True},
                {"id": "q-002", "text": "“독후감 소제목”", "selected": False},
            ],
        },
    )
    assert res_save.status_code == 200

    # 4. Dry-run publish reflects saved edits
    res_dry = client.post(
        "/api/run/publish",
        json={
            "page_id_or_url": f"https://app.notion.com/p/{DUMMY_PAGE_HEX}",
            "target_toggle_title": "2차 토론",
            "upload_images": True,
            "dry_run": True,
        },
    )
    assert res_dry.status_code == 200
    data = res_dry.json()
    assert data["dry_run"] is True
    assert data["planned_members"] == ["회원A"]
    assert data["quote_count"] == 1


def test_console_demo_mode_and_extract_path_traversal_blocked(tmp_path: Path) -> None:
    from minerva_ops.config import Settings
    from minerva_ops.web_review import create_console_app

    cfg = Settings(
        GEMINI_API_KEY="dummy-key-for-path-test",
        ESSAYS_ROOT_DIR=tmp_path,
        runs_dir=tmp_path / "runs",
    )
    client = TestClient(create_console_app(settings=cfg))

    # Demo run loads cleanly
    res_demo = client.get("/api/run", params={"run_id": "demo_sample"})
    assert res_demo.status_code == 200
    assert res_demo.json()["run_id"] == "demo_sample"

    # Live publish on demo is safely blocked
    res_live = client.post(
        "/api/run/publish",
        json={
            "run_id": "demo_sample",
            "page_id_or_url": f"https://app.notion.com/p/{DUMMY_PAGE_HEX}",
            "dry_run": False,
        },
    )
    assert res_live.status_code == 400

    # Path traversal on /api/extract is blocked with 403
    res_trav = client.post(
        "/api/extract",
        json={"folder_name": "../../outside", "book_title": "evil", "mode": "v2_guardrail"},
    )
    assert res_trav.status_code == 403


def test_upload_folder_and_path_traversal_guard(tmp_path: Path) -> None:
    from minerva_ops.config import Settings
    from minerva_ops.web_review import create_console_app

    cfg = Settings(
        ESSAYS_ROOT_DIR=tmp_path / "essays",
        runs_dir=tmp_path / "runs",
    )
    client = TestClient(create_console_app(settings=cfg))

    # Valid multi-image upload
    res_ok = client.post(
        "/api/upload-folder",
        data={"folder_name": "테스트도서"},
        files=[
            ("files", ("회원01_1.png", b"\x89PNG\r\n\x1a\nfake1", "image/png")),
            ("files", ("회원01_2.jpg", b"\xff\xd8\xff\xe0fake2", "image/jpeg")),
            ("files", ("ignore.txt", b"not an image", "text/plain")),
        ],
    )
    assert res_ok.status_code == 200
    body = res_ok.json()
    assert body["folder_name"] == "테스트도서"
    assert body["saved_count"] == 2
    assert body["rejected_files"] == ["ignore.txt"]
    assert (tmp_path / "essays" / "테스트도서" / "회원01_1.png").exists()

    # Path traversal folder name blocked with 403
    res_bad = client.post(
        "/api/upload-folder",
        data={"folder_name": "../escape"},
        files=[("files", ("a.png", b"\x89PNG", "image/png"))],
    )
    assert res_bad.status_code == 403


def test_demo_only_mode_blocks_writes_and_allows_safe_sandbox(tmp_path: Path) -> None:
    from minerva_ops.config import Settings
    from minerva_ops.web_review import create_console_app

    cfg = Settings(
        DEMO_ONLY=True,
        ESSAYS_ROOT_DIR=tmp_path,
        runs_dir=tmp_path / "runs",
    )
    client = TestClient(create_console_app(settings=cfg))

    # Healthcheck & meta
    assert client.get("/healthz").json() == {"status": "ok", "demo_only": True}
    meta = client.get("/api/meta").json()
    assert meta["demo_only"] is True
    assert meta["folders"] == []
    assert meta["has_gemini_key"] is False
    assert meta["has_notion_token"] is False

    # External API & disk writes strictly blocked with 403
    assert client.post("/api/extract", json={"folder_name": "x", "book_title": "x"}).status_code == 403
    assert (
        client.post(
            "/api/upload-folder",
            data={"folder_name": "book"},
            files=[("files", ("a.png", b"\x89PNG", "image/png"))],
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/run/publish",
            json={"run_id": "demo_sample", "page_id_or_url": f"https://app.notion.com/p/{DUMMY_PAGE_HEX}", "dry_run": False},
        ).status_code
        == 403
    )

    # Dry-Run & in-memory filename scanner sandbox work cleanly
    res_dry = client.post(
        "/api/run/publish",
        json={"run_id": "demo_sample", "page_id_or_url": f"https://app.notion.com/p/{DUMMY_PAGE_HEX}", "dry_run": True},
    )
    assert res_dry.status_code == 200
    assert res_dry.json()["dry_run"] is True

    res_scan = client.post(
        "/api/demo/scan-names",
        json={"filenames": ["김철수 2.jpg", "김철수1.jpg", "readme.txt"]},
    )
    assert res_scan.status_code == 200
    assert len(res_scan.json()["parsed"]) == 2
    assert res_scan.json()["unmatched"] == ["readme.txt"]
