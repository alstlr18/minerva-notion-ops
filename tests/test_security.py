"""Security & privacy regression tests for minerva-notion-ops."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minerva_ops.extractor import build_pseudonymized_prompt
from minerva_ops.models import EssayImage, MemberSubmission, RunState
from minerva_ops.notion_publisher import NotionPublisher
from minerva_ops.pipeline import save_run_state
from minerva_ops.web_review import create_review_app


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_llm_prompt_pseudonymizes_member_name_and_filename() -> None:
    real_name = "홍길동"
    real_filename = "홍길동1.jpg"
    prompt = build_pseudonymized_prompt(
        book_title="테스트도서",
        anon_id="member_01",
        page_count=2,
        mode="v2_guardrail",
    )
    assert real_name not in prompt
    assert real_filename not in prompt
    assert "member_01" in prompt
    assert "page_1, page_2" in prompt


def test_extractor_falls_back_on_503_unavailable(tmp_path: Path) -> None:
    """Verify 503 high-demand spikes automatically switch to fallback model."""
    from types import SimpleNamespace
    from minerva_ops.extractor import GeminiVisionExtractor

    img_file = tmp_path / "sample.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    called_models: list[str] = []

    class FakeModels:
        def generate_content(self, model: str, contents, config):
            called_models.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return SimpleNamespace(
                text='{"discussion_topics": ["테스트 질문"], "quotes": [], "extraction_notes": ""}',
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20),
            )

    ext = GeminiVisionExtractor.__new__(GeminiVisionExtractor)
    ext.client = SimpleNamespace(models=FakeModels())
    ext.model_name = "gemini-3.5-flash-lite"
    ext.fallback_models = ["gemini-3.5-flash"]
    ext.cache_dir = tmp_path / "cache"
    ext.cache_dir.mkdir()
    ext.max_retries = 1

    sub = MemberSubmission(
        member_name="회원A",
        images=[
            EssayImage(
                path=str(img_file),
                filename="회원A1.png",
                member_name="회원A",
                page_index=1,
                extension=".png",
            )
        ],
    )
    res, in_tok, out_tok, from_cache = ext.extract_member(
        book_title="샘플", submission=sub, anon_id="member_01"
    )
    assert called_models == ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
    assert res.discussion_topics == ["테스트 질문"]
    assert "폴백 모델(gemini-3.5-flash)" in res.extraction_notes
    assert in_tok == 100 and out_tok == 20 and from_cache is False


def test_review_api_blocks_path_traversal_outside_folder(tmp_path: Path) -> None:
    essays_dir = tmp_path / "essays"
    essays_dir.mkdir()
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("NOTION_TOKEN=super_secret", encoding="utf-8")

    state = RunState(
        run_id="sec_test",
        book_title="보안테스트",
        folder_path=str(essays_dir),
        created_at="2026-12-10T00:00:00Z",
        submissions=[
            MemberSubmission(
                member_name="회원A",
                images=[
                    EssayImage(
                        path=str(secret_file),
                        filename="evil.png",
                        member_name="회원A",
                        page_index=1,
                        extension=".png",
                    )
                ],
            )
        ],
    )
    run_path = save_run_state(state, tmp_path)
    client = TestClient(create_review_app(run_path))

    resp = client.get("/api/image", params={"member": "회원A", "filename": "evil.png"})
    assert resp.status_code == 403


def test_review_html_uses_escape_html_for_llm_outputs() -> None:
    html = (PROJECT_ROOT / "src" / "minerva_ops" / "static" / "review.html").read_text(
        encoding="utf-8"
    )
    assert "function escapeHtml(" in html
    assert "escapeHtml(sub.member_name)" in html
    assert "escapeHtml(q.text)" in html
    assert "escapeHtml(sub.extraction_notes)" in html
    assert "escapeHtml(q.quarantine_reason || q.source_type)" in html


def test_notion_upload_rejects_files_over_20mb(tmp_path: Path) -> None:
    big_file = tmp_path / "huge.png"
    with big_file.open("wb") as f:
        f.seek(20 * 1024 * 1024 + 10)
        f.write(b"\x00")

    img = EssayImage(
        path=str(big_file),
        filename="huge.png",
        member_name="회원A",
        page_index=1,
        extension=".png",
    )
    with NotionPublisher(token="dummy-token") as pub:
        with pytest.raises(ValueError, match="20MB"):
            pub.upload_local_image(img)


def test_git_trackable_files_have_no_leaked_secrets_or_personal_paths() -> None:
    """Verify no API tokens, hardcoded Windows paths, real Notion URLs, or real member names appear in git-visible files."""
    import yaml

    proc = subprocess.run(
        ["git", "ls-files", "--others", "--cached", "--exclude-standard"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    files = [PROJECT_ROOT / line.strip() for line in proc.stdout.splitlines() if line.strip()]

    forbidden_patterns = [
        re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
        re.compile(r"ntn_[0-9A-Za-z]{20,}"),
        re.compile(r"[A-Za-z]:\\(?:Users|[가-힣]+)\\"),
        re.compile(r"https://(?:app\.notion\.com|www\.notion\.so)/[^\s\"']*?(?!11111111|aaaaaaaa)[0-9a-f]{32}"),
    ]

    # If local private members.yaml exists, verify zero real member names leak into git-trackable files
    local_members_file = PROJECT_ROOT / "members.yaml"
    real_names: list[str] = []
    if local_members_file.exists():
        data = yaml.safe_load(local_members_file.read_text(encoding="utf-8")) or {}
        real_names = [m.strip() for m in data.get("members", []) if isinstance(m, str) and m.strip()]

    for path in files:
        if not path.is_file() or path.name == "test_security.py":
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden_patterns:
            assert not pat.search(text), f"Sensitive pattern {pat.pattern} found in {path}"
        for name in real_names:
            assert name not in text, f"Real member name from local members.yaml found in git-visible file {path}"
