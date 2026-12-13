"""Unit tests for Stage 4 Notion API publisher (URL parsing, block schema, idempotency, File Upload)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from minerva_ops.models import (
    EssayImage,
    MemberSubmission,
    ReviewQuoteItem,
    RunState,
)
from minerva_ops.notion_publisher import (
    NotionPublisher,
    build_member_toggle_block,
    build_quotes_section_blocks,
    extract_notion_page_id,
)


DUMMY_PAGE_HEX = "11111111222233334444555555555555"
DUMMY_PAGE_UUID = "11111111-2222-3333-4444-555555555555"


def test_extract_notion_page_id_variants() -> None:
    assert (
        extract_notion_page_id(
            f"https://app.notion.com/p/{DUMMY_PAGE_HEX}?v=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        )
        == DUMMY_PAGE_UUID
    )
    assert extract_notion_page_id(DUMMY_PAGE_UUID) == DUMMY_PAGE_UUID
    with pytest.raises(ValueError):
        extract_notion_page_id("not-a-valid-notion-link")


def test_block_builders_match_minerva_style() -> None:
    sub = MemberSubmission(
        member_name="회원A",
        discussion_topics=["여러분에게 ‘떠남’은 회피인가요 용기인가요"],
    )
    blk = build_member_toggle_block(sub, uploaded_file_ids=["fu-1", "fu-2"])
    assert blk["type"] == "toggle"
    children = blk["toggle"]["children"]
    assert children[0]["type"] == "bulleted_list_item"
    assert children[0]["bulleted_list_item"]["color"] == "gray"
    assert children[1]["type"] == "image"
    assert children[1]["image"]["file_upload"]["id"] == "fu-1"
    assert children[2]["type"] == "image"
    assert children[2]["image"]["file_upload"]["id"] == "fu-2"

    quotes = [
        ReviewQuoteItem(id="q-1", text="“첫 번째 문장”", selected=True),
        ReviewQuoteItem(id="q-2", text="“두 번째 문장”", selected=True),
    ]
    q_blocks = build_quotes_section_blocks(quotes)
    assert len(q_blocks) == 4
    assert q_blocks[0]["type"] == "quote"
    assert q_blocks[1]["paragraph"]["color"] == "gray_background"
    assert q_blocks[2]["paragraph"]["rich_text"] == []
    assert q_blocks[3]["paragraph"]["color"] == "gray_background"


def test_idempotent_publish_to_target_toggle_with_mocked_notion(tmp_path: Path) -> None:
    img_path = tmp_path / "회원B1.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    state = RunState(
        run_id="test_run",
        book_title="샘플도서",
        folder_path=str(tmp_path),
        created_at="2026-12-03T00:00:00Z",
        submissions=[
            MemberSubmission(member_name="회원A", discussion_topics=[]),
            MemberSubmission(
                member_name="회원B",
                discussion_topics=["샘플 발제문"],
                images=[
                    EssayImage(
                        path=str(img_path),
                        filename="회원B1.png",
                        member_name="회원B",
                        page_index=1,
                        extension=".png",
                    )
                ],
            ),
        ],
        quotes=[
            ReviewQuoteItem(id="q-1", text="“호수는 대지의 눈이다.”", selected=True),
            ReviewQuoteItem(id="q-2", text="“격리된 문장”", status="quarantined", selected=False),
        ],
    )

    appended_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == f"/v1/blocks/{DUMMY_PAGE_UUID}/children":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "toggle-2nd-id",
                            "type": "toggle",
                            "toggle": {"rich_text": [{"plain_text": "2차 토론"}]},
                        }
                    ],
                    "has_more": False,
                },
            )
        if request.method == "GET" and request.url.path == "/v1/blocks/toggle-2nd-id/children":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "existing-member-a",
                            "type": "toggle",
                            "toggle": {"rich_text": [{"plain_text": "회원A"}]},
                        }
                    ],
                    "has_more": False,
                },
            )
        if request.method == "POST" and request.url.path == "/v1/file_uploads":
            return httpx.Response(200, json={"id": "file-upload-123"})
        if request.method == "POST" and request.url.path == "/v1/file_uploads/file-upload-123/send":
            return httpx.Response(200, json={"id": "file-upload-123", "status": "uploaded"})
        if request.method == "PATCH" and request.url.path == "/v1/blocks/toggle-2nd-id/children":
            appended_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"results": []})
        return httpx.Response(404, json={"message": f"Unexpected {request.method} {request.url.path}"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with NotionPublisher(token="dummy-token", min_request_interval=0.0, http_client=client) as pub:
        report = pub.publish_run(
            run_state=state,
            page_id_or_url=f"https://app.notion.com/p/{DUMMY_PAGE_HEX}",
            target_toggle_title="2차토론",
            upload_images=True,
            dry_run=False,
        )

    assert report.target_container_id == "toggle-2nd-id"
    assert report.skipped_existing_members == ["회원A"]
    assert report.planned_members == ["회원B"]
    assert report.uploaded_images == 1
    assert report.quote_count == 1
    assert report.failed_uploads == []
    assert len(appended_payloads) == 1
    assert len(appended_payloads[0]["children"]) == 3
