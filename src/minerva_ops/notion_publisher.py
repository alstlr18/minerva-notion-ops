"""Stage 4: Idempotent Notion Official API publisher with File Upload API & rate-limit control."""

from __future__ import annotations

import mimetypes
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

from minerva_ops.models import EssayImage, MemberSubmission, ReviewQuoteItem, RunState


NOTION_BASE_URL = "https://api.notion.com/v1"
_NOTION_ID_RE = re.compile(r"([0-9a-fA-F]{32})")
_NOTION_UUID_RE = re.compile(
    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)


def extract_notion_page_id(page_id_or_url: str) -> str:
    """Parse a Notion page UUID from either a full Notion URL or raw 32-char/hyphenated ID."""
    raw = page_id_or_url.strip()
    # Strip query string (e.g. ?v=...) so we don't accidentally match a view ID
    base = raw.split("?", 1)[0]

    uuid_match = _NOTION_UUID_RE.search(base)
    if uuid_match:
        return uuid_match.group(1).lower()

    hex_matches = _NOTION_ID_RE.findall(base)
    if hex_matches:
        h = hex_matches[-1].lower()
        return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"

    raise ValueError(f"유효한 Notion 페이지 ID 또는 URL이 아닙니다: {page_id_or_url}")


def _rich_text(content: str, color: str = "default") -> List[Dict[str, Any]]:
    """Build Notion rich_text array, safely splitting strings > 1900 chars."""
    if not content:
        return []
    chunks = [content[i : i + 1900] for i in range(0, len(content), 1900)]
    return [
        {
            "type": "text",
            "text": {"content": chunk},
            "annotations": {"color": color},
        }
        for chunk in chunks
    ]


def build_member_toggle_block(
    submission: MemberSubmission,
    uploaded_file_ids: List[str],
) -> Dict[str, Any]:
    """Build one member toggle block matching exact Minerva Notion formatting."""
    children: List[Dict[str, Any]] = []
    for topic in submission.discussion_topics:
        children.append(
            {
                "object": "block",
                "type": "bulleted_list_item",
                "bulleted_list_item": {
                    "rich_text": _rich_text(topic, color="gray"),
                    "color": "gray",
                },
            }
        )

    for file_upload_id in uploaded_file_ids:
        children.append(
            {
                "object": "block",
                "type": "image",
                "image": {
                    "type": "file_upload",
                    "file_upload": {"id": file_upload_id},
                },
            }
        )

    toggle_payload: Dict[str, Any] = {
        "rich_text": _rich_text(submission.member_name, color="default"),
    }
    if children:
        toggle_payload["children"] = children

    return {
        "object": "block",
        "type": "toggle",
        "toggle": toggle_payload,
    }


def build_quotes_section_blocks(selected_quotes: List[ReviewQuoteItem]) -> List[Dict[str, Any]]:
    """Build the bottom '인용된 문구' quote header + gray-background quote blocks with blank separators."""
    blocks: List[Dict[str, Any]] = [
        {
            "object": "block",
            "type": "quote",
            "quote": {
                "rich_text": _rich_text("인용된 문구", color="default"),
            },
        }
    ]

    for idx, q in enumerate(selected_quotes):
        blocks.append(
            {
                "object": "block",
                "type": "paragraph",
                "paragraph": {
                    "rich_text": _rich_text(q.text, color="default"),
                    "color": "gray_background",
                },
            }
        )
        if idx < len(selected_quotes) - 1:
            blocks.append(
                {
                    "object": "block",
                    "type": "paragraph",
                    "paragraph": {
                        "rich_text": [],
                        "color": "default",
                    },
                }
            )

    return blocks


@dataclass
class PublishReport:
    """Audit summary returned after a dry-run or live publish."""

    dry_run: bool
    target_page_id: str
    target_container_id: str
    target_toggle_title: Optional[str]
    planned_members: List[str] = field(default_factory=list)
    skipped_existing_members: List[str] = field(default_factory=list)
    quote_count: int = 0
    skipped_existing_quotes: bool = False
    uploaded_images: int = 0
    failed_uploads: List[str] = field(default_factory=list)
    total_blocks_appended: int = 0
    elapsed_seconds: float = 0.0


class NotionPublisher:
    """Rate-limited, non-destructive Notion API client supporting File Upload API."""

    def __init__(
        self,
        token: str,
        notion_version: str = "2022-06-28",
        min_request_interval: float = 0.36,
        max_retries: int = 4,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        if not token:
            raise ValueError(
                "NOTION_TOKEN이 설정되지 않았습니다. .env 파일에 Notion Internal Integration 토큰을 입력해 주세요."
            )
        self.token = token
        self.notion_version = notion_version
        self.min_request_interval = min_request_interval
        self.max_retries = max_retries
        self._last_request_ts = 0.0
        self._client = http_client or httpx.Client(timeout=60.0)
        self._owns_client = http_client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "NotionPublisher":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _headers(self, json_body: bool = True) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Notion-Version": self.notion_version,
        }
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)
        self._last_request_ts = time.monotonic()

    def _request(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        url = f"{NOTION_BASE_URL}{path}"
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                resp = self._client.request(method, url, **kwargs)
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", 1.5 * attempt))
                    time.sleep(retry_after)
                    continue
                if resp.status_code >= 500 and attempt < self.max_retries:
                    time.sleep(1.5 * attempt)
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"Notion API error {resp.status_code} on {method} {path}: {resp.text}"
                    )
                return resp.json()
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * attempt)
                else:
                    raise RuntimeError(f"Notion HTTP failure on {method} {path}: {exc}") from exc
        raise RuntimeError(f"Notion API failed after {self.max_retries} retries: {last_exc}")

    def list_block_children(self, block_id: str) -> List[Dict[str, Any]]:
        """Fetch all direct child blocks of a page or toggle (paginated)."""
        results: List[Dict[str, Any]] = []
        cursor: Optional[str] = None
        while True:
            params: Dict[str, Any] = {"page_size": 100}
            if cursor:
                params["start_cursor"] = cursor
            data = self._request(
                "GET",
                f"/blocks/{block_id}/children",
                headers=self._headers(json_body=False),
                params=params,
            )
            results.extend(data.get("results", []))
            if not data.get("has_more"):
                break
            cursor = data.get("next_cursor")
        return results

    @staticmethod
    def _extract_block_plain_text(block: Dict[str, Any]) -> str:
        btype = block.get("type", "")
        payload = block.get(btype, {})
        rich = payload.get("rich_text", [])
        return "".join(part.get("plain_text", "") for part in rich).strip()

    def resolve_target_container(
        self,
        page_id: str,
        target_toggle_title: Optional[str],
    ) -> str:
        """Resolve either the page root or a specific child toggle block (e.g. '2차 토론')."""
        if not target_toggle_title or not target_toggle_title.strip():
            return page_id

        want_norm = re.sub(r"\s+", "", target_toggle_title).lower()
        children = self.list_block_children(page_id)
        for blk in children:
            if blk.get("type") != "toggle":
                continue
            title = self._extract_block_plain_text(blk)
            if re.sub(r"\s+", "", title).lower() == want_norm:
                return blk["id"]

        raise ValueError(
            f"페이지({page_id}) 안에서 '{target_toggle_title}' 토글을 찾지 못했습니다. "
            "노션 페이지에 해당 토글을 먼저 생성하거나 토글 이름을 확인해 주세요."
        )

    def inspect_existing_children(self, container_id: str) -> Tuple[Set[str], bool]:
        """Inspect existing children for idempotency: returns (existing_toggle_names, has_quote_header)."""
        children = self.list_block_children(container_id)
        existing_toggles: Set[str] = set()
        has_quote_header = False
        for blk in children:
            btype = blk.get("type")
            text = self._extract_block_plain_text(blk)
            if btype == "toggle" and text:
                existing_toggles.add(text)
            elif btype == "quote" and re.sub(r"\s+", "", text) == "인용된문구":
                has_quote_header = True
        return existing_toggles, has_quote_header

    def upload_local_image(self, image: EssayImage) -> str:
        """Upload a local image via Notion's official File Upload API (single_part)."""
        path = Path(image.path)
        if not path.exists():
            raise FileNotFoundError(f"Image file missing: {path}")

        max_single_part_bytes = 20 * 1024 * 1024  # Notion single_part limit (20 MB)
        size_bytes = path.stat().st_size
        if size_bytes > max_single_part_bytes:
            raise ValueError(
                f"이미지 용량 초과({size_bytes} bytes > 20MB single_part 제한): {image.filename}"
            )

        mime_type, _ = mimetypes.guess_type(str(path))
        if not mime_type:
            mime_type = "image/jpeg" if image.extension in {".jpg", ".jpeg"} else "image/png"

        # Step 1: Create file upload object
        created = self._request(
            "POST",
            "/file_uploads",
            headers=self._headers(json_body=True),
            json={
                "mode": "single_part",
                "filename": image.filename,
                "content_type": mime_type,
            },
        )
        file_upload_id = created["id"]

        # Step 2: Send binary file bytes
        with path.open("rb") as f:
            self._request(
                "POST",
                f"/file_uploads/{file_upload_id}/send",
                headers=self._headers(json_body=False),
                files={"file": (image.filename, f, mime_type)},
            )
        return file_upload_id

    def append_children_chunked(
        self, container_id: str, blocks: List[Dict[str, Any]], chunk_size: int = 80
    ) -> int:
        """Append blocks to container_id in safe chunks (Notion max 100 blocks/request)."""
        appended = 0
        for i in range(0, len(blocks), chunk_size):
            chunk = blocks[i : i + chunk_size]
            self._request(
                "PATCH",
                f"/blocks/{container_id}/children",
                headers=self._headers(json_body=True),
                json={"children": chunk},
            )
            appended += len(chunk)
        return appended

    def publish_run(
        self,
        run_state: RunState,
        page_id_or_url: str,
        target_toggle_title: Optional[str] = None,
        upload_images: bool = True,
        dry_run: bool = False,
    ) -> PublishReport:
        """Publish reviewed submissions + quotes into Notion with full idempotency."""
        started = time.perf_counter()
        page_id = extract_notion_page_id(page_id_or_url)

        if dry_run:
            # Pure offline validation plan without touching Notion
            included_subs = [s for s in run_state.submissions if s.include_in_publish]
            selected_quotes = [q for q in run_state.quotes if q.selected]
            planned_blocks = len(included_subs) + (
                len(build_quotes_section_blocks(selected_quotes)) if selected_quotes else 0
            )
            return PublishReport(
                dry_run=True,
                target_page_id=page_id,
                target_container_id=page_id,
                target_toggle_title=target_toggle_title,
                planned_members=[s.member_name for s in included_subs],
                quote_count=len(selected_quotes),
                uploaded_images=sum(len(s.images) for s in included_subs) if upload_images else 0,
                total_blocks_appended=planned_blocks,
                elapsed_seconds=round(time.perf_counter() - started, 3),
            )

        container_id = self.resolve_target_container(page_id, target_toggle_title)
        existing_toggles, has_quote_header = self.inspect_existing_children(container_id)

        report = PublishReport(
            dry_run=False,
            target_page_id=page_id,
            target_container_id=container_id,
            target_toggle_title=target_toggle_title,
        )

        blocks_to_append: List[Dict[str, Any]] = []
        for sub in run_state.submissions:
            if not sub.include_in_publish:
                continue
            if sub.member_name in existing_toggles:
                report.skipped_existing_members.append(sub.member_name)
                continue

            uploaded_ids: List[str] = []
            if upload_images and sub.images:
                for img in sub.images:
                    try:
                        fid = self.upload_local_image(img)
                        uploaded_ids.append(fid)
                        report.uploaded_images += 1
                    except Exception as exc:
                        report.failed_uploads.append(f"{img.filename}: {exc}")

            blocks_to_append.append(build_member_toggle_block(sub, uploaded_ids))
            report.planned_members.append(sub.member_name)

        selected_quotes = [q for q in run_state.quotes if q.selected]
        if selected_quotes:
            if has_quote_header:
                report.skipped_existing_quotes = True
            else:
                blocks_to_append.extend(build_quotes_section_blocks(selected_quotes))
                report.quote_count = len(selected_quotes)

        if blocks_to_append:
            report.total_blocks_appended = self.append_children_chunked(
                container_id, blocks_to_append
            )

        report.elapsed_seconds = round(time.perf_counter() - started, 3)
        return report
