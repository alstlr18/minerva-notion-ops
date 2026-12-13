"""Unit tests for Stage 1 rule-based scanner (anonymized fixtures + optional local env check)."""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path

import pytest

from minerva_ops.config import load_member_roster
from minerva_ops.scanner import parse_essay_filename, scan_book_folder


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("김철수1.jpg", ("김철수", 1)),
        ("김철수 2.jpg", ("김철수", 2)),
        ("이영희 1.jpeg", ("이영희", 1)),
        ("박민수.jpeg", ("박민수", 1)),
        ("최유진_3.PNG", ("최유진", 3)),
        ("정하늘-4.png", ("정하늘", 4)),
        ("한서윤 (2).jpg", ("한서윤", 2)),
        (unicodedata.normalize("NFD", "오지훈1.jpg"), ("오지훈", 1)),
        ("Codex 이미지 2026년.png", None),
        ("memo.txt", None),
    ],
)
def test_parse_essay_filename(filename: str, expected: tuple[str, int] | None) -> None:
    assert parse_essay_filename(filename) == expected


def test_scan_preserves_roster_order_and_detects_guest(tmp_path: Path) -> None:
    roster = ["이영희", "최유진", "박민수", "김철수"]
    for name in ["김철수 2.jpg", "김철수 1.jpg", "이영희.jpg", "게스트가.png", "readme.txt"]:
        (tmp_path / name).write_bytes(b"fake")

    res = scan_book_folder(tmp_path, roster)
    assert [s.member_name for s in res.submissions] == ["이영희", "최유진", "박민수", "김철수", "게스트가"]
    assert res.guest_members == ["게스트가"]
    assert res.unmatched_files == ["readme.txt"]
    assert res.total_images == 4
    assert res.submitted_members == 3

    # Verify page sorting for 김철수
    chulsoo = next(s for s in res.submissions if s.member_name == "김철수")
    assert [i.filename for i in chulsoo.images] == ["김철수 1.jpg", "김철수 2.jpg"]

    # Verify empty roster slots remain empty
    yujin = next(s for s in res.submissions if s.member_name == "최유진")
    assert yujin.images == []
    assert yujin.is_roster_member is True

    guest = next(s for s in res.submissions if s.member_name == "게스트가")
    assert guest.is_roster_member is False


def test_scan_optional_local_essays_dir() -> None:
    """Optional local smoke test gated by env var so no personal paths exist in source code."""
    local_dir = os.environ.get("MINERVA_LOCAL_ESSAYS_DIR")
    if not local_dir or not Path(local_dir).exists():
        pytest.skip("MINERVA_LOCAL_ESSAYS_DIR not configured")

    roster = load_member_roster()
    root = Path(local_dir)
    book_dirs = [p for p in root.iterdir() if p.is_dir() and p.name != "표지"]
    assert len(book_dirs) >= 1
    for folder in book_dirs:
        res = scan_book_folder(folder, roster)
        assert res.unmatched_files == [], f"Unexpected unmatched files in {folder.name}: {res.unmatched_files}"
        assert [s.member_name for s in res.submissions[: len(roster)]] == roster
