"""Stage 1: Deterministic rule-based scanner and filename normalizer."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from minerva_ops.models import EssayImage, MemberSubmission


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Matches Korean/English name prefix + optional separator + optional trailing page index:
# e.g. "김철수1", "김철수 2", "김철수_1", "김철수-3", "김철수 (2)", "이영희"
_FILENAME_PATTERN = re.compile(
    r"^\s*([가-힣a-zA-Z]{2,10})\s*(?:[\s_\-]*\(?\s*(\d{1,2})\s*\)?)?\s*$"
)


@dataclass(frozen=True)
class ScanResult:
    """Deterministic scan output for a book essay folder."""

    folder_path: Path
    submissions: List[MemberSubmission]
    unmatched_files: List[str]
    total_images: int
    submitted_members: int
    guest_members: List[str]


def parse_essay_filename(filename: str) -> Optional[Tuple[str, int]]:
    """Parse (member_name, page_index) from an essay image filename.

    Returns None if the extension is unsupported or the stem does not match
    a recognizable member filename pattern.
    """
    normalized = unicodedata.normalize("NFC", filename)
    path = Path(normalized)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return None

    stem = path.stem.strip()
    match = _FILENAME_PATTERN.match(stem)
    if not match:
        return None

    member_name = match.group(1).strip()
    page_str = match.group(2)
    page_index = int(page_str) if page_str is not None else 1
    if page_index < 1:
        page_index = 1
    return member_name, page_index


def scan_book_folder(
    folder_path: Path,
    roster: List[str],
    include_guests_by_default: bool = True,
) -> ScanResult:
    """Scan a local book folder and build ordered MemberSubmission slots.

    Rules:
    - Fixed roster members always appear in exact YAML order (empty images -> empty toggle).
    - Non-roster submitters (guests / new members) are appended after the roster
      in alphabetical order with `is_roster_member=False` so reviewers can confirm inclusion.
    - Multi-page images for each member are sorted deterministically by (page_index, filename).
    """
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Book folder not found: {folder}")

    grouped: Dict[str, List[EssayImage]] = {}
    unmatched: List[str] = []

    for entry in sorted(folder.iterdir(), key=lambda p: unicodedata.normalize("NFC", p.name)):
        if not entry.is_file():
            continue
        parsed = parse_essay_filename(entry.name)
        if parsed is None:
            unmatched.append(entry.name)
            continue

        member_name, page_index = parsed
        img = EssayImage(
            path=str(entry.resolve()),
            filename=unicodedata.normalize("NFC", entry.name),
            member_name=member_name,
            page_index=page_index,
            extension=entry.suffix.lower(),
        )
        grouped.setdefault(member_name, []).append(img)

    # Sort each member's images by page_index, then filename
    for imgs in grouped.values():
        imgs.sort(key=lambda x: (x.page_index, x.filename))

    normalized_roster = [unicodedata.normalize("NFC", name.strip()) for name in roster]
    roster_set = set(normalized_roster)

    submissions: List[MemberSubmission] = []
    for member_name in normalized_roster:
        submissions.append(
            MemberSubmission(
                member_name=member_name,
                is_roster_member=True,
                include_in_publish=True,
                images=grouped.get(member_name, []),
            )
        )

    guest_names = sorted(name for name in grouped.keys() if name not in roster_set)
    for guest_name in guest_names:
        submissions.append(
            MemberSubmission(
                member_name=guest_name,
                is_roster_member=False,
                include_in_publish=include_guests_by_default,
                images=grouped[guest_name],
            )
        )

    total_images = sum(len(s.images) for s in submissions)
    submitted_members = sum(1 for s in submissions if s.images)

    return ScanResult(
        folder_path=folder.resolve(),
        submissions=submissions,
        unmatched_files=unmatched,
        total_images=total_images,
        submitted_members=submitted_members,
        guest_members=guest_names,
    )
