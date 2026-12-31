"""Application configuration and member roster loader."""

from __future__ import annotations

from pathlib import Path
from typing import List

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    gemini_fallback_models: str = Field(
        default="gemini-3.5-flash,gemini-3.6-flash",
        alias="GEMINI_FALLBACK_MODELS",
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        alias="GEMINI_EMBEDDING_MODEL",
    )
    semantic_dedup_threshold: float = Field(
        default=0.91,
        alias="SEMANTIC_DEDUP_THRESHOLD",
    )

    notion_token: str = Field(default="", alias="NOTION_TOKEN")
    notion_api_version: str = Field(default="2022-06-28", alias="NOTION_API_VERSION")

    essays_root_dir: Path = Field(
        default=Path("./data/essays"),
        alias="ESSAYS_ROOT_DIR",
    )
    demo_only: bool = Field(default=False, alias="DEMO_ONLY")
    members_file: Path = Field(default=PROJECT_ROOT / "members.yaml")
    runs_dir: Path = Field(default=PROJECT_ROOT / "runs")


def get_settings() -> Settings:
    """Return initialized Settings instance."""
    settings = Settings()
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    return settings


def load_member_roster(members_file: Path | None = None) -> List[str]:
    """Load the ordered fixed member roster from YAML (falling back to example if explicit)."""
    path = members_file or (PROJECT_ROOT / "members.yaml")
    if not path.exists():
        raise FileNotFoundError(
            f"명단 파일({path})이 없습니다. members.example.yaml을 members.yaml로 복사해 사용해 주세요."
        )
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    members = data.get("members", [])
    if not isinstance(members, list) or not all(isinstance(m, str) for m in members):
        raise ValueError(f"Invalid member roster format in {path}")
    return [m.strip() for m in members if m.strip()]
