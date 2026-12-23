"""ACE itemized policy playbook (2510.04618), A-MEM longitudinal notes (2502.12110), and encryption."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from pydantic import BaseModel, Field

from trialmatch.models import PolicyBullet


class PolicyPlaybook:
    """ACE incremental delta playbook with TrialGPT 2.0 anti-leakage scoping."""

    def __init__(self, version: str = "p1") -> None:
        self.version = version
        self._bullets: dict[str, PolicyBullet] = {}
        self._source_case: dict[str, str] = {}

    def apply_delta(
        self,
        bullet_id: str,
        content: str = "",
        *,
        helpful_delta: int = 0,
        harmful_delta: int = 0,
        source_case_id: str = "",
        tags: list[str] | None = None,
    ) -> PolicyBullet:
        """Deterministic non-LLM delta merge updating counters or appending new bullets."""
        if bullet_id in self._bullets:
            existing = self._bullets[bullet_id]
            updated = existing.model_copy(
                update={
                    "content": content or existing.content,
                    "helpful_count": existing.helpful_count + helpful_delta,
                    "harmful_count": existing.harmful_count + harmful_delta,
                    "tags": list(dict.fromkeys([*existing.tags, *(tags or [])])),
                }
            )
            self._bullets[bullet_id] = updated
            return updated

        bullet = PolicyBullet(
            bullet_id=bullet_id,
            content=content,
            helpful_count=helpful_delta,
            harmful_count=harmful_delta,
            tags=list(tags or []),
        )
        self._bullets[bullet_id] = bullet
        if source_case_id:
            self._source_case[bullet_id] = source_case_id
        return bullet

    def render_for_prompt(self, *, exclude_case_id: str | None = None) -> str:
        """Render active bullets, excluding feedback originating from the case under evaluation."""
        lines: list[str] = []
        for bid, bullet in sorted(self._bullets.items()):
            if exclude_case_id and self._source_case.get(bid) == exclude_case_id:
                continue
            if bullet.harmful_count > bullet.helpful_count + 2:
                continue
            lines.append(
                f"- [{bid}] (+{bullet.helpful_count}/-{bullet.harmful_count}) {bullet.content}"
            )
        return "\n".join(lines)


class MemoryNote(BaseModel):
    """A-MEM atomic Zettelkasten note (arXiv:2502.12110)."""

    note_id: str
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    keywords: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    context: str = ""
    links: list[str] = Field(default_factory=list)
    superseded_by: str | None = None


class PatientMemoryStore:
    """Longitudinal patient memory store supporting linking and superseding older observations."""

    def __init__(self) -> None:
        self._notes: dict[str, MemoryNote] = {}

    def add_note(
        self,
        note_id: str,
        content: str,
        *,
        keywords: list[str] | None = None,
        tags: list[str] | None = None,
        context: str = "",
        timestamp: datetime | None = None,
    ) -> MemoryNote:
        new_kw = {k.lower().strip() for k in (keywords or []) if k.strip()}
        links: list[str] = []
        for existing_id, existing in self._notes.items():
            existing_kw = {k.lower().strip() for k in existing.keywords if k.strip()}
            if new_kw and existing_kw and (new_kw & existing_kw):
                links.append(existing_id)
                if existing.superseded_by is None and tags and set(tags) & set(existing.tags):
                    self._notes[existing_id] = existing.model_copy(update={"superseded_by": note_id})

        note = MemoryNote(
            note_id=note_id,
            content=content,
            timestamp=timestamp or datetime.now(UTC),
            keywords=list(new_kw),
            tags=list(tags or []),
            context=context,
            links=links,
        )
        self._notes[note_id] = note
        return note

    def active_notes(self) -> list[MemoryNote]:
        """Return only non-superseded current notes ordered newest-first."""
        return sorted(
            (n for n in self._notes.values() if n.superseded_by is None),
            key=lambda n: n.timestamp,
            reverse=True,
        )


def validate_fernet_key(raw_key: str) -> bytes:
    """Strictly verify DB_ENCRYPTION_KEY decodes to exactly 32 bytes."""
    key = raw_key.strip()
    if not key:
        raise RuntimeError("DB_ENCRYPTION_KEY must be set.")
    try:
        decoded = base64.urlsafe_b64decode(key.encode("utf-8"))
    except Exception as exc:
        raise RuntimeError("DB_ENCRYPTION_KEY must be valid url-safe base64.") from exc
    if len(decoded) != 32:
        raise RuntimeError("DB_ENCRYPTION_KEY must decode to 32 bytes.")
    return key.encode("utf-8")


def encrypt_json(payload: dict[str, Any], fernet: Fernet) -> str:
    return fernet.encrypt(json.dumps(payload, default=str).encode("utf-8")).decode("utf-8")


def decrypt_json(token: str, fernet: Fernet) -> dict[str, Any] | None:
    try:
        parsed = json.loads(fernet.decrypt(token.encode("utf-8")).decode("utf-8"))
    except (InvalidToken, json.JSONDecodeError, ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def build_checkpointer(dsn: str | None = None) -> Any:
    """Build SQLite, Postgres, or InMemory LangGraph checkpointer (with optional AES encryption)."""
    from langgraph.checkpoint.memory import InMemorySaver

    if not dsn or not dsn.strip():
        return InMemorySaver()
    target = dsn.strip()
    serde = None
    if os.getenv("LANGGRAPH_AES_KEY", "").strip():
        from langgraph.checkpoint.serde.encrypted import EncryptedSerializer

        serde = EncryptedSerializer.from_pycryptodome_aes()

    if target.startswith(("postgresql://", "postgres://")):
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        return (
            AsyncPostgresSaver.from_conn_string(target, serde=serde)
            if serde is not None
            else AsyncPostgresSaver.from_conn_string(target)
        )

    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    db_path = target.removeprefix("sqlite:///").removeprefix("sqlite://")
    return AsyncSqliteSaver.from_conn_string(db_path)


@asynccontextmanager
async def open_checkpointer(dsn: str | None = None) -> AsyncIterator[Any]:
    """Async context manager yielding a ready-to-use LangGraph checkpointer (in-memory or durable)."""
    cp = build_checkpointer(dsn)
    if hasattr(cp, "__aenter__"):
        async with cp as active:
            if hasattr(active, "setup"):
                await active.setup()
            yield active
    else:
        yield cp
