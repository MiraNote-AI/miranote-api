"""Sharing tables (collaboration v0, api #173): the shared_* tables of the
collaboration design, section 4.1 (MiraNote-AI/.github#40). All ids are
UUIDs, all times timestamptz.

They live on models.Base, in the same database and migration chain as the
accounts tables. Migrations 0006 and 0007 (api #178) are the source of
truth; these models mirror them, and tests/test_migrations.py fails when
the two drift apart.
Import this module wherever models.Base.metadata must hold every table
(migrations/env.py, the tests).

Role, mode, kind, state and status are CHECK-constrained text, like
ai_usage.feature. The foreign keys to users are described in 0006.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, Dict, Optional

from sqlalchemy import BigInteger, Boolean, CheckConstraint, ForeignKey, Integer, Text, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from models import Base, _ts


def _collection_fk() -> Any:
    return ForeignKey("shared_collections.id", ondelete="CASCADE")


class SharedProfile(Base):
    """The name other members see; one per user who shares. A row without
    a name only holds a suspension (migration 0007, api #178)."""

    __tablename__ = "shared_profiles"
    __table_args__ = (
        CheckConstraint("char_length(display_name) BETWEEN 1 AND 40", name="ck_shared_profiles_display_name"),
        CheckConstraint(
            "display_name IS NOT NULL OR suspended_at IS NOT NULL", name="ck_shared_profiles_name_or_suspended"
        ),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    display_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[dt.datetime] = _ts(now=True)
    # Set by moderation (sharing_admin suspend-user, api #178): every
    # sharing write and join answers 403 suspended.
    suspended_at: Mapped[Optional[dt.datetime]] = _ts(nullable=True)


class SharedCollection(Base):
    __tablename__ = "shared_collections"
    __table_args__ = (CheckConstraint("char_length(title) BETWEEN 1 AND 80", name="ck_shared_collections_title"),)

    # Client-made.
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    # No cascade: the sharing purge (api #177) passes ownership on first.
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(Text, nullable=False)
    cover_page_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    # The last change number in this collection.
    seq: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    created_at: Mapped[dt.datetime] = _ts(now=True)
    updated_at: Mapped[dt.datetime] = _ts(now=True)


class SharedMember(Base):
    __tablename__ = "shared_members"
    __table_args__ = (
        CheckConstraint("role IN ('owner', 'editor', 'viewer', 'removed')", name="ck_shared_members_role"),
    )

    collection_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), _collection_fk(), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    role: Mapped[str] = mapped_column(Text, nullable=False)
    joined_at: Mapped[dt.datetime] = _ts(now=True)
    via_link_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)


class SharedLink(Base):
    """An invite link; the token is rebuilt from the id (design 6.3)."""

    __tablename__ = "shared_links"
    __table_args__ = (CheckConstraint("role IN ('editor', 'viewer')", name="ck_shared_links_role"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    collection_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), _collection_fk(), nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[dt.datetime] = _ts(now=True)
    expires_at: Mapped[dt.datetime] = _ts()
    revoked_at: Mapped[Optional[dt.datetime]] = _ts(nullable=True)
    join_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))


class SharedPage(Base):
    __tablename__ = "shared_pages"
    __table_args__ = (CheckConstraint("mode IN ('own', 'together')", name="ck_shared_pages_mode"),)

    # Client-made.
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    collection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), _collection_fk(), nullable=False, index=True
    )
    # The creator. No cascade: the sharing purge (api #177) handles it.
    author_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    mode: Mapped[str] = mapped_column(Text, nullable=False)
    # +1 per save (optimistic lock).
    version: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))
    # Copied out of doc for lists.
    title: Mapped[str] = mapped_column(Text, nullable=False)
    memory_date: Mapped[dt.datetime] = _ts()
    doc: Mapped[Dict[str, Any]] = mapped_column(JSONB, nullable=False)
    snapshot_asset_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    snapshot_stale: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    created_at: Mapped[dt.datetime] = _ts(now=True)
    updated_at: Mapped[dt.datetime] = _ts(now=True)
    updated_by: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)


class SharedAsset(Base):
    """One file in R2, at c/<collection_id>/<id>."""

    __tablename__ = "shared_assets"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('photo', 'sticker', 'backdrop', 'audio', 'snapshot')", name="ck_shared_assets_kind"
        ),
        CheckConstraint("state IN ('pending', 'ready')", name="ck_shared_assets_state"),
    )

    # Client-made.
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    collection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), _collection_fk(), nullable=False, index=True
    )
    # No foreign key: a file is registered before its page is saved.
    page_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True, index=True)
    # No cascade: the storage quota, and the sharing purge (api #177).
    uploader_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    content_type: Mapped[str] = mapped_column(Text, nullable=False)
    byte_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(Text, nullable=False)
    state: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'pending'"))
    unreferenced_since: Mapped[Optional[dt.datetime]] = _ts(nullable=True)
    created_at: Mapped[dt.datetime] = _ts(now=True)


class SharedChange(Base):
    """The change feed: ids only, no content; pruned after 30 days."""

    __tablename__ = "shared_changes"
    __table_args__ = (
        CheckConstraint("kind IN ('collection', 'member', 'page')", name="ck_shared_changes_kind"),
    )

    collection_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), _collection_fk(), primary_key=True)
    seq: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    ref_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    at: Mapped[dt.datetime] = _ts(now=True)


class SharedPresence(Base):
    """Who is editing a page made together, until when."""

    __tablename__ = "shared_presence"

    page_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("shared_pages.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    until: Mapped[dt.datetime] = _ts()


class SharedReport(Base):
    """Kept a year (design 9.4), so no foreign key to the collection or page."""

    __tablename__ = "shared_reports"
    __table_args__ = (
        CheckConstraint("char_length(note) <= 500", name="ck_shared_reports_note"),
        CheckConstraint("status IN ('open', 'actioned', 'dismissed')", name="ck_shared_reports_status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    reporter_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    collection_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    page_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    reported_user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'open'"))
    created_at: Mapped[dt.datetime] = _ts(now=True)
    handled_at: Mapped[Optional[dt.datetime]] = _ts(nullable=True)
    # When the moderation webhook took it (migration 0007, api #178); null
    # until then, and the hourly pass posts it again.
    posted_at: Mapped[Optional[dt.datetime]] = _ts(nullable=True)


class SharedBlock(Base):
    __tablename__ = "shared_blocks"

    blocker_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    blocked_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    created_at: Mapped[dt.datetime] = _ts(now=True)


class SharedAssetDeletion(Base):
    """An R2 delete still to do, retried hourly."""

    __tablename__ = "shared_asset_deletions"

    r2_key: Mapped[str] = mapped_column(Text, primary_key=True)
    queued_at: Mapped[dt.datetime] = _ts(now=True)
