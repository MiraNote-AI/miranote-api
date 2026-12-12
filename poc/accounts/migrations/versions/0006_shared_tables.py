"""Sharing tables (collaboration v0, api #173; collaboration design 4.1)

shared_profiles, shared_collections, shared_members, shared_links,
shared_pages, shared_assets, shared_changes, shared_presence,
shared_reports, shared_blocks, shared_asset_deletions.

Foreign keys to users:
- CASCADE from shared_profiles, shared_members, shared_blocks and
  shared_presence: the purge takes them with the account.
- SET NULL from shared_links.created_by and from the two user columns of
  shared_reports: a link outlives its maker, a report is kept a year.
- No action from shared_collections.owner_id, shared_pages.author_id and
  shared_assets.uploader_id: the sharing purge (api #177) passes ownership
  on and deletes the pages and files first; until then deleting such a user
  fails instead of deleting a collection or pages under its other members.

Everything inside a collection cascades from shared_collections. Reports
keep a plain collection_id so they outlive the collection.

Plain DDL only, so it runs through Neon's transaction pooler like 0001-0005.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-12
"""

from __future__ import annotations

from typing import Optional

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

UUID = postgresql.UUID(as_uuid=True)
TS = sa.DateTime(timezone=True)
NOW = sa.text("now()")
GEN_UUID = sa.text("gen_random_uuid()")

# Created in this order, dropped in reverse (each refers only to earlier ones).
_TABLES = (
    "shared_profiles",
    "shared_collections",
    "shared_members",
    "shared_links",
    "shared_pages",
    "shared_assets",
    "shared_changes",
    "shared_presence",
    "shared_reports",
    "shared_blocks",
    "shared_asset_deletions",
)


def _user(column: str, ondelete: Optional[str] = None, nullable: bool = False) -> sa.Column:
    return sa.Column(column, UUID, sa.ForeignKey("users.id", ondelete=ondelete), nullable=nullable)


def _collection() -> sa.Column:
    return sa.Column(
        "collection_id", UUID, sa.ForeignKey("shared_collections.id", ondelete="CASCADE"), nullable=False
    )


def upgrade() -> None:
    op.create_table(
        "shared_profiles",
        sa.Column("user_id", UUID, sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("display_name", sa.Text, nullable=False),
        sa.Column("updated_at", TS, nullable=False, server_default=NOW),
        # Set by moderation (API-6).
        sa.Column("suspended_at", TS, nullable=True),
        sa.CheckConstraint(
            "char_length(display_name) BETWEEN 1 AND 40", name="ck_shared_profiles_display_name"
        ),
    )

    op.create_table(
        "shared_collections",
        # Client-made ids: the app creates the collection offline first.
        sa.Column("id", UUID, primary_key=True),
        _user("owner_id"),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("cover_page_id", UUID, nullable=True),
        # The last change number in this collection (design 4.1, A2).
        sa.Column("seq", sa.BigInteger, nullable=False, server_default=sa.text("0")),
        sa.Column("created_at", TS, nullable=False, server_default=NOW),
        sa.Column("updated_at", TS, nullable=False, server_default=NOW),
        sa.CheckConstraint("char_length(title) BETWEEN 1 AND 80", name="ck_shared_collections_title"),
    )
    # Not in design 4.1: the foreign key check on every delete from users,
    # a user's owned-collection count (route 3) and the sharing purge.
    op.create_index("ix_shared_collections_owner_id", "shared_collections", ["owner_id"])

    op.create_table(
        "shared_members",
        _collection(),
        _user("user_id", ondelete="CASCADE"),
        sa.Column("role", sa.Text, nullable=False),
        sa.Column("joined_at", TS, nullable=False, server_default=NOW),
        sa.Column("via_link_id", UUID, nullable=True),
        sa.PrimaryKeyConstraint("collection_id", "user_id"),
        sa.CheckConstraint(
            "role IN ('owner', 'editor', 'viewer', 'removed')", name="ck_shared_members_role"
        ),
    )
    op.create_index("ix_shared_members_user_id", "shared_members", ["user_id"])

    op.create_table(
        "shared_links",
        sa.Column("id", UUID, primary_key=True, server_default=GEN_UUID),
        _collection(),
        sa.Column("role", sa.Text, nullable=False),
        _user("created_by", ondelete="SET NULL", nullable=True),
        sa.Column("created_at", TS, nullable=False, server_default=NOW),
        sa.Column("expires_at", TS, nullable=False),
        sa.Column("revoked_at", TS, nullable=True),
        sa.Column("join_count", sa.Integer, nullable=False, server_default=sa.text("0")),
        sa.CheckConstraint("role IN ('editor', 'viewer')", name="ck_shared_links_role"),
    )

    op.create_table(
        "shared_pages",
        sa.Column("id", UUID, primary_key=True),
        _collection(),
        # The creator; the sharing purge (api #177) handles it.
        _user("author_id"),
        sa.Column("mode", sa.Text, nullable=False),
        # +1 per save (optimistic lock).
        sa.Column("version", sa.Integer, nullable=False, server_default=sa.text("1")),
        # Copied out of doc for lists.
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("memory_date", TS, nullable=False),
        sa.Column("doc", postgresql.JSONB, nullable=False),
        sa.Column("snapshot_asset_id", UUID, nullable=True),
        sa.Column("snapshot_stale", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", TS, nullable=False, server_default=NOW),
        sa.Column("updated_at", TS, nullable=False, server_default=NOW),
        sa.Column("updated_by", UUID, nullable=True),
        sa.CheckConstraint("mode IN ('own', 'together')", name="ck_shared_pages_mode"),
    )
    op.create_index("ix_shared_pages_collection_id", "shared_pages", ["collection_id"])

    op.create_table(
        "shared_assets",
        sa.Column("id", UUID, primary_key=True),
        _collection(),
        # No foreign key: a file is registered before its page is saved.
        sa.Column("page_id", UUID, nullable=True),
        _user("uploader_id"),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("content_type", sa.Text, nullable=False),
        sa.Column("byte_size", sa.BigInteger, nullable=False),
        sa.Column("sha256", sa.Text, nullable=False),
        sa.Column("state", sa.Text, nullable=False, server_default=sa.text("'pending'")),
        sa.Column("unreferenced_since", TS, nullable=True),
        sa.Column("created_at", TS, nullable=False, server_default=NOW),
        sa.CheckConstraint(
            "kind IN ('photo', 'sticker', 'backdrop', 'audio', 'snapshot')", name="ck_shared_assets_kind"
        ),
        sa.CheckConstraint("state IN ('pending', 'ready')", name="ck_shared_assets_state"),
    )
    op.create_index("ix_shared_assets_uploader_id", "shared_assets", ["uploader_id"])
    op.create_index("ix_shared_assets_page_id", "shared_assets", ["page_id"])
    # Not in design 4.1: the collection-delete cascade, and listing a deleted
    # collection's files to queue their R2 deletes.
    op.create_index("ix_shared_assets_collection_id", "shared_assets", ["collection_id"])

    # The change feed: ids only, no content; pruned after 30 days.
    op.create_table(
        "shared_changes",
        _collection(),
        sa.Column("seq", sa.BigInteger, nullable=False),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("ref_id", UUID, nullable=False),
        sa.Column("at", TS, nullable=False, server_default=NOW),
        sa.PrimaryKeyConstraint("collection_id", "seq"),
        sa.CheckConstraint("kind IN ('collection', 'member', 'page')", name="ck_shared_changes_kind"),
    )

    op.create_table(
        "shared_presence",
        sa.Column(
            "page_id", UUID, sa.ForeignKey("shared_pages.id", ondelete="CASCADE"), nullable=False
        ),
        _user("user_id", ondelete="CASCADE"),
        sa.Column("until", TS, nullable=False),
        sa.PrimaryKeyConstraint("page_id", "user_id"),
    )

    # Kept a year (design 9.4), so no foreign key to the collection or page.
    op.create_table(
        "shared_reports",
        sa.Column("id", UUID, primary_key=True, server_default=GEN_UUID),
        _user("reporter_id", ondelete="SET NULL", nullable=True),
        sa.Column("collection_id", UUID, nullable=False),
        sa.Column("page_id", UUID, nullable=True),
        _user("reported_user_id", ondelete="SET NULL", nullable=True),
        sa.Column("reason", sa.Text, nullable=False),
        sa.Column("note", sa.Text, nullable=True),
        sa.Column("status", sa.Text, nullable=False, server_default=sa.text("'open'")),
        sa.Column("created_at", TS, nullable=False, server_default=NOW),
        sa.Column("handled_at", TS, nullable=True),
        sa.CheckConstraint("char_length(note) <= 500", name="ck_shared_reports_note"),
        sa.CheckConstraint(
            "status IN ('open', 'actioned', 'dismissed')", name="ck_shared_reports_status"
        ),
    )

    op.create_table(
        "shared_blocks",
        _user("blocker_id", ondelete="CASCADE"),
        _user("blocked_id", ondelete="CASCADE"),
        sa.Column("created_at", TS, nullable=False, server_default=NOW),
        sa.PrimaryKeyConstraint("blocker_id", "blocked_id"),
    )

    # R2 deletes, retried hourly.
    op.create_table(
        "shared_asset_deletions",
        sa.Column("r2_key", sa.Text, primary_key=True),
        sa.Column("queued_at", TS, nullable=False, server_default=NOW),
    )


def downgrade() -> None:
    for table in reversed(_TABLES):
        op.drop_table(table)
