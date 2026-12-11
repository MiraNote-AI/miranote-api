"""Index taste_events (user_id, received_at) for the daily cap count
(api #156, #150 review follow-up)

The cap check in taste.py's post_events() counts taste_events rows for one
user in the last 24 h. Without this index it falls back to a sequential
scan of the whole table once it grows past the planner's row-count
threshold for ix_taste_events_user_id alone.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-10
"""

from __future__ import annotations

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_taste_events_user_id_received_at", "taste_events", ["user_id", "received_at"])


def downgrade() -> None:
    op.drop_index("ix_taste_events_user_id_received_at", table_name="taste_events")
