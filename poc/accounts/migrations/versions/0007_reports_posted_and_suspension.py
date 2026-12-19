"""Reports posted to the moderation webhook, and suspension without a
display name (collaboration v0, api #178; collaboration design 11)

- shared_reports.posted_at: when the report reached the moderation
  webhook (SHARING_REPORT_WEBHOOK_URL). A report is stored first and
  posted after its transaction commits; one whose post failed keeps a null
  posted_at, and the hourly pass posts it again. Rows already there count
  as posted, so a downgrade and upgrade does not post old reports again.
- shared_profiles.display_name may be null, but only on a suspended row:
  `sharing_admin suspend-user` must be able to suspend a user who never
  chose a name (creating a collection needs none), and the row then holds
  only the suspension. `unsuspend-user` deletes such a row again.

Plain DDL and one UPDATE, so it runs through Neon's transaction pooler
like 0001-0006. Downgrade deletes the profiles that hold only a
suspension (those users are no longer suspended) before NOT NULL is put
back, and drops posted_at.

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-14
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

NAME_OR_SUSPENDED = "ck_shared_profiles_name_or_suspended"


def upgrade() -> None:
    op.add_column("shared_reports", sa.Column("posted_at", sa.DateTime(timezone=True), nullable=True))
    op.execute("UPDATE shared_reports SET posted_at = created_at")
    op.alter_column("shared_profiles", "display_name", existing_type=sa.Text, nullable=True)
    op.create_check_constraint(
        NAME_OR_SUSPENDED, "shared_profiles", "display_name IS NOT NULL OR suspended_at IS NOT NULL"
    )


def downgrade() -> None:
    op.execute("DELETE FROM shared_profiles WHERE display_name IS NULL")
    op.drop_constraint(NAME_OR_SUSPENDED, "shared_profiles", type_="check")
    op.alter_column("shared_profiles", "display_name", existing_type=sa.Text, nullable=False)
    op.drop_column("shared_reports", "posted_at")
