"""Add describe, collections_round and transcribe to ai_usage.feature.

Cost ceilings for the AI routes that previously had none (api #151 follow-up):
image-generation's /describe and prompt-based /cutout (feature "describe"),
photo-collections' /collections/rounds/1, /rounds/2 and /rounds/shorten
(feature "collections_round"), and voice-to-text's /transcribe under the
hosted YanYi engine (feature "transcribe"). text-clean-expand's /clean,
/shorten, /keywords and /caption reuse the existing "expand" bucket and need
no new feature value.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-07
"""

from __future__ import annotations

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

_OLD_FEATURES = (
    "feature IN ('chat', 'expand', 'image_generate', 'image_edit', "
    "'photo_push', 'mood', 'free_image_grant')"
)
_NEW_FEATURES = (
    "feature IN ('chat', 'expand', 'image_generate', 'image_edit', "
    "'photo_push', 'mood', 'free_image_grant', 'describe', "
    "'collections_round', 'transcribe')"
)


def upgrade() -> None:
    op.drop_constraint("ck_ai_usage_feature", "ai_usage", type_="check")
    op.create_check_constraint("ck_ai_usage_feature", "ai_usage", _NEW_FEATURES)


def downgrade() -> None:
    op.drop_constraint("ck_ai_usage_feature", "ai_usage", type_="check")
    op.create_check_constraint("ck_ai_usage_feature", "ai_usage", _OLD_FEATURES)
