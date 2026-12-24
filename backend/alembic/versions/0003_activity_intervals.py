"""Activity intervals: how long each confirmed activity lasted, for insights."""

import sqlalchemy as sa

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = depends_on = None


def upgrade():
    # 0001 builds the current models, so a fresh database may have this table already.
    if sa.inspect(op.get_bind()).has_table("activity_intervals"):
        return
    op.create_table(
        "activity_intervals",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("event_id", sa.String(), nullable=False),
        sa.Column("person_id", sa.String(), nullable=True),
        sa.Column("person_name", sa.String(), nullable=False),
        sa.Column("identity_status", sa.String(), nullable=False),
        sa.Column("activity", sa.String(), nullable=False),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("camera_id", sa.String(), nullable=False),
        sa.Column("camera_session_id", sa.String(), nullable=False),
        sa.Column("track_id", sa.Integer(), nullable=False),
        sa.Column("started_at", sa.String(), nullable=False),
        sa.Column("ended_at", sa.String(), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("end_reason", sa.String(), nullable=True),
    )
    op.create_index("ix_activity_intervals_event_id", "activity_intervals", ["event_id"])
    op.create_index("ix_activity_intervals_started_at", "activity_intervals", ["started_at"])
    op.create_index(
        "ix_intervals_person_started", "activity_intervals", ["person_id", "started_at"]
    )
    op.create_index(
        "ix_intervals_activity_started", "activity_intervals", ["activity", "started_at"]
    )


def downgrade():
    op.drop_table("activity_intervals")
