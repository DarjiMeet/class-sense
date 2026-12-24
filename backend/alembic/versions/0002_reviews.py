"""Reviews: a person's verdict on an alert, to compare model accuracy."""

import sqlalchemy as sa

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = depends_on = None


def upgrade():
    op.create_table(
        "reviews",
        sa.Column("event_id", sa.String(), primary_key=True),
        sa.Column("verdict", sa.String(), nullable=False),
        sa.Column("true_activity", sa.String(), nullable=True),
        sa.Column("note", sa.String(), nullable=False),
        sa.Column("reviewed_at", sa.String(), nullable=False),
    )


def downgrade():
    op.drop_table("reviews")
