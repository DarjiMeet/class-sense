"""Initial local enrollment and event schema."""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = depends_on = None


def upgrade():
    # First run can adopt a database bootstrapped by the v0.1 application.
    from app.db import Base

    Base.metadata.create_all(op.get_bind())


def downgrade():
    for name in ["config", "events", "face_embeddings", "people"]:
        op.drop_table(name)
