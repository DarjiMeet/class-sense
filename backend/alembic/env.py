from sqlalchemy import create_engine

from alembic import context
from app.db import Base
from app.settings import Settings

settings = Settings()
directory = settings.resolved(settings.data_dir)
directory.mkdir(parents=True, exist_ok=True)
url = f"sqlite:///{directory / 'monitor.db'}"
if context.is_offline_mode():
    context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(url)
    with engine.connect() as connection:
        context.configure(
            connection=connection, target_metadata=Base.metadata, render_as_batch=True
        )
        with context.begin_transaction():
            context.run_migrations()
