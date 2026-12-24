import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

from cryptography.fernet import Fernet
from sqlalchemy import (
    ForeignKey,
    Index,
    LargeBinary,
    String,
    create_engine,
    delete,
    select,
    update,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from app.schemas import utcnow


def seconds_between(start, end):
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


class Base(DeclarativeBase):
    pass


class Person(Base):
    __tablename__ = "people"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    display_name: Mapped[str]
    created_at: Mapped[str]
    consent_recorded_at: Mapped[str]
    model_id: Mapped[str]


class Embedding(Base):
    __tablename__ = "face_embeddings"
    id: Mapped[str] = mapped_column(primary_key=True)
    person_id: Mapped[str] = mapped_column(ForeignKey("people.id", ondelete="CASCADE"))
    vector: Mapped[bytes] = mapped_column(LargeBinary)


class Event(Base):
    __tablename__ = "events"
    id: Mapped[str] = mapped_column(primary_key=True)
    dedupe_key: Mapped[str] = mapped_column(unique=True)
    detected_at: Mapped[str] = mapped_column(index=True)
    payload: Mapped[str]


class Review(Base):
    """A person's verdict on one alert: right, or wrong and what actually happened."""

    __tablename__ = "reviews"
    event_id: Mapped[str] = mapped_column(primary_key=True)
    verdict: Mapped[str]  # "correct" or "wrong"
    true_activity: Mapped[str | None]
    note: Mapped[str]
    reviewed_at: Mapped[str]


class ActivityInterval(Base):
    """How long one confirmed activity lasted, from its alert until the rule released it.

    Real columns (not the event payload) so insights can filter and group in SQL.
    """

    __tablename__ = "activity_intervals"
    __table_args__ = (
        Index("ix_intervals_person_started", "person_id", "started_at"),
        Index("ix_intervals_activity_started", "activity", "started_at"),
    )
    id: Mapped[str] = mapped_column(primary_key=True)
    event_id: Mapped[str] = mapped_column(index=True)
    person_id: Mapped[str | None]
    person_name: Mapped[str]
    identity_status: Mapped[str]  # "recognized" or "unknown"
    activity: Mapped[str]
    source: Mapped[str]
    camera_id: Mapped[str]
    camera_session_id: Mapped[str]
    track_id: Mapped[int]
    started_at: Mapped[str] = mapped_column(index=True)
    ended_at: Mapped[str | None]  # None while the activity is still going on
    duration_seconds: Mapped[float | None]
    # "released", "lost" (out of view), "session_end", "instant" or "interrupted" (restart).
    end_reason: Mapped[str | None]


class Config(Base):
    __tablename__ = "config"
    key: Mapped[str] = mapped_column(primary_key=True)
    payload: Mapped[str]


def interval_dict(interval):
    return dict(
        id=interval.id,
        event_id=interval.event_id,
        person_id=interval.person_id,
        person_name=interval.person_name,
        identity_status=interval.identity_status,
        activity=interval.activity,
        source=interval.source,
        camera_id=interval.camera_id,
        track_id=interval.track_id,
        started_at=interval.started_at,
        ended_at=interval.ended_at,
        duration_seconds=interval.duration_seconds,
        end_reason=interval.end_reason,
    )


def review_dict(review):
    return dict(
        verdict=review.verdict,
        true_activity=review.true_activity,
        note=review.note,
        reviewed_at=review.reviewed_at,
    )


class Store:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o700)
        keyfile = directory / "enrollment.key"
        if not keyfile.exists():
            fd = os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as file:
                file.write(Fernet.generate_key())
        self.cipher = Fernet(keyfile.read_bytes())
        self.engine = create_engine(
            f"sqlite:///{directory / 'monitor.db'}", connect_args={"check_same_thread": False}
        )
        Base.metadata.create_all(self.engine)
        (directory / "monitor.db").chmod(0o600)
        self.session = sessionmaker(self.engine)

    def people(self):
        with self.session() as db:
            return [
                {
                    "id": p.id,
                    "display_name": p.display_name,
                    "created_at": p.created_at,
                    "reference_count": len(
                        db.scalars(select(Embedding).where(Embedding.person_id == p.id)).all()
                    ),
                }
                for p in db.scalars(select(Person).order_by(Person.created_at)).all()
            ]

    def enroll(self, name, vectors, model_id):
        person_id, now = str(uuid4()), utcnow().isoformat()
        with self.session.begin() as db:
            db.add(
                Person(
                    id=person_id,
                    display_name=name,
                    created_at=now,
                    consent_recorded_at=now,
                    model_id=model_id,
                )
            )
            db.flush()
            for vector in vectors:
                db.add(
                    Embedding(
                        id=str(uuid4()),
                        person_id=person_id,
                        vector=self.cipher.encrypt(vector.astype("float32").tobytes()),
                    )
                )
        return next(p for p in self.people() if p["id"] == person_id)

    def add_references(self, person_id, vectors, model_id, limit):
        """Add face embeddings to an enrolled person and return them.

        Raises LookupError for an unknown person, ValueError when the embeddings cannot join
        theirs (another recognition model, or more than `limit` references in total).
        """
        with self.session.begin() as db:
            person = db.get(Person, person_id)
            if person is None:
                raise LookupError(person_id)
            # Embeddings from different models are not comparable.
            if person.model_id != model_id:
                raise ValueError(
                    "This person was enrolled with a different face model. "
                    "Delete and enroll them again to add photos"
                )
            count = len(db.scalars(select(Embedding).where(Embedding.person_id == person_id)).all())
            if count + len(vectors) > limit:
                raise ValueError(
                    f"{person.display_name} has {count} of {limit} reference photos; "
                    f"add at most {max(limit - count, 0)} more"
                )
            for vector in vectors:
                db.add(
                    Embedding(
                        id=str(uuid4()),
                        person_id=person_id,
                        vector=self.cipher.encrypt(vector.astype("float32").tobytes()),
                    )
                )
        return next(p for p in self.people() if p["id"] == person_id)

    def relabel_people(self, old_model_id, new_model_id):
        """Move enrollments to a new model ID when their embeddings stay valid under it."""
        with self.session.begin() as db:
            moved = db.execute(
                update(Person).where(Person.model_id == old_model_id).values(model_id=new_model_id)
            )
            return moved.rowcount

    def gallery(self, model_id):
        import numpy as np

        with self.session() as db:
            rows = db.execute(
                select(Person, Embedding).join(Embedding).where(Person.model_id == model_id)
            ).all()
            return [
                (
                    p.id,
                    p.display_name,
                    np.frombuffer(self.cipher.decrypt(e.vector), dtype="float32"),
                )
                for p, e in rows
            ]

    def rename(self, person_id, name):
        with self.session.begin() as db:
            person = db.get(Person, person_id)
            if person is None:
                return False
            person.display_name = name
            return True

    def remove(self, person_id):
        with self.session.begin() as db:
            if not db.get(Person, person_id):
                return False
            db.execute(delete(Embedding).where(Embedding.person_id == person_id))
            db.execute(delete(Person).where(Person.id == person_id))
            db.execute(delete(ActivityInterval).where(ActivityInterval.person_id == person_id))
            # Remove historical names associated with a deleted enrollment as well.
            for event in db.scalars(select(Event)):
                if json.loads(event.payload).get("person_id") == person_id:
                    db.execute(delete(Review).where(Review.event_id == event.id))
                    db.delete(event)
            return True

    def save_event(self, payload, dedupe_key):
        with self.session.begin() as db:
            if db.scalar(select(Event).where(Event.dedupe_key == dedupe_key)):
                return False
            db.add(
                Event(
                    id=payload["event_id"],
                    dedupe_key=dedupe_key,
                    detected_at=payload["detected_at"],
                    payload=json.dumps(payload),
                )
            )
            return True

    def events(self, limit=100, camera_id=None):
        with self.session() as db:
            reviews = {r.event_id: review_dict(r) for r in db.scalars(select(Review))}
            # Filter before limiting so a busy unrelated camera cannot hide results.
            items = [
                {**json.loads(e.payload), "review": reviews.get(e.id)}
                for e in db.scalars(select(Event).order_by(Event.detected_at.desc()))
            ]
            return [e for e in items if camera_id is None or e["camera_id"] == camera_id][:limit]

    def open_interval(self, event, ended_at=None, reason=None):
        """Start timing the activity behind a saved alert; returns the interval ID.

        Pass ended_at for activities that are a single moment, with no release to wait for.
        An insights query may have backfilled this alert between its save and now; that
        placeholder is taken over, so the alert never counts twice.
        """
        duration = None
        if ended_at is not None:
            duration = max(0.0, seconds_between(event["occurred_at"], ended_at))
        with self.session.begin() as db:
            interval = db.scalar(
                select(ActivityInterval).where(ActivityInterval.event_id == event["event_id"])
            )
            if interval is None:
                interval = ActivityInterval(id=str(uuid4()), event_id=event["event_id"])
                db.add(interval)
            interval.person_id = event["person_id"]
            interval.person_name = event["person_name"]
            interval.identity_status = event["identity_status"]
            interval.activity = event["activity"]
            interval.source = event["source"]
            interval.camera_id = event["camera_id"]
            interval.camera_session_id = event["camera_session_id"]
            interval.track_id = event["track_id"]
            interval.started_at = event["occurred_at"]
            interval.ended_at = ended_at
            interval.duration_seconds = duration
            interval.end_reason = reason
            return interval.id

    def close_interval(self, interval_id, ended_at, reason):
        with self.session.begin() as db:
            interval = db.get(ActivityInterval, interval_id)
            if interval is None or interval.ended_at is not None:
                return False
            interval.ended_at = ended_at
            interval.duration_seconds = max(0.0, seconds_between(interval.started_at, ended_at))
            interval.end_reason = reason
            return True

    def close_dangling(self):
        """Intervals left open by a crash or restart: their end time is unknown."""
        with self.session.begin() as db:
            moved = db.execute(
                update(ActivityInterval)
                .where(ActivityInterval.ended_at.is_(None))
                .values(
                    ended_at=ActivityInterval.started_at,
                    duration_seconds=None,
                    end_reason="interrupted",
                )
            )
            return moved.rowcount

    def backfill_intervals(self):
        """Intervals for alerts saved before durations were recorded; their length is unknown.

        Demo events are left out: they are not observations.
        """
        with self.session.begin() as db:
            missing = db.scalars(
                select(Event).where(Event.id.not_in(select(ActivityInterval.event_id)))
            ).all()
            added = 0
            for row in missing:
                event = json.loads(row.payload)
                if event.get("demo") or event.get("source") == "demo":
                    continue
                started = event.get("occurred_at") or row.detected_at
                db.add(
                    ActivityInterval(
                        id=str(uuid4()),
                        event_id=row.id,
                        person_id=event.get("person_id"),
                        person_name=event.get("person_name") or "Unknown person",
                        identity_status=event.get("identity_status") or "unknown",
                        activity=event.get("activity") or "hand_raised",
                        source=event.get("source") or "pose_rule",
                        camera_id=event.get("camera_id") or "",
                        camera_session_id=event.get("camera_session_id") or "",
                        track_id=event.get("track_id") or 0,
                        started_at=started,
                        ended_at=started,
                        duration_seconds=None,
                        end_reason="unknown",
                    )
                )
                added += 1
            return added

    def intervals(self, start, end, person_id=None, activity=None, unknown=False):
        """Intervals that started in [start, end), oldest first. ISO-8601 UTC strings.

        Every saved alert is included: any without an interval yet (saved before durations
        were recorded, or by a path that does not time them) is backfilled first.
        """
        self.backfill_intervals()
        query = select(ActivityInterval).where(
            ActivityInterval.started_at >= start, ActivityInterval.started_at < end
        )
        if unknown:
            query = query.where(ActivityInterval.person_id.is_(None))
        elif person_id is not None:
            query = query.where(ActivityInterval.person_id == person_id)
        if activity is not None:
            query = query.where(ActivityInterval.activity == activity)
        with self.session() as db:
            return [
                interval_dict(i)
                for i in db.scalars(query.order_by(ActivityInterval.started_at)).all()
            ]

    def set_review(self, event_id, verdict, true_activity, note):
        """Record a verdict on an alert; None if the alert no longer exists."""
        with self.session.begin() as db:
            if not db.get(Event, event_id):
                return None
            review = db.merge(
                Review(
                    event_id=event_id,
                    verdict=verdict,
                    true_activity=true_activity,
                    note=note,
                    reviewed_at=utcnow().isoformat(),
                )
            )
            return review_dict(review)

    def clear_review(self, event_id):
        with self.session.begin() as db:
            return db.execute(delete(Review).where(Review.event_id == event_id)).rowcount > 0

    def purge(self, days=None):
        with self.session.begin() as db:
            query = delete(Event)
            if days is not None:
                query = query.where(
                    Event.detected_at < (utcnow() - timedelta(days=days)).isoformat()
                )
            db.execute(query)
            intervals = delete(ActivityInterval)
            if days is not None:
                intervals = intervals.where(
                    ActivityInterval.started_at < (utcnow() - timedelta(days=days)).isoformat()
                )
            db.execute(intervals)
            # Reviews go with their alerts.
            db.execute(delete(Review).where(Review.event_id.not_in(select(Event.id))))

    def config(self, key, default=None):
        with self.session() as db:
            value = db.get(Config, key)
            return json.loads(value.payload) if value else default

    def set_config(self, key, payload):
        with self.session.begin() as db:
            db.merge(Config(key=key, payload=json.dumps(payload)))
