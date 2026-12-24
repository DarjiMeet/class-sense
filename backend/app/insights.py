"""Insights: who did which activity, how often and for how long, from activity intervals.

The store filters intervals by time, person and activity; these functions summarise the
rows. Days and hours are this computer's local time, which is what people ask about.
"""

import time as clock
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta, timezone

from app.schemas import utcnow
from app.worker import LIVE_STATES

# Every activity an interval can record ("waving": alerts from builds that notify waves).
ACTIVITIES = [*LIVE_STATES.values(), "clapping", "waving"]
UNKNOWN_NAME = "Unknown people"


def local_zone():
    return datetime.now().astimezone().tzinfo


def utc_iso(moment: datetime):
    """ISO-8601 UTC, the form stored in the database; naive times are local."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=local_zone())
    return moment.astimezone(timezone.utc).isoformat()


def time_range(start: datetime | None = None, end: datetime | None = None):
    """[start, end) as stored strings, defaulting to today from local midnight."""
    if start is None:
        start = datetime.combine(datetime.now().date(), time(), local_zone())
    if end is None:
        end = utcnow() + timedelta(seconds=1)
    return utc_iso(start), utc_iso(end)


def day_range(start_date: date | None = None, end_date: date | None = None):
    """Whole local days, both inclusive; the end defaults to today, the start to the end."""
    end_date = end_date or datetime.now().date()
    start_date = start_date or end_date
    if start_date > end_date:
        raise ValueError("The start date is after the end date")
    zone = local_zone()
    return (
        utc_iso(datetime.combine(start_date, time(), zone)),
        utc_iso(datetime.combine(end_date + timedelta(days=1), time(), zone)),
    )


def duration(row, now=None):
    """Seconds an interval lasted; still-running activities count up to now."""
    if row["ended_at"] is None:
        now = now or utcnow()
        return max(0.0, (now - datetime.fromisoformat(row["started_at"])).total_seconds())
    return row["duration_seconds"] or 0.0


def person_key(row):
    return row["person_id"]


def display_name(row, names):
    if row["person_id"] is None:
        return UNKNOWN_NAME
    return names.get(row["person_id"], row["person_name"])


def summary(rows, names, now=None):
    now = now or utcnow()
    activities = defaultdict(lambda: dict(count=0, duration_seconds=0.0, people=set()))
    people = Counter()
    for row in rows:
        entry = activities[row["activity"]]
        entry["count"] += 1
        entry["duration_seconds"] += duration(row, now)
        entry["people"].add(person_key(row))
        if row["person_id"] is not None:
            people[row["person_id"]] += 1
    breakdown = sorted(
        (
            dict(
                activity=activity,
                count=entry["count"],
                duration_seconds=round(entry["duration_seconds"], 1),
                average_seconds=round(entry["duration_seconds"] / entry["count"], 1),
                people=len(entry["people"]),
            )
            for activity, entry in activities.items()
        ),
        key=lambda item: (-item["count"], item["activity"]),
    )
    top_person = people.most_common(1)
    return dict(
        total_activities=len(rows),
        total_duration_seconds=round(sum(item["duration_seconds"] for item in breakdown), 1),
        people_seen=len(people),
        unknown_activities=sum(row["person_id"] is None for row in rows),
        ongoing=sum(row["ended_at"] is None for row in rows),
        most_frequent_activity=breakdown[0]["activity"] if breakdown else None,
        most_active_person=dict(
            person_id=top_person[0][0],
            person_name=names.get(top_person[0][0], top_person[0][0]),
            count=top_person[0][1],
        )
        if top_person
        else None,
        activities=breakdown,
    )


def per_person(rows, names, now=None):
    """One row per person (unknown people together), most active first."""
    now = now or utcnow()
    people = {}
    for row in rows:
        person = people.setdefault(
            person_key(row),
            dict(
                person_id=row["person_id"],
                person_name=display_name(row, names),
                total_count=0,
                total_duration_seconds=0.0,
                first_seen=row["started_at"],
                last_seen=row["started_at"],
                activities={},
            ),
        )
        seconds = duration(row, now)
        person["total_count"] += 1
        person["total_duration_seconds"] += seconds
        person["last_seen"] = max(person["last_seen"], row["ended_at"] or row["started_at"])
        activity = person["activities"].setdefault(
            row["activity"], dict(count=0, duration_seconds=0.0)
        )
        activity["count"] += 1
        activity["duration_seconds"] += seconds
    for person in people.values():
        person["total_duration_seconds"] = round(person["total_duration_seconds"], 1)
        for activity in person["activities"].values():
            activity["duration_seconds"] = round(activity["duration_seconds"], 1)
    return sorted(
        people.values(),
        key=lambda p: (p["person_id"] is None, -p["total_count"], p["person_name"]),
    )


def timeline(rows, names, now=None, limit=500):
    """The most recent intervals, oldest first, for a timeline strip."""
    now = now or utcnow()
    return [
        dict(
            id=row["id"],
            person_id=row["person_id"],
            person_name=display_name(row, names),
            activity=row["activity"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            duration_seconds=round(duration(row, now), 1),
            ongoing=row["ended_at"] is None,
            end_reason=row["end_reason"],
        )
        for row in rows[-limit:]
    ]


def hourly(rows):
    """Activities started in each local hour of the day, across the whole range."""
    zone = local_zone()
    hours = [dict(hour=hour, total=0, activities={}) for hour in range(24)]
    for row in rows:
        hour = hours[datetime.fromisoformat(row["started_at"]).astimezone(zone).hour]
        hour["total"] += 1
        hour["activities"][row["activity"]] = hour["activities"].get(row["activity"], 0) + 1
    return hours


def live(sessions):
    """Who is in view and what they are doing, from the streaming camera session."""
    session = next((s for s in sessions if not s.closed and s.live is not None), None)
    if session is None:
        return dict(type="people.live", session_id=None, camera_id=None, at=None, people=[])
    return live_message(session)


def live_message(session):
    # Frames stopped arriving: nobody is known to be in view any more.
    stale = clock.monotonic() - session.last_processed > 2.5
    return dict(
        type="people.live",
        session_id=session.id,
        camera_id=session.camera_id,
        at=utcnow().isoformat(),
        people=[] if stale else session.live,
    )
