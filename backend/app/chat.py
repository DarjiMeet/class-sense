"""Insights chatbot: a Groq model answering questions about recorded activity insights.

The model only reads insights through the tools below, which wrap app.insights. It never
sees SQL, raw frames or face data, and cannot change anything. One tool-calling loop is
enough for these questions; a multi-step flow (e.g. build a report, then send it) would be
the point to move this into a LangGraph graph behind the same endpoint.
"""

import asyncio
import json
from datetime import date, datetime

from app import insights

SYSTEM_PROMPT = """You are the Poselytics insights assistant. Poselytics watches a camera and \
records which enrolled people were seen doing which activities, how often and for how long. \
You answer questions about those recorded insights, and nothing else.

Rules:
- Get every fact from the tools. Never invent people, numbers or times. If the tools find \
nothing, say that no activity was recorded for that person or period.
- If a tool returns an error, say what it means instead of answering around it: for a \
person who is not enrolled, say so and name the people who are.
- Only answer questions about Poselytics people and activity insights. For anything else \
(general knowledge, coding, writing, advice, other systems) say briefly that you can only \
help with Poselytics activity insights, and suggest a question you can answer.
- Activities come from pose rules on a camera and can be wrong. Report what was detected; \
never claim attention, emotion, intent or behaviour beyond it.
- "Unknown people" are people the camera saw but did not recognise.
- Durations are in seconds: present them rounded to whole seconds, as hours, minutes and \
seconds (e.g. 15m 4s). Present times as local times.
- Refer to people by name, or "they"; never assume anyone's gender.
- Write activity names as plain words ("hand raised", "head down"), not as identifiers.
- Be concise: a sentence or two, or a short "- " list when comparing people. Write plain \
text: no tables, headings or other markdown besides **bold**.

Activities: {activities}.
Today is {today} ({weekday}); the local time is {now}.
"""

DATES = {
    "start_date": {
        "type": "string",
        "description": "First local day, YYYY-MM-DD. Defaults to end_date.",
    },
    "end_date": {
        "type": "string",
        "description": "Last local day (inclusive), YYYY-MM-DD. Defaults to today.",
    },
}
PERSON = {
    "type": "string",
    "description": 'A person\'s name (or part of it), or "unknown" for unrecognised people.',
}
ACTIVITY = {"type": "string", "enum": insights.ACTIVITIES}


def function(name, description, properties=None, required=()):
    return dict(
        type="function",
        function=dict(
            name=name,
            description=description,
            parameters=dict(type="object", properties=properties or {}, required=list(required)),
        ),
    )


TOOLS = [
    function("list_people", "Everyone enrolled for recognition."),
    function(
        "get_summary",
        "Totals for a period: activity counts and durations, people seen, the most frequent "
        "activity and most active person. Optionally for one person or activity.",
        {**DATES, "person": PERSON, "activity": ACTIVITY},
    ),
    function(
        "get_people_breakdown",
        "Per person: how many times and how long they did each activity in a period. Use it "
        "to compare or rank people.",
        {**DATES, "activity": ACTIVITY},
    ),
    function(
        "get_timeline",
        "Individual activity occurrences with start and end times, most recent last.",
        {
            **DATES,
            "person": PERSON,
            "activity": ACTIVITY,
            "limit": {"type": "integer", "description": "At most this many (default 50)."},
        },
    ),
    function(
        "get_hourly",
        "Activities started in each hour of the day over a period.",
        {**DATES, "person": PERSON, "activity": ACTIVITY},
    ),
    function("get_live_status", "Who is in view right now and what they are doing."),
]


class ToolError(Exception):
    pass


class InsightTools:
    """The read-only lookups the model may call, by name."""

    def __init__(self, store, sessions):
        self.store, self.sessions = store, sessions

    def call(self, name, arguments):
        handler = getattr(self, name, None)
        if name not in {tool["function"]["name"] for tool in TOOLS} or handler is None:
            return {"error": f"Unknown tool {name}"}
        try:
            return handler(**arguments)
        except (ToolError, ValueError, TypeError) as exc:
            return {"error": str(exc)}

    def names(self):
        return {p["id"]: p["display_name"] for p in self.store.people()}

    def person(self, query):
        """(person_id, unknown) for a name, part of one, or an ID."""
        if query is None:
            return None, False
        query = query.strip()
        if query.lower() in {"unknown", "unknown people", "unknown person"}:
            return None, True
        people = self.store.people()
        for match in (
            lambda p: p["id"] == query or p["display_name"].lower() == query.lower(),
            lambda p: query.lower() in p["display_name"].lower(),
        ):
            found = [p for p in people if match(p)]
            if len(found) == 1:
                return found[0]["id"], False
            if len(found) > 1:
                raise ToolError(
                    f"{query!r} matches several people: "
                    + ", ".join(p["display_name"] for p in found)
                )
        raise ToolError(
            f"No enrolled person matches {query!r}. Enrolled: "
            + (", ".join(p["display_name"] for p in people) or "nobody")
        )

    def rows(self, start_date=None, end_date=None, person=None, activity=None):
        if activity is not None and activity not in insights.ACTIVITIES:
            raise ToolError(f"Unknown activity {activity!r}")
        first, last = parse_day(start_date), parse_day(end_date)
        start, end = insights.day_range(first, last)
        person_id, unknown = self.person(person)
        # Local calendar days, as asked about; the stored UTC instants invite misreading.
        last = last or datetime.now().date()
        period = dict(first_day=(first or last).isoformat(), last_day=last.isoformat())
        return period, self.store.intervals(start, end, person_id, activity, unknown)

    def list_people(self):
        return {"people": [p["display_name"] for p in self.store.people()]}

    def get_summary(self, **filters):
        period, rows = self.rows(**filters)
        return {"period": period, **insights.summary(rows, self.names())}

    def get_people_breakdown(self, start_date=None, end_date=None, activity=None):
        period, rows = self.rows(start_date, end_date, activity=activity)
        people = insights.per_person(rows, self.names())
        # Spelled out, so "most frequent" is never mistaken for "most time".
        for person in people:
            activities = person["activities"]
            person["most_frequent_activity"] = max(activities, key=lambda a: activities[a]["count"])
            person["most_time_activity"] = max(
                activities, key=lambda a: activities[a]["duration_seconds"]
            )
        return {"period": period, "people": people}

    def get_timeline(self, limit=50, **filters):
        period, rows = self.rows(**filters)
        limit = max(1, min(int(limit), 200))
        return {
            "period": period,
            "total": len(rows),
            "occurrences": insights.timeline(rows, self.names(), limit=limit),
        }

    def get_hourly(self, **filters):
        period, rows = self.rows(**filters)
        return {"period": period, "hours": [h for h in insights.hourly(rows) if h["total"]]}

    def get_live_status(self):
        return insights.live(list(self.sessions.values()))


def parse_day(value):
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ToolError(f"Dates must be YYYY-MM-DD, not {value!r}") from None


def system_prompt():
    now = datetime.now().astimezone()
    return SYSTEM_PROMPT.format(
        activities=", ".join(insights.ACTIVITIES),
        today=now.date().isoformat(),
        weekday=now.strftime("%A"),
        now=now.strftime("%H:%M %Z"),
    )


async def answer(client, model, messages, tools: InsightTools, max_rounds=5):
    """Reply to a conversation, looking insights up through tool calls as needed."""
    conversation = [{"role": "system", "content": system_prompt()}, *messages]
    used = []
    for round_ in range(max_rounds + 1):
        last = round_ == max_rounds
        response = await client.chat.completions.create(
            model=model,
            messages=conversation,
            tools=TOOLS,
            # Out of rounds: answer with what has been looked up so far.
            tool_choice="none" if last else "auto",
            temperature=0.2,
        )
        message = response.choices[0].message
        if not message.tool_calls or last:
            return dict(reply=(message.content or "").strip(), tool_calls_used=used)
        conversation.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in message.tool_calls
                ],
            }
        )
        for call in message.tool_calls:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = None
            if isinstance(arguments, dict):
                result = await asyncio.to_thread(tools.call, call.function.name, arguments)
            else:
                result = {"error": "Tool arguments must be a JSON object"}
            used.append(call.function.name)
            conversation.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, default=str),
                }
            )
