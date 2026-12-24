# API and frame protocol

OpenAPI: `/docs`. `/health` is public. Other REST routes require an HttpOnly local cookie or `Authorization: Bearer <DEV_API_TOKEN>` if configured. POST `/api/v1/auth/local` issues a cookie only in development, from a loopback client, with an explicitly configured Origin. Frontend calls use the Vite same-origin proxy. API docs require an authorized cookie or token to execute protected requests. REST request bodies are capped at 41 MB before multipart parsing; chunked REST uploads are rejected (411). Each photo additionally has an 8 MB validation limit.

| Route | Behavior |
| --- | --- |
| GET `/api/v1/system/status` | Device, hardware, model load status, active session metrics |
| GET / POST `/api/v1/people` | Public enrollment metadata / multipart `name`, `consent`, `images` |
| POST `/api/v1/people/{id}/images` | Add reference photos: multipart `consent`, `images` (1–5 per upload, 20 per person; 409 if enrolled under another face model) |
| PUT / DELETE `/api/v1/events/{id}/review` | Mark an alert `correct` or `wrong` (with `true_activity`: an activity, `none` or `other`, and an optional `note`) / clear it |
| GET `/api/v1/reviews/summary` | Review accuracy per deciding model and per activity, with the most common corrections |
| POST / DELETE `/api/v1/cameras/sessions/{id}/recording` | Start / stop recording a live session (every received frame with the overlay and an alerts panel, MP4 via ffmpeg) |
| GET `/api/v1/recordings`, GET / DELETE `/api/v1/recordings/{name}` | Saved recordings / download (video/mp4) or delete one |
| GET / PUT `/api/v1/models` | Pose model and object detector: in use, runtime, choices (TensorRT engine or not) / switch either at runtime |
| PATCH / DELETE `/api/v1/people/{id}` | Rename / delete enrollment and associated history |
| GET / DELETE `/api/v1/events` | Latest events (`limit` 1–500, optional `camera_id`) / purge |
| GET / PUT `/api/v1/alerts/config` | Read / validate and persist hand-raise policy |
| POST `/api/v1/cameras/sessions` | `{camera_id, fps, mode: "live" or "demo"}` → session UUID |
| DELETE `/api/v1/cameras/sessions/{id}` | Stop worker and sockets, discard buffers |
| POST `/api/v1/cameras/sessions/{id}/demo` | Explicit demo-only persisted notification |
| GET `/api/v1/insights/summary` | Totals for a period: activity counts, durations and averages, people seen, unknown-person activities, most frequent activity and most active person |
| GET `/api/v1/insights/people` | One row per person (unknown people together): count and duration for each activity, first and last seen |
| GET `/api/v1/insights/timeline` | Activity intervals with start, end and duration (`limit` 1–2000, the latest) |
| GET `/api/v1/insights/hourly` | Activities started in each local hour of the day |
| GET `/api/v1/insights/live` | The latest `people.live` snapshot, with no people when no camera is streaming |
| GET `/api/v1/chat/status` | Whether the insights assistant is enabled, and its Groq model |
| POST `/api/v1/chat` | `{messages: [{role: "user" or "assistant", content}]}` ending with the user's question → `{reply, tool_calls_used}`. Returns 503 while disabled, 429 when Groq rate-limits and 502 for other Groq errors |
| WS `/ws/frames?session_id=...` | Session-bound binary JPEG ingress |
| WS `/ws/events?session_id=...` | Event/status stream, heartbeat every 10 seconds |

WebSockets require the local cookie and allowed Origin. There are no long-lived secrets in query strings. One producer per session; one camera per process. A disconnected frame socket invalidates its session. Sessions idle for 60 seconds expire.

First frame-channel message:

```json
{"type":"stream.init","width":640,"height":360,"encoding":"jpeg","rotation":0,"mirrored":true}
```

After `{"type":"stream.ready","fps":8}`, send **raw JPEG bytes with no header**. `mirrored` describes the preview only. The server assigns UTC receive timestamps and monotonically increasing sequence IDs; input camera timestamps are not transmitted in this version. Encoded frames must be ≤1 MB, dimensions 16–1280, and match the init declaration. Invalid decoded frames increment `invalid` and set a readable status error; oversized packets close with 1009. The documented Uvicorn command caps WebSocket message size before application processing.

`activity.started` payloads include event UUID, nullable person UUID, display name, identity status, camera/session IDs, ephemeral track ID, activity, display text, source, UTC detected/occurred times, severity, `model_score: null` for rules, and an explicit demo boolean. Occurred time is the server-estimated start of sustained pose evidence. It is not a measured physical gesture timestamp.

Status messages report actual received/processed/dropped/invalid counts, average ingress and processed FPS since session start, latest processing milliseconds, queue depth, current visible/recognized counts, and errors. Averages include idle time; processing milliseconds exclude browser/network delay. When no model is loaded, processed means validated transport frames, not ML inference. Stale visible-person counters clear after 2.5 seconds.

Insights filters: `start` and `end` are ISO-8601 date-times, defaulting to today from local midnight. Times without a zone are local. `person_id` takes a person's UUID, or `unknown` for unrecognized people. `activity` takes an activity name. An interval belongs to the period in which it started. Intervals still in progress count up to now and have `ended_at: null`. `end_reason` is one of the following:
- `released`: the rule let go.
- `lost`: the person left the view.
- `session_end`: monitoring stopped.
- `instant`: a PoseC3D clap.
- `interrupted`: the backend restarted mid-activity, so the duration is unknown.
- `unknown`: the alert was saved before durations were recorded. These intervals are created from event history at startup, with no duration.

While a camera streams, the events socket also carries `people.live` messages: `{type, session_id, camera_id, at, people: [{track_id, person_id, person_name, activities: [{activity, since}]}]}`. One is sent whenever someone's confirmed activities change, and at least once a second. Only enabled rules appear, and `since` is the activity's estimated start time in UTC.

On event-socket reconnection, GET recent events and deduplicate by `event_id`. Slow subscriber queues retain the newest 100 messages; REST history restores activity events after reconnect. UI acknowledgment is local to this browser; UI Clear dismisses current sidebar entries, while DELETE events removes database records.
