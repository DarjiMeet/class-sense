export interface ActivityEvent {
  event_id: string;
  person_id: string | null;
  person_name: string;
  identity_status: string;
  camera_id: string;
  camera_session_id: string;
  track_id: number;
  activity: string;
  display_text: string;
  detected_at: string;
  source: string;
  demo: boolean;
  /** PoseC3D notifications: the label and its model score. */
  action_label?: string | null;
  model_score?: number | null;
  /** The pose model and object detector running when the alert fired. */
  models?: { pose: string | null; objects: string | null };
  /** A person's verdict on this alert, for comparing model accuracy. */
  review?: Review | null;
}
export interface Review {
  verdict: "correct" | "wrong";
  /** What actually happened when wrong: an activity, "none" or "other". */
  true_activity: string | null;
  note: string;
  reviewed_at: string;
}
/** Accuracy of reviewed alerts for one deciding model. */
export interface ReviewSummaryRow {
  model: string;
  reviewed: number;
  correct: number;
  accuracy: number | null;
  activities: {
    activity: string;
    reviewed: number;
    correct: number;
    accuracy: number | null;
  }[];
  corrections: { detected: string; actual: string; count: number }[];
}
export interface RecordingStatus {
  file: string;
  seconds: number;
  /** Frames the recording skipped to keep up; tracking is never slowed. */
  dropped: number;
  encoder: string;
  error: string | null;
}
/** A saved session recording on the server. */
export interface RecordingInfo {
  name: string;
  size_bytes: number;
  created_at: string;
  duration_seconds: number | null;
  encoder: string | null;
}
export interface ModelKind {
  current: string;
  /** False when this model kind is switched off in .env. */
  loaded: boolean;
  runtime: string | null;
  options: { name: string; tensorrt: boolean }[];
}
export interface ModelChoices {
  pose: ModelKind;
  objects: ModelKind;
  tensorrt_enabled: boolean;
}
export interface Person {
  id: string;
  display_name: string;
  reference_count: number;
  created_at: string;
}
export interface ModelState {
  state: "ready" | "disabled" | "unavailable";
  detail: string;
}
export interface Metrics {
  processed: number;
  received: number;
  dropped: number;
  invalid: number;
  tracked: number;
  recognized: number;
  processed_fps: number;
  ingress_fps: number;
  processing_ms: number | null;
  error: string | null;
  stale: boolean;
  /** PoseC3D clapping score per track (the only PoseC3D action used). */
  experimental_actions?: ActionPrediction[];
  experimental_error?: string | null;
  /** Why nothing is being classified right now, e.g. too little of the body visible. */
  experimental_status?: string | null;
  /** The session recording in progress, if any. */
  recording?: RecordingStatus | null;
}
export interface ActionPrediction {
  track_id: number;
  person_name: string | null;
  /** Just the clapping score. */
  labels: { label: string; score: number }[];
  /** PoseC3D's most likely NTU60 label; clapping notifies only when it is top. */
  top_label?: string;
  age_seconds: number;
}
export interface FaceBox {
  /** x1, y1, x2, y2 in unmirrored frame pixels. */
  bbox: [number, number, number, number];
  score: number;
  track_id: number | null;
  person_name: string | null;
}
export interface PoseBox {
  track_id: number;
  bbox: [number, number, number, number];
  /** COCO17 order; each point is [x, y, score] in unmirrored frame pixels. */
  keypoints: [number, number, number][];
  /** Raw hand-raise rule result; null means an arm was not visible enough to judge. */
  raised: boolean | null;
  /** Posture check that rejected a wrist above its shoulder. */
  rejected:
    | "forearm_not_upright"
    | "hand_at_head"
    | "palm_not_visible"
    | "waving"
    | null;
  phase: "inactive" | "pending" | "active" | "cooldown";
  person_name: string | null;
  /** How the name was established: a verified face, or learned body appearance. */
  identity_source?: "face" | "body" | null;
  /** Body similarity to the named person's learned appearance, or to the best candidate. */
  body_score?: number | null;
  head: HeadState | null;
  /** Rule-based pointing state (arm out, index finger extended); null when off. */
  pointing?: "inactive" | "pending" | "active" | "cooldown" | null;
  /** A phone rule being confirmed or held for this person. */
  walking?: "inactive" | "pending" | "active" | "cooldown" | null;
  head_shake?: "inactive" | "pending" | "active" | "cooldown" | null;
  /** MediaPipe hand landmarks (21 frame-pixel points) from the latest hand search. */
  hands?: { points: [number, number][]; pointing: boolean }[];
  /** A sit-down or stand-up move being confirmed or just made. */
  posture?: {
    activity: "sitting_down" | "standing_up";
    phase: "pending" | "active";
  } | null;
  phone?: {
    activity: "phone_use";
    phase: "pending" | "active";
  } | null;
}
export interface HeadState {
  /** Raw head-down check; null means the shoulders or head were not visible enough. */
  down: boolean | null;
  variant: "head_down" | "head_in_hands" | null;
  phase: "inactive" | "pending" | "active" | "cooldown";
  /** Head-top drop and forward tilt versus this person's upright baseline, in shoulder widths. */
  drop: number | null;
  tilt: number | null;
  /** Still collecting the upright baseline for this track. */
  learning: boolean;
}
export interface Detections {
  type: "stream.detections";
  seq: number;
  width: number;
  height: number;
  faces: FaceBox[];
  people: PoseBox[];
  /** Detected objects (phones), unmirrored frame pixels. */
  objects?: {
    label: string;
    bbox: [number, number, number, number];
    score: number;
  }[];
}
export interface SystemStatus {
  device: string;
  models: Record<string, ModelState>;
  target_fps: number;
  hardware: {
    cuda_available: boolean;
    gpu?: string;
    vram_bytes?: number;
    torch?: string;
  };
  sessions: (Metrics & { session_id: string })[];
  face_threshold_calibrated: boolean;
}
export interface AlertConfig {
  hand_raised_enabled: boolean;
  unknown_alerts: boolean;
  confirm_seconds: number;
  release_seconds: number;
  cooldown_seconds: number;
  head_down_enabled: boolean;
  head_down_seconds: number;
  /** Clapping, recognized by PoseC3D: the only PoseC3D action used. */
  clapping_enabled: boolean;
  action_min_score: number;
  action_confirmations: number;
  pointing_enabled: boolean;
  pointing_seconds: number;
  phone_use_enabled: boolean;
  phone_seconds: number;
  walking_enabled: boolean;
  walking_seconds: number;
  head_shake_enabled: boolean;
  head_shake_seconds: number;
  sitting_down_enabled: boolean;
  standing_up_enabled: boolean;
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`/api/v1${path}`, {
    ...init,
    credentials: "include",
    headers:
      init.body instanceof FormData
        ? init.headers
        : { "Content-Type": "application/json", ...init.headers },
  });
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : `Request failed (${response.status})`,
    );
  }
  return response.json() as Promise<T>;
}
export function wsUrl(path: string) {
  return `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}${path}`;
}
export function mergeEvents(
  current: ActivityEvent[],
  incoming: ActivityEvent[],
) {
  return [
    ...new Map(
      [...current, ...incoming].map((event) => [event.event_id, event]),
    ).values(),
  ]
    .sort((a, b) => b.detected_at.localeCompare(a.detected_at))
    .slice(0, 500);
}

/** Who is in view and what each person is doing right now (people.live). */
export interface LivePerson {
  track_id: number;
  person_id: string | null;
  /** Null until the person is recognized. */
  person_name: string | null;
  activities: { activity: string; since: string }[];
}
export interface LiveSnapshot {
  type: "people.live";
  session_id: string | null;
  camera_id: string | null;
  at: string | null;
  people: LivePerson[];
}
export interface InsightPeriod {
  start: string;
  end: string;
}
export interface ActivityInsight {
  activity: string;
  count: number;
  duration_seconds: number;
  average_seconds: number;
  people: number;
}
export interface InsightSummary {
  period: InsightPeriod;
  total_activities: number;
  total_duration_seconds: number;
  people_seen: number;
  unknown_activities: number;
  ongoing: number;
  most_frequent_activity: string | null;
  most_active_person: {
    person_id: string;
    person_name: string;
    count: number;
  } | null;
  activities: ActivityInsight[];
}
/** One person's activities; person_id is null for everyone not recognized. */
export interface PersonInsight {
  person_id: string | null;
  person_name: string;
  total_count: number;
  total_duration_seconds: number;
  first_seen: string;
  last_seen: string;
  activities: Record<string, { count: number; duration_seconds: number }>;
}
export interface TimelineInterval {
  id: string;
  person_id: string | null;
  person_name: string;
  activity: string;
  started_at: string;
  ended_at: string | null;
  duration_seconds: number;
  ongoing: boolean;
  end_reason: string | null;
}
export interface HourInsight {
  hour: number;
  total: number;
  activities: Record<string, number>;
}
export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}
export interface ChatReply {
  reply: string;
  tool_calls_used: string[];
}
export interface InsightFilters {
  start: string;
  end: string;
  /** A person's ID, "unknown" for unrecognized people, or empty for everyone. */
  personId: string;
}
export function insightQuery(filters: InsightFilters, extra = {}) {
  const params = new URLSearchParams({
    start: filters.start,
    end: filters.end,
    ...extra,
  });
  if (filters.personId) params.set("person_id", filters.personId);
  return `?${params}`;
}
