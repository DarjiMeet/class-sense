import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowDownToLine,
  ArrowLeft,
  ArrowRight,
  Bell,
  BellRing,
  Camera,
  ChartColumn,
  Check,
  CheckCheck,
  Circle,
  ClipboardCheck,
  ChevronDown,
  CircleHelp,
  Cpu,
  Database,
  Ellipsis,
  Fingerprint,
  Hand,
  History,
  LayoutDashboard,
  LoaderCircle,
  Monitor,
  EyeOff,
  PersonStanding,
  Plus,
  Search,
  Radio,
  RefreshCw,
  ScanFace,
  Settings2,
  ShieldCheck,
  SlidersHorizontal,
  Square,
  Trash2,
  TriangleAlert,
  Users,
  Video,
  WifiOff,
  X,
} from "lucide-react";
import {
  api,
  mergeEvents,
  type ActivityEvent,
  type AlertConfig,
  type Detections,
  type HeadState,
  type Metrics,
  type ModelChoices,
  type Person,
  type PoseBox,
  type RecordingInfo,
  type Review,
  type ReviewSummaryRow,
  type SystemStatus,
} from "./api";
import { InsightsPage } from "./insights/InsightsPage";
import { ACTIVITIES, Stat } from "./shared";
import {
  SESSION_REPLACED_MESSAGE,
  cameraError,
  useMonitor,
  useWebcam,
} from "./hooks";

type Page =
  | "dashboard"
  | "insights"
  | "people"
  | "history"
  | "review"
  | "alerts"
  | "settings";
const dateLabel = (date: string) =>
  new Date(date).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
const initialConfig: AlertConfig = {
  hand_raised_enabled: true,
  unknown_alerts: true,
  confirm_seconds: 1,
  release_seconds: 0.6,
  cooldown_seconds: 3,
  head_down_enabled: true,
  head_down_seconds: 8,
  clapping_enabled: true,
  action_min_score: 0.6,
  action_confirmations: 2,
  pointing_enabled: true,
  pointing_seconds: 1,
  phone_use_enabled: true,
  phone_seconds: 2,
  walking_enabled: true,
  walking_seconds: 2,
  head_shake_enabled: true,
  head_shake_seconds: 0.5,
  sitting_down_enabled: true,
  standing_up_enabled: true,
};
const activityOf = (event: ActivityEvent) =>
  ACTIVITIES[event.activity] ?? { label: event.activity, Icon: Activity };

function CameraVideo({ stream }: { stream: MediaStream | null }) {
  const ref = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    if (ref.current) {
      ref.current.srcObject = stream;
      if (stream) void ref.current.play().catch(() => {});
    }
  }, [stream]);
  return (
    <video
      ref={ref}
      autoPlay
      muted
      playsInline
      className={stream ? "camera-video" : "camera-video hidden"}
      aria-label="Live local webcam preview"
    />
  );
}

// Same evidence bar the hand-raise rule applies to shoulders and wrists.
const MIN_KEYPOINT_SCORE = 0.5;
const SKELETON: [number, number][] = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];
const RULE_JOINTS = new Set([5, 6, 9, 10]);
// MediaPipe hand landmarks: 0 wrist, then thumb, index, middle, ring, pinky (4 each).
const HAND_BONES: [number, number][] = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [13, 17],
  [17, 18],
  [18, 19],
  [19, 20],
  [0, 17],
];
const POSE_STATUS = {
  active: "Hand raised",
  pending: "Raising…",
  cooldown: "Cooling down",
  down: "Hands down",
  hidden: "Arms not visible",
  forearm_not_upright: "Arm not raised upright · ignored",
  hand_at_head: "Hand at head · ignored",
  palm_not_visible: "Palm not fully visible · ignored",
  waving: "Waving, not a raise · ignored",
} as const;

function poseStatus(person: PoseBox): keyof typeof POSE_STATUS {
  if (person.phase !== "inactive") return person.phase;
  // A wrist above the shoulder that failed a posture check, e.g. fixing hair.
  if (person.rejected) return person.rejected;
  return person.raised === null ? "hidden" : "down";
}

function headStatus(head: HeadState): [string, string] {
  if (head.phase === "active")
    return [
      "active",
      head.variant === "head_in_hands" ? "Head in hands" : "Head down",
    ];
  if (head.phase === "pending") return ["pending", "Head dropping…"];
  if (head.phase === "cooldown") return ["cooldown", "Head up again"];
  return head.down === null
    ? ["hidden", "Head not visible"]
    : ["up", "Head up"];
}

function headMeasures(head: HeadState) {
  if (head.learning) return "learning posture";
  const value = (v: number | null) => (v === null ? "–" : v.toFixed(2));
  return `drop ${value(head.drop)} · tilt ${value(head.tilt)}`;
}

/** " · Label" while a rule holds, " · Label…" while it is being confirmed. */
function phaseSuffix(phase: PoseBox["walking"], label: string) {
  if (phase === "active") return ` · ${label}`;
  return phase === "pending" ? ` · ${label}…` : "";
}

function personLabel(person: PoseBox, showName = true) {
  const phone = person.phone
    ? ` · Using phone${person.phone.phase === "pending" ? "…" : ""}`
    : "";
  const posture = person.posture
    ? ` · ${person.posture.activity === "sitting_down" ? "Sitting down" : "Standing up"}${person.posture.phase === "pending" ? "…" : ""}`
    : "";
  const actions =
    phaseSuffix(person.head_shake, "Shaking head") +
    phaseSuffix(person.walking, "Walking") +
    posture +
    phaseSuffix(person.pointing, "Pointing") +
    phone;
  if (!person.person_name || !showName)
    return `Person ${person.track_id}${actions}`;
  // Names carried by body appearance alone are marked, since faces are the stronger proof.
  return person.identity_source === "body"
    ? `${person.person_name} (body)${actions}`
    : `${person.person_name}${actions}`;
}

function bodyMeasure(person: PoseBox) {
  return person.body_score == null
    ? ""
    : ` · body ${person.body_score.toFixed(2)}`;
}

/** MediaPipe's hand landmarks; a hand read as pointing is highlighted. */
function HandSkeleton({
  points,
  pointing,
  width,
  stroke,
}: {
  points: [number, number][];
  pointing: boolean;
  width: number;
  stroke: number;
}) {
  // Frames are sent unmirrored; the preview is mirrored with CSS.
  const mx = (x: number) => width - x;
  return (
    <g className={pointing ? "hand pointing" : "hand"}>
      {HAND_BONES.map(([a, b]) => (
        <line
          key={`${a}-${b}`}
          x1={mx(points[a][0])}
          y1={points[a][1]}
          x2={mx(points[b][0])}
          y2={points[b][1]}
          strokeWidth={stroke * 0.6}
        />
      ))}
      {points.map(([x, y], i) => (
        <circle
          key={i}
          className={i === 8 ? "index-tip" : undefined}
          cx={mx(x)}
          cy={y}
          r={stroke * (i === 8 ? 1.6 : 1)}
        />
      ))}
    </g>
  );
}

function PoseSkeleton({
  person,
  width,
  height,
  stroke,
  font,
  lines,
  names,
  labels,
}: {
  person: PoseBox;
  width: number;
  height: number;
  stroke: number;
  font: number;
  /** Draw the skeleton; without it only the labels show. */
  lines: boolean;
  /** Show recognized names; without them people are "Person N". */
  names: boolean;
  /** Draw the status and head-status text. */
  labels: boolean;
}) {
  const points = person.keypoints;
  const visible = (i: number) => points[i]?.[2] >= MIN_KEYPOINT_SCORE;
  // Frames are sent unmirrored; the preview is mirrored with CSS.
  const mx = (x: number) => width - x;
  const status = poseStatus(person);
  const [x1, y1, x2, y2] = person.bbox;
  // Mirrors hand_raised(): a wrist must rise this far above its shoulder.
  const margin =
    (person.phase === "active" ? 0.01 : 0.06) * Math.max(1, y2 - y1);
  const reach = (x2 - x1) * 0.14;
  return (
    <g className={`pose pose-${status}`}>
      {lines &&
        [5, 6]
          .filter(visible)
          .map((shoulder) => (
            <line
              key={`threshold-${shoulder}`}
              className="pose-threshold"
              x1={mx(points[shoulder][0]) - reach}
              x2={mx(points[shoulder][0]) + reach}
              y1={points[shoulder][1] - margin}
              y2={points[shoulder][1] - margin}
              strokeWidth={stroke * 0.8}
              strokeDasharray={`${stroke * 3} ${stroke * 2}`}
            />
          ))}
      {lines &&
        SKELETON.filter(([a, b]) => visible(a) && visible(b)).map(([a, b]) => (
          <line
            key={`${a}-${b}`}
            x1={mx(points[a][0])}
            y1={points[a][1]}
            x2={mx(points[b][0])}
            y2={points[b][1]}
            strokeWidth={stroke}
          />
        ))}
      {lines &&
        points.map(([x, y], i) =>
          visible(i) ? (
            <circle
              key={i}
              className={RULE_JOINTS.has(i) ? "rule-joint" : undefined}
              cx={mx(x)}
              cy={y}
              r={stroke * (RULE_JOINTS.has(i) ? 2.6 : 1.6)}
            />
          ) : null,
        )}
      {labels && (
        <text
          x={mx(x2) + font * 0.4}
          y={Math.min(y2, height) - font * 0.6}
          fontSize={font}
          strokeWidth={font / 4}
        >
          {`${personLabel(person, names)} · ${POSE_STATUS[status]}`}
        </text>
      )}
      {labels && person.head && (
        <text
          className={`head-status head-${headStatus(person.head)[0]}`}
          x={mx(x2) + font * 0.4}
          y={Math.min(y2, height) - font * 1.9}
          fontSize={font * 0.85}
          strokeWidth={font / 4}
        >
          {`${headStatus(person.head)[1]} · ${headMeasures(person.head)}${bodyMeasure(person)}`}
        </text>
      )}
    </g>
  );
}

/** A preference kept in this browser, on by default; storage may be unavailable
 * (private mode, blocked), in which case the toggle still applies to this page. */
function useStoredToggle(key: string): [boolean, () => void] {
  const [on, setOn] = useState(() => {
    try {
      return localStorage.getItem(key) !== "false";
    } catch {
      return true;
    }
  });
  const toggle = useCallback(() => {
    setOn((current) => {
      try {
        localStorage.setItem(key, String(!current));
      } catch {
        // Not remembered across reloads.
      }
      return !current;
    });
  }, [key]);
  return [on, toggle];
}

function OverlayToggle({
  Icon,
  label,
  hint,
  on,
  onToggle,
}: {
  Icon: typeof Hand;
  label: string;
  /** What the toggle shows on the video, for its tooltip. */
  hint: string;
  on: boolean;
  onToggle: () => void;
}) {
  return (
    <button
      type="button"
      className="button secondary overlay-toggle"
      aria-pressed={on}
      title={`${on ? "Hide" : "Show"} ${hint}`}
      onClick={onToggle}
    >
      <Icon size={15} />
      {label}
    </button>
  );
}

export function DetectionOverlay({
  detections,
  showFaces = true,
  showPose = true,
}: {
  detections: Detections | null;
  /** Face boxes and names; without them people are labelled "Person N". */
  showFaces?: boolean;
  /** Body skeletons and hand landmarks. With faces and pose both off, no text is drawn
   * either; phone boxes always show. */
  showPose?: boolean;
}) {
  const labels = showFaces || showPose;
  if (!detections || !(detections.faces.length || detections.people.length))
    return null;
  const { width, height } = detections;
  const stroke = Math.max(1.5, width / 320);
  const font = Math.max(10, width / 42);
  // viewBox + "meet" tracks the video's object-fit: contain letterboxing.
  return (
    <svg
      className="detection-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="xMidYMid meet"
      aria-hidden="true"
    >
      {detections.people.map((person) => (
        <PoseSkeleton
          key={`pose-${person.track_id}`}
          person={person}
          width={width}
          height={height}
          stroke={stroke}
          font={font}
          lines={showPose}
          names={showFaces}
          labels={labels}
        />
      ))}
      {showPose &&
        detections.people.flatMap((person) =>
          (person.hands ?? []).map((hand, index) => (
            <HandSkeleton
              key={`hand-${person.track_id}-${index}`}
              points={hand.points}
              pointing={hand.pointing}
              width={width}
              stroke={stroke}
            />
          )),
        )}
      {(detections.objects ?? []).map((item, index) => {
        const [x1, y1, x2, y2] = item.bbox;
        return (
          <g key={`object-${index}`} className="object-box">
            <rect
              x={width - x2}
              y={y1}
              width={x2 - x1}
              height={y2 - y1}
              rx={stroke * 2}
              strokeWidth={stroke}
            />
            {labels && (
              <text
                x={width - x2}
                y={y1 - font * 0.3}
                fontSize={font * 0.8}
                strokeWidth={font / 4}
              >
                {`${item.label} ${Math.round(item.score * 100)}%`}
              </text>
            )}
          </g>
        );
      })}
      {(showFaces ? detections.faces : []).map((face, index) => {
        const [x1, y1, x2, y2] = face.bbox;
        // Frames are sent unmirrored; the preview is mirrored with CSS.
        const x = width - x2;
        const labelY = y1 - font * 0.45 >= font ? y1 - font * 0.45 : y2 + font;
        return (
          <g
            key={face.track_id ?? `face-${index}`}
            className={face.person_name ? "face-box known" : "face-box"}
          >
            <rect
              x={x}
              y={y1}
              width={x2 - x1}
              height={y2 - y1}
              rx={stroke * 2}
              strokeWidth={stroke}
            />
            <text x={x} y={labelY} fontSize={font} strokeWidth={font / 4}>
              {face.person_name ?? "Unknown"}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export default function App() {
  const [page, setPage] = useState<Page>("dashboard");
  const [online, setOnline] = useState(false);
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [people, setPeople] = useState<Person[]>([]);
  const [events, setEvents] = useState<ActivityEvent[]>([]);
  const [config, setConfig] = useState(initialConfig);
  const [wanted, setWanted] = useState(false);
  const [mode, setMode] = useState<"live" | "demo">("live");
  const [device, setDevice] = useState("");
  const [notice, setNotice] = useState("");
  const [enrolling, setEnrolling] = useState(false);
  const [addingPhotos, setAddingPhotos] = useState<Person | null>(null);
  const [showFaces, toggleFaces] = useStoredToggle("poselytics-show-faces");
  const [showPose, togglePose] = useStoredToggle("poselytics-show-pose");
  const [recordingFile, setRecordingFile] = useState<string | null>(null);
  const [recordBusy, setRecordBusy] = useState(false);
  const [recordingsVersion, setRecordingsVersion] = useState(0);
  const [filter, setFilter] = useState("all");
  const [clearedAt, setClearedAt] = useState("");
  const [acknowledged, setAcknowledged] = useState<Set<string>>(() => {
    try {
      return new Set(
        JSON.parse(
          localStorage.getItem("poselytics-acknowledged") || "[]",
        ) as string[],
      );
    } catch {
      return new Set();
    }
  });
  const camera = useWebcam();
  const onEvent = useCallback(
    (event: ActivityEvent) =>
      setEvents((current) => mergeEvents(current, [event])),
    [],
  );
  const reconcile = useCallback(() => {
    void api<ActivityEvent[]>("/events?limit=500")
      .then(setEvents)
      .catch(() => {});
  }, []);
  const cameraStop = camera.stop;
  const onReplaced = useCallback(() => {
    // Release this tab's webcam; the other tab or device now holds the session.
    setWanted(false);
    cameraStop();
    setNotice(SESSION_REPLACED_MESSAGE);
  }, [cameraStop]);
  const monitor = useMonitor(
    wanted,
    mode,
    camera.stream,
    onEvent,
    reconcile,
    onReplaced,
  );
  useEffect(() => {
    let mounted = true;
    const load = async () => {
      try {
        await api("/auth/local", { method: "POST" });
        const [nextStatus, nextPeople, nextEvents, nextConfig] =
          await Promise.all([
            api<SystemStatus>("/system/status"),
            api<Person[]>("/people"),
            api<ActivityEvent[]>("/events?limit=500"),
            api<AlertConfig>("/alerts/config"),
          ]);
        if (mounted) {
          setOnline(true);
          setStatus(nextStatus);
          setPeople(nextPeople);
          setEvents((current) => mergeEvents(current, nextEvents));
          setConfig(nextConfig);
        }
      } catch {
        if (mounted) setOnline(false);
      }
    };
    void load();
    const timer = setInterval(() => {
      void api<SystemStatus>("/system/status")
        .then((next) => {
          if (mounted) {
            setStatus(next);
            setOnline(true);
          }
        })
        .catch(() => {
          if (mounted) {
            setOnline(false);
            void load();
          }
        });
    }, 3000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);
  useEffect(() => {
    if (wanted && mode === "live" && !camera.stream && !camera.waiting)
      setWanted(false);
  }, [wanted, mode, camera.stream, camera.waiting]);
  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(""), 6000);
    return () => clearTimeout(timer);
  }, [notice]);
  const stop = () => {
    setWanted(false);
    camera.stop();
  };
  const start = async () => {
    setMode("live");
    if (await camera.start(device)) setWanted(true);
  };
  const demo = () => {
    stop();
    setMode("demo");
    setWanted(true);
  };
  const metrics =
    status?.sessions.find((s) => s.session_id === monitor.sessionId) ??
    monitor.metrics;
  const visibleEvents = events.filter(
    (e) =>
      e.detected_at > clearedAt &&
      (filter === "all" || (filter === "demo" ? e.demo : !e.demo)),
  );
  const alerts = visibleEvents.filter(
    (e) => !acknowledged.has(e.event_id),
  ).length;
  const acknowledge = (id: string) => {
    setAcknowledged((current) => {
      const next = new Set(current);
      next.add(id);
      localStorage.setItem(
        "poselytics-acknowledged",
        JSON.stringify([...next].slice(-1000)),
      );
      return next;
    });
  };
  const download = () => {
    const blob = new Blob([JSON.stringify(events, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "poselytics-events.json";
    link.click();
    URL.revokeObjectURL(url);
  };
  const refreshPeople = async () => {
    setPeople(await api<Person[]>("/people"));
    reconcile();
  };
  const saveSettings = async () => {
    try {
      setConfig(
        await api<AlertConfig>("/alerts/config", {
          method: "PUT",
          body: JSON.stringify(config),
        }),
      );
      setNotice("Notification settings saved.");
    } catch (err) {
      setNotice(String(err));
    }
  };
  const nav = (next: Page) => setPage(next);
  const recording = recordingFile ? (monitor.metrics?.recording ?? null) : null;
  const toggleRecording = async () => {
    if (!monitor.sessionId) return;
    const path = `/cameras/sessions/${monitor.sessionId}/recording`;
    setRecordBusy(true);
    try {
      if (recordingFile) {
        const saved = await api<{ duration_seconds: number }>(path, {
          method: "DELETE",
        });
        setRecordingFile(null);
        setRecordingsVersion((n) => n + 1);
        setNotice(
          `Recording saved (${clock(saved.duration_seconds)}). Download it from Event history → Recordings.`,
        );
      } else {
        const started = await api<{ file: string }>(path, { method: "POST" });
        setRecordingFile(started.file);
      }
    } catch (err) {
      setNotice(err instanceof Error ? err.message : String(err));
    } finally {
      setRecordBusy(false);
    }
  };
  useEffect(() => {
    // Stopping monitoring finishes the recording on the server.
    if (!wanted && recordingFile) {
      setRecordingFile(null);
      setRecordingsVersion((n) => n + 1);
      setNotice(
        "Recording saved. Download it from Event history → Recordings.",
      );
    }
  }, [wanted, recordingFile]);

  return (
    <div className="app-shell">
      <aside className="navigation">
        <a
          href="#dashboard"
          className="brand"
          onClick={(e) => {
            e.preventDefault();
            nav("dashboard");
          }}
        >
          <span className="brand-icon">
            <Activity size={24} />
          </span>
          poselytics<span className="brand-dot">.</span>
        </a>
        <div className="workspace">
          <span className="workspace-avatar">
            <Monitor size={19} />
          </span>
          <span>
            <strong>Local workspace</strong>
            <small>Personal environment</small>
          </span>
          <ChevronDown size={14} />
        </div>
        <span className="nav-label">WORKSPACE</span>
        <nav aria-label="Main navigation">
          {(
            [
              { id: "dashboard", label: "Overview", icon: LayoutDashboard },
              { id: "insights", label: "Insights", icon: ChartColumn },
              { id: "people", label: "People", icon: Users },
              { id: "history", label: "Event history", icon: History },
              { id: "review", label: "Review results", icon: ClipboardCheck },
              { id: "alerts", label: "Notifications", icon: BellRing },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              className={`nav-item ${page === item.id ? "selected" : ""}`}
              onClick={() => nav(item.id)}
              aria-current={page === item.id ? "page" : undefined}
            >
              <item.icon size={18} />
              <span>{item.label}</span>
              {item.id === "people" && (
                <span className="nav-count">{people.length}</span>
              )}
            </button>
          ))}
          <button
            className={`nav-item ${page === "settings" ? "selected" : ""}`}
            onClick={() => nav("settings")}
            aria-current={page === "settings" ? "page" : undefined}
          >
            <Settings2 size={18} />
            Settings
          </button>
        </nav>
        <div className="sidebar-bottom">
          <div className="privacy-card">
            <ShieldCheck size={21} />
            <strong>Your space. Your data.</strong>
            <p>
              Frames stay on your local server. Video is saved only when you
              press Record.
            </p>
            <button onClick={() => nav("settings")}>
              Privacy & controls <ArrowRight size={13} />
            </button>
          </div>
          <div className="environment">
            <span className={`dot ${online ? "green" : "gray"}`} />
            <span>Local server</span>
            <small>{online ? "Connected" : "Offline"}</small>
          </div>
        </div>
      </aside>

      <div className="main-shell">
        <header className="topbar">
          <div>
            <span className="breadcrumb">Workspace</span>
            <span className="crumb-divider">/</span>
            <strong>
              {
                {
                  dashboard: "Overview",
                  insights: "Insights",
                  people: "People",
                  history: "Event history",
                  review: "Review results",
                  alerts: "Notifications",
                  settings: "Settings",
                }[page]
              }
            </strong>
          </div>
          <div className="topbar-right">
            <span className="private-pill">
              <ShieldCheck size={13} />
              Local & private
            </span>
            <button
              className="icon-button"
              aria-label="View event history"
              onClick={() => nav("history")}
            >
              <Bell size={18} />
              {alerts > 0 && <span className="notification-dot" />}
            </button>
            <span className="user-avatar">LW</span>
          </div>
        </header>
        <main>
          <div className="page-heading">
            <div>
              <div className="eyebrow">YOUR SPACE, IN VIEW</div>
              <h1>
                {
                  {
                    dashboard: "Activity overview",
                    insights: "Activity insights",
                    people: "Your people",
                    history: "Event history",
                    review: "Review results",
                    alerts: "What notifies you",
                    settings: "Workspace settings",
                  }[page]
                }
              </h1>
              <p>
                {
                  {
                    dashboard:
                      "A live view of the people and activity in your space.",
                    insights:
                      "Who did which activity, how often and for how long — live and over time.",
                    people:
                      "Recognize the volunteers who have given permission to enroll.",
                    history:
                      "A record of observed activity, with demo events clearly marked.",
                    review:
                      "Mark each result right or wrong to compare accuracy between models.",
                    alerts:
                      "Choose which observations create notifications. Everything else stays on the live view.",
                    settings:
                      "Check your local inference environment and model status.",
                  }[page]
                }
              </p>
            </div>
            <div className="heading-actions">
              {page === "dashboard" && (
                <button
                  className="button secondary"
                  onClick={() => nav("people")}
                >
                  <Users size={16} />
                  Manage people
                </button>
              )}
              {page === "people" && (
                <button
                  className="button primary"
                  onClick={() => setEnrolling(true)}
                >
                  <Plus size={16} />
                  Enroll a person
                </button>
              )}
              {page === "history" && (
                <button className="button secondary" onClick={download}>
                  <ArrowDownToLine size={16} />
                  Export events
                </button>
              )}
            </div>
          </div>
          {!online && (
            <div className="banner warning">
              <WifiOff size={16} />
              <span>
                Local server unavailable. Start the backend to connect. Your
                webcam preview stays local.
              </span>
            </div>
          )}
          {camera.error && (
            <div role="alert" className="banner warning">
              <Camera size={16} />
              {camera.error}
            </div>
          )}
          {monitor.error && wanted && (
            <div role="alert" className="banner warning">
              <WifiOff size={16} />
              {monitor.error}
            </div>
          )}

          {page === "dashboard" && (
            <>
              <div className="stats-grid">
                <Stat
                  icon={Users}
                  label="People in view"
                  value={
                    wanted &&
                    mode === "live" &&
                    status?.models.pose?.state === "ready"
                      ? String(metrics?.tracked ?? 0)
                      : "—"
                  }
                  detail={
                    wanted
                      ? "Current camera session"
                      : "Start a monitoring session"
                  }
                />
                <Stat
                  icon={Fingerprint}
                  label="Recognized people"
                  value={
                    wanted &&
                    mode === "live" &&
                    status?.models.face?.state === "ready"
                      ? String(metrics?.recognized ?? 0)
                      : "—"
                  }
                  detail={`${people.length} ${people.length === 1 ? "person" : "people"} enrolled`}
                />
                <Stat
                  icon={BellRing}
                  label="Session alerts"
                  value={String(
                    events.filter(
                      (e) => e.camera_session_id === monitor.sessionId,
                    ).length,
                  )}
                  detail={
                    mode === "demo" && wanted
                      ? "Demo events only"
                      : "Confirmed activity transitions"
                  }
                />
                <Stat
                  icon={Cpu}
                  label="Processing device"
                  value={
                    status
                      ? status.device.startsWith("cuda")
                        ? "GPU"
                        : "CPU"
                      : "—"
                  }
                  detail={status?.hardware.gpu ?? "Automatic device selection"}
                />
              </div>
              <div className="monitor-grid">
                <section className="panel camera-panel">
                  <div className="panel-heading">
                    <div className="panel-title">
                      <Video size={17} />
                      <h2>Live camera</h2>
                      <span className="subtle-label">WEBCAM 01</span>
                    </div>
                    <span
                      className={`status-pill ${wanted && camera.stream ? "good" : ""}`}
                    >
                      <span
                        className={`dot ${wanted && camera.stream ? "green" : "gray"}`}
                      />
                      {camera.stream
                        ? "Camera on"
                        : wanted && mode === "demo"
                          ? "Demo mode"
                          : "Standby"}
                    </span>
                  </div>
                  <div
                    className={`camera-stage ${camera.stream ? "is-live" : ""}`}
                  >
                    <CameraVideo stream={camera.stream} />
                    {!camera.stream && (
                      <div className="camera-placeholder">
                        <div className="camera-orbit">
                          <div className="camera-symbol">
                            <Camera size={31} strokeWidth={1.4} />
                          </div>
                        </div>
                        <h3>
                          {wanted && mode === "demo"
                            ? "Demo session is active"
                            : "A little awareness. In real time."}
                        </h3>
                        <p>
                          {wanted && mode === "demo"
                            ? "Send a sample event to test your notification flow."
                            : "Start your camera to see what’s happening in your space."}
                        </p>
                        {!wanted && (
                          <button
                            className="button camera-start"
                            onClick={() => void start()}
                            disabled={camera.waiting}
                          >
                            <Video size={16} />
                            {camera.waiting
                              ? "Waiting for permission…"
                              : "Enable camera"}
                          </button>
                        )}
                        <span className="stage-privacy">
                          <ShieldCheck size={12} />
                          {wanted && mode === "demo"
                            ? "Demo events do not represent real observations"
                            : "Your preview stays in this browser"}
                        </span>
                      </div>
                    )}
                    {camera.stream && (
                      <>
                        <DetectionOverlay
                          detections={monitor.detections}
                          showFaces={showFaces}
                          showPose={showPose}
                        />
                        <span className="live-badge">
                          <span className="dot red" />
                          LIVE PREVIEW
                        </span>
                        {recordingFile && (
                          <span className="rec-badge" role="status">
                            <span className="dot red" />
                            REC {clock(recording?.seconds ?? 0)}
                          </span>
                        )}
                        <span className="preview-tag">
                          <ShieldCheck size={12} />
                          Local preview
                        </span>
                      </>
                    )}
                  </div>
                  <div className="camera-toolbar">
                    <label className="camera-select">
                      <Camera size={15} />
                      <select
                        aria-label="Camera device"
                        value={device}
                        disabled={wanted || camera.waiting}
                        onChange={(e) => setDevice(e.target.value)}
                      >
                        <option value="">Default camera</option>
                        {camera.devices.map((d, i) => (
                          <option key={d.deviceId || i} value={d.deviceId}>
                            {d.label || `Camera ${i + 1}`}
                          </option>
                        ))}
                      </select>
                    </label>
                    <div className="camera-actions">
                      <OverlayToggle
                        Icon={ScanFace}
                        label="Faces"
                        hint="face boxes and names"
                        on={showFaces}
                        onToggle={toggleFaces}
                      />
                      <OverlayToggle
                        Icon={PersonStanding}
                        label="Pose"
                        hint="body pose and hand lines"
                        on={showPose}
                        onToggle={togglePose}
                      />
                      {wanted && mode === "live" && (
                        <button
                          className={`button ${recordingFile ? "stop" : "secondary"} record-button`}
                          aria-pressed={Boolean(recordingFile)}
                          disabled={recordBusy || !monitor.sessionId}
                          title="Save a video of this session, with the tracking overlay and alerts drawn in. Recording never slows tracking."
                          onClick={() => void toggleRecording()}
                        >
                          {recordingFile ? (
                            <>
                              <Square size={12} fill="currentColor" />
                              Stop recording · {clock(recording?.seconds ?? 0)}
                            </>
                          ) : (
                            <>
                              <Circle
                                size={12}
                                fill="currentColor"
                                className="rec-dot"
                              />
                              Record
                            </>
                          )}
                        </button>
                      )}
                      {wanted ? (
                        <button className="button stop" onClick={stop}>
                          <Square size={13} fill="currentColor" />
                          Stop monitoring
                        </button>
                      ) : (
                        <button
                          className="button primary"
                          disabled={camera.waiting}
                          onClick={() => void start()}
                        >
                          {camera.waiting ? (
                            <LoaderCircle size={15} className="spin" />
                          ) : (
                            <Radio size={15} />
                          )}
                          Start monitoring
                        </button>
                      )}
                    </div>
                  </div>
                  <div className="stream-footer">
                    <span>
                      <span
                        className={`dot ${monitor.connection === "connected" ? "green" : "gray"}`}
                      />
                      {monitor.connection === "connected"
                        ? "Stream connected"
                        : monitor.connection === "offline"
                          ? "Stream inactive"
                          : "Reconnecting…"}
                    </span>
                    <span>
                      {metrics && wanted
                        ? `${metrics.processed_fps.toFixed(1)} processed FPS`
                        : "— FPS"}
                      <i />{" "}
                      {metrics?.processing_ms != null && wanted
                        ? `${metrics.processing_ms.toFixed(0)} ms / frame`
                        : "Awaiting frames"}
                    </span>
                  </div>
                </section>
                <section className="panel alerts-panel">
                  <div className="panel-heading">
                    <div className="panel-title">
                      <Bell size={16} />
                      <h2>Notifications</h2>
                      <span className="count-pill">{alerts}</span>
                    </div>
                    <button
                      className="text-button"
                      onClick={() => setClearedAt(new Date().toISOString())}
                      disabled={!visibleEvents.length}
                      title="Dismiss current notifications; keep event history"
                    >
                      Clear
                    </button>
                  </div>
                  <div className="alert-filters">
                    <span className="listening">
                      <span className={`dot ${wanted ? "green" : "gray"}`} />
                      {wanted ? "Listening for activity" : "Ready when you are"}
                    </span>
                    <select
                      value={filter}
                      onChange={(e) => setFilter(e.target.value)}
                      aria-label="Filter notifications"
                    >
                      <option value="all">All alerts</option>
                      <option value="live">Live only</option>
                      <option value="demo">Demo only</option>
                    </select>
                  </div>
                  <div
                    className="notification-list"
                    aria-live="polite"
                    aria-relevant="additions"
                  >
                    {visibleEvents.length ? (
                      visibleEvents
                        .slice(0, 25)
                        .map((event) => (
                          <EventItem
                            key={event.event_id}
                            event={event}
                            acknowledged={acknowledged.has(event.event_id)}
                            onAcknowledge={() => acknowledge(event.event_id)}
                          />
                        ))
                    ) : (
                      <div className="empty-notifications">
                        <span className="empty-bell">
                          <Bell size={26} strokeWidth={1.4} />
                        </span>
                        <h3>All quiet for now</h3>
                        <p>
                          Activity notifications will appear here when
                          monitoring begins.
                        </p>
                        <span className="small-tag">
                          <CheckCheck size={12} />
                          One alert per activity transition
                        </span>
                      </div>
                    )}
                  </div>
                  <button className="all-events" onClick={() => nav("history")}>
                    View event history <ArrowRight size={14} />
                  </button>
                </section>
              </div>
              <div className="below-grid">
                <section className="panel detection-panel">
                  <div className="panel-heading">
                    <div className="panel-title">
                      <Activity size={17} />
                      <h2>Detection status</h2>
                    </div>
                    <button
                      className="text-button"
                      onClick={() => nav("settings")}
                    >
                      Configure <ArrowRight size={12} />
                    </button>
                  </div>
                  <div className="detection-items">
                    {[
                      { name: "Pose & tracking", key: "pose", icon: Users },
                      {
                        name: "Face recognition",
                        key: "face",
                        icon: Fingerprint,
                      },
                      { name: "Body re-ID", key: "reid", icon: PersonStanding },
                      { name: "PoseC3D", key: "posec3d", icon: Activity },
                    ].map((item) => (
                      <div className="detection-item" key={item.key}>
                        <item.icon size={20} />
                        <span>
                          <strong>{item.name}</strong>
                          <small>
                            {status?.models[item.key]?.state === "ready"
                              ? "Model loaded"
                              : status?.models[item.key]?.state ===
                                  "unavailable"
                                ? "Setup required"
                                : "Not enabled"}
                          </small>
                        </span>
                        <span
                          className={`dot ${status?.models[item.key]?.state === "ready" ? "green" : "gray"}`}
                        />
                      </div>
                    ))}
                  </div>
                  {status?.models.posec3d?.state === "ready" && (
                    <ActionPredictions metrics={metrics} live={wanted} />
                  )}
                </section>
                <section className="demo-card">
                  <span className="demo-icon">
                    <CircleHelp size={20} />
                  </span>
                  <div>
                    <h3>Try the notification flow</h3>
                    <p>A labeled demo, without using your camera.</p>
                  </div>
                  <button
                    className="button secondary"
                    disabled={!online}
                    onClick={
                      wanted && mode === "demo"
                        ? () => {
                            if (monitor.sessionId)
                              void api(
                                `/cameras/sessions/${monitor.sessionId}/demo`,
                                { method: "POST" },
                              ).catch((err) => setNotice(String(err)));
                          }
                        : demo
                    }
                  >
                    {wanted && mode === "demo" ? "Send demo event" : "Try demo"}
                    <ArrowRight size={14} />
                  </button>
                </section>
              </div>
              <div className="dashboard-footnote">
                <ShieldCheck size={13} />
                <span>
                  Consent-based recognition. Uncertain identities stay unknown.
                  No raw video is stored.
                </span>
                <span className="footnote-right">
                  <span className="dot green" />
                  Built for local monitoring
                </span>
              </div>
            </>
          )}

          {page === "people" && (
            <>
              <section className="panel people-panel">
                <div className="panel-heading">
                  <div className="panel-title">
                    <Users size={17} />
                    <h2>Enrolled volunteers</h2>
                    <span className="count-pill">{people.length}</span>
                  </div>
                  <span className="subtle-label">PRIVATE ENROLLMENTS</span>
                </div>
                {people.length ? (
                  <div className="people-grid">
                    {people.map((person) => (
                      <PersonCard
                        key={person.id}
                        person={person}
                        onUpdate={refreshPeople}
                        onError={setNotice}
                        onAddPhotos={() => setAddingPhotos(person)}
                      />
                    ))}
                  </div>
                ) : (
                  <div className="large-empty">
                    <span className="empty-bell">
                      <Users size={30} />
                    </span>
                    <h3>A familiar face starts here</h3>
                    <p>
                      Enroll a consenting volunteer with one to five clear
                      photos. Reference images are discarded after processing.
                    </p>
                    <button
                      className="button primary"
                      onClick={() => setEnrolling(true)}
                    >
                      <Plus size={15} />
                      Enroll your first person
                    </button>
                  </div>
                )}
              </section>
              <div className="banner">
                <ShieldCheck size={17} />
                <span>
                  Embeddings are encrypted on your local server. Deleting a
                  person removes their enrollment and associated event history.
                </span>
              </div>
            </>
          )}

          {page === "insights" && (
            <InsightsPage
              people={people}
              live={monitor.live}
              monitoring={wanted && mode === "live"}
              latestEvent={events[0]?.event_id}
            />
          )}

          {page === "history" && (
            <section className="panel history-panel">
              <div className="panel-heading">
                <div className="panel-title">
                  <History size={17} />
                  <h2>Recent events</h2>
                  <span className="count-pill">{events.length}</span>
                </div>
                <div className="history-actions">
                  <button className="text-button" onClick={reconcile}>
                    <RefreshCw size={13} />
                    Refresh
                  </button>
                  <button
                    className="text-button danger"
                    disabled={!events.length}
                    onClick={async () => {
                      if (
                        !window.confirm(
                          "Permanently delete all event history from the local database?",
                        )
                      )
                        return;
                      try {
                        await api("/events", { method: "DELETE" });
                        setEvents([]);
                      } catch (err) {
                        setNotice(String(err));
                      }
                    }}
                  >
                    <Trash2 size={13} />
                    Delete history
                  </button>
                </div>
              </div>
              {events.length ? (
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Person</th>
                        <th>Activity</th>
                        <th>Time</th>
                        <th>Camera</th>
                        <th>Source</th>
                      </tr>
                    </thead>
                    <tbody>
                      {events.map((event) => (
                        <tr key={event.event_id}>
                          <td>
                            <span className="table-person">
                              <span className="person-initial">
                                {event.person_name[0]}
                              </span>
                              {event.person_name}
                            </span>
                          </td>
                          <td>
                            <ActivityLabel event={event} />
                          </td>
                          <td>
                            <time dateTime={event.detected_at}>
                              {new Date(event.detected_at).toLocaleDateString()}{" "}
                              · {dateLabel(event.detected_at)}
                            </time>
                          </td>
                          <td>{event.camera_id}</td>
                          <td>
                            <span
                              className={`source-tag ${event.demo ? "demo" : ""}`}
                            >
                              {event.demo
                                ? "Demo"
                                : event.source === "posec3d"
                                  ? "PoseC3D"
                                  : "Pose rule"}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="large-empty">
                  <History size={32} />
                  <h3>Your timeline starts here</h3>
                  <p>
                    Start monitoring or send a demo notification to create your
                    first event.
                  </p>
                  <button
                    className="button secondary"
                    onClick={() => nav("dashboard")}
                  >
                    <ArrowLeft size={14} />
                    Back to overview
                  </button>
                </div>
              )}
              <div className="table-footer">
                Showing the most recent {events.length} events · 30-day default
                retention
              </div>
            </section>
          )}

          {page === "history" && (
            <RecordingsPanel refresh={recordingsVersion} onError={setNotice} />
          )}

          {page === "review" && (
            <ReviewPage
              events={events}
              onReviewed={(id, review) =>
                setEvents((current) =>
                  current.map((event) =>
                    event.event_id === id ? { ...event, review } : event,
                  ),
                )
              }
              onError={setNotice}
            />
          )}

          {page === "alerts" && (
            <NotificationRules
              config={config}
              setConfig={setConfig}
              onSave={() => void saveSettings()}
              online={online}
            />
          )}

          {page === "settings" && (
            <div className="settings-grid">
              <section className="panel">
                <div className="panel-heading">
                  <div className="panel-title">
                    <Bell size={17} />
                    <h2>Notifications</h2>
                  </div>
                </div>
                <div className="settings-body">
                  <p className="settings-note">
                    Choose which pose rules and actions notify you, and their
                    timing, on the Notifications page.
                  </p>
                  <button
                    className="button secondary"
                    onClick={() => nav("alerts")}
                  >
                    <BellRing size={15} />
                    Open notification settings
                  </button>
                </div>
              </section>
              <section className="panel">
                <div className="panel-heading">
                  <div className="panel-title">
                    <Cpu size={17} />
                    <h2>Inference environment</h2>
                  </div>
                </div>
                <div className="settings-body">
                  <div className="device-detail">
                    <span className="device-icon">
                      <Cpu size={23} />
                    </span>
                    <div>
                      <strong>
                        {status?.device.startsWith("cuda")
                          ? status.hardware.gpu || "CUDA GPU"
                          : "CPU processing"}
                      </strong>
                      <p>Automatically uses CUDA when available.</p>
                    </div>
                    <span className="source-tag">AUTO</span>
                  </div>
                  {Object.entries(status?.models ?? {})
                    .filter(([name]) => name !== "device_error")
                    .map(([name, model]) => (
                      <div className="model-detail" key={name}>
                        <span>
                          <strong>
                            {{
                              pose: "YOLO Pose + ByteTrack",
                              face: "Face detection + AuraFace",
                              hand: "MediaPipe hands (palm check)",
                              reid: "YOLO26n-ReID",
                              posec3d: "PoseC3D (experimental)",
                            }[name] ?? name}
                          </strong>
                          <span
                            className={`source-tag ${model.state === "ready" ? "ready" : ""}`}
                          >
                            {model.state}
                          </span>
                        </span>
                        <p>{model.detail}</p>
                      </div>
                    ))}
                  <a
                    className="text-button"
                    href="http://127.0.0.1:8000/docs"
                    target="_blank"
                    rel="noreferrer"
                  >
                    Open local API documentation <ArrowRight size={13} />
                  </a>
                </div>
              </section>
              <ModelPicker online={online} onNotice={setNotice} />
              <section className="panel privacy-settings">
                <div className="panel-heading">
                  <div className="panel-title">
                    <ShieldCheck size={17} />
                    <h2>Privacy by default</h2>
                  </div>
                </div>
                <div className="privacy-columns">
                  <div>
                    <Database size={21} />
                    <h3>Stored locally</h3>
                    <p>
                      Encrypted face embeddings and event metadata stay on this
                      machine. Reference photos are discarded.
                    </p>
                  </div>
                  <div>
                    <Camera size={21} />
                    <h3>Recording only on request</h3>
                    <p>
                      Frames are processed in memory and discarded. Press Record
                      to save a session video on this server; delete it any time
                      from Event history.
                    </p>
                  </div>
                  <div>
                    <Users size={21} />
                    <h3>Permission first</h3>
                    <p>
                      Enroll only consenting volunteers. An uncertain face match
                      is shown as Unknown person.
                    </p>
                  </div>
                </div>
              </section>
            </div>
          )}
        </main>
      </div>
      {notice && (
        <div role="status" className="toast">
          <span>{notice}</span>
          <button
            className="icon-button"
            onClick={() => setNotice("")}
            aria-label="Dismiss message"
          >
            <X size={16} />
          </button>
        </div>
      )}
      {enrolling && (
        <EnrollmentDialog
          available={status?.models.face?.state === "ready"}
          cameraStream={camera.stream}
          onClose={() => setEnrolling(false)}
          onSuccess={async () => {
            setEnrolling(false);
            await refreshPeople();
            setNotice("Person enrolled. Reference photos discarded.");
          }}
        />
      )}
      {addingPhotos && (
        <EnrollmentDialog
          person={addingPhotos}
          available={status?.models.face?.state === "ready"}
          cameraStream={camera.stream}
          onClose={() => setAddingPhotos(null)}
          onSuccess={async () => {
            setAddingPhotos(null);
            await refreshPeople();
            setNotice("Photos added. Reference photos discarded.");
          }}
        />
      )}
    </div>
  );
}

export function ActionPredictions({
  metrics,
  live,
}: {
  metrics: Metrics | null | undefined;
  live: boolean;
}) {
  const predictions = metrics?.experimental_actions ?? [];
  return (
    <div className="action-predictions">
      <h3>Clapping · PoseC3D, experimental</h3>
      {metrics?.experimental_error && (
        <p className="action-error">{metrics.experimental_error}</p>
      )}
      {predictions.length ? (
        <ul>
          {predictions.map((prediction) => (
            <li key={prediction.track_id}>
              <strong>
                {prediction.person_name ?? `Person ${prediction.track_id}`}
              </strong>
              <span>
                {prediction.labels.map((item) => (
                  <span key={item.label}>
                    {item.label} {Math.round(item.score * 100)}%
                  </span>
                ))}
                {prediction.top_label !== "clapping" && (
                  <span className="runner-up">not clapping</span>
                )}
              </span>
            </li>
          ))}
        </ul>
      ) : (
        <p className={metrics?.experimental_status ? "action-status" : ""}>
          {!live
            ? "Start monitoring to see clapping scores."
            : (metrics?.experimental_status ??
              "Keep a person in view for about 4 seconds. One person is classified every few seconds.")}
        </p>
      )}
      <small>
        PoseC3D's clapping score is a model guess; it notifies only when
        clapping is its top guess, confident and repeated.
      </small>
    </div>
  );
}

function ActivityLabel({ event }: { event: ActivityEvent }) {
  const { label, Icon } = activityOf(event);
  return (
    <>
      <Icon size={14} /> {label}
    </>
  );
}
/** m:ss for a duration in seconds. */
const clock = (seconds: number) =>
  `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;

/** Saved session recordings: download or delete. */
export function RecordingsPanel({
  refresh,
  onError,
}: {
  refresh: number;
  onError: (message: string) => void;
}) {
  const [items, setItems] = useState<RecordingInfo[]>([]);
  const load = useCallback(
    () =>
      api<RecordingInfo[]>("/recordings")
        .then(setItems)
        .catch(() => {}),
    [],
  );
  useEffect(() => {
    void load();
  }, [load, refresh]);
  const remove = async (name: string) => {
    if (!window.confirm(`Delete the recording ${name}?`)) return;
    try {
      await api(`/recordings/${encodeURIComponent(name)}`, {
        method: "DELETE",
      });
      await load();
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    }
  };
  return (
    <section className="panel history-panel recordings-panel">
      <div className="panel-heading">
        <div className="panel-title">
          <Video size={17} />
          <h2>Recordings</h2>
          <span className="count-pill">{items.length}</span>
        </div>
        <span className="subtle-label">SAVED ON THIS SERVER</span>
      </div>
      {items.length ? (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Recording</th>
                <th>Saved</th>
                <th>Length</th>
                <th>Size</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <tr key={item.name}>
                  <td>{item.name}</td>
                  <td>
                    <time dateTime={item.created_at}>
                      {new Date(item.created_at).toLocaleString()}
                    </time>
                  </td>
                  <td>
                    {item.duration_seconds === null
                      ? "–"
                      : clock(item.duration_seconds)}
                  </td>
                  <td>{(item.size_bytes / 1_000_000).toFixed(1)} MB</td>
                  <td className="review-actions">
                    <a
                      className="text-button"
                      href={`/api/v1/recordings/${encodeURIComponent(item.name)}`}
                      download={item.name}
                    >
                      <ArrowDownToLine size={13} /> Download
                    </a>
                    <button
                      className="text-button danger"
                      aria-label={`Delete ${item.name}`}
                      onClick={() => void remove(item.name)}
                    >
                      <Trash2 size={13} /> Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="settings-note review-empty">
          Press Record on the live camera to save a video of the session, with
          the tracking overlay and alerts drawn in.
        </p>
      )}
    </section>
  );
}

const MODEL_KINDS = [
  {
    kind: "pose",
    title: "Pose model",
    hint: "Keypoints behind every pose rule. Larger models find more distant people but take longer per frame.",
  },
  {
    kind: "objects",
    title: "Object detector",
    hint: "Finds phones for the phone-use rule.",
  },
] as const;

/** Switch the YOLO pose model and object detector without restarting the backend. */
export function ModelPicker({
  online,
  onNotice,
}: {
  online: boolean;
  onNotice: (message: string) => void;
}) {
  const [choices, setChoices] = useState<ModelChoices | null>(null);
  const [draft, setDraft] = useState({ pose: "", objects: "" });
  const [busy, setBusy] = useState(false);
  const show = (next: ModelChoices) => {
    setChoices(next);
    setDraft({ pose: next.pose.current, objects: next.objects.current });
  };
  useEffect(() => {
    if (online)
      void api<ModelChoices>("/models")
        .then(show)
        .catch(() => {});
  }, [online]);
  if (!choices) return null;
  const changed = MODEL_KINDS.filter(
    ({ kind }) => draft[kind] !== choices[kind].current,
  );
  const apply = async () => {
    setBusy(true);
    try {
      const body = Object.fromEntries(
        changed.map(({ kind }) => [kind, draft[kind]]),
      );
      show(
        await api<ModelChoices>("/models", {
          method: "PUT",
          body: JSON.stringify(body),
        }),
      );
      onNotice("Models switched. Tracking restarted with the new model.");
    } catch (err) {
      onNotice(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };
  const runtime = (option: { tensorrt: boolean }) =>
    option.tensorrt && choices.tensorrt_enabled ? "TensorRT" : "PyTorch";
  return (
    <section className="panel model-picker">
      <div className="panel-heading">
        <div className="panel-title">
          <SlidersHorizontal size={17} />
          <h2>Detection models</h2>
        </div>
      </div>
      <div className="settings-body">
        {MODEL_KINDS.map(({ kind, title, hint }) => (
          <label className="field-label" key={kind}>
            {title}
            <select
              value={draft[kind]}
              disabled={!choices[kind].loaded || busy}
              onChange={(e) => setDraft({ ...draft, [kind]: e.target.value })}
            >
              {choices[kind].options.map((option) => (
                <option key={option.name} value={option.name}>
                  {option.name} · {runtime(option)}
                </option>
              ))}
            </select>
            <small>
              {choices[kind].loaded
                ? `In use: ${choices[kind].current} (${choices[kind].runtime}). ${hint}`
                : "Switched off in .env."}
            </small>
          </label>
        ))}
        <p className="settings-note">
          TensorRT options run as FP16 engines, about two to three times faster.
          Build an engine for a new model with{" "}
          <code>backend/scripts/build_tensorrt.py</code>. Each alert records the
          models that produced it, so Review results compares them.
        </p>
        <button
          className="button primary"
          disabled={!changed.length || busy}
          onClick={() => void apply()}
        >
          {busy ? (
            <LoaderCircle size={15} className="spin" />
          ) : (
            <Check size={15} />
          )}
          {busy ? "Loading model…" : "Use these models"}
        </button>
      </div>
    </section>
  );
}

/** What actually happened, for a wrong result: any activity, nothing, or other. */
const TRUE_RESULTS = [
  { value: "none", label: "Nothing — false alarm" },
  ...Object.entries(ACTIVITIES)
    .filter(([key]) => !["action", "phone_call", "waving"].includes(key))
    .map(([value, { label }]) => ({ value, label })),
  { value: "other", label: "Something else" },
];
const trueResultLabel = (value: string | null) =>
  TRUE_RESULTS.find((item) => item.value === value)?.label ?? value ?? "";

/** The model that decided an alert, as the review summary groups it. */
function decidingModel(event: ActivityEvent) {
  if (event.source === "posec3d") return "PoseC3D";
  const name =
    event.activity === "phone_use" ? event.models?.objects : event.models?.pose;
  return name ?? "not recorded";
}

function ReviewRow({
  event,
  onReviewed,
  onError,
}: {
  event: ActivityEvent;
  onReviewed: (id: string, review: Review | null) => void;
  onError: (message: string) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [truth, setTruth] = useState(event.review?.true_activity ?? "none");
  const [note, setNote] = useState(event.review?.note ?? "");
  const [busy, setBusy] = useState(false);
  const save = async (verdict: "correct" | "wrong") => {
    setBusy(true);
    try {
      const review = await api<Review>(`/events/${event.event_id}/review`, {
        method: "PUT",
        body: JSON.stringify({
          verdict,
          true_activity: verdict === "wrong" ? truth : null,
          note,
        }),
      });
      onReviewed(event.event_id, review);
      setEditing(false);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };
  const clear = async () => {
    try {
      await api(`/events/${event.event_id}/review`, { method: "DELETE" });
      onReviewed(event.event_id, null);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    }
  };
  const review = event.review;
  return (
    <>
      <tr className={review ? `reviewed ${review.verdict}` : undefined}>
        <td>{event.person_name}</td>
        <td>
          <ActivityLabel event={event} />
        </td>
        <td>
          <time dateTime={event.detected_at}>
            {new Date(event.detected_at).toLocaleDateString()} ·{" "}
            {dateLabel(event.detected_at)}
          </time>
        </td>
        <td>
          <span className="source-tag">{decidingModel(event)}</span>
        </td>
        <td>
          {review ? (
            <span className="review-verdict">
              {review.verdict === "correct" ? (
                <>
                  <Check size={13} /> Correct
                </>
              ) : (
                <>
                  <X size={13} /> Wrong · was{" "}
                  {trueResultLabel(review.true_activity)}
                </>
              )}
              {review.note && <small>{review.note}</small>}
            </span>
          ) : (
            <span className="review-verdict pending">Not reviewed</span>
          )}
        </td>
        <td className="review-actions">
          <button
            className="text-button"
            disabled={busy}
            aria-label={`Mark ${event.display_text} correct`}
            onClick={() => void save("correct")}
          >
            <Check size={13} /> Correct
          </button>
          <button
            className="text-button danger"
            disabled={busy}
            aria-label={`Mark ${event.display_text} wrong`}
            onClick={() => setEditing(!editing)}
          >
            <X size={13} /> Wrong
          </button>
          {review && (
            <button className="text-button" onClick={() => void clear()}>
              Clear
            </button>
          )}
        </td>
      </tr>
      {editing && (
        <tr className="review-edit">
          <td colSpan={6}>
            <label>
              What actually happened
              <select
                aria-label="What actually happened"
                value={truth}
                onChange={(e) => setTruth(e.target.value)}
              >
                {TRUE_RESULTS.map((item) => (
                  <option key={item.value} value={item.value}>
                    {item.label}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Note
              <input
                aria-label="Review note"
                maxLength={300}
                placeholder="Optional, e.g. scratching head"
                value={note}
                onChange={(e) => setNote(e.target.value)}
              />
            </label>
            <button
              className="button primary"
              disabled={busy}
              onClick={() => void save("wrong")}
            >
              Save as wrong
            </button>
          </td>
        </tr>
      )}
    </>
  );
}

/** Mark alerts right or wrong, and compare accuracy between models. */
export function ReviewPage({
  events,
  onReviewed,
  onError,
}: {
  events: ActivityEvent[];
  onReviewed: (id: string, review: Review | null) => void;
  onError: (message: string) => void;
}) {
  const [filter, setFilter] = useState<"todo" | "all" | "wrong">("todo");
  const [summary, setSummary] = useState<ReviewSummaryRow[]>([]);
  const results = events.filter((event) => !event.demo);
  // Reload the summary whenever a review changes.
  const reviewed = results.map((e) => e.review?.reviewed_at ?? "").join();
  useEffect(() => {
    void api<ReviewSummaryRow[]>("/reviews/summary")
      .then(setSummary)
      .catch(() => {});
  }, [reviewed]);
  const shown = results.filter((event) =>
    filter === "all"
      ? true
      : filter === "todo"
        ? !event.review
        : event.review?.verdict === "wrong",
  );
  const percent = (value: number | null) =>
    value === null ? "–" : `${Math.round(value * 100)}%`;
  return (
    <>
      <section className="panel review-summary">
        <div className="panel-heading">
          <div className="panel-title">
            <CheckCheck size={17} />
            <h2>Accuracy by model</h2>
          </div>
          <span className="subtle-label">FROM YOUR REVIEWS</span>
        </div>
        {summary.length ? (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Reviewed</th>
                  <th>Correct</th>
                  <th>Accuracy</th>
                  <th>By activity</th>
                  <th>Most common mistakes</th>
                </tr>
              </thead>
              <tbody>
                {summary.map((row) => (
                  <tr key={row.model}>
                    <td>
                      <strong>{row.model}</strong>
                    </td>
                    <td>{row.reviewed}</td>
                    <td>{row.correct}</td>
                    <td>
                      <strong>{percent(row.accuracy)}</strong>
                    </td>
                    <td>
                      {row.activities
                        .map(
                          (a) =>
                            `${ACTIVITIES[a.activity]?.label ?? a.activity} ${percent(a.accuracy)} (${a.correct}/${a.reviewed})`,
                        )
                        .join(" · ")}
                    </td>
                    <td>
                      {row.corrections
                        .slice(0, 3)
                        .map(
                          (c) =>
                            `${ACTIVITIES[c.detected]?.label ?? c.detected} → ${trueResultLabel(c.actual)} ×${c.count}`,
                        )
                        .join(" · ") || "–"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="settings-note review-empty">
            Mark a few results below as correct or wrong to see accuracy per
            model. Switch models on the Settings page to compare them.
          </p>
        )}
        <small className="review-footnote">
          Reviews cover alerts that fired, so this shows wrong alerts, not
          activities the system missed. Phone use counts for the object
          detector, clapping for PoseC3D, everything else for the pose model.
        </small>
      </section>
      <section className="panel history-panel">
        <div className="panel-heading">
          <div className="panel-title">
            <History size={17} />
            <h2>Results to review</h2>
            <span className="count-pill">{shown.length}</span>
          </div>
          <div className="segmented" role="tablist" aria-label="Show results">
            {(
              [
                ["todo", "Not reviewed"],
                ["wrong", "Marked wrong"],
                ["all", "All"],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                role="tab"
                aria-selected={filter === value}
                className={filter === value ? "selected" : ""}
                onClick={() => setFilter(value)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        {shown.length ? (
          <div className="table-scroll">
            <table className="review-table">
              <thead>
                <tr>
                  <th>Person</th>
                  <th>Result</th>
                  <th>Time</th>
                  <th>Decided by</th>
                  <th>Review</th>
                  <th>Mark</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((event) => (
                  <ReviewRow
                    key={event.event_id}
                    event={event}
                    onReviewed={onReviewed}
                    onError={onError}
                  />
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="settings-note review-empty">
            {filter === "todo"
              ? "Everything is reviewed. New alerts appear here as they happen."
              : "No results here yet."}
          </p>
        )}
      </section>
    </>
  );
}

function EventItem({
  event,
  acknowledged,
  onAcknowledge,
}: {
  event: ActivityEvent;
  acknowledged: boolean;
  onAcknowledge: () => void;
}) {
  const { label, Icon } = activityOf(event);
  return (
    <article className={`event-item ${acknowledged ? "acknowledged" : ""}`}>
      <span className="event-icon">
        <Icon size={18} />
      </span>
      <div className="event-content">
        <div className="event-meta">
          <span>{event.demo ? "DEMO EVENT" : label.toUpperCase()}</span>
          <time dateTime={event.detected_at}>
            {dateLabel(event.detected_at)}
          </time>
        </div>
        <p>{event.display_text}</p>
        <div className="event-bottom">
          <span>{event.camera_id}</span>
          <button
            aria-label={
              acknowledged
                ? "Acknowledged"
                : `Acknowledge ${event.display_text}`
            }
            disabled={acknowledged}
            onClick={onAcknowledge}
          >
            <Check size={12} />
            {acknowledged ? "Seen" : "Mark seen"}
          </button>
        </div>
      </div>
    </article>
  );
}
const CONFIRMATION_CHOICES = [1, 2, 3, 4, 5];

// Geometric pose rules: always available, on by default, independent of PoseC3D.
const POSE_RULES = [
  {
    key: "hand_raised_enabled",
    label: "Hand raised",
    hint: "Wrist held above the shoulder, forearm upright, away from the head; with the palm check on, an open palm fully in view.",
  },
  {
    key: "head_down_enabled",
    label: "Head down",
    hint: "Head dropped, tilted forward or resting in the hands, against the person's own upright posture.",
  },
  {
    key: "pointing_enabled",
    label: "Pointing",
    hint: "A hand with only the index finger extended and the other fingers curled, at any arm angle, including pointing at the camera. Not while using a phone. Needs the palm-check hand model; its hand points are drawn on the video.",
  },
  {
    key: "phone_use_enabled",
    label: "Using a phone",
    hint: "A detected phone with a finger touching it (with the palm-check hand model; otherwise held at the wrist), e.g. texting, scrolling or at the ear. A phone behind a raised hand never counts. Needs phone detection (PHONE_DETECTION_ENABLED).",
  },
  {
    key: "clapping_enabled",
    label: "Clapping",
    hint: 'Recognized by PoseC3D (NTU60 "clapping"), the only PoseC3D action used. Needs POSEC3D_ENABLED=true and about 4 seconds of the person in view, arms visible. Experimental: it may miss real clapping.',
  },
  {
    key: "walking_enabled",
    label: "Walking",
    hint: "Steady travel across or toward the camera, with alternating steps when the legs are visible. Needs the hips in view.",
  },
  {
    key: "head_shake_enabled",
    label: "Head shake",
    hint: "The face turning left and right at least twice while the body stays still. Needs the face in view and reasonably close.",
  },
  {
    key: "sitting_down_enabled",
    label: "Sitting down",
    hint: "Hips and shoulders dropping together by a good part of a torso length, without walking. Needs the hips in view.",
  },
  {
    key: "standing_up_enabled",
    label: "Standing up",
    hint: "Hips and shoulders rising together from a seated position, without walking. Needs the hips in view.",
  },
] as const;

function Chip({
  label,
  title,
  checked,
  onChange,
}: {
  label: string;
  title?: string;
  checked: boolean;
  onChange: () => void;
}) {
  return (
    <label className={`action-chip ${checked ? "selected" : ""}`} title={title}>
      <input type="checkbox" checked={checked} onChange={onChange} />
      {label}
    </label>
  );
}

export function NotificationRules({
  config,
  setConfig,
  onSave,
  online,
}: {
  config: AlertConfig;
  setConfig: (config: AlertConfig) => void;
  onSave: () => void;
  online: boolean;
}) {
  const [query, setQuery] = useState("");
  const matches = (label: string) =>
    label.toLowerCase().includes(query.trim().toLowerCase());
  const number = (key: keyof AlertConfig, value: string) =>
    setConfig({ ...config, [key]: Number(value) });
  const rules = POSE_RULES.filter((rule) => matches(rule.label));
  const count = POSE_RULES.filter((rule) => config[rule.key]).length;
  return (
    <>
      <div className="rules-grid">
        <section className="panel action-rules">
          <div className="panel-heading">
            <div className="panel-title">
              <BellRing size={17} />
              <h2>Notify me about</h2>
            </div>
            <span className="source-tag">{count} SELECTED</span>
          </div>
          <div className="settings-body">
            <div className="action-search">
              <Search size={14} />
              <input
                type="search"
                placeholder={`Search ${POSE_RULES.length} options`}
                aria-label="Search notification options"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </div>
            {rules.length > 0 && (
              <fieldset className="action-group">
                <legend>
                  Activities
                  <small className="neutral">
                    On by default. Built-in pose checks; clapping is recognized
                    by PoseC3D.
                  </small>
                </legend>
                <div className="action-chips">
                  {rules.map((rule) => (
                    <Chip
                      key={rule.key}
                      label={rule.label}
                      title={rule.hint}
                      checked={config[rule.key]}
                      onChange={() =>
                        setConfig({ ...config, [rule.key]: !config[rule.key] })
                      }
                    />
                  ))}
                </div>
              </fieldset>
            )}
            {!rules.length && query && (
              <p className="settings-note">Nothing matches “{query}”.</p>
            )}
          </div>
        </section>
        <section className="panel">
          <div className="panel-heading">
            <div className="panel-title">
              <SlidersHorizontal size={17} />
              <h2>Timing & safeguards</h2>
            </div>
          </div>
          <div className="settings-body">
            <Toggle
              label="Unknown people"
              description="Also notify when the person cannot be identified. Applies to every rule and action."
              checked={config.unknown_alerts}
              onChange={(v) => setConfig({ ...config, unknown_alerts: v })}
            />
            <div className="duration-fields">
              {(
                [
                  {
                    key: "confirm_seconds",
                    label: "Hand raised for",
                    min: 0.3,
                    max: 10,
                  },
                  {
                    key: "head_down_seconds",
                    label: "Head down for",
                    min: 2,
                    max: 120,
                  },
                  {
                    key: "pointing_seconds",
                    label: "Pointing for",
                    min: 0.3,
                    max: 10,
                  },
                  {
                    key: "phone_seconds",
                    label: "Phone held for",
                    min: 0.5,
                    max: 30,
                  },
                  {
                    key: "walking_seconds",
                    label: "Walking for",
                    min: 0.5,
                    max: 30,
                  },
                  {
                    key: "head_shake_seconds",
                    label: "Head shaking for",
                    min: 0.2,
                    max: 5,
                  },
                  {
                    key: "release_seconds",
                    label: "Hand-raise release",
                    min: 0.2,
                    max: 10,
                  },
                  {
                    key: "cooldown_seconds",
                    label: "Cooldown between alerts",
                    min: 0,
                    max: 60,
                  },
                ] as const
              ).map((field) => (
                <label key={field.key}>
                  {field.label}
                  <div>
                    <input
                      type="number"
                      step="0.1"
                      min={field.min}
                      max={field.max}
                      value={config[field.key]}
                      onChange={(e) => number(field.key, e.target.value)}
                    />
                    seconds
                  </div>
                </label>
              ))}
            </div>
            {config.clapping_enabled && (
              <div className="duration-fields action-safeguards">
                <p className="settings-note">
                  Clapping comes from PoseC3D, a model that guesses among 60
                  actions. It notifies only when clapping is its top guess,
                  confident, clearly ahead of the next guess, and repeated.
                </p>
                <label>
                  Minimum confidence
                  <div>
                    <input
                      type="range"
                      min={0.3}
                      max={0.95}
                      step={0.05}
                      value={config.action_min_score}
                      aria-label="Minimum confidence"
                      onChange={(e) =>
                        number("action_min_score", e.target.value)
                      }
                    />
                    {Math.round(config.action_min_score * 100)}%
                  </div>
                </label>
                <label>
                  Agreeing predictions in a row
                  <div>
                    <select
                      value={config.action_confirmations}
                      aria-label="Agreeing predictions in a row"
                      onChange={(e) =>
                        number("action_confirmations", e.target.value)
                      }
                    >
                      {CONFIRMATION_CHOICES.map((n) => (
                        <option key={n} value={n}>
                          {n}
                        </option>
                      ))}
                    </select>
                  </div>
                </label>
                <small>
                  People are classified in turn, so with several in view each
                  waits longer for its next prediction. More in a row means
                  fewer false alerts but slower ones.
                </small>
              </div>
            )}
          </div>
        </section>
      </div>
      <div className="rules-footer">
        <button className="button primary" disabled={!online} onClick={onSave}>
          <Check size={15} />
          Save notification settings
        </button>
      </div>
    </>
  );
}

function Toggle({
  label,
  description,
  checked,
  onChange,
}: {
  label: string;
  description: string;
  checked: boolean;
  onChange: (value: boolean) => void;
}) {
  return (
    <label className="toggle-row">
      <span>
        <strong>{label}</strong>
        <small>{description}</small>
      </span>
      <input
        type="checkbox"
        role="switch"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
    </label>
  );
}
function PersonCard({
  person,
  onUpdate,
  onError,
  onAddPhotos,
}: {
  person: Person;
  onUpdate: () => Promise<void>;
  onError: (s: string) => void;
  onAddPhotos: () => void;
}) {
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState(person.display_name);
  return (
    <div className="person-card">
      <div className="person-card-top">
        <span className="large-initial">
          {person.display_name.slice(0, 2).toUpperCase()}
        </span>
        <button
          className="icon-button danger"
          aria-label={`Delete ${person.display_name}`}
          onClick={async () => {
            if (
              !window.confirm(
                `Delete ${person.display_name}, all their embeddings, and their associated events?`,
              )
            )
              return;
            try {
              await api(`/people/${person.id}`, { method: "DELETE" });
              await onUpdate();
            } catch (err) {
              onError(String(err));
            }
          }}
        >
          <Trash2 size={16} />
        </button>
      </div>
      {editing ? (
        <form
          onSubmit={async (e) => {
            e.preventDefault();
            try {
              await api(`/people/${person.id}`, {
                method: "PATCH",
                body: JSON.stringify({ display_name: name }),
              });
              await onUpdate();
              setEditing(false);
            } catch (err) {
              onError(String(err));
            }
          }}
        >
          <input
            aria-label="New display name"
            maxLength={80}
            required
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
          <button className="text-button" type="submit">
            Save
          </button>
          <button
            className="text-button"
            type="button"
            onClick={() => setEditing(false)}
          >
            Cancel
          </button>
          <button
            className="button secondary add-photos"
            type="button"
            disabled={person.reference_count >= MAX_PERSON_REFERENCES}
            onClick={() => {
              setEditing(false);
              onAddPhotos();
            }}
          >
            <Camera size={15} />
            Add photos
          </button>
        </form>
      ) : (
        <h3>
          {person.display_name}
          <button
            className="icon-button"
            onClick={() => setEditing(true)}
            aria-label={`Edit ${person.display_name}`}
          >
            <Ellipsis size={17} />
          </button>
        </h3>
      )}
      <p>
        {person.reference_count} of {MAX_PERSON_REFERENCES} reference{" "}
        {person.reference_count === 1 ? "photo" : "photos"}
      </p>
      <span className="consent-badge">
        <ShieldCheck size={12} />
        Permission recorded
      </span>
    </div>
  );
}
const MAX_REFERENCE_PHOTOS = 5; // Per upload.
const MAX_PERSON_REFERENCES = 20; // In total, same limits as the API.

/** Live camera preview that captures full-resolution, unmirrored JPEG stills. */
function CameraCapture({
  shared,
  full,
  onCapture,
  onClose,
}: {
  /** The monitoring stream, reused when the camera is already open. */
  shared: MediaStream | null;
  full: boolean;
  onCapture: (photo: File) => void;
  onClose: () => void;
}) {
  const video = useRef<HTMLVideoElement>(null);
  const [stream, setStream] = useState<MediaStream | null>(shared);
  const [error, setError] = useState("");
  const [flash, setFlash] = useState(false);
  useEffect(() => {
    if (shared) {
      setStream(shared);
      return;
    }
    let own: MediaStream | null = null;
    let cancelled = false;
    if (!navigator.mediaDevices?.getUserMedia) {
      setError(
        "Camera access requires localhost or HTTPS and a supported browser.",
      );
      return;
    }
    navigator.mediaDevices
      .getUserMedia({
        audio: false,
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      })
      .then((next) => {
        if (cancelled) next.getTracks().forEach((track) => track.stop());
        else {
          own = next;
          setStream(next);
        }
      })
      .catch((err) => !cancelled && setError(cameraError(err)));
    // Release a camera this dialog opened; a shared monitoring stream keeps running.
    return () => {
      cancelled = true;
      own?.getTracks().forEach((track) => track.stop());
    };
  }, [shared]);
  useEffect(() => {
    const element = video.current;
    if (!element || !stream) return;
    element.srcObject = stream;
    void element.play()?.catch(() => {});
  }, [stream]);
  const capture = () => {
    const element = video.current;
    if (!element?.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = element.videoWidth;
    canvas.height = element.videoHeight;
    // Drawn unmirrored, at the camera's own resolution, for the largest, sharpest face.
    canvas.getContext("2d")?.drawImage(element, 0, 0);
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        onCapture(
          new File([blob], `camera-${Date.now()}.jpg`, { type: "image/jpeg" }),
        );
        setFlash(true);
        setTimeout(() => setFlash(false), 180);
      },
      "image/jpeg",
      0.92,
    );
  };
  return (
    <div className="capture-panel">
      {error ? (
        <p role="alert" className="form-error">
          {error}
        </p>
      ) : (
        <div className={`capture-stage ${flash ? "flash" : ""}`}>
          <video
            ref={video}
            autoPlay
            muted
            playsInline
            aria-label="Camera preview for reference photos"
          />
          {!stream && <span>Starting camera…</span>}
        </div>
      )}
      <div className="capture-actions">
        <small>
          Face the camera in good light, about an arm's length away.
        </small>
        <button type="button" className="button secondary" onClick={onClose}>
          Done
        </button>
        <button
          type="button"
          className="button primary"
          disabled={!stream || full || Boolean(error)}
          onClick={capture}
        >
          <Camera size={15} />
          Capture photo
        </button>
      </div>
    </div>
  );
}

function PhotoThumbnails({
  files,
  onRemove,
}: {
  files: File[];
  onRemove: (index: number) => void;
}) {
  const urls = useMemo(
    () =>
      files.map((file) =>
        typeof URL.createObjectURL === "function"
          ? URL.createObjectURL(file)
          : "",
      ),
    [files],
  );
  useEffect(
    () => () => urls.forEach((url) => url && URL.revokeObjectURL(url)),
    [urls],
  );
  if (!files.length) return null;
  return (
    <ul className="photo-thumbnails" aria-label="Selected reference photos">
      {files.map((file, index) => (
        <li key={`${file.name}-${index}`}>
          {urls[index] && (
            <img src={urls[index]} alt={`Reference ${index + 1}`} />
          )}
          <button
            type="button"
            aria-label={`Remove photo ${index + 1}`}
            onClick={() => onRemove(index)}
          >
            <X size={12} />
          </button>
        </li>
      ))}
    </ul>
  );
}

/** Enrolls someone new, or with `person` adds reference photos to their enrollment. */
export function EnrollmentDialog({
  available,
  person,
  cameraStream = null,
  onClose,
  onSuccess,
}: {
  available: boolean;
  person?: Person;
  cameraStream?: MediaStream | null;
  onClose: () => void;
  onSuccess: () => Promise<void>;
}) {
  const [name, setName] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [capturing, setCapturing] = useState(false);
  // Adding photos is capped by the person's total as well as the per-upload limit.
  const limit = person
    ? Math.max(
        0,
        Math.min(
          MAX_REFERENCE_PHOTOS,
          MAX_PERSON_REFERENCES - person.reference_count,
        ),
      )
    : MAX_REFERENCE_PHOTOS;
  const addPhotos = (added: File[]) => {
    const room = limit - files.length;
    setFiles([...files, ...added.slice(0, Math.max(0, room))]);
    setError(
      added.length > room
        ? `Up to ${limit} photos; extra ones were not added.`
        : "",
    );
  };
  const [consent, setConsent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    dialog.current?.showModal();
    dialog.current?.querySelector<HTMLInputElement>("input")?.focus();
  }, []);
  return (
    <dialog
      ref={dialog}
      className="enrollment-dialog"
      onCancel={(e) => {
        if (busy) e.preventDefault();
        else onClose();
      }}
    >
      <div className="dialog-heading">
        <div>
          <span className="eyebrow">PEOPLE</span>
          <h2>
            {person
              ? `Add photos of ${person.display_name}`
              : "Enroll a person"}
          </h2>
        </div>
        <button
          className="icon-button"
          disabled={busy}
          aria-label="Close enrollment"
          onClick={onClose}
        >
          <X size={19} />
        </button>
      </div>
      <p className="dialog-description">
        {person
          ? `Add more clear face photos, ideally other angles, lighting or glasses, so ${person.display_name} is recognized more reliably. ${person.reference_count} of ${MAX_PERSON_REFERENCES} reference photos used. Photos are discarded after processing.`
          : "Add clear face photos of a volunteer who has given permission. Photos are discarded after enrollment."}
      </p>
      {!available && (
        <div className="banner warning">
          Face enrollment is unavailable. Enable the local face model before
          enrolling people.
        </div>
      )}
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          if (!files.length || files.length > limit) {
            setError(
              limit === 1
                ? "Choose one reference photo."
                : `Choose one to ${limit} reference photos.`,
            );
            return;
          }
          if (files.some((f) => f.size > 8_000_000)) {
            setError("Each photo must be 8 MB or smaller.");
            return;
          }
          setBusy(true);
          setError("");
          try {
            const data = new FormData();
            if (!person) data.set("name", name);
            data.set("consent", String(consent));
            files.forEach((f) => data.append("images", f));
            await api(person ? `/people/${person.id}/images` : "/people", {
              method: "POST",
              body: data,
            });
            await onSuccess();
          } catch (err) {
            setError(err instanceof Error ? err.message : "Enrollment failed");
          } finally {
            setBusy(false);
          }
        }}
      >
        {!person && (
          <label className="field-label">
            Display name
            <input
              autoFocus
              required
              maxLength={80}
              placeholder="e.g. Meet"
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </label>
        )}
        {person && limit === 0 && (
          <div className="banner warning">
            {person.display_name} already has the maximum of{" "}
            {MAX_PERSON_REFERENCES} reference photos.
          </div>
        )}
        <div className="photo-sources">
          <label className="upload-area">
            <Plus size={23} />
            <strong>
              {files.length
                ? `${files.length} ${files.length === 1 ? "photo" : "photos"} selected`
                : "Choose reference photos"}
            </strong>
            <small>
              {limit === 1 ? "1" : `1–${limit}`} JPG, PNG or WebP images · up to
              8 MB each
            </small>
            <input
              aria-label="Reference photos"
              type="file"
              multiple
              accept="image/jpeg,image/png,image/webp"
              onChange={(e) => {
                addPhotos(Array.from(e.target.files ?? []));
                e.target.value = ""; // Allow choosing the same file again.
              }}
            />
          </label>
          <button
            type="button"
            className="upload-area take-photo"
            aria-pressed={capturing}
            onClick={() => setCapturing(!capturing)}
          >
            <Camera size={23} />
            <strong>Take photo</strong>
            <small>Capture with this device's camera</small>
          </button>
        </div>
        {capturing && (
          <CameraCapture
            shared={cameraStream}
            full={files.length >= limit}
            onCapture={(photo) => addPhotos([photo])}
            onClose={() => setCapturing(false)}
          />
        )}
        <PhotoThumbnails
          files={files}
          onRemove={(index) => setFiles(files.filter((_, i) => i !== index))}
        />
        <label className="consent-check">
          <input
            type="checkbox"
            required
            checked={consent}
            onChange={(e) => setConsent(e.target.checked)}
          />
          <span>
            {person
              ? `${person.display_name} has explicitly agreed to these additional photos being used for identification in this workspace.`
              : "This person has explicitly agreed to face enrollment and identification in this workspace."}
          </span>
        </label>
        {error && (
          <p role="alert" className="form-error">
            {error}
          </p>
        )}
        <div className="dialog-actions">
          <button
            type="button"
            className="button secondary"
            disabled={busy}
            onClick={onClose}
          >
            Cancel
          </button>
          <button
            type="submit"
            className="button primary"
            disabled={busy || !available || !consent || limit === 0}
          >
            {busy ? (
              <LoaderCircle size={15} className="spin" />
            ) : (
              <Plus size={15} />
            )}
            {person ? "Add photos" : "Enroll person"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
