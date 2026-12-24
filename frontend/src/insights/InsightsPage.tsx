import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  Bot,
  ChartColumn,
  ChartNoAxesGantt,
  Clock,
  Grid3x3,
  RadioTower,
  RefreshCw,
  Trophy,
  Users,
} from "lucide-react";
import {
  api,
  insightQuery,
  type HourInsight,
  type InsightFilters,
  type InsightSummary,
  type LiveSnapshot,
  type Person,
  type PersonInsight,
  type TimelineInterval,
} from "../api";
import { Stat, activityLabel } from "../shared";
import {
  ActivityBars,
  HourlyHeatmap,
  Timeline,
  type BarMetric,
} from "./charts";
import { ChatPanel } from "./ChatPanel";
import {
  RANGES,
  dayLabel,
  formatDuration,
  rangeFor,
  timeLabel,
  type RangeId,
} from "./format";

const REFRESH_MS = 15_000;
const LIVE_POLL_MS = 2_000;

interface Insights {
  summary: InsightSummary;
  people: PersonInsight[];
  timeline: { total: number; intervals: TimelineInterval[] };
  hours: HourInsight[];
}

/** Ticks once a second, for running durations. */
function useNow(active = true) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [active]);
  return now;
}

export function InsightsPage({
  people,
  live: streamed,
  monitoring,
  latestEvent,
}: {
  people: Person[];
  /** Live snapshot from this tab's monitoring socket, when it is streaming. */
  live: LiveSnapshot | null;
  monitoring: boolean;
  /** Changes whenever a new activity event arrives, to refresh the insights. */
  latestEvent: string | undefined;
}) {
  const [range, setRange] = useState<RangeId>("7d");
  const [personId, setPersonId] = useState("");
  const [metric, setMetric] = useState<BarMetric>("count");
  const [data, setData] = useState<Insights | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [chatOpen, setChatOpen] = useState(false);
  const [polled, setPolled] = useState<LiveSnapshot | null>(null);
  const now = useNow();

  const filters: InsightFilters = useMemo(
    () => ({ ...rangeFor(range), personId }),
    // Recomputed on each new event too, which refreshes the insights (and moves the
    // day boundaries after midnight).
    [range, personId, latestEvent],
  );

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const everyone = { ...filters, personId: "" };
      const [summary, peopleRows, timeline, hourly] = await Promise.all([
        api<InsightSummary>(`/insights/summary${insightQuery(filters)}`),
        api<{ people: PersonInsight[] }>(
          `/insights/people${insightQuery(everyone)}`,
        ),
        api<{ total: number; intervals: TimelineInterval[] }>(
          `/insights/timeline${insightQuery(filters, { limit: "500" })}`,
        ),
        api<{ hours: HourInsight[] }>(
          `/insights/hourly${insightQuery(filters)}`,
        ),
      ]);
      setData({
        summary,
        people: peopleRows.people,
        timeline,
        hours: hourly.hours,
      });
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load insights");
    } finally {
      setLoading(false);
    }
  }, [filters]);

  useEffect(() => {
    void load();
    const timer = setInterval(() => void load(), REFRESH_MS);
    return () => clearInterval(timer);
  }, [load]);

  // Without this tab's socket (monitoring elsewhere, or not at all), poll instead.
  useEffect(() => {
    if (monitoring) return;
    let mounted = true;
    const poll = () =>
      void api<LiveSnapshot>("/insights/live")
        .then((next) => mounted && setPolled(next))
        .catch(() => {});
    poll();
    const timer = setInterval(poll, LIVE_POLL_MS);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, [monitoring]);
  const live = monitoring ? streamed : polled;

  const summary = data?.summary;
  const shownPeople = (data?.people ?? []).filter(
    (p) => !personId || (p.person_id ?? "unknown") === personId,
  );
  const tableActivities = [
    ...new Set(shownPeople.flatMap((p) => Object.keys(p.activities))),
  ];
  const selectedName =
    personId === "unknown"
      ? "Unknown people"
      : people.find((p) => p.id === personId)?.display_name;
  const intervals = data?.timeline.intervals ?? [];

  return (
    <div className={`insights ${loading && data ? "refreshing" : ""}`}>
      <div className="insights-toolbar">
        <div className="segmented" role="group" aria-label="Date range">
          {RANGES.map((r) => (
            <button
              key={r.id}
              className={range === r.id ? "selected" : ""}
              aria-pressed={range === r.id}
              onClick={() => setRange(r.id)}
            >
              {r.label}
            </button>
          ))}
        </div>
        <select
          aria-label="Person"
          value={personId}
          onChange={(event) => setPersonId(event.target.value)}
        >
          <option value="">Everyone</option>
          {people.map((p) => (
            <option key={p.id} value={p.id}>
              {p.display_name}
            </option>
          ))}
          <option value="unknown">Unknown people</option>
        </select>
        <button
          className="icon-button"
          onClick={() => void load()}
          aria-label="Refresh insights"
          title="Refresh"
        >
          <RefreshCw size={15} className={loading ? "spin" : ""} />
        </button>
        <span className="toolbar-spacer" />
        <button className="button primary" onClick={() => setChatOpen(true)}>
          <Bot size={16} />
          Ask about insights
        </button>
      </div>

      {error && (
        <div role="alert" className="banner warning">
          {error}
        </div>
      )}

      <div className="stats-grid">
        <Stat
          icon={Activity}
          label="Activities"
          value={summary ? String(summary.total_activities) : "—"}
          detail={
            summary?.ongoing
              ? `${summary.ongoing} still going on`
              : "Confirmed activities in this period"
          }
        />
        <Stat
          icon={Clock}
          label="Time spent"
          value={summary ? formatDuration(summary.total_duration_seconds) : "—"}
          detail="Across all activities"
        />
        <Stat
          icon={Users}
          label="People recognized"
          value={summary ? String(summary.people_seen) : "—"}
          detail={
            summary?.unknown_activities
              ? `${summary.unknown_activities} activities by unknown people`
              : "Enrolled people with activity"
          }
        />
        <Stat
          icon={Trophy}
          label="Most frequent"
          value={
            summary?.most_frequent_activity
              ? activityLabel(summary.most_frequent_activity).label
              : "—"
          }
          detail={
            summary?.most_active_person
              ? `Most active: ${summary.most_active_person.person_name} (${summary.most_active_person.count})`
              : "No recognized activity yet"
          }
        />
      </div>

      <section className="panel live-panel">
        <div className="panel-heading">
          <div className="panel-title">
            <RadioTower size={17} />
            <h2>Right now</h2>
            <span className="count-pill">
              {live?.people.length ?? 0} in view
            </span>
          </div>
          {live?.at && (
            <span className="live-dot" aria-label="Live">
              Live
            </span>
          )}
        </div>
        {live?.people.length ? (
          <ul className="live-board">
            {live.people.map((p) => (
              <li key={p.track_id} className="live-card">
                <strong>{p.person_name ?? "Unknown person"}</strong>
                <small>Track {p.track_id}</small>
                <div className="live-activities">
                  {p.activities.length ? (
                    p.activities.map((a) => {
                      const { label, Icon } = activityLabel(a.activity);
                      return (
                        <span key={a.activity} className="live-chip">
                          <Icon size={13} />
                          {label}
                          <em>
                            {formatDuration(
                              Math.max(
                                0,
                                (now - new Date(a.since).getTime()) / 1000,
                              ),
                            )}
                          </em>
                        </span>
                      );
                    })
                  ) : (
                    <span className="live-idle">No activity</span>
                  )}
                </div>
              </li>
            ))}
          </ul>
        ) : (
          <p className="insights-empty">
            {live?.session_id || monitoring
              ? "Nobody in view right now."
              : "Start monitoring on the Overview page to see who is doing what, live."}
          </p>
        )}
      </section>

      <div className="insights-grid">
        <section className="panel">
          <div className="panel-heading">
            <div className="panel-title">
              <ChartColumn size={17} />
              <h2>{metric === "count" ? "How often" : "How long"}</h2>
              {selectedName && (
                <span className="count-pill">{selectedName}</span>
              )}
            </div>
            <div className="segmented" role="group" aria-label="Measure">
              <button
                className={metric === "count" ? "selected" : ""}
                aria-pressed={metric === "count"}
                onClick={() => setMetric("count")}
              >
                Times
              </button>
              <button
                className={metric === "duration_seconds" ? "selected" : ""}
                aria-pressed={metric === "duration_seconds"}
                onClick={() => setMetric("duration_seconds")}
              >
                Duration
              </button>
            </div>
          </div>
          <div className="panel-body">
            {summary?.activities.length ? (
              <ActivityBars activities={summary.activities} metric={metric} />
            ) : (
              <p className="insights-empty">No activity in this period.</p>
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div className="panel-title">
              <Grid3x3 size={17} />
              <h2>By hour of day</h2>
            </div>
          </div>
          <div className="panel-body">
            {data?.hours.some((h) => h.total) ? (
              <HourlyHeatmap hours={data.hours} />
            ) : (
              <p className="insights-empty">No activity in this period.</p>
            )}
          </div>
        </section>
      </div>

      <section className="panel">
        <div className="panel-heading">
          <div className="panel-title">
            <ChartNoAxesGantt size={17} />
            <h2>Timeline</h2>
            <span className="count-pill">
              {selectedName ?? "Everyone"}
              {data && data.timeline.total > intervals.length
                ? ` · latest ${intervals.length} of ${data.timeline.total}`
                : ""}
            </span>
          </div>
        </div>
        <div className="panel-body">
          {intervals.length ? (
            <Timeline
              intervals={intervals}
              laneBy={personId ? "activity" : "person"}
              now={now}
            />
          ) : (
            <p className="insights-empty">No activity in this period.</p>
          )}
        </div>
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div className="panel-title">
            <Users size={17} />
            <h2>People and their activities</h2>
            <span className="count-pill">{shownPeople.length}</span>
          </div>
        </div>
        {shownPeople.length ? (
          <div className="table-scroll">
            <table className="people-insights">
              <thead>
                <tr>
                  <th>Person</th>
                  <th>Total</th>
                  {tableActivities.map((a) => (
                    <th key={a}>{activityLabel(a).label}</th>
                  ))}
                  <th>Last seen</th>
                </tr>
              </thead>
              <tbody>
                {shownPeople.map((p) => {
                  const id = p.person_id ?? "unknown";
                  return (
                    <tr
                      key={id}
                      className={personId === id ? "selected" : ""}
                      onClick={() => setPersonId(personId === id ? "" : id)}
                      title={
                        personId === id
                          ? "Show everyone"
                          : `Show only ${p.person_name}`
                      }
                    >
                      <td>
                        <button className="link-button">{p.person_name}</button>
                      </td>
                      <td>
                        <strong>{p.total_count}</strong>
                        <small>
                          {formatDuration(p.total_duration_seconds)}
                        </small>
                      </td>
                      {tableActivities.map((a) => {
                        const cell = p.activities[a];
                        return (
                          <td key={a}>
                            {cell ? (
                              <>
                                <strong>{cell.count}</strong>
                                <small>
                                  {formatDuration(cell.duration_seconds)}
                                </small>
                              </>
                            ) : (
                              <span className="muted">—</span>
                            )}
                          </td>
                        );
                      })}
                      <td>
                        {range === "today" ? "" : `${dayLabel(p.last_seen)} `}
                        {timeLabel(p.last_seen)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="insights-empty">No activity in this period.</p>
        )}
      </section>

      <ChatPanel open={chatOpen} onClose={() => setChatOpen(false)} />
    </div>
  );
}
