import { useEffect, useState, type ReactNode } from "react";
import type { ActivityInsight, HourInsight, TimelineInterval } from "../api";
import { activityLabel } from "../shared";
import { dayLabel, formatDuration, timeLabel, timeWithSeconds } from "./format";

// Room the readout needs above a mark; nearer the top of the window it opens below.
const TIP_ROOM = 96;

/**
 * One hover/focus readout per chart. Fixed to the window so panels cannot clip it;
 * scrolling moves the marks, so it closes then.
 */
function useTooltip() {
  const [tip, setTip] = useState<{
    x: number;
    y: number;
    below: boolean;
    content: ReactNode;
  } | null>(null);
  useEffect(() => {
    if (!tip) return;
    const close = () => setTip(null);
    window.addEventListener("scroll", close, true);
    return () => window.removeEventListener("scroll", close, true);
  }, [tip]);
  const place = (target: Element, content: ReactNode) => {
    const mark = target.getBoundingClientRect();
    const below = mark.top < TIP_ROOM;
    setTip({
      x: mark.left + mark.width / 2,
      y: below ? mark.bottom : mark.top,
      below,
      content,
    });
  };
  const handlers = (content: ReactNode) => ({
    onPointerEnter: (event: { currentTarget: Element }) =>
      place(event.currentTarget, content),
    onFocus: (event: { currentTarget: Element }) =>
      place(event.currentTarget, content),
    onPointerLeave: () => setTip(null),
    onBlur: () => setTip(null),
  });
  const overlay = tip && (
    <div
      className={`viz-tooltip ${tip.below ? "below" : ""}`}
      role="tooltip"
      style={{ left: tip.x, top: tip.y }}
    >
      {tip.content}
    </div>
  );
  return { handlers, overlay };
}

function TipRows({
  value,
  label,
  rows = [],
}: {
  value: string;
  label: string;
  rows?: string[];
}) {
  return (
    <>
      <strong>{value}</strong>
      <span>{label}</span>
      {rows.map((row) => (
        <small key={row}>{row}</small>
      ))}
    </>
  );
}

export type BarMetric = "count" | "duration_seconds";

/** How often, or how long, each activity happened: one series, sorted. */
export function ActivityBars({
  activities,
  metric,
}: {
  activities: ActivityInsight[];
  metric: BarMetric;
}) {
  const { handlers, overlay } = useTooltip();
  const sorted = [...activities].sort((a, b) => b[metric] - a[metric]);
  const max = Math.max(1, ...sorted.map((a) => a[metric]));
  const format = (a: ActivityInsight) =>
    metric === "count" ? String(a.count) : formatDuration(a.duration_seconds);
  return (
    <div className="viz-frame">
      <ul className="activity-bars" aria-label="Activities">
        {sorted.map((a) => {
          const { label, Icon } = activityLabel(a.activity);
          return (
            <li key={a.activity}>
              <span className="bar-label">
                <Icon size={14} />
                {label}
              </span>
              <span className="bar-track">
                <span
                  className="bar"
                  tabIndex={0}
                  aria-label={`${label}: ${a.count} times, ${formatDuration(a.duration_seconds)}`}
                  style={{ width: `${(a[metric] / max) * 100}%` }}
                  {...handlers(
                    <TipRows
                      value={format(a)}
                      label={label}
                      rows={[
                        `${a.count} time${a.count === 1 ? "" : "s"}`,
                        `${formatDuration(a.duration_seconds)} in total`,
                        `${formatDuration(a.average_seconds)} on average`,
                        `${a.people} ${a.people === 1 ? "person" : "people"}`,
                      ]}
                    />,
                  )}
                />
                <span className="bar-value">{format(a)}</span>
              </span>
            </li>
          );
        })}
      </ul>
      {overlay}
    </div>
  );
}

// One hue, light to dark: more activity is darker. Zero stays on the empty tint.
const HEAT = ["#d5ede3", "#a8d8c3", "#74bf9f", "#3f9f7a", "#268766", "#185a44"];

function heat(value: number, max: number) {
  if (!value) return undefined;
  return HEAT[
    Math.min(HEAT.length - 1, Math.floor((value / max) * HEAT.length))
  ];
}

/** When in the day each activity starts, hour by hour. */
export function HourlyHeatmap({ hours }: { hours: HourInsight[] }) {
  const { handlers, overlay } = useTooltip();
  const activities = [
    ...new Set(hours.flatMap((h) => Object.keys(h.activities))),
  ].sort((a, b) =>
    activityLabel(a).label.localeCompare(activityLabel(b).label),
  );
  const max = Math.max(1, ...hours.flatMap((h) => Object.values(h.activities)));
  const hourLabel = (hour: number) =>
    new Date(2000, 0, 1, hour).toLocaleTimeString([], { hour: "numeric" });
  return (
    <div className="viz-frame">
      <div
        className="heatmap"
        role="table"
        aria-label="Activities by hour of day"
      >
        {activities.map((activity) => {
          const { label } = activityLabel(activity);
          return (
            <div className="heat-row" role="row" key={activity}>
              <span className="heat-label" role="rowheader">
                {label}
              </span>
              {hours.map((h) => {
                const value = h.activities[activity] ?? 0;
                return (
                  <span
                    key={h.hour}
                    role="cell"
                    tabIndex={value ? 0 : -1}
                    className="heat-cell"
                    aria-label={`${label}, ${hourLabel(h.hour)}: ${value}`}
                    style={{ background: heat(value, max) }}
                    {...handlers(
                      <TipRows
                        value={String(value)}
                        label={label}
                        rows={[
                          `${hourLabel(h.hour)} – ${hourLabel((h.hour + 1) % 24)}`,
                        ]}
                      />,
                    )}
                  />
                );
              })}
            </div>
          );
        })}
        <div className="heat-row heat-axis" aria-hidden>
          <span className="heat-label" />
          {hours.map((h) => (
            <span key={h.hour}>
              {h.hour % 3 === 0 ? hourLabel(h.hour) : ""}
            </span>
          ))}
        </div>
      </div>
      <div className="heat-legend" aria-hidden>
        <span>Fewer</span>
        {HEAT.map((color) => (
          <i key={color} style={{ background: color }} />
        ))}
        <span>More</span>
      </div>
      {overlay}
    </div>
  );
}

const TICK_STEPS = [5, 15, 30, 60, 120, 180, 360, 720, 1440, 2880, 10080].map(
  (minutes) => minutes * 60_000,
);

/** Who did what when: one lane per person, or per activity for one person. */
export function Timeline({
  intervals,
  laneBy,
  now,
}: {
  intervals: TimelineInterval[];
  laneBy: "person" | "activity";
  now: number;
}) {
  const { handlers, overlay } = useTooltip();
  const spans = intervals.map((interval) => {
    const start = new Date(interval.started_at).getTime();
    const end = interval.ongoing
      ? now
      : start + interval.duration_seconds * 1000;
    return { interval, start, end };
  });
  const hour = 3_600_000;
  const from = Math.floor(Math.min(...spans.map((s) => s.start)) / hour) * hour;
  const to = Math.max(
    from + hour,
    Math.ceil(Math.max(...spans.map((s) => s.end)) / hour) * hour,
  );
  const step =
    TICK_STEPS.find((candidate) => (to - from) / candidate <= 8) ??
    TICK_STEPS[TICK_STEPS.length - 1];
  const ticks: number[] = [];
  for (let t = Math.ceil(from / step) * step; t <= to; t += step) ticks.push(t);
  const multiDay = to - from > 24 * hour;
  const position = (t: number) => ((t - from) / (to - from)) * 100;
  const lanes = new Map<string, { label: string; spans: typeof spans }>();
  for (const span of spans) {
    const key =
      laneBy === "person"
        ? (span.interval.person_id ?? "unknown")
        : span.interval.activity;
    const label =
      laneBy === "person"
        ? span.interval.person_name
        : activityLabel(span.interval.activity).label;
    if (!lanes.has(key)) lanes.set(key, { label, spans: [] });
    lanes.get(key)!.spans.push(span);
  }
  return (
    <div className="viz-frame">
      <div className="timeline">
        {[...lanes.entries()].map(([key, lane]) => (
          <div className="timeline-lane" key={key}>
            <span className="timeline-label">{lane.label}</span>
            <span className="timeline-track">
              {ticks.map((t) => (
                <i
                  key={t}
                  className="timeline-grid"
                  style={{ left: `${position(t)}%` }}
                />
              ))}
              {lane.spans.map(({ interval, start, end }) => {
                const { label } = activityLabel(interval.activity);
                return (
                  <span
                    key={interval.id}
                    tabIndex={0}
                    className={`timeline-mark ${interval.ongoing ? "ongoing" : ""}`}
                    aria-label={`${interval.person_name}, ${label}, ${timeWithSeconds(interval.started_at)}, ${formatDuration(interval.duration_seconds)}`}
                    style={{
                      left: `${position(start)}%`,
                      width: `${Math.max(0, position(end) - position(start))}%`,
                    }}
                    {...handlers(
                      <TipRows
                        value={formatDuration(interval.duration_seconds)}
                        label={`${interval.person_name} · ${label}`}
                        rows={[
                          `${multiDay ? `${dayLabel(interval.started_at)} ` : ""}${timeWithSeconds(interval.started_at)} – ${
                            interval.ongoing
                              ? "now"
                              : timeWithSeconds(new Date(end))
                          }`,
                        ]}
                      />,
                    )}
                  />
                );
              })}
            </span>
          </div>
        ))}
        <div className="timeline-lane timeline-axis" aria-hidden>
          <span className="timeline-label" />
          <span className="timeline-track">
            {ticks.map((t) => (
              <span key={t} style={{ left: `${position(t)}%` }}>
                {multiDay && step >= 24 * hour
                  ? dayLabel(new Date(t))
                  : timeLabel(new Date(t))}
              </span>
            ))}
          </span>
        </div>
      </div>
      {overlay}
    </div>
  );
}
