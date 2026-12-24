export function formatDuration(seconds: number) {
  const total = Math.round(seconds);
  if (seconds <= 0) return "0s";
  if (total < 1) return "<1s";
  const hours = Math.floor(total / 3600),
    minutes = Math.floor((total % 3600) / 60),
    rest = total % 60;
  if (hours) return minutes ? `${hours}h ${minutes}m` : `${hours}h`;
  if (minutes) return rest ? `${minutes}m ${rest}s` : `${minutes}m`;
  return `${rest}s`;
}

export const timeLabel = (date: string | Date) =>
  new Date(date).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

export const timeWithSeconds = (date: string | Date) =>
  new Date(date).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });

export const dayLabel = (date: string | Date) =>
  new Date(date).toLocaleDateString([], { month: "short", day: "numeric" });

export type RangeId = "today" | "yesterday" | "7d" | "30d";
export const RANGES: { id: RangeId; label: string }[] = [
  { id: "today", label: "Today" },
  { id: "yesterday", label: "Yesterday" },
  { id: "7d", label: "Last 7 days" },
  { id: "30d", label: "Last 30 days" },
];

/** Whole local days, as ISO instants: [start, end). */
export function rangeFor(id: RangeId, now = new Date()) {
  const midnight = (offset: number) =>
    new Date(now.getFullYear(), now.getMonth(), now.getDate() + offset);
  const [from, to] = {
    today: [0, 1],
    yesterday: [-1, 0],
    "7d": [-6, 1],
    "30d": [-29, 1],
  }[id];
  return {
    start: midnight(from).toISOString(),
    end: midnight(to).toISOString(),
  };
}
