import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { vi, afterEach, beforeEach, describe, it, expect } from "vitest";
import type { LiveSnapshot, Person } from "../src/api";
import { InsightsPage } from "../src/insights/InsightsPage";
import { ChatPanel } from "../src/insights/ChatPanel";
import { formatDuration, rangeFor } from "../src/insights/format";

const started = new Date(Date.now() - 10 * 60_000).toISOString();
const people: Person[] = [
  { id: "asha", display_name: "Asha", created_at: started, reference_count: 3 },
];
const responses: Record<string, unknown> = {
  "/insights/summary": {
    period: { start: started, end: started },
    total_activities: 3,
    total_duration_seconds: 75,
    people_seen: 1,
    unknown_activities: 1,
    ongoing: 0,
    most_frequent_activity: "hand_raised",
    most_active_person: { person_id: "asha", person_name: "Asha", count: 2 },
    activities: [
      {
        activity: "hand_raised",
        count: 2,
        duration_seconds: 15,
        average_seconds: 7.5,
        people: 1,
      },
      {
        activity: "head_down",
        count: 1,
        duration_seconds: 60,
        average_seconds: 60,
        people: 1,
      },
    ],
  },
  "/insights/people": {
    people: [
      {
        person_id: "asha",
        person_name: "Asha",
        total_count: 2,
        total_duration_seconds: 15,
        first_seen: started,
        last_seen: started,
        activities: { hand_raised: { count: 2, duration_seconds: 15 } },
      },
      {
        person_id: null,
        person_name: "Unknown people",
        total_count: 1,
        total_duration_seconds: 60,
        first_seen: started,
        last_seen: started,
        activities: { head_down: { count: 1, duration_seconds: 60 } },
      },
    ],
  },
  "/insights/timeline": {
    total: 1,
    intervals: [
      {
        id: "i1",
        person_id: "asha",
        person_name: "Asha",
        activity: "hand_raised",
        started_at: started,
        ended_at: started,
        duration_seconds: 7,
        ongoing: false,
        end_reason: "released",
      },
    ],
  },
  "/insights/hourly": {
    hours: Array.from({ length: 24 }, (_, hour) => ({
      hour,
      total: hour === 10 ? 3 : 0,
      activities: hour === 10 ? { hand_raised: 2, head_down: 1 } : {},
    })),
  },
  "/insights/live": {
    type: "people.live",
    session_id: null,
    camera_id: null,
    at: null,
    people: [],
  },
  "/chat/status": { enabled: true, model: "openai/gpt-oss-120b" },
};
let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  sessionStorage.clear();
  fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    const path = url.replace("/api/v1", "").split("?")[0];
    if (path === "/chat") {
      const body = JSON.parse(String(init?.body));
      return {
        ok: true,
        json: async () => ({
          reply: `**Asha** raised a hand 2 times.\n- for 15s (${body.messages.length} message)\nMostly *hand raised*.`,
          tool_calls_used: ["get_summary"],
        }),
      };
    }
    return { ok: true, json: async () => responses[path] ?? {} };
  });
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("insights page", () => {
  it("shows totals, charts and the people table for the period", async () => {
    render(
      <InsightsPage
        people={people}
        live={null}
        monitoring={false}
        latestEvent={undefined}
      />,
    );
    await waitFor(() => expect(screen.getByText("1m 15s")).toBeInTheDocument());
    expect(screen.getAllByText("Hand raised").length).toBeGreaterThan(0);
    expect(
      screen.getByLabelText("Hand raised: 2 times, 15s"),
    ).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "" });
    expect(within(table).getByText("Unknown people")).toBeInTheDocument();
    expect(
      screen.getByText(/Start monitoring on the Overview page/),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByText("Duration"));
    expect(screen.getByText("How long")).toBeInTheDocument();
    // Picking a person scopes every request to them.
    fireEvent.change(screen.getByLabelText("Person"), {
      target: { value: "asha" },
    });
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(
          ([url]) =>
            String(url).includes("/insights/summary?") &&
            String(url).includes("person_id=asha"),
        ),
      ).toBe(true),
    );
    // The people table always loads everyone and filters on the page.
    expect(
      fetchMock.mock.calls.some(
        ([url]) =>
          String(url).includes("/insights/people?") &&
          String(url).includes("person_id"),
      ),
    ).toBe(false);
  });

  it("shows who is doing what from the live socket", async () => {
    const live: LiveSnapshot = {
      type: "people.live",
      session_id: "s1",
      camera_id: "webcam_01",
      at: new Date().toISOString(),
      people: [
        {
          track_id: 4,
          person_id: "asha",
          person_name: "Asha",
          activities: [
            {
              activity: "head_down",
              since: new Date(Date.now() - 65_000).toISOString(),
            },
          ],
        },
        { track_id: 5, person_id: null, person_name: null, activities: [] },
      ],
    };
    render(
      <InsightsPage
        people={people}
        live={live}
        monitoring
        latestEvent={undefined}
      />,
    );
    expect(screen.getByText("2 in view")).toBeInTheDocument();
    expect(screen.getByText("Unknown person")).toBeInTheDocument();
    expect(screen.getByText("No activity")).toBeInTheDocument();
    expect(screen.getByText(/^1m \d+s$/)).toBeInTheDocument();
    // This tab's socket is the source while monitoring: no polling.
    expect(
      fetchMock.mock.calls.some(([url]) =>
        String(url).includes("/insights/live"),
      ),
    ).toBe(false);
  });
});

describe("insights assistant", () => {
  it("sends the conversation and renders the reply", async () => {
    render(<ChatPanel open onClose={() => {}} />);
    await waitFor(() =>
      expect(screen.getByLabelText("Your question")).not.toBeDisabled(),
    );
    fireEvent.change(screen.getByLabelText("Your question"), {
      target: { value: "How often did Asha raise a hand?" },
    });
    fireEvent.click(screen.getByLabelText("Send"));
    await waitFor(() =>
      expect(screen.getByText("Asha").tagName).toBe("STRONG"),
    );
    expect(screen.getByText("for 15s (1 message)").tagName).toBe("LI");
    expect(screen.getByText("hand raised").tagName).toBe("EM");
    expect(
      JSON.parse(sessionStorage.getItem("poselytics-insights-chat")!),
    ).toHaveLength(2);
  });

  it("explains how to turn the assistant on", async () => {
    responses["/chat/status"] = { enabled: false, model: null };
    render(<ChatPanel open onClose={() => {}} />);
    await waitFor(() =>
      expect(screen.getByText("The assistant is off")).toBeInTheDocument(),
    );
    expect(screen.getByLabelText("Your question")).toBeDisabled();
    responses["/chat/status"] = { enabled: true, model: "m" };
  });
});

describe("formatting", () => {
  it("formats durations and whole-day ranges", () => {
    expect(formatDuration(0)).toBe("0s");
    expect(formatDuration(0.2)).toBe("<1s");
    expect(formatDuration(75)).toBe("1m 15s");
    expect(formatDuration(3600 * 2 + 60 * 5)).toBe("2h 5m");
    const now = new Date(2026, 9, 23, 15, 30);
    const week = rangeFor("7d", now);
    expect(new Date(week.start)).toEqual(new Date(2026, 9, 17));
    expect(new Date(week.end)).toEqual(new Date(2026, 9, 24));
  });
});
