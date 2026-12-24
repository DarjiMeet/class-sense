import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { vi, afterEach, beforeEach, describe, it, expect } from "vitest";
import { useState } from "react";
import App, {
  ActionPredictions,
  DetectionOverlay,
  EnrollmentDialog,
  ModelPicker,
  NotificationRules,
  RecordingsPanel,
  ReviewPage,
} from "../src/App";
import type { AlertConfig, Detections } from "../src/api";
import { cameraError, pacingWindow } from "../src/hooks";
import { mergeEvents, type ActivityEvent } from "../src/api";

const fixture = {
  device: "cpu",
  hardware: { cuda_available: false },
  models: {
    pose: { state: "disabled", detail: "Enable in .env after setup" },
    face: { state: "disabled", detail: "Enable in .env after setup" },
    posec3d: { state: "disabled", detail: "Enable after verification" },
  },
  sessions: [],
  target_fps: 8,
};
beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => ({
      ok: true,
      json: async () =>
        url.includes("system/status")
          ? fixture
          : url.includes("/people") || url.includes("/events")
            ? []
            : url.includes("alerts")
              ? {
                  hand_raised_enabled: true,
                  unknown_alerts: true,
                  confirm_seconds: 1,
                  release_seconds: 0.6,
                  cooldown_seconds: 3,
                }
              : {},
    })),
  );
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: {
      enumerateDevices: vi.fn(async () => []),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      getUserMedia: vi
        .fn()
        .mockRejectedValue(new DOMException("Denied", "NotAllowedError")),
    },
  });
  HTMLDialogElement.prototype.showModal = vi.fn();
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("dashboard", () => {
  it("shows truthful empty and model-disabled states", async () => {
    render(<App />);
    expect(screen.getByText("Activity overview")).toBeInTheDocument();
    expect(screen.getByText("All quiet for now")).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText("CPU")).toBeInTheDocument());
    expect(screen.getAllByText("Not enabled")).toHaveLength(4);
    expect(screen.queryByText("Meet raised a hand")).not.toBeInTheDocument();
  });
  it("explains denied camera permissions", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Start monitoring" }));
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent(
        "permission was denied",
      ),
    );
    expect(
      screen.getByRole("button", { name: "Start monitoring" }),
    ).toBeEnabled();
  });
  it("opens the People manager and blocks unavailable enrollment", async () => {
    render(<App />);
    await waitFor(() => expect(screen.getByText("CPU")).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Manage people" }));
    expect(screen.getByText("Your people")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Enroll a person" }));
    expect(
      screen.getByText(/Face enrollment is unavailable/),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Enroll person", hidden: true }),
    ).toBeDisabled();
  });
  it("deduplicates event recovery and pushes by event ID", () => {
    const e = {
      event_id: "1",
      detected_at: "2026-10-16T12:00:00Z",
    } as ActivityEvent;
    expect(mergeEvents([e], [e])).toHaveLength(1);
  });
  it("handles camera busy and missing-device errors", () => {
    expect(cameraError(new DOMException("", "NotReadableError"))).toContain(
      "busy",
    );
    expect(cameraError(new DOMException("", "NotFoundError"))).toContain(
      "No camera",
    );
  });
  it("mirrors face boxes to match the preview and labels verified names", () => {
    const { container } = render(
      <DetectionOverlay
        detections={{
          type: "stream.detections",
          seq: 1,
          width: 640,
          height: 360,
          faces: [
            {
              bbox: [100, 50, 200, 170],
              score: 0.9,
              track_id: 1,
              person_name: "Dishan",
            },
            {
              bbox: [400, 60, 480, 150],
              score: 0.85,
              track_id: null,
              person_name: null,
            },
          ],
          people: [],
        }}
      />,
    );
    const boxes = container.querySelectorAll("rect");
    expect(container.querySelector("svg")).toHaveAttribute(
      "viewBox",
      "0 0 640 360",
    );
    expect(boxes[0]).toHaveAttribute("x", "440");
    expect(boxes[0]).toHaveAttribute("width", "100");
    expect(boxes[1]).toHaveAttribute("x", "160");
    expect(screen.getByText("Dishan")).toBeInTheDocument();
    expect(screen.getByText("Unknown")).toBeInTheDocument();
  });
  it("draws the pose skeleton with the hand-raise state and threshold", () => {
    const keypoints = Array.from(
      { length: 17 },
      () => [100, 150, 0.95] as [number, number, number],
    );
    keypoints[0] = [100, 20, 0.2]; // Low-confidence nose stays hidden.
    keypoints[5] = [80, 100, 0.95];
    keypoints[6] = [120, 100, 0.95];
    keypoints[9] = [90, 45, 0.95];
    const { container } = render(
      <DetectionOverlay
        detections={{
          type: "stream.detections",
          seq: 2,
          width: 640,
          height: 360,
          faces: [],
          people: [
            {
              track_id: 3,
              bbox: [0, 0, 200, 300],
              keypoints,
              raised: true,
              rejected: null,
              phase: "active",
              person_name: null,
              head: null,
            },
          ],
        }}
      />,
    );
    expect(container.querySelector(".pose-active")).toBeInTheDocument();
    expect(screen.getByText("Person 3 · Hand raised")).toBeInTheDocument();
    // 16 visible joints; the raised wrist is mirrored to 640 - 90.
    expect(container.querySelectorAll("circle")).toHaveLength(16);
    const wrist = container.querySelectorAll(".rule-joint")[2];
    expect(wrist).toHaveAttribute("cx", "550");
    // Active hysteresis margin: 1% of the 300px box above each shoulder.
    const thresholds = container.querySelectorAll(".pose-threshold");
    expect(thresholds).toHaveLength(2);
    expect(thresholds[0]).toHaveAttribute("y1", "97");
    // Edges touching the hidden nose are skipped.
    expect(container.querySelectorAll("line")).toHaveLength(14 + 2);
  });
  it("explains why a raised-looking pose was ignored", () => {
    const { container, rerender } = render(
      <DetectionOverlay
        detections={{
          type: "stream.detections",
          seq: 3,
          width: 640,
          height: 360,
          faces: [],
          people: [
            {
              track_id: 4,
              bbox: [0, 0, 200, 300],
              keypoints: Array.from({ length: 17 }, () => [100, 150, 0.95]),
              raised: false,
              rejected: "hand_at_head",
              phase: "inactive",
              person_name: "Dishan",
              head: null,
            },
          ],
        }}
      />,
    );
    expect(container.querySelector(".pose-hand_at_head")).toBeInTheDocument();
    expect(
      screen.getByText("Dishan · Hand at head · ignored"),
    ).toBeInTheDocument();
    rerender(
      <DetectionOverlay
        detections={{
          type: "stream.detections",
          seq: 4,
          width: 640,
          height: 360,
          faces: [],
          people: [
            {
              track_id: 4,
              bbox: [0, 0, 200, 300],
              keypoints: Array.from({ length: 17 }, () => [100, 150, 0.95]),
              raised: false,
              rejected: "palm_not_visible",
              phase: "inactive",
              person_name: "Dishan",
              head: null,
            },
          ],
        }}
      />,
    );
    expect(
      screen.getByText("Dishan · Palm not fully visible · ignored"),
    ).toBeInTheDocument();
  });
  it("renders no overlay without faces", () => {
    const { container } = render(<DetectionOverlay detections={null} />);
    expect(container).toBeEmptyDOMElement();
  });
  it("shows head-down state with the measurements behind it", () => {
    const person = {
      track_id: 5,
      bbox: [0, 40, 200, 300] as [number, number, number, number],
      keypoints: Array.from(
        { length: 17 },
        () => [100, 150, 0.95] as [number, number, number],
      ),
      raised: false,
      rejected: null,
      phase: "inactive" as const,
      person_name: null,
    };
    const { container, rerender } = render(
      <DetectionOverlay
        detections={{
          type: "stream.detections",
          seq: 4,
          width: 640,
          height: 360,
          faces: [],
          people: [
            {
              ...person,
              head: {
                down: true,
                variant: "head_in_hands",
                phase: "active",
                drop: 0.81,
                tilt: null,
                learning: false,
              },
            },
          ],
        }}
      />,
    );
    expect(container.querySelector(".head-active")).toHaveTextContent(
      "Head in hands · drop 0.81 · tilt –",
    );
    rerender(
      <DetectionOverlay
        detections={{
          type: "stream.detections",
          seq: 5,
          width: 640,
          height: 360,
          faces: [],
          people: [
            {
              ...person,
              head: {
                down: false,
                variant: null,
                phase: "inactive",
                drop: null,
                tilt: null,
                learning: true,
              },
            },
          ],
        }}
      />,
    );
    expect(container.querySelector(".head-up")).toHaveTextContent(
      "Head up · learning posture",
    );
  });
  it("labels head-down alerts in notifications", async () => {
    const event = {
      event_id: "head-1",
      person_id: null,
      person_name: "Unknown person",
      identity_status: "unknown",
      camera_id: "webcam_01",
      camera_session_id: "s",
      track_id: 1,
      activity: "head_down",
      display_text: "Unknown person put their head down",
      detected_at: new Date().toISOString(),
      source: "pose_rule",
      demo: false,
    };
    const base = vi.mocked(fetch).getMockImplementation()!;
    vi.mocked(fetch).mockImplementation(async (url, init) =>
      String(url).includes("/events")
        ? ({ ok: true, json: async () => [event] } as Response)
        : base(url, init),
    );
    render(<App />);
    expect(
      await screen.findByText("Unknown person put their head down"),
    ).toBeInTheDocument();
    expect(screen.getByText("HEAD DOWN")).toBeInTheDocument();
  });
  it("marks names carried by body appearance and shows the body score", () => {
    const { container } = render(
      <DetectionOverlay
        detections={{
          type: "stream.detections",
          seq: 6,
          width: 640,
          height: 360,
          faces: [],
          people: [
            {
              track_id: 7,
              bbox: [0, 40, 200, 300],
              keypoints: Array.from({ length: 17 }, () => [100, 150, 0.95]),
              raised: false,
              rejected: null,
              phase: "inactive",
              person_name: "Dishan",
              identity_source: "body",
              body_score: 0.83,
              head: {
                down: false,
                variant: null,
                phase: "inactive",
                drop: 0.02,
                tilt: 0.01,
                learning: false,
              },
            },
          ],
        }}
      />,
    );
    expect(screen.getByText("Dishan (body) · Hands down")).toBeInTheDocument();
    expect(container.querySelector(".head-up")).toHaveTextContent(
      "Head up · drop 0.02 · tilt 0.01 · body 0.83",
    );
  });
  it("lists experimental action predictions per person", () => {
    const metrics = {
      processed: 10,
      received: 10,
      dropped: 0,
      invalid: 0,
      tracked: 2,
      recognized: 1,
      processed_fps: 8,
      ingress_fps: 8,
      processing_ms: 40,
      error: null,
      stale: false,
      experimental_actions: [
        {
          track_id: 3,
          person_name: "Dishan",
          labels: [{ label: "clapping", score: 0.62 }],
          top_label: "clapping",
          age_seconds: 1.2,
        },
        {
          track_id: 8,
          person_name: null,
          labels: [{ label: "clapping", score: 0.04 }],
          top_label: "sitting down",
          age_seconds: 4,
        },
      ],
      experimental_error: "Action classification failed: out of memory",
    };
    const { container, rerender } = render(
      <ActionPredictions metrics={metrics} live />,
    );
    expect(
      screen.getByText("Clapping · PoseC3D, experimental"),
    ).toBeInTheDocument();
    expect(screen.getByText("Dishan")).toBeInTheDocument();
    // Only the clapping score is shown, never the other NTU60 labels.
    expect(screen.getByText("clapping 62%")).toBeInTheDocument();
    expect(screen.getByText("Person 8")).toBeInTheDocument();
    expect(screen.getByText("clapping 4%")).toBeInTheDocument();
    expect(screen.getByText("not clapping")).toHaveClass("runner-up");
    expect(screen.queryByText(/sitting down/)).not.toBeInTheDocument();
    expect(container.querySelector(".action-error")).toHaveTextContent(
      "out of memory",
    );
    rerender(
      <ActionPredictions
        metrics={{
          ...metrics,
          experimental_actions: [],
          experimental_error: null,
          experimental_status:
            "Person 1 skipped: 3 of 48 recent poses show 6+ clear joints, 24 needed.",
        }}
        live
      />,
    );
    expect(screen.getByText(/Person 1 skipped/)).toHaveClass("action-status");
    rerender(<ActionPredictions metrics={null} live={false} />);
    expect(
      screen.getByText("Start monitoring to see clapping scores."),
    ).toBeInTheDocument();
  });
  it("chooses which activities notify, clapping included", () => {
    const saved: AlertConfig[] = [];
    function Harness() {
      const [config, setConfig] = useState<AlertConfig>({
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
      });
      return (
        <NotificationRules
          config={config}
          setConfig={setConfig}
          onSave={() => saved.push(config)}
          online
        />
      );
    }
    render(<Harness />);
    for (const label of [
      "Hand raised",
      "Head down",
      "Pointing",
      "Using a phone",
      "Clapping",
      "Walking",
      "Head shake",
      "Sitting down",
      "Standing up",
    ])
      expect(screen.getByLabelText(label)).toBeChecked();
    expect(screen.queryByLabelText("Waving")).not.toBeInTheDocument();
    expect(screen.getByText("9 SELECTED")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Head down"));
    expect(screen.getByText("8 SELECTED")).toBeInTheDocument();
    // Clapping's PoseC3D safeguards show only while clapping is on.
    fireEvent.change(screen.getByLabelText("Agreeing predictions in a row"), {
      target: { value: "3" },
    });
    fireEvent.click(screen.getByLabelText("Clapping"));
    expect(
      screen.queryByLabelText("Agreeing predictions in a row"),
    ).not.toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Clapping"));
    fireEvent.change(screen.getByLabelText("Search notification options"), {
      target: { value: "clap" },
    });
    expect(screen.getByLabelText("Clapping")).toBeInTheDocument();
    expect(screen.queryByLabelText("Head down")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Search notification options"), {
      target: { value: "" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: "Save notification settings" }),
    );
    expect(saved[0]).toMatchObject({
      head_down_enabled: false,
      clapping_enabled: true,
      action_confirmations: 3,
    });
  });
  it("opens the Notifications page from the sidebar", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Notifications" }));
    expect(
      screen.getByRole("heading", { name: "What notifies you" }),
    ).toBeInTheDocument();
    expect(screen.getByLabelText("Hand raised")).toBeChecked();
    expect(screen.getByLabelText("Head down")).toBeChecked();
  });
  it("captures reference photos with the camera and uploads them", async () => {
    // jsdom's dialog stub never opens; open it so its contents are accessible.
    HTMLDialogElement.prototype.showModal = function () {
      this.setAttribute("open", "");
    };
    const stop = vi.fn();
    const stream = { getTracks: () => [{ stop }] } as unknown as MediaStream;
    const getUserMedia = vi.fn().mockResolvedValue(stream);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
      drawImage: vi.fn(),
    } as unknown as CanvasRenderingContext2D);
    vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(
      function (callback) {
        callback(new Blob(["jpeg"], { type: "image/jpeg" }));
      },
    );
    URL.createObjectURL = vi.fn(() => "blob:photo");
    URL.revokeObjectURL = vi.fn();
    const onSuccess = vi.fn().mockResolvedValue(undefined);
    render(
      <EnrollmentDialog available onClose={() => {}} onSuccess={onSuccess} />,
    );
    fireEvent.click(screen.getByRole("button", { name: /Take photo/ }));
    const preview = screen.getByLabelText(
      "Camera preview for reference photos",
    );
    Object.defineProperty(preview, "videoWidth", { value: 1280 });
    Object.defineProperty(preview, "videoHeight", { value: 720 });
    const capture = screen.getByRole("button", { name: "Capture photo" });
    await waitFor(() => expect(capture).toBeEnabled());
    fireEvent.click(capture);
    expect(screen.getByText("1 photo selected")).toBeInTheDocument();
    expect(screen.getByAltText("Reference 1")).toBeInTheDocument();
    for (let i = 0; i < 5; i++) fireEvent.click(capture);
    expect(screen.getByText("5 photos selected")).toBeInTheDocument();
    expect(capture).toBeDisabled(); // The five-photo limit.
    fireEvent.click(screen.getByRole("button", { name: "Remove photo 1" }));
    expect(screen.getByText("4 photos selected")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(stop).toHaveBeenCalled(); // The camera this dialog opened is released.
    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: "Dishan" },
    });
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: "Enroll person" }));
    await waitFor(() => expect(onSuccess).toHaveBeenCalled());
    const [, init] = vi
      .mocked(fetch)
      .mock.calls.find(([url]) => String(url).endsWith("/people"))!;
    const body = init!.body as FormData;
    expect(body.get("name")).toBe("Dishan");
    const images = body.getAll("images") as File[];
    expect(images).toHaveLength(4);
    expect(images.every((f) => f.type === "image/jpeg")).toBe(true);
  });
  it("adds reference photos to an enrolled person", async () => {
    HTMLDialogElement.prototype.showModal = function () {
      this.setAttribute("open", "");
    };
    URL.createObjectURL = vi.fn(() => "blob:photo");
    URL.revokeObjectURL = vi.fn();
    const onSuccess = vi.fn().mockResolvedValue(undefined);
    render(
      <EnrollmentDialog
        available
        person={{
          id: "p1",
          display_name: "Dishan",
          created_at: "2026-10-21T10:00:00Z",
          reference_count: 18,
        }}
        onClose={() => {}}
        onSuccess={onSuccess}
      />,
    );
    expect(
      screen.getByRole("heading", { name: "Add photos of Dishan" }),
    ).toBeInTheDocument();
    expect(screen.queryByText("Display name")).not.toBeInTheDocument();
    // 18 of 20 used: only two more fit.
    const photo = (i: number) =>
      new File(["jpeg"], `p${i}.jpg`, { type: "image/jpeg" });
    fireEvent.change(screen.getByLabelText("Reference photos"), {
      target: { files: [photo(1), photo(2), photo(3)] },
    });
    expect(screen.getByText("2 photos selected")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Up to 2 photos");
    const submit = screen.getByRole("button", { name: "Add photos" });
    expect(submit).toBeDisabled(); // Permission first.
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(submit);
    await waitFor(() => expect(onSuccess).toHaveBeenCalled());
    const [, init] = vi
      .mocked(fetch)
      .mock.calls.find(([url]) => String(url).endsWith("/people/p1/images"))!;
    const body = init!.body as FormData;
    expect(body.get("name")).toBeNull();
    expect(body.get("consent")).toBe("true");
    expect(body.getAll("images")).toHaveLength(2);
  });
  it("reuses the monitoring camera instead of opening another", async () => {
    // jsdom's dialog stub never opens; open it so its contents are accessible.
    HTMLDialogElement.prototype.showModal = function () {
      this.setAttribute("open", "");
    };
    const stop = vi.fn();
    const shared = { getTracks: () => [{ stop }] } as unknown as MediaStream;
    const getUserMedia = vi.fn();
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    render(
      <EnrollmentDialog
        available
        cameraStream={shared}
        onClose={() => {}}
        onSuccess={async () => {}}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /Take photo/ }));
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Capture photo" }),
      ).toBeEnabled(),
    );
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(getUserMedia).not.toHaveBeenCalled();
    expect(stop).not.toHaveBeenCalled(); // Monitoring keeps its camera.
  });
  it("widens the frame window to cover slow links", () => {
    expect(pacingWindow(0, 30)).toBe(2); // No measurement yet.
    expect(pacingWindow(40, 30)).toBe(3); // Local: about 40 ms round trip.
    expect(pacingWindow(130, 30)).toBe(5); // Through a tunnel.
    expect(pacingWindow(1000, 30)).toBe(6); // Capped, so delay stays bounded.
    expect(pacingWindow(130, 8)).toBe(3);
  });
  it("draws MediaPipe hand landmarks and highlights a pointing hand", () => {
    const points = Array.from(
      { length: 21 },
      (_, i) => [200 + i, 100 + i] as [number, number],
    );
    const { container } = render(
      <DetectionOverlay
        detections={{
          type: "stream.detections",
          seq: 3,
          width: 640,
          height: 360,
          faces: [],
          people: [
            {
              track_id: 4,
              bbox: [100, 50, 300, 360],
              keypoints: Array.from({ length: 17 }, () => [150, 150, 0.95]),
              raised: false,
              rejected: null,
              phase: "inactive",
              person_name: null,
              head: null,
              hands: [
                { points, pointing: true },
                { points, pointing: false },
              ],
            },
          ],
        }}
      />,
    );
    const hands = container.querySelectorAll("g.hand");
    expect(hands).toHaveLength(2);
    expect(hands[0]).toHaveClass("pointing");
    expect(hands[1]).not.toHaveClass("pointing");
    expect(hands[0].querySelectorAll("circle")).toHaveLength(21);
    expect(hands[0].querySelectorAll("line")).toHaveLength(21);
    // Mirrored like the video: x 208 (index tip) is drawn at 640 - 208.
    expect(hands[0].querySelector(".index-tip")).toHaveAttribute("cx", "432");
  });
  it("toggles face boxes and names, and pose and hand lines, separately", () => {
    const points = Array.from(
      { length: 21 },
      (_, i) => [200 + i, 100 + i] as [number, number],
    );
    const detections: Detections = {
      type: "stream.detections",
      seq: 5,
      width: 640,
      height: 360,
      faces: [
        {
          bbox: [150, 60, 210, 130],
          score: 0.9,
          track_id: 7,
          person_name: "Dishan",
        },
      ],
      people: [
        {
          track_id: 7,
          bbox: [100, 50, 300, 360],
          keypoints: Array.from({ length: 17 }, () => [150, 150, 0.95]),
          raised: false,
          rejected: null,
          phase: "inactive",
          person_name: "Dishan",
          head: null,
          hands: [{ points, pointing: true }],
        },
      ],
    };
    const view = render(
      <DetectionOverlay detections={detections} showPose={false} />,
    );
    // Pose off: no skeleton or hand lines; the face box and name stay.
    expect(
      view.container.querySelectorAll(".pose line, .pose circle"),
    ).toHaveLength(0);
    expect(view.container.querySelectorAll("g.hand")).toHaveLength(0);
    expect(view.container.querySelectorAll(".face-box")).toHaveLength(1);
    expect(screen.getByText(/^Dishan · /)).toBeInTheDocument();
    view.rerender(
      <DetectionOverlay detections={detections} showFaces={false} />,
    );
    // Faces off: no face box, and the person is labelled without the name.
    expect(view.container.querySelectorAll(".face-box")).toHaveLength(0);
    expect(screen.queryByText(/Dishan/)).not.toBeInTheDocument();
    expect(screen.getByText(/^Person 7 · /)).toBeInTheDocument();
    expect(view.container.querySelectorAll("g.hand")).toHaveLength(1);
    view.rerender(
      <DetectionOverlay
        detections={detections}
        showFaces={false}
        showPose={false}
      />,
    );
    // Both off: no text at all on the video.
    expect(view.container.querySelectorAll("text")).toHaveLength(0);
    expect(
      view.container.querySelectorAll("g.hand, .face-box, .pose line"),
    ).toHaveLength(0);
  });
  it("draws detected phones and labels phone use", () => {
    const { container } = render(
      <DetectionOverlay
        detections={{
          type: "stream.detections",
          seq: 9,
          width: 640,
          height: 360,
          faces: [],
          objects: [{ label: "phone", bbox: [100, 50, 140, 120], score: 0.82 }],
          people: [
            {
              track_id: 2,
              bbox: [0, 0, 300, 360],
              keypoints: Array.from({ length: 17 }, () => [100, 150, 0.95]),
              raised: false,
              rejected: null,
              phase: "inactive",
              person_name: "Dishan",
              head: null,
              phone: { activity: "phone_use", phase: "active" },
              walking: "active",
              posture: { activity: "standing_up", phase: "active" },
            },
          ],
        }}
      />,
    );
    const phone = container.querySelector(".object-box rect");
    expect(phone).toHaveAttribute("x", "500"); // Mirrored: 640 - 140.
    expect(screen.getByText("phone 82%")).toBeInTheDocument();
    expect(
      screen.getByText(/Dishan · Walking · Standing up · Using phone/),
    ).toBeInTheDocument();
  });
  it("marks results right or wrong and shows accuracy per model", async () => {
    const summary = [
      {
        model: "Pose · yolo26x-pose.pt",
        reviewed: 2,
        correct: 1,
        accuracy: 0.5,
        activities: [
          { activity: "hand_raised", reviewed: 2, correct: 1, accuracy: 0.5 },
        ],
        corrections: [{ detected: "hand_raised", actual: "none", count: 1 }],
      },
    ];
    const calls: [string, RequestInit | undefined][] = [];
    vi.mocked(fetch).mockImplementation(async (url, init) => {
      calls.push([String(url), init]);
      const body = init?.body ? JSON.parse(String(init.body)) : {};
      return {
        ok: true,
        json: async () =>
          String(url).includes("summary")
            ? summary
            : { ...body, reviewed_at: "2026-10-21T10:00:00Z" },
      } as Response;
    });
    const event = (id: string): ActivityEvent => ({
      event_id: id,
      person_id: null,
      person_name: "Dishan",
      identity_status: "recognized",
      camera_id: "cam",
      camera_session_id: "s",
      track_id: 1,
      activity: "hand_raised",
      display_text: `Dishan raised a hand ${id}`,
      detected_at: "2026-10-21T10:00:00Z",
      source: "pose_rule",
      demo: false,
      models: { pose: "yolo26x-pose.pt", objects: "yolo26m.pt" },
      review: null,
    });
    const reviewed = vi.fn();
    render(
      <ReviewPage
        events={[event("a"), event("b")]}
        onReviewed={reviewed}
        onError={() => {}}
      />,
    );
    expect(
      await screen.findByText("Pose · yolo26x-pose.pt"),
    ).toBeInTheDocument();
    expect(screen.getByText("50%")).toBeInTheDocument();
    expect(
      screen.getByText(/Hand raised → Nothing — false alarm ×1/),
    ).toBeInTheDocument();
    // Each result shows the model that decided it.
    expect(screen.getAllByText("yolo26x-pose.pt")).toHaveLength(2);
    fireEvent.click(
      screen.getByRole("button", {
        name: "Mark Dishan raised a hand a correct",
      }),
    );
    await waitFor(() =>
      expect(reviewed).toHaveBeenCalledWith(
        "a",
        expect.objectContaining({ verdict: "correct" }),
      ),
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Mark Dishan raised a hand b wrong" }),
    );
    fireEvent.change(screen.getByLabelText("What actually happened"), {
      target: { value: "head_down" },
    });
    fireEvent.change(screen.getByLabelText("Review note"), {
      target: { value: "looking at desk" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save as wrong" }));
    await waitFor(() =>
      expect(reviewed).toHaveBeenCalledWith(
        "b",
        expect.objectContaining({
          verdict: "wrong",
          true_activity: "head_down",
        }),
      ),
    );
    const [, init] = calls.find(([url]) => url.endsWith("/events/b/review"))!;
    expect(JSON.parse(String(init!.body))).toEqual({
      verdict: "wrong",
      true_activity: "head_down",
      note: "looking at desk",
    });
  });
  it("switches the pose model and object detector", async () => {
    const choices = {
      pose: {
        current: "yolo26s-pose.pt",
        loaded: true,
        runtime: "TensorRT FP16",
        options: [
          { name: "yolo26s-pose.pt", tensorrt: true },
          { name: "yolo26x-pose.pt", tensorrt: true },
          { name: "yolo26m-pose.pt", tensorrt: false },
        ],
      },
      objects: {
        current: "yolo26m.pt",
        loaded: true,
        runtime: "TensorRT FP16",
        options: [
          { name: "yolo26m.pt", tensorrt: true },
          { name: "yolo26s.pt", tensorrt: false },
        ],
      },
      tensorrt_enabled: true,
    };
    const puts: unknown[] = [];
    vi.mocked(fetch).mockImplementation(async (_url, init) => {
      if (init?.method === "PUT") {
        puts.push(JSON.parse(String(init.body)));
        return {
          ok: true,
          json: async () => ({
            ...choices,
            pose: { ...choices.pose, current: "yolo26x-pose.pt" },
          }),
        } as Response;
      }
      return { ok: true, json: async () => choices } as Response;
    });
    const notices: string[] = [];
    render(<ModelPicker online onNotice={(m) => notices.push(m)} />);
    const pose = await screen.findByLabelText(/Pose model/);
    // Each option says whether it runs as a TensorRT engine.
    expect(
      screen.getByRole("option", { name: "yolo26m-pose.pt · PyTorch" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("option", { name: "yolo26x-pose.pt · TensorRT" }),
    ).toBeInTheDocument();
    const apply = screen.getByRole("button", { name: "Use these models" });
    expect(apply).toBeDisabled();
    fireEvent.change(pose, { target: { value: "yolo26x-pose.pt" } });
    fireEvent.click(apply);
    await waitFor(() => expect(notices).toHaveLength(1));
    expect(puts).toEqual([{ pose: "yolo26x-pose.pt" }]); // Only what changed.
    expect(screen.getByText(/In use: yolo26x-pose.pt/)).toBeInTheDocument();
  });
  it("lists saved recordings to download or delete", async () => {
    let items = [
      {
        name: "poselytics-20261022-150000.mp4",
        size_bytes: 12_400_000,
        created_at: "2026-10-22T15:02:00+05:30",
        duration_seconds: 125,
        encoder: "NVENC",
      },
    ];
    const deleted: string[] = [];
    vi.mocked(fetch).mockImplementation(async (url, init) => {
      if (init?.method === "DELETE") {
        deleted.push(String(url));
        items = [];
      }
      return { ok: true, json: async () => items } as Response;
    });
    vi.spyOn(window, "confirm").mockReturnValue(true);
    render(<RecordingsPanel refresh={0} onError={() => {}} />);
    expect(
      await screen.findByText("poselytics-20261022-150000.mp4"),
    ).toBeInTheDocument();
    expect(screen.getByText("2:05")).toBeInTheDocument();
    expect(screen.getByText("12.4 MB")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Download/ })).toHaveAttribute(
      "href",
      "/api/v1/recordings/poselytics-20261022-150000.mp4",
    );
    fireEvent.click(
      screen.getByRole("button", {
        name: "Delete poselytics-20261022-150000.mp4",
      }),
    );
    await waitFor(() =>
      expect(screen.getByText(/Press Record/)).toBeInTheDocument(),
    );
    expect(deleted[0]).toContain("/recordings/poselytics-20261022-150000.mp4");
  });
});
