import { useCallback, useEffect, useRef, useState } from "react";
import {
  api,
  wsUrl,
  type ActivityEvent,
  type Detections,
  type LiveSnapshot,
  type Metrics,
} from "./api";

export function cameraError(error: unknown) {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError")
    return "Camera permission was denied. Allow camera access in your browser settings and try again.";
  if (name === "NotFoundError")
    return "No camera was found. Connect a webcam and try again.";
  if (name === "NotReadableError")
    return "The camera is busy or unavailable. Close other apps using it and try again.";
  if (name === "OverconstrainedError")
    return "This camera is unavailable. Choose another camera and try again.";
  return error instanceof Error ? error.message : "Could not start the camera.";
}

export function useWebcam() {
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [error, setError] = useState("");
  const [waiting, setWaiting] = useState(false);
  const current = useRef<MediaStream | null>(null);
  const generation = useRef(0);
  const stop = useCallback(() => {
    generation.current++;
    current.current?.getTracks().forEach((track) => track.stop());
    current.current = null;
    setStream(null);
    setWaiting(false);
  }, []);
  const refreshDevices = useCallback(async () => {
    try {
      setDevices(
        ((await navigator.mediaDevices?.enumerateDevices()) ?? []).filter(
          (d) => d.kind === "videoinput",
        ),
      );
    } catch {
      /* Device labels may be unavailable before permission. */
    }
  }, []);
  useEffect(() => {
    void refreshDevices();
    navigator.mediaDevices?.addEventListener("devicechange", refreshDevices);
    return () => {
      stop();
      navigator.mediaDevices?.removeEventListener(
        "devicechange",
        refreshDevices,
      );
    };
  }, [refreshDevices, stop]);
  const start = useCallback(
    async (deviceId: string) => {
      stop();
      setError("");
      setWaiting(true);
      const own = generation.current;
      try {
        if (!navigator.mediaDevices?.getUserMedia)
          throw new Error(
            "Camera access requires localhost or HTTPS and a supported browser.",
          );
        const next = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
          },
        });
        if (own !== generation.current) {
          next.getTracks().forEach((t) => t.stop());
          return false;
        }
        current.current = next;
        setStream(next);
        await refreshDevices();
        next.getVideoTracks()[0].addEventListener("ended", () => {
          stop();
          setError("Camera disconnected. Reconnect it and start again.");
        });
        return true;
      } catch (err) {
        if (own === generation.current) setError(cameraError(err));
        return false;
      } finally {
        if (own === generation.current) setWaiting(false);
      }
    },
    [stop, refreshDevices],
  );
  return { stream, devices, error, waiting, start, stop };
}

// WebSocket close code: this tab's camera session was taken over by another tab or device.
export const SESSION_REPLACED = 4001;
export const SESSION_REPLACED_MESSAGE =
  "Monitoring moved to another tab or device. Start monitoring here to take it back.";

// Frames are paced by the backend's acknowledgements, so the rate is whatever this
// machine sustains (up to the server's INFERENCE_TARGET_FPS) without wasted uploads.
const MAX_FPS = 30;
const MIN_IN_FLIGHT = 2;
const MAX_IN_FLIGHT = 6;
const ACK_TIMEOUT_MS = 2000;

/**
 * Frames allowed in flight to sustain `fps` over a link with this round-trip time.
 * Over a tunnel each frame spends most of its round trip on the network, so a fixed
 * window caps the rate at window / RTT (2 / 130 ms is about 15 FPS) while the GPU idles.
 * The backend keeps its own two-frame queue (oldest dropped), so delay cannot pile up.
 */
export function pacingWindow(rttMs: number, fps: number) {
  if (!(rttMs > 0)) return MIN_IN_FLIGHT;
  const needed = Math.ceil((rttMs * fps) / 1000) + 1;
  return Math.min(MAX_IN_FLIGHT, Math.max(MIN_IN_FLIGHT, needed));
}

export function useMonitor(
  wanted: boolean,
  mode: "live" | "demo",
  stream: MediaStream | null,
  onEvent: (event: ActivityEvent) => void,
  reconcile: () => void,
  onReplaced: () => void = () => {},
) {
  const [connection, setConnection] = useState("offline");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [detections, setDetections] = useState<Detections | null>(null);
  const [live, setLive] = useState<LiveSnapshot | null>(null);
  const [error, setError] = useState("");
  const callbacks = useRef({ onEvent, reconcile, onReplaced });
  callbacks.current = { onEvent, reconcile, onReplaced };
  useEffect(() => {
    setDetections(null);
    setLive(null);
    if (!wanted || (mode === "live" && !stream)) {
      setConnection("offline");
      setSessionId(null);
      setMetrics(null);
      return;
    }
    let disposed = false,
      id: string | null = null,
      frameSocket: WebSocket | null = null,
      eventSocket: WebSocket | null = null;
    let retry: ReturnType<typeof setTimeout> | undefined,
      sample: ReturnType<typeof setInterval> | undefined;
    let eventRetry: ReturnType<typeof setTimeout> | undefined;
    let detectionExpiry: ReturnType<typeof setTimeout> | undefined;
    let attempt = 0,
      encoding = false,
      inFlight = 0,
      lastAck = 0,
      sent = 0,
      rtt = 0;
    const sentAt = new Map<number, number>();
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.srcObject = stream;
    const canvas = document.createElement("canvas");
    setError("");
    const stopSockets = () => {
      clearInterval(sample);
      clearTimeout(eventRetry);
      if (frameSocket) {
        frameSocket.onclose = null;
        frameSocket.close();
        frameSocket = null;
      }
      if (eventSocket) {
        eventSocket.onclose = null;
        eventSocket.close();
        eventSocket = null;
      }
    };
    // Another tab or device started monitoring: stop here instead of taking the camera back,
    // which would make the two fight over it.
    const replaced = (event: CloseEvent) => {
      if (event.code !== SESSION_REPLACED || disposed) return false;
      disposed = true;
      clearTimeout(retry);
      stopSockets();
      id = null; // The server already ended it.
      setConnection("offline");
      setError(SESSION_REPLACED_MESSAGE);
      callbacks.current.onReplaced();
      return true;
    };
    const connectEvents = (session: string) => {
      if (disposed || id !== session) return;
      eventSocket = new WebSocket(
        wsUrl(`/ws/events?session_id=${encodeURIComponent(session)}`),
      );
      eventSocket.onopen = () => {
        if (!disposed) {
          setConnection("connected");
          callbacks.current.reconcile();
        }
      };
      eventSocket.onmessage = (message) => {
        if (disposed) return;
        try {
          const data = JSON.parse(String(message.data));
          if (data.event_id) callbacks.current.onEvent(data as ActivityEvent);
          else if (data.type === "stream.status") setMetrics(data as Metrics);
          else if (data.type === "people.live") setLive(data as LiveSnapshot);
          else if (
            data.type === "events.cleared" ||
            data.type === "people.changed"
          )
            callbacks.current.reconcile();
        } catch {
          setError("Received an invalid server message.");
        }
      };
      eventSocket.onclose = (event) => {
        if (replaced(event)) return;
        if (!disposed && id === session) {
          setConnection("reconnecting");
          if (mode === "demo")
            retry = setTimeout(connect, Math.min(15000, 1000 * 2 ** attempt++));
          else eventRetry = setTimeout(() => connectEvents(session), 1500);
        }
      };
    };
    const connect = async () => {
      if (disposed) return;
      setConnection(attempt ? "reconnecting" : "connecting");
      stopSockets();
      const old = id;
      id = null;
      if (old)
        await api(`/cameras/sessions/${old}`, { method: "DELETE" }).catch(
          () => {},
        );
      try {
        await api("/auth/local", { method: "POST" });
        const session = await api<{
          session_id: string;
          fps: number;
          max_size?: number;
        }>("/cameras/sessions", {
          method: "POST",
          body: JSON.stringify({
            camera_id: "webcam_01",
            mode,
            fps: MAX_FPS,
          }),
        });
        if (disposed) {
          await api(`/cameras/sessions/${session.session_id}`, {
            method: "DELETE",
          }).catch(() => {});
          return;
        }
        id = session.session_id;
        setSessionId(id);
        setError("");
        connectEvents(id);
        if (mode === "demo") {
          attempt = 0;
          return;
        }
        await video.play();
        if (disposed) return;
        const width = video.videoWidth,
          height = video.videoHeight;
        if (!width || !height) throw new Error("Waiting for camera frames.");
        // The server sets the frame size (STREAM_MAX_SIZE); never upscale the camera.
        const scale = Math.min(
          1,
          (session.max_size ?? 640) / Math.max(width, height),
        );
        canvas.width = Math.max(16, Math.round(width * scale));
        canvas.height = Math.max(16, Math.round(height * scale));
        frameSocket = new WebSocket(
          wsUrl(`/ws/frames?session_id=${encodeURIComponent(id)}`),
        );
        frameSocket.onopen = () =>
          frameSocket?.send(
            JSON.stringify({
              type: "stream.init",
              width: canvas.width,
              height: canvas.height,
              encoding: "jpeg",
              rotation: 0,
              mirrored: true,
            }),
          );
        frameSocket.onmessage = (message) => {
          const data = JSON.parse(String(message.data));
          if (data.type === "frame.done" || data.type === "stream.detections") {
            // Each frame is acknowledged once, analysed or skipped: room for the next.
            inFlight = Math.max(0, inFlight - 1);
            lastAck = performance.now();
            // Acks carry the server's frame number, which counts frames in send order.
            const started = sentAt.get(data.seq);
            if (started !== undefined) {
              sentAt.delete(data.seq);
              const sample = lastAck - started;
              rtt = rtt ? rtt * 0.8 + sample * 0.2 : sample;
            }
          }
          if (data.type === "stream.detections") {
            if (disposed) return;
            setDetections(data as Detections);
            // Hide boxes that inference has stopped refreshing instead of freezing them.
            clearTimeout(detectionExpiry);
            detectionExpiry = setTimeout(() => setDetections(null), 1000);
            return;
          }
          if (data.type !== "stream.ready") return;
          attempt = 0;
          inFlight = 0;
          lastAck = performance.now();
          sent = 0;
          rtt = 0;
          sentAt.clear();
          sample = setInterval(() => {
            if (
              disposed ||
              encoding ||
              !frameSocket ||
              frameSocket.readyState !== WebSocket.OPEN ||
              frameSocket.bufferedAmount > 512_000 ||
              video.readyState < 2
            )
              return;
            if (inFlight >= pacingWindow(rtt, session.fps)) {
              if (performance.now() - lastAck < ACK_TIMEOUT_MS) return;
              inFlight = 0; // An acknowledgement went missing; never stall the stream.
              sentAt.clear();
            }
            const ctx = canvas.getContext("2d");
            if (!ctx) return;
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            encoding = true;
            canvas.toBlob(
              (blob) => {
                encoding = false;
                if (
                  !disposed &&
                  blob &&
                  frameSocket?.readyState === WebSocket.OPEN
                ) {
                  frameSocket.send(blob);
                  inFlight += 1;
                  sent += 1;
                  sentAt.set(sent, performance.now());
                }
              },
              "image/jpeg",
              0.65,
            );
          }, 1000 / session.fps);
        };
        frameSocket.onclose = (event) => {
          if (replaced(event)) return;
          if (!disposed) {
            setConnection("reconnecting");
            retry = setTimeout(connect, Math.min(15000, 1000 * 2 ** attempt++));
          }
        };
      } catch (err) {
        if (disposed) return;
        setError(err instanceof Error ? err.message : "Connection failed");
        setConnection("reconnecting");
        retry = setTimeout(connect, Math.min(15000, 1000 * 2 ** attempt++));
      }
    };
    void connect();
    return () => {
      disposed = true;
      clearTimeout(retry);
      clearTimeout(detectionExpiry);
      stopSockets();
      video.pause();
      video.srcObject = null;
      if (id)
        void api(`/cameras/sessions/${id}`, { method: "DELETE" }).catch(
          () => {},
        );
    };
  }, [wanted, mode, stream]);
  return { connection, sessionId, metrics, detections, live, error };
}
