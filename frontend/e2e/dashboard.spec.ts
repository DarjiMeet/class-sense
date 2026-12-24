import { test, expect } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.goto("/");
  await page.request.delete("/api/v1/events");
});

test.afterEach(async ({ page }) => {
  const response = await page.request.get("/api/v1/system/status");
  if (response.ok()) {
    for (const session of (await response.json()).sessions)
      await page.request.delete(
        `/api/v1/cameras/sessions/${session.session_id}`,
      );
    await page.request.delete("/api/v1/events");
  }
});

test("labeled demo is streamed, persisted, and kept in history after dismissing", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.getByText("Connected", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Try demo" }).click();
  await expect(page.getByText("Stream connected")).toBeVisible();
  await page.getByRole("button", { name: "Send demo event" }).click();
  await expect(page.getByText("Demo person raised a hand")).toBeVisible();
  await expect(page.getByText("DEMO EVENT", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Clear", exact: true }).click();
  await expect(page.getByText("All quiet for now")).toBeVisible();
  await page
    .getByRole("button", { name: "View event history", exact: true })
    .last()
    .click();
  await expect(page.getByRole("cell", { name: "Demo person" })).toBeVisible();
  await page.getByRole("button", { name: "Overview", exact: true }).click();
  await page.getByRole("button", { name: "Stop monitoring" }).click();
  // Remove only this test's demo history; the E2E backend uses an isolated data directory.
  await page.request.delete("/api/v1/events");
});

test("browser webcam stays local while sampled frames reach FastAPI", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Start monitoring" }).click();
  await expect(page.getByText("LIVE PREVIEW")).toBeVisible();
  await expect(page.getByText("Stream connected")).toBeVisible();
  await expect
    .poll(async () => {
      const response = await page.request.get("/api/v1/system/status");
      const status = await response.json();
      return status.sessions[0]?.processed ?? 0;
    })
    .toBeGreaterThan(0);
  const result = await page
    .locator("video")
    .evaluate((video: HTMLVideoElement) => ({
      local: video.srcObject instanceof MediaStream,
      width: video.videoWidth,
      muted: video.muted,
    }));
  expect(result.local).toBe(true);
  expect(result.width).toBeGreaterThan(0);
  expect(result.muted).toBe(true);
  await page.getByRole("button", { name: "Stop monitoring" }).click();
  await expect(page.getByText("Standby", { exact: true })).toBeVisible();
  await expect
    .poll(
      async () =>
        (await (await page.request.get("/api/v1/system/status")).json())
          .sessions.length,
    )
    .toBe(0);
});

test("mobile dashboard fits the viewport and enrollment is accessible", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.getByText("Activity overview")).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.getByRole("button", { name: "Manage people" }).click();
  await page.getByRole("button", { name: "Enroll a person" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(
    page.getByRole("textbox", { name: "Display name" }),
  ).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).not.toBeVisible();
});

test("frame disconnect reconnects with a new session and keeps preview", async ({
  page,
}) => {
  await page.addInitScript(() => {
    const sockets: WebSocket[] = [];
    (window as unknown as { testSockets: WebSocket[] }).testSockets = sockets;
    window.WebSocket = class extends WebSocket {
      constructor(url: string | URL, protocols?: string | string[]) {
        super(url, protocols);
        sockets.push(this);
      }
    };
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Start monitoring" }).click();
  await expect(page.getByText("Stream connected")).toBeVisible();
  const initial = (
    await (await page.request.get("/api/v1/system/status")).json()
  ).sessions[0].session_id;
  await page.evaluate(() =>
    (window as unknown as { testSockets: WebSocket[] }).testSockets
      .find((s) => s.url.includes("/ws/frames"))
      ?.close(),
  );
  await expect(page.getByText("LIVE PREVIEW")).toBeVisible();
  await expect
    .poll(
      async () => {
        const sessions = (
          await (await page.request.get("/api/v1/system/status")).json()
        ).sessions;
        return (
          sessions.length &&
          sessions[0].session_id !== initial &&
          sessions[0].processed > 0
        );
      },
      { timeout: 15000 },
    )
    .toBeTruthy();
  await page.getByRole("button", { name: "Stop monitoring" }).click();
});

test("insights page shows activity insights and the assistant", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Insights", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Activity insights" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Last 7 days" }).click();
  await expect(page.getByText("Right now")).toBeVisible();
  await expect(
    page.getByText(/Start monitoring on the Overview page/),
  ).toBeVisible();
  await page.getByRole("button", { name: "Ask about insights" }).click();
  await expect(
    page.getByRole("complementary", { name: "Insights assistant" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Close assistant" }).click();
});
