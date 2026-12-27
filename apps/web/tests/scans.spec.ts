import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
test("compare, inspect, export and clear an image pair", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Try an example" }).click();
  await expect(
    page.getByRole("heading", { name: "Visible differences" }),
  ).toBeVisible({ timeout: 20000 });
  await page.getByText("Aligned reference", { exact: true }).click();
  await expect(page.getByAltText("Aligned reference")).toBeVisible();
  const waiting = page.waitForEvent("download");
  await page.getByText("Export summary").click();
  const report = JSON.parse(
    await readFile(await (await waiting).path(), "utf8"),
  );
  expect(report.comparison.percent).toBeGreaterThan(0);
  expect(report.previews).toBeUndefined();
  expect(report.rows).toBeUndefined();
  await page.getByText("Clear", { exact: true }).click();
  await expect(page.getByText("Choose file")).toBeVisible();
});
test("mobile example flows and real uploads", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 800 });
  await page.goto("/");
  await page.getByRole("button", { name: "Code", exact: true }).click();
  await page.getByRole("button", { name: "Try an example" }).click();
  await expect(page.getByText(/2 of 3 lines/)).toBeVisible();
  await page.getByText("Clear", { exact: true }).click();
  await page.getByRole("button", { name: "Document", exact: true }).click();
  await page.getByLabel("Choose file").setInputFiles({
    name: "new.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("New 899"),
  });
  await page.getByLabel("Add comparison").setInputFiles({
    name: "old.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("New 399"),
  });
  await page.getByText("Analyze files").click();
  await expect(page.getByText("399 → 899")).toBeVisible();
  expect(
    await page.evaluate(() => document.body.scrollWidth <= innerWidth),
  ).toBeTruthy();
  await page.getByText("Clear", { exact: true }).click();
  await page.getByRole("button", { name: "Privacy" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
});
