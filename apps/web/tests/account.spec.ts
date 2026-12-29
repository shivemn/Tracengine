import { randomBytes } from "node:crypto";
import { test, expect } from "@playwright/test";

test("create a private account, opt into history and erase it", async ({
  page,
}) => {
  await page.goto("/");
  const modal = page.getByRole("dialog");
  const press = (name: string | RegExp) =>
    modal.getByRole("button", { name, exact: true }).click({ timeout: 5000 });
  const password = randomBytes(12).toString("hex");
  await page.getByRole("button", { name: "Sign in" }).click({ timeout: 5000 });
  await press("Create account");
  await modal
    .getByLabel("Username")
    .fill("user_" + randomBytes(6).toString("hex"), { timeout: 5000 });
  await modal.getByLabel("Password").fill(password);
  await press("Create account");
  await expect(modal.locator("code")).toBeVisible();
  await press(/saved my key/);
  await press("Close");
  await page.getByRole("button", { name: "Document", exact: true }).click();
  await page.getByLabel("Choose file").setInputFiles({
    name: "private.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("confidential material"),
  });
  const save = page.getByLabel(/Save scan summary/);
  await expect(save).not.toBeChecked();
  await save.check();
  await page
    .getByText("Analyze file", { exact: true })
    .click({ timeout: 5000 });
  await page
    .getByRole("button", { name: /Summary saved to history/ })
    .click({ timeout: 10000 });
  await modal.locator("summary").click();
  await expect(modal.getByText(/Words/)).toBeVisible();
  await expect(modal).not.toContainText(/private.txt|confidential/);
  await press("Clear history");
  await press("Delete all saved scans");
  await expect(modal.getByText(/Words/)).toHaveCount(0);
  await press("Account settings");
  await press("Delete account");
  await modal.getByLabel("Password").fill(password);
  await press("Permanently delete account");
  await expect(page.getByRole("button", { name: "Sign in" })).toBeVisible();
});

test("mobile navigation to signature tool and plans", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await page.goto("/");
  await page.getByRole("button", { name: "Tools" }).click();
  await page
    .getByRole("link", { name: "PDF signature checker", exact: true })
    .first()
    .click({ timeout: 5000 });
  await expect(page).toHaveURL(/pdf-signature-checker\/$/);
  await page.getByRole("button", { name: "Tools" }).click();
  await page.getByRole("button", { name: "Pricing" }).click({ timeout: 5000 });
  await expect(page.getByRole("dialog")).toContainText("Pro");
  expect(
    await page.evaluate(() => document.body.scrollWidth <= innerWidth),
  ).toBeTruthy();
});

test("static crawler responses have unique titles, canonical URLs and structured answers", async ({
  request,
}) => {
  const sitemap = await (await request.get("/sitemap.xml")).text();
  const urls = Array.from(sitemap.matchAll(/<loc>(.*?)<\/loc>/g), (m) => m[1]);
  expect(urls.length).toBe(10);
  const titles = new Set();
  for (const url of urls) {
    const response = await request.get(new URL(url).pathname);
    expect(response.ok()).toBeTruthy();
    const html = await response.text();
    expect(html).toContain('rel="canonical" href="' + url + '"');
    const title = html.match(/<title>(.*?)<\/title>/)?.[1];
    expect(title).toBeTruthy();
    titles.add(title);
    expect(html).toContain("<h1");
    if (new URL(url).pathname !== "/") {
      expect(html).toContain("application/ld+json");
      expect(html).toContain("FAQPage");
    }
  }
  expect(titles.size).toBe(urls.length);
});
