import { execFileSync, spawnSync } from "node:child_process";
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
test("experimental Python analysis is optional and separate from attribution", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Code", exact: true }).click();
  await page.getByLabel("Choose file").setInputFiles({
    name: "stats.py",
    mimeType: "text/plain",
    buffer: Buffer.from(
      Array.from(
        { length: 16 },
        (_, i) => "value_" + i + " = " + i + " * 2",
      ).join("\n"),
    ),
  });
  const toggle = page.getByRole("checkbox", { name: /experimental AI/ });
  await expect(toggle).not.toBeChecked();
  await toggle.check();
  await page.getByRole("button", { name: "Analyze file" }).click();
  await expect(page.getByText(/of 1 assessed files/)).toBeVisible({
    timeout: 12000,
  });
  await expect(page.getByText(/No line attribution/)).toBeVisible();
  await page.getByRole("button", { name: "Clear" }).click();
  await expect(toggle).toHaveCount(0);
});

test("the local image model and copy-move overlay run on a single upload", async ({
  page,
}) => {
  const buffer = execFileSync("python", [
    "-c",
    `
import sys
import numpy as np
from PIL import Image
rgb=np.random.default_rng(7).integers(0,256,(400,480,3),dtype=np.uint8)
rgb[30:182,260:412]=rgb[210:362,40:192]
Image.fromarray(rgb).save(sys.stdout.buffer,"JPEG",quality=82)
`,
  ]);
  await page.goto("/");
  await page
    .getByLabel("Choose file")
    .setInputFiles({ name: "scan.jpg", mimeType: "image/jpeg", buffer });
  await page.getByRole("checkbox", { name: /experimental AI/ }).check();
  await page.getByRole("button", { name: "Analyze file" }).click();
  await expect(page.getByAltText("Repeated regions")).toBeVisible({
    timeout: 15000,
  });
  await expect(page.getByText("Tracengine image model")).toBeVisible();
  await expect(page.getByText(/image-v[12] score/)).toBeVisible();
  await page.getByRole("button", { name: "Submitted", exact: true }).click();
  await expect(page.getByAltText("Submitted")).toBeVisible();
});

test("OCR preview is local to the report and excluded from JSON", async ({
  page,
}) => {
  test.skip(
    spawnSync("tesseract", ["--version"]).status !== 0,
    "Requires local Tesseract",
  );
  const buffer = execFileSync("python", [
    "-c",
    `
import io,sys
from PIL import Image,ImageDraw,ImageFont
im=Image.new("RGB",(1024,300),"white")
ImageDraw.Draw(im).text((60,80),"INVOICE 7300",font=ImageFont.load_default(size=68),fill="black")
b=io.BytesIO()
im.save(b,"PDF",resolution=150)
sys.stdout.buffer.write(b.getvalue())
`,
  ]);
  await page.goto("/");
  await page.getByRole("button", { name: "Document", exact: true }).click();
  await page
    .getByLabel("Choose file")
    .setInputFiles({ name: "bill.pdf", mimeType: "application/pdf", buffer });
  await page.getByRole("button", { name: "Analyze file" }).click();
  await page.getByText("Review OCR text").click({ timeout: 15000 });
  await expect(page.getByText("INVOICE 7300")).toBeVisible();
  const waiting = page.waitForEvent("download");
  await page.getByText("Export summary").click();
  const raw = await readFile(await (await waiting).path(), "utf8");
  expect(JSON.parse(raw).ocr_preview).toBeUndefined();
  expect(raw).not.toContain("7300");
});

for (const version of ["v3", "v4", "v5", "v6", "v6.1"]) {
  test(
    version + " requires an explicit choice on enabled servers",
    async ({ page }) => {
      test.skip(
        process.env["TRACENGINE_" + version.toUpperCase().replace(".", "")] !==
          "1",
        "Optional encoder required",
      );
      const buffer = execFileSync("python", [
        "-c",
        `
import sys
import numpy as np
from PIL import Image
Image.fromarray(np.random.default_rng(1).integers(0,256,(320,320,3),dtype=np.uint8)).save(sys.stdout.buffer,'PNG')
`,
      ]);
      await page.goto("/");
      await page
        .getByLabel("Choose file")
        .setInputFiles({ name: "photo.png", mimeType: "image/png", buffer });
      const select = page.getByRole("combobox", { name: /Image detector/ });
      await expect(select).toHaveCount(0);
      await page.getByRole("checkbox", { name: /experimental AI/ }).check();
      await expect(select).toHaveValue("v2");
      await select.selectOption(version);
      await page.getByRole("button", { name: "Analyze file" }).click();
      await expect(
        page.getByText(new RegExp("image-" + version + " (score|abstained)")),
      ).toBeVisible({
        timeout: 15000,
      });
      await page.getByRole("button", { name: "Clear", exact: true }).click();
      await expect(select).toHaveCount(0);
    },
  );
}
