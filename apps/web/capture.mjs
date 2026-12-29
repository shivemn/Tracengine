// Local-only browser rendering for screenshot benchmarks.
import { chromium } from "@playwright/test";
import { readdir } from "node:fs/promises";
import { join } from "node:path";
const folder = process.argv[2];
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH,
});
try {
  console.log("Chromium", browser.version());
  const page = await browser.newPage({
    viewport: { width: 480, height: 520 },
    deviceScaleFactor: 1,
  });
  await page.route("**/*", (route) => route.abort());
  await page.setContent(
    `<style>body{margin:0;background:white;color:#1d2532;font:15px sans-serif}header,footer{padding:0 18px;line-height:44px}footer{line-height:36px}img{display:block;width:480px;height:440px;object-fit:cover}</style><header>Photos</header><img alt=""><footer>View photo</footer>`,
  );
  // Use a local file input to avoid copying large data URLs through Playwright.
  await page.evaluate(() => {
    const input = document.createElement("input");
    input.type = "file";
    input.hidden = true;
    document.body.appendChild(input);
  });
  for (const name of (await readdir(folder))
    .filter((n) => n.endsWith(".input.png"))
    .sort()) {
    await page.locator("input").setInputFiles(join(folder, name));
    await page.evaluate(async () => {
      const image = document.querySelector("img");
      const file = document.querySelector("input").files[0];
      const url = URL.createObjectURL(file);
      try {
        image.src = url;
        await image.decode();
      } finally {
        URL.revokeObjectURL(url);
      }
    });
    await page.screenshot({
      path: join(folder, name.replace(".input.png", ".screen.png")),
    });
  }
} finally {
  await browser.close();
}
