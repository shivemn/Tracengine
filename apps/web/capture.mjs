// Local-only browser rendering for the v3 screenshot benchmark.
import { chromium } from "@playwright/test";
import { readdir, readFile } from "node:fs/promises";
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
  for (const name of (await readdir(folder))
    .filter((n) => n.endsWith(".input.png"))
    .sort()) {
    const url =
      "data:image/png;base64," +
      (await readFile(join(folder, name))).toString("base64");
    await page.locator("img").evaluate(async (image, src) => {
      image.src = src;
      await image.decode();
    }, url);
    await page.screenshot({
      path: join(folder, name.replace(".input.png", ".screen.png")),
    });
  }
} finally {
  await browser.close();
}
