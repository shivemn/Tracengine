import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "./tests",
  workers: 1,
  timeout: 60000,
  use: {
    baseURL: "http://127.0.0.1:8013",
    launchOptions: { executablePath: process.env.CHROMIUM_PATH },
  },
  webServer: {
    command:
      "python -m uvicorn tracengine.main:app --app-dir services/api --port 8013",
    cwd: "../..",
    url: "http://127.0.0.1:8013/api/health",
    env: { TRACENGINE_DB: "artifacts/browser-tests.db" },
    reuseExistingServer: false,
  },
});
