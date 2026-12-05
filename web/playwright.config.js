import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  globalSetup: './tests/serve-fixture.js',
  use: { baseURL: 'http://127.0.0.1:5179', channel: process.env.YOLO_TEST_BROWSER || undefined },
});
