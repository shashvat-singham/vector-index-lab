import {defineConfig} from "vitest/config";

export default defineConfig({
  test: {include: ["engine/**/*.test.ts"], testTimeout: 180_000}
});
