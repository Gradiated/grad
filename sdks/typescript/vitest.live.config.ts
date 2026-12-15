import { defineConfig } from "vitest/config";

// Live tests against grad-test-stack (they skip when the binary is missing).
export default defineConfig({
  test: {
    environment: "node",
    include: ["test/live/**/*.live.test.ts"],
    fileParallelism: false,
    testTimeout: 300_000,
    hookTimeout: 600_000,
  },
});
