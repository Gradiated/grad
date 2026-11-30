import type { StorybookConfig } from "@storybook/react-vite";

// Component and page-state catalogue, built from ../vite.config.ts
// (so the @sdk alias and JSX settings match the app). `pnpm storybook`.
const config: StorybookConfig = {
  framework: "@storybook/react-vite",
  stories: ["../stories/**/*.stories.tsx"],
  staticDirs: ["../public"],
  core: { disableTelemetry: true },
};

export default config;
