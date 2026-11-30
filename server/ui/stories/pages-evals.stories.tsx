import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { AWAITING_EVAL, ENV_EVAL_FAIL, ENV_EVAL_PASS, EVAL, RUNNING_EVAL, workspace } from "./fake.js";

const meta = {
  title: "Pages/Evals",
  component: Console,
  args: { path: "/evals", routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const List: Story = {};

export const Empty: Story = {
  args: { routes: workspace({ "GET /v1/evals": { data: [], next_cursor: null } }) },
};

export const DetailSummaryAndFailures: Story = {
  name: "Detail / Summary, Outputs & Failures",
  args: { path: `/evals/${String(EVAL.id)}` },
};

export const DetailEnvGatePassed: Story = {
  name: "Detail / Env Eval & Gate Passed",
  args: { path: `/evals/${String(ENV_EVAL_PASS.id)}` },
};

export const DetailEnvGateFailed: Story = {
  name: "Detail / Regression Gate Failed",
  args: { path: `/evals/${String(ENV_EVAL_FAIL.id)}` },
};

export const DetailRunning: Story = {
  name: "Detail / Running",
  args: { path: `/evals/${String(RUNNING_EVAL.id)}` },
};

export const DetailAwaitingOutputs: Story = {
  name: "Detail / Awaiting Outputs",
  args: { path: `/evals/${String(AWAITING_EVAL.id)}` },
};
