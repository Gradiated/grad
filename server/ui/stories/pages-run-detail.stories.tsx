import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { checkpointsFor, never, problem, RUNS, workspace } from "./fake.js";

const idOf = (r: Record<string, unknown>) => String(r.id);

const meta = {
  title: "Pages/Run Detail",
  component: Console,
  args: { path: `/runs/${idOf(RUNS.finished)}`, routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const Finished: Story = {};

export const TrainingLive: Story = {
  name: "Training (Live)",
  args: { path: `/runs/${idOf(RUNS.training)}` },
};

export const WaitingForGpu: Story = {
  name: "Waiting for GPU",
  args: { path: `/runs/${idOf(RUNS.waiting)}` },
};

export const InterruptedAndResumed: Story = {
  name: "Interrupted & Resumed",
  args: { path: `/runs/${idOf(RUNS.interrupted)}` },
};

export const Failed: Story = {
  args: { path: `/runs/${idOf(RUNS.failed)}` },
};

export const StoppedAtCap: Story = {
  name: "Stopped at Cap",
  args: { path: `/runs/${idOf(RUNS.capped)}` },
};

export const StoppedOutOfBalance: Story = {
  name: "Stopped Out of Balance",
  args: { path: `/runs/${idOf(RUNS.outOfBalance)}` },
};

export const ExportableVsStateOnlyCheckpoints: Story = {
  name: "Exportable vs State-Only Checkpoints",
  args: {
    path: `/runs/${idOf(RUNS.finished)}`,
    routes: workspace({
      [`GET /v1/runs/${idOf(RUNS.finished)}/checkpoints`]: checkpointsFor(RUNS.finished, 400, { mixedStateOnly: true }),
    }),
  },
};

export const SaveArtifactModalOpen: Story = {
  name: "Save as Artifact Modal",
  args: {
    path: `/runs/${idOf(RUNS.finished)}`,
    openButton: "Save as artifact",
  },
};

export const CancelModalOpen: Story = {
  name: "Cancel Run Modal",
  args: {
    path: `/runs/${idOf(RUNS.training)}`,
    openButton: "Cancel",
  },
};

export const ResumeModalOpen: Story = {
  name: "Resume Run Modal",
  args: {
    path: `/runs/${idOf(RUNS.capped)}`,
    openButton: "Resume",
  },
};

export const Loading: Story = {
  args: {
    path: `/runs/${idOf(RUNS.finished)}`,
    routes: workspace({ [`GET /v1/runs/${idOf(RUNS.finished)}`]: () => never() }),
  },
};

export const NotFound: Story = {
  name: "Not Found",
  args: {
    path: "/runs/run_missing",
    routes: workspace({ "GET /v1/runs/run_missing": () => problem(404, "run_not_found", "Run 'run_missing' not found.") }),
  },
};
