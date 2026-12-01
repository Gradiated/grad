import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { TRAINERS, workspace } from "./fake.js";

const idOf = (r: Record<string, unknown>) => String(r.id);

const meta = {
  title: "Pages/Trainers",
  component: Console,
  args: { path: "/trainers", routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const List: Story = {};

export const Empty: Story = {
  args: { routes: workspace({ "GET /v1/trainers": { data: [], next_cursor: null } }) },
};

export const ReadyLoop: Story = {
  name: "Detail / Live Sampling & RL Metrics",
  args: { path: `/trainers/${idOf(TRAINERS.ready)}` },
};

export const RecentSamplesTab: Story = {
  name: "Detail / Recent Samples Tab",
  args: { path: `/trainers/${idOf(TRAINERS.ready)}?tab=samples` },
};

export const TrainingPhase: Story = {
  name: "Detail / Training Phase Bar",
  args: {
    path: `/trainers/${idOf(TRAINERS.ready)}`,
    routes: workspace({
      [`GET /v1/trainers/${idOf(TRAINERS.ready)}`]: {
        ...TRAINERS.ready,
        sample_queue: { queued: 0, running: 0 },
      },
    }),
  },
};

export const Queued: Story = {
  name: "Detail / Queued",
  args: { path: `/trainers/${idOf(TRAINERS.queued)}` },
};

export const ParkedNearCap: Story = {
  name: "Detail / Paused ($0/hr) Near Cap",
  args: { path: `/trainers/${idOf(TRAINERS.parked)}` },
};

export const Failed: Story = {
  name: "Detail / Failed",
  args: { path: `/trainers/${idOf(TRAINERS.failed)}` },
};

export const CloseModalOpen: Story = {
  name: "Detail / Close Modal",
  args: {
    path: `/trainers/${idOf(TRAINERS.ready)}`,
    openButton: "Close",
  },
};
