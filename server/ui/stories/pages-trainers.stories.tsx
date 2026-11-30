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
  name: "Detail / Running a Loop",
  args: { path: `/trainers/${idOf(TRAINERS.ready)}` },
};

export const Queued: Story = {
  name: "Detail / Queued",
  args: { path: `/trainers/${idOf(TRAINERS.queued)}` },
};

export const ParkedNearCap: Story = {
  name: "Detail / Parked Near Cap",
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
