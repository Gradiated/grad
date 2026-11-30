import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { workspace } from "./fake.js";

const meta = {
  title: "Pages/Datasets",
  component: Console,
  args: { path: "/datasets", routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const List: Story = {};

export const Empty: Story = {
  args: { routes: workspace({ "GET /v1/datasets": { data: [], next_cursor: null } }) },
};

export const Detail: Story = {
  name: "Detail / Records, Sources & Imports",
  args: { path: "/datasets/support-prod" },
};

export const DetailBenchmark: Story = {
  name: "Detail / Benchmark Dataset",
  args: { path: "/datasets/math500", routes: workspace({ "GET /v1/sources": { data: [], next_cursor: null }, "GET /v1/imports": { data: [], next_cursor: null } }) },
};
