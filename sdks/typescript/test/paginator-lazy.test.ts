import { expect, it, vi } from "vitest";
import { Paginator } from "../src/pagination.js";

it("fetches only when the iterator advances and reuses the first page", async () => {
  const fetchPage = vi.fn(async () => ({ data: [1], nextCursor: null }));
  const list = new Paginator(fetchPage);
  const stream = list.pages();
  expect(fetchPage).not.toHaveBeenCalled();
  expect(await stream.next()).toMatchObject({ value: { data: [1] }, done: false });
  expect((await list).data).toEqual([1]);
  expect(fetchPage).toHaveBeenCalledTimes(1);
});
