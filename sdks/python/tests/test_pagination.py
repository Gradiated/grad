"""Pagination safety: a server that repeats ``next_cursor`` or returns empty pages cannot loop the SDK.

Regression for the round-3 host OOM, where a fake endpoint that always returned the same
``next_cursor`` made an unguarded pager buffer pages until the kernel killed it.
"""

from __future__ import annotations

import copy
import pickle
import unittest
from typing import Any

from _fakes import FakeSender, fixture, json_reply, make_client

import grad
from grad import PaginationLoopError
from grad._models import CursorTrail

RUNS_PAGE = fixture("python-runs-page.json")
RECORDS_PAGE = fixture("python-dataset-records-page.json")
METRICS_PAGE = fixture("python-metrics-page.json")
CKPTS_PAGE = fixture("python-checkpoints-page.json")


def with_cursor(page: dict[str, Any], cursor: str | None) -> dict[str, Any]:
    out = copy.deepcopy(page)
    out["next_cursor"] = cursor
    return out


def looping(page: dict[str, Any]) -> dict[str, Any]:
    """A page that always points at the same cursor (the fake repeats it at most MAX_REQUESTS times)."""
    return with_cursor(page, "cur_same")


class SyncPaginationTests(unittest.TestCase):
    def test_list_raises_on_repeated_cursor_after_yielding_pages(self) -> None:
        client, sender, _ = make_client({"GET /v1/runs": json_reply(looping(RUNS_PAGE))})
        seen = []
        with self.assertRaises(PaginationLoopError) as ctx:
            for run in client.runs.list():
                seen.append(run)
        self.assertIsInstance(ctx.exception, grad.GradError)
        self.assertEqual(ctx.exception.cursor, "cur_same")
        self.assertEqual(ctx.exception.code, "pagination_loop")
        self.assertIn("cur_same", str(ctx.exception))
        # First page (cursor=None), then cur_same once; the repeat is refused before a third request.
        self.assertEqual(len(sender.sent), 2)
        self.assertEqual(len(seen), 2 * len(RUNS_PAGE["data"]))

    def test_cursor_cycle_across_pages_is_detected(self) -> None:
        pages = [with_cursor(RUNS_PAGE, "a"), with_cursor(RUNS_PAGE, "b"), with_cursor(RUNS_PAGE, "a")]
        client, sender, _ = make_client({"GET /v1/runs": [json_reply(p) for p in pages]})
        with self.assertRaises(PaginationLoopError):
            list(client.runs.list())
        self.assertEqual(len(sender.sent), 3)

    def test_empty_page_with_cursor_ends_the_walk(self) -> None:
        empty = {"data": [], "next_cursor": "cur_more"}
        client, sender, _ = make_client({"GET /v1/runs": [json_reply(with_cursor(RUNS_PAGE, "c1")), json_reply(empty)]})
        page = client.runs.list()
        items = list(page)
        self.assertEqual(len(items), len(RUNS_PAGE["data"]))
        self.assertEqual(len(sender.sent), 2)
        last = list(page.iter_pages())[-1]
        self.assertFalse(last.has_more)

    def test_next_page_is_repeatable_on_the_same_page(self) -> None:
        client, sender, _ = make_client({"GET /v1/runs": [json_reply(with_cursor(RUNS_PAGE, "c1")), json_reply(with_cursor(RUNS_PAGE, None))]})
        page = client.runs.list()
        self.assertIsNotNone(page.next_page())
        self.assertIsNotNone(page.next_page())  # asking the same page twice is not a loop

    def test_standalone_pages_can_be_copied_and_pickled(self) -> None:
        page = grad.Page([1], None)
        for restored in (copy.deepcopy(page), pickle.loads(pickle.dumps(page))):
            self.assertEqual(restored.to_list(), [1])

    def test_existing_trail_is_respected(self) -> None:
        trail = CursorTrail("runs")
        trail.follow("a", [1])
        page = grad.Page([2], "a", lambda _: grad.Page([3], None), trail=trail)
        with self.assertRaises(PaginationLoopError):
            page.next_page()

    def test_independent_roots_can_share_a_seeded_trail(self) -> None:
        trail = CursorTrail("runs")
        trail.follow("a", [1])
        for _ in range(2):
            page = grad.Page([2], "b", lambda _: grad.Page([3], None), trail=trail)
            self.assertEqual(page.to_list(), [2, 3])

    def test_a_list_can_be_walked_again(self) -> None:
        pages = [with_cursor(RUNS_PAGE, "c1"), with_cursor(RUNS_PAGE, "c2"), with_cursor(RUNS_PAGE, None)]
        # The second walk reuses the first page and fetches c1 and c2 again.
        client, sender, _ = make_client({"GET /v1/runs": [json_reply(p) for p in pages + pages[1:]]})
        page = client.runs.list()
        first = [run.id for run in page]
        self.assertEqual([run.id for run in page.to_list()], first)
        self.assertEqual(len(first), 3 * len(RUNS_PAGE["data"]))
        self.assertEqual([s.query.get("cursor") for s in sender.sent], [None, ["c1"], ["c2"], ["c1"], ["c2"]])

    def test_interleaved_walks_can_use_different_page_boundaries(self) -> None:
        # The first walk follows a -> b -> z. The second follows a -> c -> b.
        pages = [with_cursor(RUNS_PAGE, cursor) for cursor in ("a", "b", "z", "c", "b", None, None)]
        client, sender, _ = make_client({"GET /v1/runs": [json_reply(p) for p in pages]})
        root = client.runs.list()
        first = root.iter_pages()
        self.assertIs(next(first), root)
        self.assertEqual(next(first).next_cursor, "b")
        self.assertEqual(next(first).next_cursor, "z")
        self.assertEqual([p.next_cursor for p in root.iter_pages()], ["a", "c", "b", None])
        self.assertEqual([p.next_cursor for p in first], [None])
        self.assertEqual(len(sender.sent), 7)

    def test_branch_from_a_later_page_keeps_only_ancestor_cursors(self) -> None:
        # Two calls from page a fetch b independently. Only the second branch cycles back to a.
        pages = [with_cursor(RUNS_PAGE, cursor) for cursor in ("a", "b", "c", None, "d", "c", "a")]
        client, sender, _ = make_client({"GET /v1/runs": [json_reply(p) for p in pages]})
        a = client.runs.list().next_page()
        assert a is not None
        self.assertEqual([p.next_cursor for p in a.iter_pages()], ["b", "c", None])
        with self.assertRaises(PaginationLoopError) as ctx:
            list(a.iter_pages())
        self.assertEqual(ctx.exception.cursor, "a")
        self.assertEqual(len(sender.sent), 7)

    def test_dataset_records_and_metrics_raise_on_repeated_cursor(self) -> None:
        client, sender, _ = make_client(
            {
                "GET /v1/datasets/support/records": json_reply(looping(RECORDS_PAGE)),
                "GET /v1/runs/run_x/metrics": json_reply(looping(METRICS_PAGE)),
            }
        )
        with self.assertRaises(PaginationLoopError):
            list(client.datasets.records("support"))
        with self.assertRaises(PaginationLoopError):
            list(client.runs.metrics("run_x"))
        self.assertEqual(len(sender.sent), 4)

    def test_filtered_metrics_follow_empty_pages(self) -> None:
        empty = {**METRICS_PAGE, "data": []}
        first = {**METRICS_PAGE, "data": [{**METRICS_PAGE["data"][0], "step": 101}]}
        last = {**METRICS_PAGE, "data": [{**METRICS_PAGE["data"][0], "step": 102}]}
        pages = [with_cursor(empty, "c1"), with_cursor(empty, "c2"), with_cursor(first, "c3"), with_cursor(empty, "c4"), last]
        client, sender, _ = make_client({"GET /v1/runs/run_x/metrics": [json_reply(p) for p in pages]})

        self.assertEqual([m.step for m in client.runs.metrics("run_x", after_step=100)], [101, 102])
        self.assertEqual([s.query.get("cursor") for s in sender.sent], [None, ["c1"], ["c2"], ["c3"], ["c4"]])
        self.assertTrue(all(s.query["after_step"] == ["100"] for s in sender.sent))

    def test_filtered_metrics_without_matches_stop_at_the_last_page(self) -> None:
        empty = {**METRICS_PAGE, "data": []}
        client, sender, _ = make_client(
            {"GET /v1/runs/run_x/metrics": [json_reply(with_cursor(empty, "c1")), json_reply(empty)]}
        )

        self.assertEqual(list(client.runs.metrics("run_x", after_step=100)), [])
        self.assertEqual(len(sender.sent), 2)

    def test_filtered_metrics_detect_repeated_cursors_on_empty_pages(self) -> None:
        empty = {**METRICS_PAGE, "data": [], "next_cursor": "same"}
        client, sender, _ = make_client({"GET /v1/runs/run_x/metrics": json_reply(empty)})

        with self.assertRaises(PaginationLoopError):
            list(client.runs.metrics("run_x", after_step=0))
        self.assertEqual(len(sender.sent), 2)

    def test_unfiltered_metrics_still_stop_on_an_empty_page(self) -> None:
        empty = {**METRICS_PAGE, "data": [], "next_cursor": "more"}
        client, sender, _ = make_client({"GET /v1/runs/run_x/metrics": json_reply(empty)})

        self.assertEqual(list(client.runs.metrics("run_x")), [])
        self.assertEqual(len(sender.sent), 1)

    def test_collect_all_helpers_raise_instead_of_buffering_forever(self) -> None:
        run_id = "run_x"
        client, sender, _ = make_client({f"GET /v1/runs/{run_id}/checkpoints": json_reply(looping(CKPTS_PAGE))})
        with self.assertRaises(PaginationLoopError):
            client.runs.checkpoints(run_id)
        self.assertEqual(len(sender.sent), 2)

    def test_collect_all_is_bounded_even_with_fresh_cursors(self) -> None:
        counter = iter(range(10_000))

        def handler(request: Any) -> Any:
            return json_reply(with_cursor(RUNS_PAGE, f"c{next(counter)}"))

        client, sender, _ = make_client(handler=handler)
        with self.assertRaises(PaginationLoopError) as ctx:
            client.runs.list().to_list(max_items=5)
        self.assertIn("more than 5 items", str(ctx.exception))
        self.assertLessEqual(len(sender.sent), 6)

    def test_page_without_fetcher_stops(self) -> None:
        page = grad.Page([1, 2], "cur")
        self.assertTrue(page.has_more)
        self.assertIsNone(page.next_page())
        self.assertEqual(page.to_list(), [1, 2])

    def test_fakes_are_finite(self) -> None:
        sender = FakeSender({"GET /x": json_reply({})})
        self.assertGreater(sender.MAX_REQUESTS, 0)
        client, sender, _ = make_client({"GET /v1/runs": json_reply(looping(RUNS_PAGE))})
        sender.MAX_REQUESTS = 1
        with self.assertRaises(AssertionError):
            list(client.runs.list())


if __name__ == "__main__":
    unittest.main()
