"""Import status and dataset readiness share one wait budget (issue #247)."""

from __future__ import annotations

import time
import unittest

import httpx

from _fakes import FakeClock, make_client, problem, timed_out

from grad import Grad, WaitTimeoutError

STATUS = "GET /v1/imports/imp_1"
RUNNING = {"id": "imp_1", "dataset": "logs", "status": "running"}
COMPLETED = {**RUNNING, "status": "completed", "dataset_version": 2}


class ImportWaitTests(unittest.TestCase):
    def test_expired_wait_never_starts_another_poll(self) -> None:
        for timeout, polls in [(-1, 0), (0, 0), (0.25, 1)]:
            with self.subTest(timeout=timeout):
                client, sender, _ = make_client({STATUS: RUNNING})
                with client, self.assertRaisesRegex(WaitTimeoutError, f"after {timeout:g}s"):
                    client.imports.wait("imp_1", timeout=timeout)
                self.assertEqual(sender.paths(), [STATUS] * polls)

    def test_last_known_job_survives_a_stalled_poll(self) -> None:
        client, sender, _ = make_client({STATUS: [RUNNING, timed_out()]})
        with client, self.assertRaises(WaitTimeoutError) as ctx:
            client.imports.wait("imp_1", timeout=0.75)
        self.assertEqual(sender.paths(), [STATUS, STATUS])
        self.assertEqual(ctx.exception.resource.status, "running")

    def test_readiness_uses_only_the_remaining_time(self) -> None:
        clock = FakeClock()
        requests = []

        def send(request: httpx.Request) -> httpx.Response:
            timeout = request.extensions["timeout"]["read"]
            requests.append((request.url.path, timeout))
            if len(requests) == 1:
                clock.now += 0.75
                return httpx.Response(200, json=COMPLETED)
            clock.now += timeout
            raise httpx.ReadTimeout("stalled")

        with Grad(api_key="grad_test_key", _http_transport=httpx.MockTransport(send), _clock=clock, _env={}, timeout=1) as client:
            with self.assertRaises(WaitTimeoutError) as ctx:
                client.imports.wait("imp_1", timeout=1.25)
        self.assertEqual(requests, [("/v1/imports/imp_1", 1), ("/v1/datasets/logs", 0.5)])
        self.assertEqual(ctx.exception.resource.dataset_version, 2)

    def test_no_readiness_request_after_deadline(self) -> None:
        def finish(_request):
            clock.now += 0.25
            return COMPLETED

        client, sender, clock = make_client({STATUS: finish})
        with client, self.assertRaises(WaitTimeoutError):
            client.imports.wait("imp_1", timeout=0.25)
        self.assertEqual(sender.paths(), [STATUS])

    def test_stalled_status_poll_is_bounded_without_changing_normal_retries(self) -> None:
        clock = FakeClock()
        timeouts = []

        def send(request: httpx.Request) -> httpx.Response:
            timeout = request.extensions["timeout"]["read"]
            timeouts.append(timeout)
            if len(timeouts) == 3:
                return httpx.Response(200, json=RUNNING)
            clock.now += timeout
            raise httpx.ReadTimeout("stalled")

        with Grad(api_key="grad_test_key", _http_transport=httpx.MockTransport(send), _clock=clock, _env={}) as client:
            with self.assertRaises(WaitTimeoutError):
                client.imports.wait("imp_1", timeout=0.25)
            self.assertEqual(timeouts, [0.25])
            self.assertEqual(client.imports.get("imp_1").status, "running")
            self.assertEqual(timeouts, [0.25, 60, 60])

    def test_trickling_body_cannot_extend_the_wait(self) -> None:
        class Trickle(httpx.SyncByteStream):
            def __iter__(self):
                for _ in range(30):
                    time.sleep(0.025)
                    yield b" "
                yield b'{"id":"imp_1","dataset":"logs","status":"completed"}'

        def send(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "application/json"}, stream=Trickle())

        with Grad(api_key="grad_test_key", _http_transport=httpx.MockTransport(send), _env={}) as client:
            start = time.monotonic()
            with self.assertRaises(WaitTimeoutError):
                client.imports.wait("imp_1", timeout=0.15)
            self.assertLess(time.monotonic() - start, 0.5)

    def test_retry_after_applies_to_transport_and_poll_retries(self) -> None:
        for retries in (0, 2):
            for status in (429, 503):
                with self.subTest(retries=retries, status=status):
                    busy = problem(status, "busy", **{"retry-after": "10"})
                    client, sender, clock = make_client({STATUS: busy}, max_retries=retries)
                    with client, self.assertRaises(WaitTimeoutError):
                        client.imports.wait("imp_1", timeout=3)
                    self.assertEqual(sender.paths(), [STATUS])
                    self.assertEqual(clock.sleeps, [3])

    def test_408_on_readiness_retries_without_restarting_status(self) -> None:
        dataset = "GET /v1/datasets/logs"
        routes = {STATUS: COMPLETED, dataset: [problem(408, "timeout"), {"id": "ds_1", "name": "logs", "version": 2, "ready_version": 2}]}
        client, sender, clock = make_client(routes, max_retries=1)
        with client:
            self.assertEqual(client.imports.wait("imp_1", timeout=1).status, "completed")
        self.assertEqual(sender.paths(), [STATUS, dataset, dataset])
        self.assertEqual(clock.sleeps, [0.375])

    def test_408_after_transport_retries_is_transient(self) -> None:
        client, sender, _ = make_client({STATUS: [problem(408, "timeout"), {**RUNNING, "status": "completed"}]}, max_retries=0)
        with client:
            self.assertEqual(client.imports.wait("imp_1", timeout=2).status, "completed")
        self.assertEqual(sender.paths(), [STATUS, STATUS])
