"""Import status and dataset readiness share one wait budget (issue #247)."""

from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from _fakes import FakeClock, Reply, fixture, make_client, problem, timed_out

from grad._login import CliLogin
from grad import AuthenticationError, Grad, GradConfigError, ImportFailedError, InvalidResponseError, NotFoundError, WaitTimeoutError

STATUS = "GET /v1/imports/imp_1"
RUNNING = {"id": "imp_1", "dataset": "logs", "status": "running"}
COMPLETED = {**RUNNING, "status": "completed", "dataset_version": 2}


class ResourceWaitTests(unittest.TestCase):
    def test_scheduled_sleep_allows_one_final_status_read(self) -> None:
        pending = {"id": "ds", "name": "logs", "version": 2, "ready_version": 1}
        for path, initial, final, wait in [
            ("GET /v1/datasets/logs", pending, {**pending, "ready_version": 2},
             lambda c, t: c.datasets.wait_ready("logs", timeout=t).ready_version == 2),
            ("GET /v1/runs/run_1", fixture("python-run-queued.json"), fixture("python-run-completed.json"),
             lambda c, t: c.runs.wait("run_1", timeout=t, progress=False).status == "completed"),
            ("GET /v1/evals/eval_1", fixture("python-eval-queued.json"), fixture("python-eval-completed.json"),
             lambda c, t: c.evals.wait("eval_1", timeout=t).status == "completed"),
        ]:
            client, sender, clock = make_client({path: [initial, final]})
            with self.subTest(path=path), client, patch.object(sender, "handle_request", wraps=sender.handle_request) as send:
                for timeout in (-1, 0):
                    with self.assertRaises(WaitTimeoutError):
                        wait(client, timeout)
                self.assertEqual(sender.paths(), [])
                self.assertTrue(wait(client, 0.25))
                self.assertEqual(sender.paths(), [path, path])
                self.assertEqual(clock.sleeps, [0.25])
                self.assertLessEqual(send.call_args.args[0].extensions["timeout"]["read"], 1)

    def test_late_wakeup_consumes_final_read_budget(self) -> None:
        path = "GET /v1/runs/run_1"
        for late in (0.25, 1.0, 1.25):
            client, sender, clock = make_client({path: [
                fixture("python-run-queued.json"), fixture("python-run-completed.json"),
            ]})
            sleep = clock.sleep
            clock.sleep = lambda seconds: sleep(seconds + late)
            with self.subTest(late=late), client, patch.object(sender, "handle_request", wraps=sender.handle_request) as send:
                if late < 1:
                    self.assertEqual(client.runs.wait("run_1", timeout=0.25, progress=False).status, "completed")
                    self.assertLessEqual(send.call_args.args[0].extensions["timeout"]["read"], 1 - late)
                else:
                    with self.assertRaises(WaitTimeoutError) as ctx:
                        client.runs.wait("run_1", timeout=0.25, progress=False)
                    self.assertEqual(ctx.exception.resource.status, "queued")
                    self.assertEqual(sender.paths(), [path])

    def test_final_read_cannot_retry(self) -> None:
        path = "GET /v1/runs/run_1"
        queued = fixture("python-run-queued.json")
        corrupt = Reply(body=b"broken", headers={"content-encoding": "gzip"})
        for reply in (queued, problem(408, "timeout"), problem(503, "busy"), timed_out(), problem(401, "unauthorized"), corrupt):
            client, sender, clock = make_client({path: [queued, reply, fixture("python-run-completed.json")]}, timeout=0.4)
            login = CliLogin("https://api.test", "work", "fixture")
            login._save(("grada_cached", 300), time.monotonic())
            with self.subTest(reply=type(reply)), client, patch.object(
                client._transport, "_login_for", return_value=login
            ), patch.object(login, "_exchange") as exchange, patch.object(sender, "handle_request", wraps=sender.handle_request) as send:
                with self.assertRaises(WaitTimeoutError) as ctx:
                    client.runs.wait("run_1", timeout=0.25, progress=False)
                self.assertEqual(ctx.exception.resource.status, "queued")
                self.assertEqual(sender.paths(), [path, path])
                self.assertEqual(clock.sleeps, [0.25])
                self.assertLessEqual(send.call_args.args[0].extensions["timeout"]["read"], 0.4)
                exchange.assert_not_called()

    def test_final_read_preserves_nontransient_errors(self) -> None:
        path = "GET /v1/runs/run_1"
        client, sender, _ = make_client({path: [fixture("python-run-queued.json"), problem(404, "not_found")]})
        with client, self.assertRaises(NotFoundError):
            client.runs.wait("run_1", timeout=0.25, progress=False)
        self.assertEqual(sender.paths(), [path, path])

    def test_final_read_cannot_start_scoring_or_fetch_an_artifact(self) -> None:
        for path, initial, final, wait in [
            ("GET /v1/evals/eval_1", fixture("python-eval-queued.json"), fixture("python-eval-awaiting.json"),
             lambda c: c.evals.wait("eval_1", timeout=0.25)),
            ("GET /v1/artifact-imports/imp_1", {**RUNNING, "name": "artifact"},
             {**COMPLETED, "name": "artifact", "artifact_id": "art_1"}, lambda c: c.artifacts.wait_import("imp_1", timeout=0.25)),
        ]:
            client, sender, _ = make_client({path: [initial, final]})
            with self.subTest(path=path), client, self.assertRaises(WaitTimeoutError) as ctx:
                wait(client)
            self.assertEqual(ctx.exception.resource.status, final["status"])
            self.assertEqual(sender.paths(), [path, path])

    def test_outage_during_status_poll_never_renews_after_backoff_expires(self) -> None:
        for path, response, wait in [
            ("GET /v1/datasets/logs", {"id": "ds", "name": "logs", "version": 2, "ready_version": 1},
             lambda c: c.datasets.wait_ready("logs", timeout=1)),
            ("POST /v1/datasets/logs/exports", {"id": "export", "status": "queued"},
             lambda c: c.datasets.download("logs", "unused", timeout=1, poll_interval=0.5)),
            ("GET /v1/artifact-imports/imp_1", {**RUNNING, "name": "artifact"},
             lambda c: c.artifacts.wait_import("imp_1", timeout=1)),
        ]:
            client, sender, clock = make_client({path: response})
            login = CliLogin("https://training.example", "work", "fixture-session")
            with self.subTest(path=path), client, patch.object(
                client._transport, "_login_for", side_effect=[None, login]
            ), patch.object(login, "_exchange", side_effect=ConnectionError) as exchange:
                with self.assertRaises(WaitTimeoutError) as ctx:
                    wait(client)
                self.assertIsNotNone(ctx.exception.resource)
                self.assertEqual(exchange.call_count, 1)
                self.assertEqual(sender.paths(), [path])
                self.assertEqual(clock.sleeps, [0.5, 0.5])

    def test_readiness_respects_retry_after_beyond_transport_limit(self) -> None:
        path = "GET /v1/datasets/logs"
        ready = {"id": "ds", "name": "logs", "version": 2, "ready_version": 2}
        for status in (429, 503):
            with self.subTest(status=status):
                busy = problem(status, "busy", **{"retry-after": "120"})
                client, sender, clock = make_client({path: [busy, ready]})
                with client:
                    self.assertEqual(client.datasets.wait_ready("logs", timeout=125).ready_version, 2)
                self.assertEqual(clock.sleeps, [120])
                self.assertEqual(sender.paths(), [path, path])

    def test_corrupt_poll_response_is_retried(self) -> None:
        path = "GET /v1/datasets/logs"
        ready = {"id": "ds", "name": "logs", "version": 2, "ready_version": 2}
        for retries in (0, 1):
            client, sender, _ = make_client({path: [httpx.DecodingError("bad gzip"), ready]}, max_retries=retries)
            with self.subTest(retries=retries), client:
                self.assertEqual(client.datasets.wait_ready("logs", timeout=10).ready_version, 2)
            self.assertEqual(sender.paths(), [path, path])

    def test_persistent_corrupt_status_has_a_bounded_retry_budget(self) -> None:
        path = "GET /v1/datasets/logs"
        for retries in (0, 1, 2):
            client, sender, _ = make_client({path: Reply(body=b"broken", headers={"content-encoding": "gzip"})}, max_retries=retries)
            with self.subTest(retries=retries), client, self.assertRaises(InvalidResponseError) as error:
                client.datasets.wait_ready("logs", timeout=30)
            self.assertIsInstance(error.exception.__cause__, httpx.DecodingError)
            self.assertEqual(sender.paths(), [path] * (1 + max(1, retries)))

    def test_corrupt_error_body_preserves_status(self) -> None:
        path = "GET /v1/datasets/logs"
        for timeout in (30, float("inf")):
            client, sender, _ = make_client({path: Reply(status=404, body=b"broken", headers={"content-encoding": "gzip"})})
            with self.subTest(timeout=timeout), client, self.assertRaises(NotFoundError):
                client.datasets.wait_ready("logs", timeout=timeout)
            self.assertEqual(sender.paths(), [path])

    def test_infinite_poll_delay_requires_a_finite_deadline(self) -> None:
        client, _, clock = make_client({STATUS: RUNNING})
        with client, patch.object(clock, "sleep", side_effect=AssertionError("unbounded sleep")), self.assertRaises(ValueError):
            client.imports.wait("imp_1", timeout=float("inf"), poll_interval=float("inf"))

        client, _, clock = make_client({STATUS: RUNNING})
        with client, self.assertRaises(WaitTimeoutError):
            client.imports.wait("imp_1", timeout=3, poll_interval=float("inf"))
        self.assertEqual(clock.sleeps, [3])

    def test_unbounded_wait_splits_large_retry_after_without_polling_early(self) -> None:
        path = "GET /v1/datasets/logs"
        delay = int(threading.TIMEOUT_MAX) + 123
        busy = problem(503, "busy", **{"retry-after": str(delay)})
        ready = {"id": "ds", "name": "logs", "version": 2, "ready_version": 2}
        client, sender, clock = make_client({path: [busy, ready]})
        with client:
            self.assertEqual(client.datasets.wait_ready("logs", timeout=float("inf")).ready_version, 2)
        self.assertLess(max(clock.sleeps), threading.TIMEOUT_MAX)
        self.assertEqual(sum(clock.sleeps), delay)
        self.assertEqual(sender.paths(), [path, path])

    def test_final_artifact_retry_after_cannot_outlive_wait(self) -> None:
        job = "GET /v1/artifact-imports/imp_1"
        artifact = "GET /v1/artifacts/art_1"
        client, sender, clock = make_client({
            job: {**COMPLETED, "name": "artifact", "artifact_id": "art_1"},
            artifact: problem(503, "busy", **{"retry-after": "120"}),
        })
        with client, self.assertRaises(WaitTimeoutError):
            client.artifacts.wait_import("imp_1", timeout=3)
        self.assertEqual(clock.sleeps, [3])
        self.assertEqual(sender.paths(), [job, artifact])

    def test_initial_readiness_check_retries_login_within_budget(self) -> None:
        path = "GET /v1/datasets/logs"
        client, sender, clock = make_client({path: {"id": "ds", "name": "logs", "version": 2, "ready_version": 2}})
        login = CliLogin("https://training.example", "work", "fixture-session")
        with client, patch.object(client._transport, "_login_for", return_value=login), patch.object(
            login, "_exchange", side_effect=[ConnectionError, ("grada_new", 300)]
        ):
            self.assertEqual(client.datasets.wait_ready("logs", timeout=1).ready_version, 2)
        self.assertEqual(sender.paths(), [path])
        self.assertEqual(clock.sleeps, [0.5])

    def test_expired_budget_skips_initial_status_and_final_artifact_read(self) -> None:
        path = "GET /v1/artifact-imports/imp_1"

        def complete(_request):
            clock.now += 1
            return {**COMPLETED, "name": "artifact", "artifact_id": "art_1"}

        client, sender, clock = make_client({path: complete})
        with client:
            with self.assertRaises(WaitTimeoutError):
                client.datasets.wait_ready("logs", timeout=0)
            with self.assertRaises(WaitTimeoutError):
                client.artifacts.wait_import("imp_1", timeout=0)
            with self.assertRaises(WaitTimeoutError) as ctx:
                client.artifacts.wait_import("imp_1", timeout=1)
        self.assertEqual(ctx.exception.resource.status, "completed")
        self.assertIn("fetching artifact art_1", str(ctx.exception))
        self.assertEqual(sender.paths(), [path])


class ImportWaitTests(unittest.TestCase):
    def test_import_wait_retries_only_temporary_login_failures(self) -> None:
        for failure, retry in [(ConnectionError, True), (TimeoutError, True), (FileNotFoundError, False), (ValueError, False)]:
            client, sender, clock = make_client({STATUS: {**RUNNING, "status": "completed"}})
            login = CliLogin("https://training.example", "work", "fixture-session")
            with self.subTest(failure=failure), client, patch.object(client._transport, "_login_for", return_value=login), patch.object(
                login, "_exchange", side_effect=[failure, ("grada_new", 300)]
            ) as exchange:
                if retry:
                    self.assertEqual(client.imports.wait("imp_1", timeout=5).status, "completed")
                    self.assertEqual(sender.paths(), [STATUS])
                    self.assertEqual(exchange.call_count, 2)
                    self.assertEqual(len(clock.sleeps), 1)
                else:
                    with self.assertRaises(GradConfigError):
                        client.imports.wait("imp_1", timeout=5)
                    self.assertEqual(exchange.call_count, 1)
                    self.assertEqual(clock.sleeps, [])

    def test_persistent_login_outage_exhausts_only_the_wait_budget(self) -> None:
        client, sender, clock = make_client({STATUS: RUNNING})
        login = CliLogin("https://training.example", "work", "fixture-session")
        with client, patch.object(client._transport, "_login_for", return_value=login), patch.object(login, "_exchange", side_effect=ConnectionError):
            with self.assertRaises(WaitTimeoutError):
                client.imports.wait("imp_1", timeout=1)
        self.assertEqual(sender.paths(), [])
        self.assertAlmostEqual(sum(clock.sleeps), 1)

    def test_login_wait_uses_the_poll_budget_before_sending(self) -> None:
        client, sender, _ = make_client({STATUS: RUNNING})
        login = CliLogin("https://training.example", "work", "fixture-session")
        release = threading.Event()

        def renew(_pending):
            release.wait(3)
            return "grada_new", 300

        with client, patch.object(client._transport, "_login_for", return_value=login), patch.object(login, "_exchange", side_effect=renew):
            try:
                with self.assertRaises(WaitTimeoutError):
                    client.imports.wait("imp_1", timeout=0.1)
                self.assertEqual(sender.paths(), [])
                pending = login._pending
            finally:
                release.set()
            self.assertEqual(pending.result(timeout=2), "grada_new")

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

    def test_trickling_body_times_out_and_releases_the_only_connection(self) -> None:
        started = threading.Event()
        stop = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if not started.is_set():
                    started.set()
                    try:
                        for _ in range(100):
                            self.wfile.write(b" ")
                            if stop.wait(0.025):
                                return
                    except ConnectionError:
                        return
                self.wfile.write(b'{"id":"imp_1","dataset":"logs","status":"completed"}')

            def log_message(self, *args: object) -> None:
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            transport = httpx.HTTPTransport(limits=httpx.Limits(max_connections=1))
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                with Grad(api_key="", base_url=url, _http_transport=transport, _env={}, max_retries=0, timeout=1) as client:
                    with self.assertRaises(WaitTimeoutError):
                        client.imports.wait("imp_1", timeout=0.3)
                    self.assertTrue(started.is_set())
                    self.assertEqual(client.imports.get("imp_1").status, "completed")
            finally:
                stop.set()
                server.shutdown()
                thread.join()

    def test_terminal_answers_at_deadline_are_honored(self) -> None:
        def finish(_request):
            clock.now += 1
            return answer

        for answer in ({**RUNNING, "status": "failed"}, {**RUNNING, "status": "completed"}):
            client, _, clock = make_client({STATUS: finish})
            with client, self.subTest(status=answer["status"]):
                if answer["status"] == "failed":
                    with self.assertRaises(ImportFailedError):
                        client.imports.wait("imp_1", timeout=1)
                else:
                    self.assertEqual(client.imports.wait("imp_1", timeout=1).status, "completed")

        answer = {"id": "ds_1", "name": "logs", "version": 2, "ready_version": 2}
        client, _, clock = make_client({STATUS: COMPLETED, "GET /v1/datasets/logs": finish})
        with client:
            self.assertEqual(client.imports.wait("imp_1", timeout=1).status, "completed")

    def test_login_poll_replays_without_reading_rejected_body(self) -> None:
        class Unreadable(httpx.SyncByteStream):
            def __iter__(self):
                raise AssertionError("a stalled 401 body must not delay replay")

        login = CliLogin("https://api.test", "work", "fixture")
        login._save(("grada_old", 300), time.monotonic())
        seen = []
        rejected = httpx.Response(401, stream=Unreadable())

        def send(request):
            seen.append(request.headers["authorization"])
            if len(seen) == 1:
                return rejected
            return httpx.Response(200, json={**RUNNING, "status": "completed"})

        with Grad(api_key="", base_url="https://api.test", _env={}, _http_transport=httpx.MockTransport(send)) as client:
            client._transport._login = login
            with patch.object(login, "_exchange", return_value=("grada_new", 300)):
                self.assertEqual(client.imports.wait("imp_1", timeout=2).status, "completed")
        self.assertTrue(rejected.is_closed)
        self.assertEqual(seen, ["Bearer grada_old", "Bearer grada_new"])

    def test_final_poll_401_evicts_grant_before_body_read(self) -> None:
        login = CliLogin("https://api.test", "work", "fixture")
        login._save(("grada_old", 300), time.monotonic())

        class FinalBody(httpx.SyncByteStream):
            def __iter__(self):
                if login._grant is not None:
                    raise AssertionError("401 headers must invalidate the replacement immediately")
                yield b"{}"

        replies = iter([httpx.Response(401), httpx.Response(401, stream=FinalBody())])
        with Grad(api_key="", base_url="https://api.test", _env={}, _http_transport=httpx.MockTransport(lambda req: next(replies))) as client:
            client._transport._login = login
            with patch.object(login, "_exchange", return_value=("grada_new", 300)) as exchange:
                with self.assertRaises(AuthenticationError):
                    client.imports.wait("imp_1", timeout=2)
                exchange.assert_called_once()

    def test_error_headers_survive_a_truncated_body(self) -> None:
        client, _, _ = make_client({STATUS: Reply(status=401, error=timed_out())})
        with client, self.assertRaises(AuthenticationError):
            client.imports.wait("imp_1", timeout=1)
        busy = Reply(status=503, headers={"retry-after": "10"}, error=timed_out())
        client, sender, _ = make_client({STATUS: busy})
        with client, self.assertRaises(WaitTimeoutError):
            client.imports.wait("imp_1", timeout=1)
        self.assertEqual(sender.paths(), [STATUS])

    def test_early_socket_timeout_is_retried(self) -> None:
        client, _, _ = make_client({STATUS: [TimeoutError(), {**RUNNING, "status": "completed"}]})
        with client:
            self.assertEqual(client.imports.wait("imp_1", timeout=2).status, "completed")

    def test_unbounded_wait_keeps_normal_http_timeout(self) -> None:
        def send(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.extensions["timeout"]["read"], 3)
            return httpx.Response(200, json={**RUNNING, "status": "completed"})

        with Grad(api_key="grad_test_key", _http_transport=httpx.MockTransport(send), _env={}, timeout=3) as client:
            for timeout in (float("inf"), threading.TIMEOUT_MAX * 2):
                with self.subTest(timeout=timeout):
                    self.assertEqual(client.imports.wait("imp_1", timeout=timeout).status, "completed")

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

    def test_deadline_during_close_cannot_shutdown_a_released_socket(self) -> None:
        from unittest.mock import Mock

        closing = threading.Event()
        resume = threading.Event()
        finished = threading.Event()
        network = Mock()
        traces = []

        class Body(httpx.SyncByteStream):
            def __iter__(self):
                yield b"{}"

            def close(self) -> None:
                closing.set()
                resume.wait(3)
                finished.set()

        def send(request: httpx.Request) -> httpx.Response:
            traces.append(request.extensions["trace"])
            return httpx.Response(200, stream=Body(), extensions={"network_stream": network})

        with Grad(api_key="grad_test_key", _http_transport=httpx.MockTransport(send), _env={}) as client:
            try:
                with self.assertRaises(WaitTimeoutError):
                    client.imports.wait("imp_1", timeout=0.3)
                self.assertTrue(closing.is_set())
                network.get_extra_info.return_value.shutdown.assert_not_called()
                trace = traces[0]
                trace("http11.response_closed.started", {})
                for event in ("connection.connect_tcp.started", "connection.start_tls.started"):
                    with self.assertRaises(TimeoutError):
                        trace(event, {})
            finally:
                resume.set()
                finished.wait(2)

    def test_deadline_cancels_trickling_headers_through_a_proxy(self) -> None:
        from grad.deployed import Slots, timed_request

        disconnected = threading.Event()
        stop = threading.Event()

        class Proxy(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                try:
                    self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Trickle: ")
                    while not stop.wait(0.025):
                        self.wfile.write(b"x")
                except ConnectionError:
                    disconnected.set()

            def log_message(self, *args: object) -> None:
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            proxy = httpx.HTTPTransport(proxy=f"http://127.0.0.1:{server.server_port}")
            try:
                with httpx.Client(base_url="http://example.test", mounts={"http://example.test": proxy}, trust_env=False) as http:
                    with self.assertRaises(TimeoutError):
                        timed_request(
                            http, "GET", "/status", headers={}, content=None,
                            deadline=time.monotonic() + 0.3, slots=Slots(1), attempt_timeout=2,
                        )
                    self.assertTrue(disconnected.wait(1))
            finally:
                stop.set()
                server.shutdown()
                thread.join()

    def test_late_tcp_connect_is_closed_before_tls(self) -> None:
        import socket
        from unittest.mock import patch

        from grad.deployed import Slots, timed_request

        slots = Slots(1)
        connecting = threading.Event()
        resume = threading.Event()

        def connect(*args, **kwargs):
            connecting.set()
            resume.wait(3)
            return sock

        with (
            socket.socket() as sock,
            httpx.Client(trust_env=False) as http,
            patch("socket.create_connection", connect),
            patch("grad.deployed._pending_stream") as lookup,
        ):
            try:
                with self.assertRaises(TimeoutError):
                    timed_request(
                        http, "GET", "https://example.test/status", headers={}, content=None,
                        deadline=time.monotonic() + 0.3, slots=slots, attempt_timeout=1,
                    )
                self.assertTrue(connecting.is_set())
                lookup.assert_not_called()  # No HTTP request has claimed this socket yet.
            finally:
                resume.set()
            # Wait for the worker to exit, keeping a reference so GC cannot hide a leak.
            slots.acquire(deadline=time.monotonic() + 2)
            slots.release()
            self.assertEqual(sock.fileno(), -1)

    def test_deadline_rejects_multiplexed_requests_before_sending_headers(self) -> None:
        from grad import GradConfigError

        def send(request: httpx.Request) -> httpx.Response:
            request.extensions["trace"]("http2.send_request_headers.started", {"stream_id": 1})
            self.fail("a timed request cannot take ownership of an HTTP/2 connection")

        with Grad(api_key="grad_test_key", _http_transport=httpx.MockTransport(send), _env={}) as client:
            with self.assertRaisesRegex(GradConfigError, "HTTP/1.1"):
                client.imports.wait("imp_1", timeout=1)
            self.assertEqual(client._transport._poll_slots.in_use, 0)

    def test_prematurely_closed_response_is_retried(self) -> None:
        def send(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                response = httpx.Response(200, stream=httpx.ByteStream(b""))
                response.close()
                return response
            return httpx.Response(200, json={**RUNNING, "status": "completed"})

        calls = 0
        with Grad(api_key="grad_test_key", _http_transport=httpx.MockTransport(send), _clock=FakeClock(), _env={}) as client:
            self.assertEqual(client.imports.wait("imp_1", timeout=1).status, "completed")
        self.assertEqual(calls, 2)
