"""Transport policy: auth, user agent, request ids, retries, redirects, timeouts, error mapping."""

from __future__ import annotations

import json
import unittest

from _fakes import BASE, Reply, fixture_reply, json_reply, make_client, problem, refused, reset, timed_out

import grad
from grad._errors import error_from_response, parse_retry_after
from grad._transport import USER_AGENT, encode_query, quote_path_param


class RequestShapeTests(unittest.TestCase):
    def test_headers_auth_user_agent_and_request_id(self) -> None:
        client, sender, _ = make_client({"GET /v1/base-models": json_reply({"data": []})})
        client.models.list()
        sent = sender.sent[0]
        self.assertEqual(sent.header("Authorization"), "Bearer grad_test_key")
        self.assertEqual(sent.header("User-Agent"), USER_AGENT)
        self.assertTrue(USER_AGENT.startswith("grad-python/"))
        self.assertTrue((sent.header("x-request-id") or "").startswith("req_"))
        self.assertEqual(sent.header("Accept"), "application/json")

    def test_no_auth_header_without_key(self) -> None:
        client, sender, _ = make_client({"GET /v1/base-models": json_reply({"data": []})}, api_key="", base_url="https://grad.internal")
        client.models.list()
        self.assertIsNone(sender.sent[0].header("Authorization"))

    def test_default_headers_and_json_body(self) -> None:
        client, sender, _ = make_client({"POST /v1/datasets": json_reply({"id": "ds", "name": "x"}, 201)}, default_headers={"X-Team": "ml"})
        client.datasets.create("x", metadata={"a": 1})
        sent = sender.sent[0]
        self.assertEqual(sent.header("X-Team"), "ml")
        self.assertEqual(sent.header("Content-Type"), "application/json")
        self.assertEqual(sent.json, {"name": "x", "metadata": {"a": 1}})

    def test_checkpoint_hint_is_scoped_to_one_upload_ticket(self) -> None:
        client, sender, _ = make_client({"POST /v1/uploads": json_reply({}, 201)})
        body = {"purpose": "artifact_import", "execution_identity": "owner", "filename": "recovery",
                "size_bytes": 100, "sha256": "a" * 64}
        client.wire.create_upload(body, x_grad_device_checkpoint="1", idempotency_key="backup")
        client.wire.create_upload(body)
        self.assertEqual(sender.sent[0].header("X-Grad-Device-Checkpoint"), "1")
        self.assertEqual(sender.sent[0].header("Idempotency-Key"), "backup")
        self.assertIsNone(sender.sent[1].header("X-Grad-Device-Checkpoint"))
        self.assertTrue(sender.sent[1].header("Idempotency-Key"))
        self.assertEqual(sender.sent[0].json, body)

    def test_query_encoding(self) -> None:
        self.assertEqual(encode_query({"a": True, "b": False, "c": None, "d": [1, 2], "e": "x y"}), "a=true&b=false&d=1&d=2&e=x+y")
        self.assertEqual(encode_query(None), "")

    def test_path_params_are_quoted_and_dot_segments_rejected(self) -> None:
        self.assertEqual(quote_path_param("a/b c", "id"), "a%2Fb%20c")
        self.assertEqual(quote_path_param("sql@latest", "id"), "sql@latest")
        for bad in ("", ".", ".."):
            with self.assertRaises(ValueError):
                quote_path_param(bad, "id")
        client, sender, _ = make_client({"GET /v1/artifacts/a%2Fb@latest": json_reply(grad_fixture("python-artifact.json"))})
        client.wire.get_artifact("a/b@latest")
        self.assertIn("/v1/artifacts/a%2Fb@latest", sender.sent[0].url)


def grad_fixture(name: str) -> object:
    from _fakes import fixture

    return fixture(name)


class ErrorMappingTests(unittest.TestCase):
    def check(self, reply: Reply, cls: type[Exception], code: str) -> grad.GradAPIError:
        client, _, _ = make_client({"GET /v1/runs/x": reply}, max_retries=0)
        with self.assertRaises(cls) as ctx:
            client.runs.get("x")
        err = ctx.exception
        assert isinstance(err, grad.GradAPIError)
        self.assertEqual(err.code, code)
        self.assertIn("GET https://api.test/v1/runs/x", str(err))
        return err

    def test_status_classes(self) -> None:
        cases = [
            (400, grad.BadRequestError),
            (401, grad.AuthenticationError),
            (403, grad.PermissionDeniedError),
            (404, grad.NotFoundError),
            (409, grad.ConflictError),
            (413, grad.PayloadTooLargeError),
            (422, grad.ValidationError),
            (429, grad.RateLimitError),
            (500, grad.ServerError),
            (503, grad.ServerError),
            (501, grad.FeatureUnavailableError),
            (418, grad.GradAPIError),
        ]
        for status, cls in cases:
            with self.subTest(status=status):
                err = self.check(problem(status, f"c{status}"), cls, f"c{status}")
                self.assertEqual(err.status, status)
                self.assertIsInstance(err, grad.GradError)

    def test_request_id_prefers_header(self) -> None:
        err = self.check(problem(404, "run_not_found"), grad.NotFoundError, "run_not_found")
        self.assertEqual(err.request_id, "req_hdr")
        self.assertIn("request_id=req_hdr", str(err))

    def test_code_based_501_classes(self) -> None:
        err = error_from_response(status=501, headers={}, body=b'{"code":"inference_unavailable","detail":"no INFERENCE_BASE_URL"}', method="POST", url="u")
        self.assertIsInstance(err, grad.InferenceUnavailableError)

    def test_cloud_bare_404_says_cloud_training_is_not_available(self) -> None:
        cloud = "https://api.gradiated.com/v1/datasets"
        err = error_from_response(status=404, headers={}, body=b"", method="GET", url=cloud)
        self.assertIsInstance(err, grad.FeatureUnavailableError)
        self.assertEqual((err.status, err.code), (404, "cloud_training_unavailable"))
        self.assertIn("grad --profile local ui --no-open", str(err))
        # A real problem body, or any other server, stays a plain NotFoundError.
        err = error_from_response(status=404, headers={}, body=b'{"code":"dataset_not_found"}', method="GET", url=cloud)
        self.assertIsInstance(err, grad.NotFoundError)
        err = error_from_response(status=404, headers={}, body=b"", method="GET", url="https://grad.example.com/v1/datasets")
        self.assertIsInstance(err, grad.NotFoundError)

    def test_validation_field_errors_from_fixture(self) -> None:
        client, _, _ = make_client({"POST /v1/runs/plan": fixture_reply("python-problem-422.json")})
        with self.assertRaises(grad.ValidationError) as ctx:
            client.runs.plan("support", name="ok", recipe={"kind": "sft"})
        paths = [e.path for e in ctx.exception.errors]
        self.assertEqual(paths, ["name", "recipe.lr"])
        err = error_from_response(status=422, headers={}, body=b'{"detail":"x","errors":[{"path":["a",0],"message":"bad"},{"field":"b","detail":"worse"}]}', method="POST", url="u")
        self.assertEqual([(e.path, e.message) for e in err.errors], [("a.0", "bad"), ("b", "worse")])

    def test_401_hints(self) -> None:
        client, _, _ = make_client({"GET /v1/runs/x": fixture_reply("python-problem-401.json")})
        with self.assertRaises(grad.AuthenticationError) as ctx:
            client.runs.get("x")
        self.assertIn("Check the API key", str(ctx.exception))
        self.assertNotIn("grad login", str(ctx.exception))
        client, _, _ = make_client({"GET /v1/runs/x": problem(401, "unauthorized")}, api_key="", base_url="http://localhost:18787")
        with self.assertRaises(grad.AuthenticationError) as ctx:
            client.runs.get("x")
        self.assertIn("No API key was sent", str(ctx.exception))

    def test_odd_bodies(self) -> None:
        for body, ctype in ((b'["oops"]', "application/json"), (b"null", "application/json"), (b"<html>Bad gateway</html>", "text/html"), (b"", "")):
            with self.subTest(body=body):
                err = self.check(Reply(status=502, body=body, headers={"content-type": ctype}), grad.ServerError, "http_502")
                self.assertEqual(err.status, 502)
        err = self.check(Reply(status=502, body=b"<html>Bad gateway</html>"), grad.ServerError, "http_502")
        self.assertIn("Bad gateway", err.detail)
        err = error_from_response(status=500, headers={}, body=b'{"status": null, "detail": 5}', method="GET", url="u")
        self.assertEqual(err.status, 500)

    def test_invalid_json_success_body(self) -> None:
        client, _, _ = make_client({"GET /v1/runs/x": Reply(200, b"{not json", {"content-type": "application/json"})})
        with self.assertRaises(grad.InvalidResponseError) as ctx:
            client.wire.get_run("x")
        self.assertIn("Is base_url pointing at grad-server", str(ctx.exception))

    def test_non_json_success_body_is_returned_raw(self) -> None:
        client, _, _ = make_client({"GET /v1/base-models": Reply(200, b"plain", {"content-type": "text/plain"})})
        self.assertEqual(client.wire.list_base_models(), b"plain")

    def test_presigned_result_url_decodes_json_with_octet_stream_or_missing_content_type(self) -> None:
        payload = {"type": "forward", "loss": 0.42, "logprobs": []}
        raw = json.dumps(payload).encode("utf-8")
        for headers in ({"content-type": "application/octet-stream"}, {}):
            with self.subTest(headers=headers):
                client, sender, _ = make_client({"GET /bucket/ops/1.json": Reply(200, raw, headers)})
                got = client._transport.request("GET", "https://s3.example/bucket/ops/1.json?X-Amz-Signature=abc", auth=False)
                self.assertEqual(got, payload)
                self.assertIsNone(sender.sent[0].header("Authorization"))
        # Invalid JSON on a presigned result_url raises InvalidResponseError rather than returning bytes.
        client, _, _ = make_client({"GET /bucket/ops/bad.json": Reply(200, b"not-json", {"content-type": "application/octet-stream"})})
        with self.assertRaises(grad.InvalidResponseError):
            client._transport.request("GET", "https://s3.example/bucket/ops/bad.json", auth=False)

    def test_empty_success_body(self) -> None:
        client, _, _ = make_client({"GET /v1/base-models": Reply(204, b"")})
        self.assertIsNone(client.wire.list_base_models())

    def test_retry_after_parsing(self) -> None:
        self.assertEqual(parse_retry_after("3"), 3.0)
        self.assertEqual(parse_retry_after("-1"), 0.0)
        self.assertIsNone(parse_retry_after(None))
        self.assertIsNone(parse_retry_after("soon"))
        self.assertIsNone(parse_retry_after("1e999"))
        self.assertAlmostEqual(parse_retry_after("Wed, 21 Oct 2015 07:28:10 GMT", now=1445412480.0) or 0, 10.0, places=3)
        err = error_from_response(status=429, headers={"retry-after": "7"}, body=b"{}", method="GET", url="u")
        assert isinstance(err, grad.RateLimitError)
        self.assertEqual(err.retry_after, 7.0)


class RetryTests(unittest.TestCase):
    def test_get_retries_5xx_with_backoff_then_succeeds(self) -> None:
        client, sender, clock = make_client({"GET /v1/base-models": [problem(503, "busy"), problem(502, "bad"), json_reply({"data": []})]})
        self.assertEqual(client.models.list(), [])
        self.assertEqual(len(sender.sent), 3)
        self.assertEqual(clock.sleeps, [0.375, 0.75])  # 0.5*2^n * (0.5 + 0.5/2)
        ids = {s.header("x-request-id") for s in sender.sent}
        self.assertEqual(len(ids), 1, "a logical request keeps its id across retries")

    def test_retries_exhausted(self) -> None:
        client, sender, _ = make_client({"GET /v1/base-models": problem(500, "boom")})
        with self.assertRaises(grad.ServerError):
            client.models.list()
        self.assertEqual(len(sender.sent), 3)

    def test_max_retries_zero(self) -> None:
        client, sender, _ = make_client({"GET /v1/base-models": problem(503, "busy")}, max_retries=0)
        with self.assertRaises(grad.ServerError):
            client.models.list()
        self.assertEqual(len(sender.sent), 1)

    def test_retry_after_is_honoured(self) -> None:
        client, _, clock = make_client({"GET /v1/base-models": [problem(429, "slow", **{"retry-after": "4"}), json_reply({"data": []})]})
        client.models.list()
        self.assertEqual(clock.sleeps, [4.0])
        client, sender, clock = make_client({"GET /v1/base-models": [problem(503, "slow", **{"retry-after": "9999"}), json_reply({"data": []})]})
        with self.assertRaises(grad.ServerError) as ctx:
            client.models.list()
        self.assertEqual((clock.sleeps, len(sender.sent), ctx.exception.retry_after), ([], 1, 9999.0), "a wait over 60 s raises at once")

    def test_client_errors_are_not_retried(self) -> None:
        for status in (400, 401, 403, 404, 409, 422):
            client, sender, _ = make_client({"GET /v1/runs/x": problem(status, "nope")})
            with self.assertRaises(grad.GradAPIError):
                client.runs.get("x")
            self.assertEqual(len(sender.sent), 1, status)

    def test_keyed_post_retried_on_5xx_and_after_send_with_one_key(self) -> None:
        run = grad_fixture("python-run-queued.json")
        client, sender, _ = make_client({"POST /v1/runs": [problem(503, "busy"), reset("receive"), json_reply(run, 202)]})
        created = client.runs.create("support", name="a", recipe={"kind": "sft"})
        self.assertEqual(created.id, run["id"])  # type: ignore[index]
        keys = {s.header("Idempotency-Key") for s in sender.sent}
        self.assertEqual(len(sender.sent), 3)
        self.assertEqual(len(keys), 1, "every retry reuses the logical call's key")
        self.assertRegex(keys.pop() or "", r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
        client, sender, _ = make_client({"POST /v1/runs": [json_reply(run, 202), json_reply(run, 202)]})
        client.wire.create_run({"dataset": "d", "name": "n", "recipe": {"kind": "sft"}})
        client.wire.create_run({"dataset": "d", "name": "n", "recipe": {"kind": "sft"}}, idempotency_key="mine")
        first, second = (s.header("Idempotency-Key") for s in sender.sent)
        self.assertNotEqual(first, "mine")
        self.assertEqual(second, "mine")

    def test_keyed_post_retries_409_in_progress_only_with_retry_after(self) -> None:
        run = grad_fixture("python-run-queued.json")
        busy = problem(409, "idempotency_in_progress", **{"retry-after": "1"})
        client, sender, clock = make_client({"POST /v1/runs": [busy, json_reply(run, 202, **{"idempotent-replayed": "true"})]})
        client.runs.create("support", name="a", recipe={"kind": "sft"})
        self.assertEqual(len(sender.sent), 2)
        self.assertEqual(clock.sleeps, [1.0])
        client, sender, _ = make_client({"POST /v1/runs": [problem(409, "run_exists"), json_reply(run, 202)]})
        with self.assertRaises(grad.ConflictError):
            client.runs.create("support", name="a", recipe={"kind": "sft"})
        self.assertEqual(len(sender.sent), 1)
        client, sender, _ = make_client({"GET /v1/runs/x": [busy, json_reply(run)]})
        with self.assertRaises(grad.ConflictError):
            client.runs.get("x")
        self.assertEqual(len(sender.sent), 1, "only keyed requests treat 409 as in progress")

    def test_unkeyed_post_retried_only_on_429_and_before_sending(self) -> None:
        # Every public POST carries a key; the rule still guards raw transport calls.
        def post(client: grad.Grad) -> object:
            return client._transport.request("POST", "/v1/raw", json_body={})

        client, sender, _ = make_client({"POST /v1/raw": [problem(503, "busy"), json_reply({"id": "t"})]})
        with self.assertRaises(grad.ServerError):
            post(client)
        self.assertEqual(len(sender.sent), 1)
        self.assertIsNone(sender.sent[0].header("Idempotency-Key"))
        for failure in (reset("receive"), reset("send")):
            client, sender, _ = make_client({"POST /v1/raw": [failure, json_reply({"id": "t"})]})
            with self.assertRaises(grad.APIConnectionError):
                post(client)
            self.assertEqual(len(sender.sent), 1, "an unkeyed POST that may have been processed is never replayed")
        client, sender, _ = make_client({"POST /v1/raw": [problem(429, "slow"), refused(), json_reply({"id": "t"})]})
        self.assertEqual(post(client), {"id": "t"})
        self.assertEqual(len(sender.sent), 3)

    def test_queue_limit_is_never_retried(self) -> None:
        # 429 queue_limit is the workspace's queued-jobs cap, not rate limiting:
        # retrying can't succeed until queued jobs start, so it raises at once.
        run = grad_fixture("python-run-queued.json")
        full = problem(429, "queue_limit")
        for route, call in (
            ("POST /v1/runs", lambda c: c.runs.create("support", name="a", recipe={"kind": "sft"})),
            ("POST /v1/raw", lambda c: c._transport.request("POST", "/v1/raw", json_body={})),
            ("GET /v1/runs/x", lambda c: c.runs.get("x")),
        ):
            with self.subTest(route=route):
                client, sender, clock = make_client({route: [full, json_reply(run, 202)]})
                with self.assertRaises(grad.QueueLimitError) as ctx:
                    call(client)
                self.assertEqual(len(sender.sent), 1)
                self.assertEqual(clock.sleeps, [])
                self.assertIsInstance(ctx.exception, grad.RateLimitError)
                self.assertEqual((ctx.exception.status, ctx.exception.code), (429, "queue_limit"))
        client, sender, _ = make_client({"POST /v1/runs": [problem(429, "rate_limited"), json_reply(run, 202)]})
        client.runs.create("support", name="a", recipe={"kind": "sft"})
        self.assertEqual(len(sender.sent), 2, "other 429s are still retried")

    def test_connection_errors_and_timeouts(self) -> None:
        client, sender, _ = make_client({"GET /v1/base-models": refused()})
        with self.assertRaises(grad.APIConnectionError) as ctx:
            client.models.list()
        self.assertEqual(len(sender.sent), 3)
        self.assertIn("Cannot reach grad-server at https://api.test", str(ctx.exception))
        self.assertIn("GRADIATED_BASE_URL", str(ctx.exception))
        self.assertNotIsInstance(ctx.exception, grad.APITimeoutError)
        client, sender, _ = make_client({"GET /v1/base-models": [timed_out(), json_reply({"data": []})]})
        self.assertEqual(client.models.list(), [])
        client, _, _ = make_client({"GET /v1/base-models": timed_out()}, max_retries=0)
        with self.assertRaises(grad.APITimeoutError) as tctx:
            client.models.list()
        self.assertIsInstance(tctx.exception, TimeoutError)
        self.assertIsInstance(tctx.exception, grad.APIConnectionError)

    def test_body_read_failure_is_a_connection_error(self) -> None:
        client, _, _ = make_client({"GET /v1/base-models": Reply(200, chunks=[b'{"da'], error=ConnectionResetError("reset"))})
        with self.assertRaises(grad.APIConnectionError):
            client.models.list()


class RedirectTests(unittest.TestCase):
    def test_no_redirect_is_followed_and_credentials_stay_home(self) -> None:
        for method, status, location in (("GET", 302, "http://evil.example/v1/runs"), ("GET", 307, "/v1/runs/"), ("POST", 303, "/elsewhere")):
            with self.subTest(method=method, status=status):
                client, sender, _ = make_client({f"{method} /v1/runs": Reply(status, b"", {"location": location})})
                with self.assertRaises(grad.UnexpectedRedirectError) as ctx:
                    client.wire.list_runs() if method == "GET" else client.runs.create("support", name="a", recipe={"kind": "sft"})
                self.assertEqual(sender.paths(), [f"{method} /v1/runs"])
                self.assertEqual(ctx.exception.location, location)
                self.assertIn("never redirects", str(ctx.exception))


class UploadTests(unittest.TestCase):
    def test_upload_sends_no_credentials_and_resolves_relative_urls(self) -> None:
        import io

        client, sender, _ = make_client({"PUT /blobs/uploads/u1": json_reply({"upload_id": "u1"})})
        client._transport.upload("/blobs/uploads/u1?sig=x", io.BytesIO(b"abc"), length=3, headers={"Content-Type": "application/octet-stream"})
        sent = sender.sent[0]
        self.assertIsNone(sent.header("Authorization"))
        self.assertEqual(sent.url, f"{BASE}/blobs/uploads/u1?sig=x")
        self.assertEqual(sent.body, b"abc")
        self.assertEqual(sent.header("Content-Length"), "3")

    def test_upload_retries_rewind_the_file(self) -> None:
        import io

        client, sender, _ = make_client({"PUT /blobs/uploads/u1": [problem(503, "busy"), Reply(200, b"", {})]})
        self.assertIsNone(client._transport.upload("https://s3.example/blobs/uploads/u1", io.BytesIO(b"abc"), length=3))
        self.assertEqual([s.body for s in sender.sent], [b"abc", b"abc"])

    def test_upload_failure_is_typed(self) -> None:
        import io

        client, _, _ = make_client({"PUT /x": problem(403, "signature_expired")})
        with self.assertRaises(grad.PermissionDeniedError):
            client._transport.upload("/x", io.BytesIO(b"a"), length=1)


class SenderContractTests(unittest.TestCase):
    def test_fake_sender_reports_unknown_routes(self) -> None:
        client, _, _ = make_client({})
        with self.assertRaises(AssertionError):
            client.models.list()

    def test_json_body_rejects_nan(self) -> None:
        client, _, _ = make_client({"POST /v1/runs/plan": json_reply({})})
        with self.assertRaises(ValueError):
            client.wire.plan_run({"dataset": "d", "name": "n", "recipe": {"kind": "sft", "lr": float("nan")}})
        self.assertEqual(json.dumps({"a": 1}), '{"a": 1}')


class ActionableHintsAndReprTests(unittest.TestCase):
    def test_code_hints_and_loopback_connection_hint(self) -> None:
        cases = [
            (410, "checkpoint_expired", "ttl_s=None"),
            (422, "uncalibrated_model", "AdamW(lr=3e-5)"),
            (422, "unsupported_modality", "grad models list"),
            (422, "sample_only_trainer", "trainers.create"),
        ]
        for status, code, want in cases:
            with self.subTest(code=code):
                client, _, _ = make_client({"GET /v1/base-models": problem(status, code, detail=f"failed: {code}")})
                with self.assertRaises(grad.GradAPIError) as ctx:
                    client.models.list()
                self.assertEqual(ctx.exception.status, status)
                self.assertEqual(ctx.exception.code, code)
                self.assertIn(want, str(ctx.exception))
                if code == "unsupported_modality":
                    # Never hardcode specific model IDs when the server did not list them.
                    self.assertNotIn("qwen/qwen3.5-2b", str(ctx.exception))

        # Dynamic multimodal hint uses server-provided available_models when present.
        dyn_body = {"code": "unsupported_modality", "title": "Unprocessable", "detail": "text-only model", "available_models": ["custom/vl-1", "custom/omni-2"]}
        dyn_client, _, _ = make_client({"GET /v1/base-models": json_reply(dyn_body, status=422)})
        with self.assertRaises(grad.ValidationError) as dctx:
            dyn_client.models.list()
        self.assertIn("custom/vl-1", str(dctx.exception))
        self.assertIn("custom/omni-2", str(dctx.exception))

        # Cloud errors omit self-hosted GRAD_EXTRA_MODELS_JSON guidance; self-hosted keeps it.
        extra_detail = "Model 'foo/bar' is not in the trainable catalog. Run `grad models list` (GET /v1/base-models) to see it; self-hosted servers can add models with GRAD_EXTRA_MODELS_JSON."
        cloud_client, _, _ = make_client(
            {"GET /v1/base-models": problem(422, "unknown_model", detail=extra_detail)},
            base_url="https://api.gradiated.com",
        )
        with self.assertRaises(grad.ValidationError) as cctx:
            cloud_client.models.list()
        self.assertNotIn("GRAD_EXTRA_MODELS_JSON", str(cctx.exception))
        self.assertIn("grad models list", str(cctx.exception))

        self_hosted_client, _, _ = make_client(
            {"GET /v1/base-models": problem(422, "unknown_model", detail=extra_detail)},
            base_url="http://127.0.0.1:8080",
        )
        with self.assertRaises(grad.ValidationError) as sctx:
            self_hosted_client.models.list()
        self.assertIn("GRAD_EXTRA_MODELS_JSON", str(sctx.exception))

        # Localhost connection error includes actionable grad --profile local ui --no-open hint
        local_client, _, _ = make_client({"GET /v1/base-models": refused()}, base_url="http://127.0.0.1:18787")
        with self.assertRaises(grad.APIConnectionError) as lctx:
            local_client.models.list()
        self.assertIn("grad --profile local ui --no-open", str(lctx.exception))

    def test_informative_secret_safe_reprs(self) -> None:
        from unittest import mock

        traj = grad.Trajectory(messages=[{"role": "user", "content": "x" * 500}], turns=2, reward=0.75, finish_reason="done", rollout_id="r1")
        self.assertIn("messages=1", repr(traj))
        self.assertIn("turns=2", repr(traj))
        self.assertIn("reward=0.75", repr(traj))
        self.assertNotIn("xxxxx", repr(traj))

        datum = grad.Datum(tokens=[1, 2, 3, 4], weights=[0.0, 1.0, 1.0, 1.0])
        self.assertEqual(repr(datum), "Datum(tokens=4, fields=['weights'])")

        comp = grad.ContextCompactor(8192, strategy="sliding_window", keep_recent_turns=6)
        self.assertIn("ContextCompactor(max_context_tokens=8192", repr(comp))
        self.assertIn("sliding_window", repr(comp))

        fake_student = mock.Mock(id="trn_demo")
        fake_teacher = mock.Mock()
        opd = grad.OnPolicyDistiller(fake_student, fake_teacher, kl_coef=0.5)
        pd = grad.PromptDistiller(fake_student, system_prompt="secret prompt text", teacher=fake_teacher)
        sd = grad.SelfDistiller(fake_student, hint_fn=lambda _p: "hint", teacher=fake_teacher)
        self.assertIn("OnPolicyDistiller(student='trn_demo'", repr(opd))
        self.assertIn("PromptDistiller(student='trn_demo'", repr(pd))
        self.assertNotIn("secret prompt text", repr(pd))
        self.assertIn("SelfDistiller(student='trn_demo'", repr(sd))

    def test_cloud_bare_404_whoami_and_sample_thinking_and_push_fallback(self) -> None:
        from unittest import mock
        from grad._errors import ValidationError, error_from_response
        from grad.trainers import _sample_body

        # 1. Bare 404 on api.gradiated.com/v1/whoami should report endpoint_not_found, not cloud_training_unavailable
        err = error_from_response(
            status=404,
            body=b"Not Found",
            headers={},
            method="GET",
            url="https://api.gradiated.com/v1/whoami",
        )
        self.assertEqual(err.code, "endpoint_not_found")
        self.assertIn("/v1/whoami", str(err))

        # 2. _sample_body propagates top-level thinking kwarg to chat prompts
        body_off = _sample_body([[{"role": "user", "content": "hi"}]], 8, 1, 0.0, 1.0, None, None, thinking=False)
        self.assertEqual(body_off["prompts"][0]["thinking"], "off")
        body_on = _sample_body([[{"role": "user", "content": "hi"}]], 8, 1, 0.0, 1.0, None, None, thinking=True)
        self.assertEqual(body_on["prompts"][0]["thinking"], "on")
        body_str = _sample_body([[{"role": "user", "content": "hi"}]], 8, 1, 0.0, 1.0, None, None, thinking="auto")
        self.assertEqual(body_str["prompts"][0]["thinking"], "auto")

        # 3. Datasets.push falls back to sequential chunks when server rejects upload_id with 422 unknown_field
        wire = mock.Mock()
        wire.create_upload.return_value = {"upload_id": "up_1", "url": "https://upload.example/put", "method": "PUT", "headers": {}}
        pushed_bodies: list[dict] = []

        def fake_push(name: str, body: dict, **kwargs: object) -> dict:
            pushed_bodies.append(body)
            if "upload_id" in body:
                raise ValidationError(
                    status=422,
                    code="unknown_field",
                    title="Validation error",
                    detail="body: unknown fields 'upload_id', 'format'",
                    request_id=None,
                    method="POST",
                    url="https://api.gradiated.com/v1/datasets/legacy-ds/records",
                )
            return {"id": "ds_1", "name": name, "version": len(pushed_bodies) - 1, "record_count": 3}

        wire.push_dataset_records.side_effect = fake_push
        transport = mock.Mock(timeout=30.0)
        client = mock.Mock(_transport=transport, wire=wire)
        from grad._resources import Datasets

        ds_res = Datasets(client)
        recs = [{"messages": [{"role": "user", "content": f"q{i}"}]} for i in range(3)]
        ds = ds_res.push("legacy-ds", recs, chunk_size=1, metadata={"env": "test"}, idempotency_key="ik1")
        self.assertEqual(ds.name, "legacy-ds")
        self.assertEqual(len(pushed_bodies), 4)  # 1 failed upload_id + 3 sequential chunks
        self.assertIn("upload_id", pushed_bodies[0])
        self.assertEqual(len(pushed_bodies[1]["records"]), 1)
        self.assertEqual(pushed_bodies[3]["metadata"], {"env": "test"})


if __name__ == "__main__":
    unittest.main()
