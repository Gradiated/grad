"""Import runner: file sources through the connectors, HF sources, batching, per-row errors."""

from __future__ import annotations

import gzip
import json
import os
import sys
import tracemalloc
from unittest import mock

from helpers import TempDirCase, fake_hf_datasets

from grad_trainer import import_runner, sources
from grad_trainer.errors import SourceUnavailableError


class ImportRunnerTests(TempDirCase):
    def run_import(self, source, connector=None):
        batches: list[list[dict]] = []
        summary = import_runner.run(source, connector, emit_batch=batches.append, workdir=self.tmpdir())
        return summary, batches

    def test_jsonl_with_mixed_connectors_and_bad_lines(self) -> None:
        path = self.tmpdir() / "traces.jsonl"
        lines = [
            json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}),
            "{not json",
            "",
            json.dumps({"event": "$ai_generation", "properties": {"$ai_input": "q", "$ai_output_choices": [{"role": "assistant", "content": "a"}]}}),
            json.dumps([1, 2]),
            json.dumps({"messages": []}),
        ] + [json.dumps({"prompt": f"p{i}", "chosen": "c", "rejected": "r"}) for i in range(5)]
        path.write_text("\n".join(lines))
        summary, batches = self.run_import({"type": "file", "path": str(path), "batch_size": 3})
        self.assertEqual((summary.records, summary.skipped), (7, 3))
        self.assertEqual([len(b) for b in batches], [3, 3, 1])
        self.assertEqual(summary.errors[0], "line 2: invalid JSON (Expecting property name enclosed in double quotes)")
        self.assertIn("line 5: skipped (not_an_object)", summary.errors)
        self.assertEqual(batches[0][1]["metadata"]["source"], "posthog")

    def test_an_export_with_raw_provider_payloads_imports_them_again(self) -> None:
        from grad_trainer import segments
        from grad_trainer.parts import record_error
        from grad_trainer.providers.langfuse import LangfuseProvider

        provider = LangfuseProvider()
        observation = {"traceId": "t", "id": "root", "projectId": "p", "startTime": "2026-12-01T10:00:00Z",
                       "input": "Question", "output": "Answer", "model": "m"}
        record = provider.map_objects([provider.trace_object(observation)])
        row = segments.record_to_row(record, 0)
        exported = segments.row_to_record(row, admitted=True, include_raw=True)
        path = self.tmpdir() / "export.jsonl"
        path.write_text(json.dumps(exported) + "\n" + json.dumps({**exported, "id": "other", "raw": "text column"}) + "\n")
        summary, batches = self.run_import({"type": "file", "path": str(path)})
        self.assertEqual(summary.records, 2)
        imported, other = batches[0]
        self.assertEqual(imported["raw"], record["raw"])
        self.assertNotIn("raw", other)
        self.assertIsNone(record_error(imported))

    def test_boolean_scores_are_imported_as_numbers(self) -> None:
        path = self.tmpdir() / "scored.jsonl"
        rows = [
            {"messages": [{"role": "user", "content": "q"}], "scores": {"passed": True, "refused": False, "helpful": {"avg": True}, "quality": 0.5}},
            {"prompt": "p", "scores": {"a/x": True, "b/y": False}},
        ]
        path.write_text("\n".join(json.dumps(row) for row in rows))
        _, batches = self.run_import({"type": "file", "path": str(path)})
        self.assertEqual(
            [record.get("scores") for record in batches[0]],
            [{"passed": 1.0, "refused": 0.0, "helpful": 1.0, "quality": 0.5}, {"a/x": 1.0, "b/y": 0.0}],
        )

    def test_a_bad_row_drops_that_row_not_the_import(self) -> None:
        # Bad bytes, a BOM (Windows editors) and a row nested past the parser's limit.
        path = self.tmpdir() / "traces.jsonl"
        good = json.dumps({"prompt": "p", "chosen": "c", "rejected": "r"}).encode()
        path.write_bytes(b"\n".join([b"\xef\xbb\xbf" + good, b'{"prompt": "\xff\xfe"}', b"[" * 100_000, good]))
        summary, batches = self.run_import({"type": "file", "path": str(path)})
        self.assertEqual((summary.records, summary.skipped), (2, 2))
        self.assertEqual(summary.errors, ["line 2: invalid UTF-8", "line 3: invalid JSON (nested too deeply)"])
        array = self.tmpdir() / "rows.json"
        array.write_bytes(b"\xef\xbb\xbf[" + good + b"]")
        self.assertEqual(self.run_import({"type": "file", "path": str(array)})[0].records, 1)

    def test_an_oversized_record_is_dropped_without_being_held_in_memory(self) -> None:
        good = json.dumps({"prompt": "p", "completion": "c"}).encode() + b"\n"
        mib, limit = 1024 * 1024, 256 * 1024
        for name, opener in (("big.jsonl", open), ("big.jsonl.gz", gzip.open)):
            path = self.tmpdir() / name
            with opener(path, "wb") as fh:
                fh.write(good)
                fh.write(b'{"prompt": "SECRET-CONTENT')
                for _ in range(16):  # a 16 MiB line with no newline inside
                    fh.write(b"x" * mib)
                fh.write(b'"}\n')
                fh.write(good)
            with mock.patch.object(sources, "MAX_RECORD_BYTES", limit):
                tracemalloc.start()
                try:
                    summary, batches = self.run_import({"type": "file", "path": str(path)})
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
            self.assertEqual((summary.records, summary.skipped), (2, 1), name)
            self.assertEqual(summary.errors, [f"line 2: record is over the {limit}-byte limit for one record (one JSONL line)"])
            self.assertEqual(len(batches[0]), 2)
            self.assertLess(peak, 4 * mib, f"{name}: the 16 MiB line was never held whole")

    def test_the_record_limit_counts_the_record_not_its_line_ending(self) -> None:
        limit = 4096
        shell = len(json.dumps({"prompt": "", "completion": "c"}))

        def record(size: int) -> bytes:
            return json.dumps({"prompt": "p" * (size - shell), "completion": "c"}).encode()

        self.assertEqual(len(record(limit)), limit)
        for ending in (b"\n", b"\r\n", b""):
            for size, imported in ((limit - 1, True), (limit, True), (limit + 1, False), (limit + 2, False), (3 * limit, False)):
                path = self.tmpdir() / "edge.jsonl"
                # The record under test last (so it can end the file without a newline), after a small one.
                path.write_bytes(record(64) + ending + (b"" if ending else b"\n") + record(size) + ending)
                with mock.patch.object(sources, "MAX_RECORD_BYTES", limit):
                    summary, batches = self.run_import({"type": "file", "path": str(path), "format": "jsonl"})
                what = f"{size} bytes ending {ending!r}"
                self.assertEqual([len(r["prompt"]) + shell for r in batches[0]], [64, size] if imported else [64], what)
                self.assertEqual(
                    summary.errors,
                    [] if imported else ["line 2: record is over the 4096-byte limit for one record (one JSONL line)"],
                    what,
                )
        # A record after a dropped one is read from its own start, whatever the line endings.
        path.write_bytes(record(limit + 1) + b"\r\n" + record(limit) + b"\r\n" + record(limit + 2) + b"\n" + record(limit) + b"\n")
        with mock.patch.object(sources, "MAX_RECORD_BYTES", limit):
            summary, batches = self.run_import({"type": "file", "path": str(path), "format": "jsonl"})
        self.assertEqual([len(r["prompt"]) + shell for r in batches[0]], [limit, limit])
        self.assertEqual([e.split(":")[0] for e in summary.errors], ["line 1", "line 3"])

    def test_the_record_limit_is_256_mib_and_reads_are_bounded(self) -> None:
        import io

        self.assertEqual(sources.MAX_RECORD_BYTES, 256 * 1024 * 1024, "the most a staged push takes uncompressed")
        self.assertEqual(sources._oversized(sources.MAX_RECORD_BYTES), "record is over the 256 MiB limit for one record (one JSONL line)")

        class Counting(io.BytesIO):
            largest = 0

            def readline(self, size: int = -1) -> bytes:  # type: ignore[override]
                assert size > 0, "every read is bounded"
                line = super().readline(size)
                self.largest = max(self.largest, len(line))
                return line

        data = b"a\n" + b"b" * 100 + b"\n" + b"\n" + b"c" * 5_000_000 + b"\n" + b"d" * 101 + b"\nlast"
        fh = Counting(data)
        lines = list(sources.bounded_lines(fh, 100))
        self.assertEqual(lines, [b"a\n", b"b" * 100 + b"\n", b"\n", None, None, b"last"])
        self.assertLessEqual(fh.largest, 1024 * 1024)
        # Line numbers carry on after a dropped line.
        rows = list(sources.jsonl_rows([b"1\n", None, b"{bad\n"], start=7, limit=100))
        self.assertEqual([(where, error is None) for where, _, error in rows], [("line 7", True), ("line 8", False), ("line 9", False)])
        self.assertEqual(rows[1][2], "record is over the 100-byte limit for one record (one JSONL line)")
        # A long line of nothing but whitespace is an empty line, not a dropped record.
        blank = b"1\n" + b" " * 300 + b"\n" + b"\t" * 2_000_000 + b"\r\n" + b" " * 300 + b"x\n" + b" " * 101
        self.assertEqual(list(sources.bounded_lines(io.BytesIO(blank), 100)), [b"1\n", b"\n", b"\n", None, b"\n"])
        self.assertEqual([where for where, _, _ in sources.jsonl_rows(sources.bounded_lines(io.BytesIO(blank), 100), limit=100)], ["line 1", "line 4"])
        # A limit that would read nothing, or everything, is refused rather than used.
        for bad in (0, -1, -2):
            with self.assertRaises(ValueError):
                list(sources.bounded_lines(io.BytesIO(data), bad))

    def test_large_records_are_emitted_by_bytes_and_the_parts_do_not_change(self) -> None:
        from grad_trainer import parts, segments

        def imported(path, batch_bytes: int):
            # The worker's wiring: batches go to a PartWriter, which cuts the parts.
            got: list[tuple[int, str, list[dict]]] = []
            workdir = self.tmpdir()
            writer = parts.PartWriter(
                workdir, lambda p: got.append((p.seq, p.sha256, segments.read_records(p.path))), id_prefix="job:1", max_bytes=20_000
            )
            sizes: list[int] = []

            def emit(batch: list[dict]) -> None:
                sizes.append(len(batch))
                writer.write(batch)

            with mock.patch.object(import_runner, "BATCH_BYTES", batch_bytes):
                summary = import_runner.run({"type": "file", "path": str(path)}, None, emit_batch=emit, workdir=workdir)
            writer.close()
            return summary, sizes, got

        small = [json.dumps({"prompt": f"p{i}", "completion": "c"}) for i in range(1200)]  # no ids: generated
        large = [json.dumps({"id": f"big{i}", "prompt": "x" * 3000, "completion": "c"}) for i in range(40)]
        lines = small[:700] + ["{bad"] + large[:25] + [""] + small[700:] + large[25:]
        path = self.tmpdir() / "mixed.jsonl"
        path.write_text("\n".join(lines) + "\n")

        by_count, count_sizes, count_parts = imported(path, 1 << 60)  # as before: 500 records a batch
        self.assertEqual(count_sizes, [500, 500, 240])
        by_bytes, byte_sizes, byte_parts = imported(path, 10_000)
        # The 3 KB records go out four at a time, without waiting for 500.
        self.assertIn(4, byte_sizes)
        self.assertGreater(len(byte_sizes), 12)
        self.assertLessEqual(max(byte_sizes), 500)
        # Same records, order, generated ids, part boundaries and hashes, and the same errors.
        self.assertGreater(len(count_parts), 3)
        self.assertEqual(byte_parts, count_parts)
        self.assertEqual((by_bytes.records, by_bytes.skipped, by_bytes.errors), (by_count.records, by_count.skipped, by_count.errors))
        self.assertEqual(by_bytes.errors, ["line 701: invalid JSON (Expecting property name enclosed in double quotes)"])

        # A file of ordinary records never reaches the real threshold: batches of 500, as before.
        self.assertEqual(import_runner.BATCH_BYTES, 64 * 1024 * 1024)
        normal = self.tmpdir() / "normal.jsonl"
        normal.write_text("\n".join(small) + "\n")
        sizes: list[int] = []
        import_runner.run({"type": "file", "path": str(normal)}, None, emit_batch=lambda b: sizes.append(len(b)), workdir=self.tmpdir())
        self.assertEqual(sizes, [500, 500, 200])

    def test_json_array_gzip_and_forced_connector(self) -> None:
        path = self.tmpdir() / "rows.json.gz"
        rows = [{"input": "q", "output": "a", "sessionId": "s"}] * 2
        with gzip.open(path, "wt") as fh:
            json.dump(rows, fh)
        summary, batches = self.run_import({"path": str(path)}, connector="langfuse")
        self.assertEqual(summary.records, 2)
        self.assertEqual(batches[0][0]["session_id"], "s")

    def test_error_cap_and_parser_exceptions(self) -> None:
        path = self.tmpdir() / "bad.jsonl"
        path.write_text("\n".join(["x"] * 150 + [json.dumps({"attributes": {"gen_ai.input.messages": 5}})]))
        with mock.patch.object(import_runner, "parse_row", side_effect=[RuntimeError("boom")]):
            summary, _ = self.run_import({"path": str(path)})
        self.assertEqual(summary.skipped, 151)
        self.assertEqual(len(summary.errors), import_runner.MAX_ERRORS + 1)
        self.assertEqual(summary.errors[-1], "further errors omitted")

    def test_source_errors(self) -> None:
        with self.assertRaisesRegex(SourceUnavailableError, "does not exist"):
            self.run_import({"type": "file", "path": "/nope.jsonl"})
        with self.assertRaisesRegex(SourceUnavailableError, "needs a local 'path'"):
            self.run_import({"type": "file"})
        with self.assertRaisesRegex(SourceUnavailableError, "Unknown import source"):
            self.run_import({"type": "ftp"})
        with self.assertRaisesRegex(SourceUnavailableError, "Unknown connector"):
            self.run_import({"path": "x"}, connector="splunk")
        bad = self.tmpdir() / "bad.json"
        bad.write_text("[1, 2")
        with self.assertRaisesRegex(SourceUnavailableError, "not a valid JSON array"):
            self.run_import({"path": str(bad)})

    def test_huggingface_source_with_column_mapping(self) -> None:
        rows = [{"conv": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}], "other": i} for i in range(5)]
        calls = []

        def load_dataset(repo, config, **kwargs):
            calls.append((repo, config, kwargs))
            return iter(rows)

        fake = fake_hf_datasets(load_dataset)
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""}):
            summary, batches = self.run_import(
                {"type": "hf", "repo": "org/chats", "split": "train_sft", "messages": "conv", "limit": 3}
            )
            self.assertEqual(summary.records, 3)
            self.assertEqual(batches[0][0]["id"], "org/chats:train_sft:0")
            self.assertEqual(batches[0][0]["messages"][0]["content"], "q0")
            self.assertEqual(calls[0][2]["split"], "train_sft")
            self.assertIs(calls[0][2]["token"], False, "no secret: never the worker's own HF login")
            # A gated dataset: the token from the workspace secret reaches the Hub client only.
            self.run_import({"type": "hf", "repo": "org/gated", "messages": "conv", "token": "hf_secret_token"})
            self.assertEqual(calls[-1][2]["token"], "hf_secret_token")
            fake.load_dataset = mock.Mock(side_effect=ValueError("401 for token hf_secret_token"))
            with self.assertRaises(SourceUnavailableError) as raised:
                self.run_import({"type": "hf", "repo": "org/gated", "token": "hf_secret_token"})
            self.assertNotIn("hf_secret_token", str(raised.exception))
            fake.load_dataset = load_dataset
            # Without a mapping, only DatasetRecord fields are kept.
            fake.load_dataset = lambda *a, **k: iter([{"query": "q", "positive": "d", "junk": 1}])
            _, batches = self.run_import({"type": "hf", "repo": "org/pairs"})
            self.assertNotIn("junk", batches[0][0])
            with self.assertRaisesRegex(SourceUnavailableError, "no column"):
                self.run_import({"type": "hf", "repo": "org/pairs", "columns": {"messages": "missing"}})
            # r8 P2-19: a repo that names a directory on the worker is never loaded.
            local = self.tmpdir() / "workerstate"
            (local / "data").mkdir(parents=True)
            (local / "data.jsonl").write_text('{"messages": []}\n')
            loads = len(calls)
            fake.load_dataset = load_dataset
            cwd = os.getcwd()
            os.chdir(local)
            self.addCleanup(os.chdir, cwd)
            for repo in ("workerstate/..", "../etc", ".hidden", "a/./b", "a..b/c", "/abs/path", "a/b/c", str(local), "data"):
                with self.subTest(repo=repo), self.assertRaisesRegex(SourceUnavailableError, "not a Hugging Face dataset id"):
                    self.run_import({"type": "hf", "repo": repo})
            self.assertEqual(len(calls), loads)
            fake.load_dataset = mock.Mock(side_effect=ValueError("404"))
            with self.assertRaisesRegex(SourceUnavailableError, "Can't load"):
                self.run_import({"type": "hf", "repo": "org/missing"})
            with self.assertRaisesRegex(SourceUnavailableError, "needs 'repo'"):
                self.run_import({"type": "hf"})
            # Regression: completion= and answer= mappings used to be dropped.
            fake.load_dataset = lambda *a, **k: iter([{"question": "2+2?", "solution": "4", "final": "4"}])
            _, batches = self.run_import(
                {"type": "hf", "repo": "org/math", "prompt": "question", "completion": "solution", "answer": "final"}
            )
            self.assertEqual(
                {k: batches[0][0][k] for k in ("prompt", "completion", "expected_output")},
                {"prompt": "2+2?", "completion": "4", "expected_output": "4"},
            )
            _, batches = self.run_import({"type": "hf", "repo": "org/math", "columns": {"prompt": "question", "answer": "final"}})
            self.assertEqual(batches[0][0]["expected_output"], "4")
            # Optional metadata_columns (list or dict) and keep_extra_metadata preserve non-native HF columns.
            fake.load_dataset = lambda *a, **k: iter(
                [{"question": "2+2?", "final": "4", "difficulty": "easy", "topic": "math", "extra": 7}]
            )
            _, batches = self.run_import(
                {
                    "type": "hf",
                    "repo": "org/math",
                    "prompt": "question",
                    "answer": "final",
                    "metadata_columns": ["difficulty", "topic"],
                }
            )
            self.assertEqual(batches[0][0]["metadata"], {"difficulty": "easy", "topic": "math"})
            _, batches = self.run_import(
                {
                    "type": "hf",
                    "repo": "org/math",
                    "prompt": "question",
                    "answer": "final",
                    "metadata_columns": {"level": "difficulty"},
                }
            )
            self.assertEqual(batches[0][0]["metadata"], {"level": "easy"})
            _, batches = self.run_import(
                {
                    "type": "hf",
                    "repo": "org/math",
                    "prompt": "question",
                    "answer": "final",
                    "keep_extra_metadata": True,
                }
            )
            self.assertEqual(batches[0][0]["metadata"], {"difficulty": "easy", "topic": "math", "extra": 7})
            with self.assertRaisesRegex(SourceUnavailableError, "no column"):
                self.run_import(
                    {"type": "hf", "repo": "org/math", "prompt": "question", "metadata_columns": ["missing_meta"]}
                )
        with mock.patch.dict(os.environ, {"GRAD_OFFLINE": "1"}):
            with self.assertRaisesRegex(SourceUnavailableError, "offline mode"):
                self.run_import({"type": "hf", "repo": "org/chats"})
        with mock.patch.dict(sys.modules, {"datasets": None}), mock.patch.dict(os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""}):
            with self.assertRaisesRegex(SourceUnavailableError, "datasets"):
                self.run_import({"type": "hf", "repo": "org/chats"})

    def test_huggingface_nested_columns_expanded_fields_and_auto_detect(self) -> None:
        fake = fake_hf_datasets(lambda *a, **k: iter([]))
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""}):
            # 1. Dotted nested paths + system + prompt/completion + label + id/group_id/session_id + metadata
            nested_rows = [
                {
                    "data": {"sys": "Be concise.", "question": "2+2?", "answer": "4"},
                    "meta": {"source": "custom", "rid": "r1", "gid": "g1", "sid": "s1"},
                    "is_good": True,
                    "extra": "keep-me",
                },
                {
                    "data": {"sys": "Be concise.", "question": "3+3?", "answer": "7"},
                    "meta": {"source": "custom", "rid": "r2", "gid": "g1", "sid": "s1"},
                    "is_good": False,
                    "extra": "keep-me-2",
                },
            ]
            fake.load_dataset = lambda *a, **k: iter(nested_rows)
            summary, batches = self.run_import(
                {
                    "type": "hf",
                    "repo": "org/nested",
                    "columns": {
                        "system": "data.sys",
                        "prompt": "data.question",
                        "completion": "data.answer",
                        "label": "is_good",
                        "id": "meta.rid",
                        "group_id": "meta.gid",
                        "session_id": "meta.sid",
                    },
                    "metadata_columns": {"origin": "meta.source"},
                    "keep_extra_metadata": True,
                }
            )
            self.assertEqual(summary.records, 2)
            r0, r1 = batches[0]
            self.assertEqual(r0["id"], "r1")
            self.assertEqual(r0["group_id"], "g1")
            self.assertEqual(r0["session_id"], "s1")
            self.assertEqual(
                r0["messages"],
                [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "2+2?"},
                    {"role": "assistant", "content": "4"},
                ],
            )
            self.assertEqual(r0["scores"], {"label": 1.0})
            self.assertEqual(r1["scores"], {"label": 0.0})
            self.assertEqual(r0["metadata"], {"extra": "keep-me", "origin": "custom"})

            # Missing nested segment raises clear error
            with self.assertRaisesRegex(SourceUnavailableError, "missing segment 'nope' under 'data'"):
                self.run_import({"type": "hf", "repo": "org/nested", "columns": {"prompt": "data.nope"}})
            # Unsafe path rejected
            with self.assertRaisesRegex(SourceUnavailableError, "Invalid Hugging Face column path"):
                self.run_import({"type": "hf", "repo": "org/nested", "columns": {"prompt": "data..question"}})

            # 2. system + messages prepends system only when missing
            fake.load_dataset = lambda *a, **k: iter(
                [
                    {"sys": "You are helpful.", "chat": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]},
                    {"sys": "Ignored.", "chat": [{"role": "system", "content": "Already set."}, {"role": "user", "content": "hi"}]},
                ]
            )
            _, batches = self.run_import({"type": "hf", "repo": "org/sysmsg", "columns": {"system": "sys", "messages": "chat"}})
            self.assertEqual(batches[0][0]["messages"][0], {"role": "system", "content": "You are helpful."})
            self.assertEqual(batches[0][1]["messages"][0], {"role": "system", "content": "Already set."})

            # 3. input/output/expected_output/tools/negatives explicit mapping + scores overrides label
            fake.load_dataset = lambda *a, **k: iter(
                [
                    {
                        "instr": "Translate",
                        "ctx": "Hello",
                        "resp": "Bonjour",
                        "gold": "Bonjour",
                        "tool_defs": [{"type": "function"}],
                        "negs": ["Hola", "Ciao"],
                        "sc": {"quality": 0.9},
                        "lbl": False,
                    }
                ]
            )
            _, batches = self.run_import(
                {
                    "type": "hf",
                    "repo": "org/allfields",
                    "columns": {
                        "prompt": "instr",
                        "input": "ctx",
                        "output": "resp",
                        "expected_output": "gold",
                        "tools": "tool_defs",
                        "negatives": "negs",
                        "scores": "sc",
                        "label": "lbl",
                    },
                }
            )
            rec = batches[0][0]
            self.assertEqual(rec["prompt"], "Translate\n\nHello")
            self.assertEqual(rec["completion"], "Bonjour")
            self.assertEqual(rec["expected_output"], "Bonjour")
            self.assertEqual(rec["tools"], [{"type": "function"}])
            self.assertEqual(rec["negatives"], ["Hola", "Ciao"])
            self.assertEqual(rec["scores"], {"quality": 0.9})

            # 4. Auto-detect: ShareGPT / OpenHermes conversations
            fake.load_dataset = lambda *a, **k: iter(
                [
                    {
                        "conversations": [
                            {"from": "system", "value": "Sys"},
                            {"from": "human", "value": "Hi"},
                            {"from": "gpt", "value": "Hello!"},
                        ],
                        "source_tag": "openhermes",
                    }
                ]
            )
            _, batches = self.run_import({"type": "hf", "repo": "org/sharegpt", "keep_extra_metadata": True})
            self.assertEqual(
                batches[0][0]["messages"],
                [
                    {"role": "system", "content": "Sys"},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ],
            )
            self.assertEqual(batches[0][0]["metadata"], {"source_tag": "openhermes"})

            # 5. Auto-detect: Alpaca (non-empty and empty input)
            fake.load_dataset = lambda *a, **k: iter(
                [
                    {"instruction": "Summarize", "input": "Long text", "output": "Short"},
                    {"instruction": "Say hi", "input": "", "output": "Hi!"},
                ]
            )
            _, batches = self.run_import({"type": "hf", "repo": "org/alpaca"})
            self.assertEqual(batches[0][0]["prompt"], "Summarize\n\nLong text")
            self.assertEqual(batches[0][0]["completion"], "Short")
            self.assertEqual(batches[0][1]["prompt"], "Say hi")
            self.assertEqual(batches[0][1]["completion"], "Hi!")

            # 6. Auto-detect: QA (question+answer) and Math (problem+solution)
            fake.load_dataset = lambda *a, **k: iter([{"question": "1+1?", "answer": "2"}])
            _, batches = self.run_import({"type": "hf", "repo": "org/gsm8k"})
            self.assertEqual((batches[0][0]["prompt"], batches[0][0]["expected_output"]), ("1+1?", "2"))

            fake.load_dataset = lambda *a, **k: iter([{"problem": "Solve x=1", "solution": "1"}])
            _, batches = self.run_import({"type": "hf", "repo": "org/math"})
            self.assertEqual((batches[0][0]["prompt"], batches[0][0]["expected_output"]), ("Solve x=1", "1"))

            # 7. Explicit columns ALWAYS take precedence over auto-detect
            fake.load_dataset = lambda *a, **k: iter(
                [{"instruction": "auto-instr", "output": "auto-out", "my_q": "custom-q", "my_a": "custom-a"}]
            )
            _, batches = self.run_import(
                {"type": "hf", "repo": "org/override", "columns": {"prompt": "my_q", "completion": "my_a"}}
            )
            self.assertEqual((batches[0][0]["prompt"], batches[0][0]["completion"]), ("custom-q", "custom-a"))

    def test_huggingface_auto_detect_reports_ignored_columns(self) -> None:
        note = (
            "non-empty columns ignored by auto-detection (keep them with --keep-extra-metadata, or map every "
            "column you need with --column): "
        )
        qa = {"question": "q", "answer": "a", "context": "CREATE TABLE t", "source": "s", "topic": None, "notes": "", "tags": []}
        rows = [qa, {**qa, "topic": {"name": "sql"}}]
        fake = fake_hf_datasets(lambda *a, **k: iter(rows))
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(os.environ, {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""}):
            source = {"type": "hf", "repo": "org/qa"}
            summary, _ = self.run_import(source)
            self.assertEqual((summary.records, summary.skipped), (2, 0))
            self.assertEqual(summary.errors, [note + "'context', 'topic'"])
            for options, ignored in (
                ({"limit": 1}, [note + "'context'"]),  # only the rows that were read count
                ({"metadata_columns": ["context"]}, [note + "'topic'"]),
                ({"keep_extra_metadata": True}, []),
                ({"columns": {"prompt": "question", "completion": "answer"}}, []),
            ):
                with self.subTest(options=options):
                    self.assertEqual(self.run_import({**source, **options})[0].errors, ignored)

            # A row that matches no layout doesn't make the columns other rows used look ignored.
            blank = {**qa, "answer": None, "source": None}
            for rows in ([qa, blank], [blank, qa]):
                summary, _ = self.run_import(source)
                self.assertEqual((summary.records, summary.skipped), (1, 1))
                self.assertEqual(summary.errors[0], note + "'context'")

            # Native grad fields are auto-detected too, and part of a nested column can be kept.
            rows = [{"query": "q", "positive": "d", "junk": 1, "meta": {"lang": "en"}}]
            self.assertEqual(self.run_import(source)[0].errors, [note + "'junk', 'meta'"])
            nested = {**source, "metadata_columns": {"lang": "meta.lang"}}
            self.assertEqual(self.run_import(nested)[0].errors, [note + "'junk'"])


class FileFormatDetectionTests(TempDirCase):
    """Uploads reach the worker without an extension, so formats are detected by content."""

    RECORD = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}

    def run_import(self, path, fmt=None):
        batches: list[list[dict]] = []
        source = {"kind": "file", "path": str(path)}
        if fmt is not None:
            source["format"] = fmt
        summary = import_runner.run(source, None, emit_batch=batches.append, workdir=self.tmpdir())
        return summary, [r for b in batches for r in b]

    def test_gzip_without_suffix_is_detected_by_magic_bytes(self) -> None:
        path = self.tmpdir() / "import-input"
        path.write_bytes(gzip.compress((json.dumps(self.RECORD) + "\n").encode()))
        summary, records = self.run_import(path)
        self.assertEqual((summary.records, summary.skipped), (1, 0))
        self.assertEqual(records[0]["messages"][1]["content"], "a")

    def test_parquet_is_detected_by_magic_bytes(self) -> None:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow not installed")
        path = self.tmpdir() / "import-input"
        pq.write_table(pa.Table.from_pylist([self.RECORD, self.RECORD]), path)
        summary, records = self.run_import(path)
        self.assertEqual(summary.records, 2)
        self.assertEqual(records[0]["messages"][0]["role"], "user")

    def test_parquet_tool_results_preserve_non_json_scalars(self) -> None:
        from datetime import datetime
        from decimal import Decimal

        import pyarrow as pa
        import pyarrow.parquet as pq

        payload = {"price": Decimal("12.50"), "at": datetime(2026, 12, 1, 10, 30)}
        result = {"type": "tool_result", "tool_use_id": "t1", "content": payload}
        row = {"messages": [{"role": "user", "content": [result]}]}
        path = self.tmpdir() / "tools.parquet"
        pq.write_table(pa.Table.from_pylist([row]), path)
        summary, records = self.run_import(path)
        self.assertEqual((summary.records, summary.skipped), (1, 0), summary.errors)
        tool = records[0]["messages"][0]
        self.assertEqual((tool["role"], tool["tool_call_id"]), ("tool", "t1"))
        self.assertEqual(json.loads(tool["content"]), {k: str(v) for k, v in payload.items()})

    def test_explicit_json_format_requires_an_array(self) -> None:
        path = self.tmpdir() / "import-input"
        path.write_text(json.dumps(self.RECORD))
        with self.assertRaises(SourceUnavailableError):
            self.run_import(path, "json")

    def test_unknown_format_is_rejected(self) -> None:
        path = self.tmpdir() / "import-input"
        path.write_text("{}")
        with self.assertRaisesRegex(SourceUnavailableError, "Unknown import file format"):
            self.run_import(path, "csv")

    def test_invalid_parquet_reports_a_clear_error(self) -> None:
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("pyarrow not installed")
        path = self.tmpdir() / "import-input"
        path.write_bytes(b"PAR1garbage")
        with self.assertRaisesRegex(SourceUnavailableError, "not a valid Parquet file"):
            self.run_import(path)
