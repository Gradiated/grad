"""Hugging Face imports read only the named Hub dataset repo, whatever its dataset card says.

These run the real ``datasets`` library against a Hub that lives in a temporary directory: the
``hf://`` filesystem and the Hub API calls are replaced, and every other filesystem the card could
name (``http``, ``memory``, local files) records what it is asked for. No test opens a socket.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import threading
import types
import unittest
from typing import Any
from unittest import mock

from helpers import TempDirCase, fake_hf_datasets

from grad_trainer import local_hf, sources
from grad_trainer.errors import SourceUnavailableError

try:
    import datasets
    import huggingface_hub
    from fsspec.implementations.dirfs import DirFileSystem
    from fsspec.implementations.local import LocalFileSystem
    from fsspec.implementations.memory import MemoryFileSystem
    from fsspec.registry import _registry as fsspec_registry
except ImportError:  # the SDK-only test environments have no datasets
    datasets = None

SHA = "0123456789abcdef0123456789abcdef01234567"
ONLINE = {"GRAD_OFFLINE": "", "HF_HUB_OFFLINE": ""}


def hf_rows(source: dict[str, Any]) -> list[Any]:
    return [row for _, row, _ in sources.hf_rows({"type": "hf", **source})]


@unittest.skipIf(datasets is None, "datasets is not installed")
class HubScopeTests(TempDirCase):
    def setUp(self) -> None:
        root = self.root = self.tmpdir()
        touched = self.touched = []  # (protocol, path) for everything asked of a filesystem
        tokens = self.tokens = []
        outside = self.outside = self.tmpdir()

        def spy(base: type, protocol: str) -> type:
            def record(method: str) -> Any:
                def call(fs: Any, path: Any, *args: Any, **kwargs: Any) -> Any:
                    touched.append((protocol, str(path)))
                    return getattr(base, method)(fs, path, *args, **kwargs)

                return call

            members = {name: record(name) for name in ("glob", "info", "ls", "exists", "open", "cat_file")}
            return type(f"Spy{base.__name__}", (base,), {"protocol": protocol, "cachable": False, **members})

        class Hub(spy(DirFileSystem, "hf")):
            def __init__(self, token: Any = None, **kwargs: Any) -> None:
                tokens.append(token)
                super().__init__(path=str(root), fs=LocalFileSystem())

        class Api:
            def hf_hub_download(api: Any, repo_id: str, filename: str, *, revision: Any = None, **kwargs: Any) -> str:
                tokens.append(api.token)
                repo_dir = root / "datasets" / f"{repo_id}@{SHA}"
                if not repo_dir.is_dir():
                    raise huggingface_hub.errors.RepositoryNotFoundError(f"no dataset {repo_id}")
                if revision not in (None, "main", SHA):
                    raise huggingface_hub.errors.RevisionNotFoundError(f"no revision {revision}")
                if not (repo_dir / filename).is_file():
                    raise huggingface_hub.errors.EntryNotFoundError(f"no {filename} in {repo_id}")
                # Like the Hub cache: the snapshot directory is named after the commit.
                cached = root / "cache" / repo_id / SHA / filename
                cached.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(repo_dir / filename, cached)
                return str(cached)

            def dataset_info(api: Any, repo_id: str, **kwargs: Any) -> Any:
                if not (root / "datasets" / f"{repo_id}@{SHA}").is_dir():
                    raise huggingface_hub.errors.RepositoryNotFoundError(f"no dataset {repo_id}")
                return types.SimpleNamespace(sha=SHA)

        def resolve_path(fs: Any, path: str, *args: Any, **kwargs: Any) -> Any:
            repo_and_revision, _, path_in_repo = path.removeprefix("hf://datasets/").partition(f"@{SHA}")
            return types.SimpleNamespace(
                repo_id=repo_and_revision, repo_type="dataset", revision=SHA, path_in_repo=path_in_repo.lstrip("/")
            )

        def no_viewer(*args: Any, **kwargs: Any) -> Any:
            raise datasets.utils._dataset_viewer.DatasetViewerError("no dataset viewer in tests")

        memory = spy(MemoryFileSystem, "memory")
        memory.store = {}
        memory.pseudo_dirs = [""]
        self.memory = memory(skip_instance_cache=True)
        for patch in (
            mock.patch.dict(os.environ, ONLINE),
            mock.patch.dict(
                fsspec_registry,
                {
                    "hf": Hub,
                    "memory": memory,
                    "file": spy(LocalFileSystem, "file"),
                    "local": spy(LocalFileSystem, "file"),
                    # An http URL lands in an empty in-memory filesystem: nothing is ever sent.
                    "http": spy(MemoryFileSystem, "http"),
                    "https": spy(MemoryFileSystem, "http"),
                },
            ),
            mock.patch.object(huggingface_hub.HfApi, "hf_hub_download", Api.hf_hub_download),
            mock.patch.object(huggingface_hub.HfApi, "dataset_info", Api.dataset_info),
            mock.patch.object(huggingface_hub.HfFileSystem, "resolve_path", resolve_path),
            mock.patch.object(datasets.utils._dataset_viewer, "get_exported_dataset_infos", no_viewer),
            mock.patch.object(datasets.load, "increase_load_count", lambda name: None),
            mock.patch.object(datasets.config, "HF_DATASETS_CACHE", outside / "datasets-cache"),
            mock.patch.object(datasets.config, "HF_HUB_OFFLINE", False),  # CI sets HF_HUB_OFFLINE=1
        ):
            patch.start()
            self.addCleanup(patch.stop)
        # What a card must never reach: a file on the worker, and one behind another protocol.
        self.secret = outside / "secret.csv"
        self.secret.write_text("prompt,completion\nworker secret,leaked\n")
        self.memory.pipe_file("/internal/secret.csv", b"prompt,completion\ninternal secret,leaked\n")
        touched.clear()

    def hub(self, repo: str, files: dict[str, str | bytes]) -> None:
        for name, content in files.items():
            path = self.root / "datasets" / f"{repo}@{SHA}" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content if isinstance(content, bytes) else content.encode())

    def card(self, configs: list[dict[str, Any]], **extra: Any) -> str:
        return f"---\n{json.dumps({'configs': configs, **extra})}\n---\n# A dataset\n"

    def touched_outside(self) -> list[tuple[str, str]]:
        return [
            (protocol, path)
            for protocol, path in self.touched
            if protocol in ("http", "memory") or (protocol == "file" and str(self.outside) in path)
        ]

    def assert_refused(self, repo: str, expected: str = "outside the repository", **source: Any) -> None:
        with self.assertRaisesRegex(SourceUnavailableError, expected) as raised:
            hf_rows({"repo": repo, **source})
        self.assertIn(repo, str(raised.exception))
        self.assertEqual(self.touched_outside(), [], "the card's target was never looked up or read")

    # --- ordinary repositories load as before ---------------------------------------------

    def test_a_repo_without_a_card_loads_its_data_files(self) -> None:
        self.hub("org/plain", {"train.jsonl": '{"prompt": "p0", "completion": "c0"}\n{"prompt": "p1", "completion": "c1"}\n'})
        rows = hf_rows({"repo": "org/plain"})
        self.assertEqual([row["prompt"] for row in rows], ["p0", "p1"])
        self.assertEqual(rows[0]["id"], "org/plain:train:0")
        self.assertEqual(set(self.tokens), {False}, "no secret: never the worker's own HF login")
        self.assertEqual(self.touched_outside(), [])

    def test_local_reader_uses_public_hub_mapping_and_reports_discarded_columns(self) -> None:
        messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]
        row = json.dumps({"messages": messages, "category": "greeting"}) + "\n"
        self.hub("org/chat", {"train.jsonl": row * 2})
        source = {"kind": "hf", "repo": "org/chat", "split": "train", "limit": 1}
        output = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(json.dumps(source))), mock.patch("sys.stdout", output):
            local_hf.main()
        record, warning = output.getvalue().splitlines()
        self.assertEqual(json.loads(record), {"id": "org/chat:train:0", "messages": messages})
        self.assertEqual(warning, "WARNING " + json.dumps(sources.ignored_columns_note({"category"})))
        self.assertEqual(set(self.tokens), {False})

    def test_local_reader_normalizes_scores_and_preserves_explicit_ids(self) -> None:
        row = {"key": "explicit", "text": "Hi", "ratings": [{"name": "quality", "value": 1}]}
        self.hub("org/scores", {"train.jsonl": json.dumps(row) + "\n"})
        source = {"repo": "org/scores", "columns": {"id": "key", "prompt": "text", "scores": "ratings"}}
        output = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(json.dumps(source))), mock.patch("sys.stdout", output):
            local_hf.main()
        record = json.loads(output.getvalue())
        self.assertEqual(record["id"], "explicit")
        self.assertEqual(record["scores"], {"quality": 1})

    def test_a_card_with_configs_splits_and_globs_loads(self) -> None:
        self.hub(
            "org/multi",
            {
                "README.md": self.card(
                    [
                        {"config_name": "chat", "default": True, "data_files": [
                            {"split": "train", "path": "chat/train-*.jsonl"},
                            {"split": "test", "path": ["chat/test.jsonl"]},
                        ]},
                        {"config_name": "faq", "data_files": "faq/**"},
                        {"config_name": "notes", "data_dir": "notes"},
                    ]
                ),
                "chat/train-00000.jsonl": '{"prompt": "tr0", "completion": "x"}\n',
                "chat/train-00001.jsonl": '{"prompt": "tr1", "completion": "x"}\n',
                "chat/test.jsonl": '{"prompt": "te0", "completion": "x"}\n',
                "faq/en/part.jsonl": '{"prompt": "faq0", "completion": "x"}\n',
                "notes/train.jsonl": '{"prompt": "note0", "completion": "x"}\n',
            },
        )
        def first_id(**options: Any) -> str:
            return next(sources.hf_rows({"repo": "org/multi", **options}, scope_ids_by_config=True))[1]["id"]

        self.assertEqual(first_id(), first_id(config="chat"))
        self.assertNotEqual(first_id(), first_id(config="faq"))
        self.assertEqual([row["prompt"] for row in hf_rows({"repo": "org/multi"})], ["tr0", "tr1"])
        self.assertEqual([row["prompt"] for row in hf_rows({"repo": "org/multi", "split": "test"})], ["te0"])
        self.assertEqual([row["prompt"] for row in hf_rows({"repo": "org/multi", "config": "faq"})], ["faq0"])
        self.assertEqual([row["prompt"] for row in hf_rows({"repo": "org/multi", "config": "notes", "revision": SHA})], ["note0"])
        self.assertEqual([row["prompt"] for row in hf_rows({"repo": "org/multi", "limit": 1})], ["tr0"])
        self.assertEqual(self.touched_outside(), [])

    def test_parquet_and_csv_repos_load(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.table({"prompt": ["pq0", "pq1"], "completion": ["a", "b"]}), self.root / "shard.parquet")
        shard = (self.root / "shard.parquet").read_bytes()
        self.hub(
            "org/columnar",
            {
                "README.md": self.card([{"config_name": "default", "data_files": [{"split": "train", "path": "data/train-*"}]}]),
                "data/train-00000-of-00001.parquet": shard,
            },
        )
        self.assertEqual([row["prompt"] for row in hf_rows({"repo": "org/columnar"})], ["pq0", "pq1"])
        self.hub("org/tables", {"train.csv": "prompt,completion\ncsv0,x\n", "test.csv": "prompt,completion\ncsv1,x\n"})
        self.assertEqual([row["prompt"] for row in hf_rows({"repo": "org/tables", "split": "test"})], ["csv1"])
        self.assertEqual(self.touched_outside(), [])

    def test_a_gated_repo_is_read_with_the_workspace_token_only(self) -> None:
        self.hub("org/gated", {"data/train.csv": "prompt,completion\ng0,x\n"})
        self.assertEqual([row["prompt"] for row in hf_rows({"repo": "org/gated", "token": "hf_workspace_token"})], ["g0"])
        self.assertEqual(set(self.tokens), {"hf_workspace_token"})

    def test_a_missing_repo_reports_the_hub_error_without_the_token(self) -> None:
        with self.assertRaisesRegex(SourceUnavailableError, "Can't load Hugging Face dataset 'org/absent'") as raised:
            hf_rows({"repo": "org/absent", "token": "hf_workspace_token"})
        self.assertNotIn("hf_workspace_token", str(raised.exception))

    def test_media_columns_are_left_undecoded(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        features = datasets.Features({"prompt": datasets.Value("string"), "picture": datasets.Image()})
        table = pa.table(
            {"prompt": ["p0"], "picture": [{"bytes": None, "path": str(self.secret)}]},
            schema=pa.schema(features.arrow_schema, metadata={"huggingface": json.dumps({"info": {"features": features.to_dict()}})}),
        )
        pq.write_table(table, self.root / "media.parquet")
        self.hub("org/media", {"train.parquet": (self.root / "media.parquet").read_bytes()})
        with mock.patch.object(datasets.Image, "decode_example", side_effect=AssertionError("decoded")):
            rows = hf_rows({"repo": "org/media", "keep_extra_metadata": True})
        self.assertEqual(rows[0]["prompt"], "p0")
        self.assertEqual(rows[0]["metadata"]["picture"], {"bytes": None, "path": str(self.secret)})

    def test_embedded_media_bytes_stay_json_serializable(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        features = datasets.Features({"prompt": datasets.Value("string"), "picture": datasets.Image()})
        table = pa.table(
            {"prompt": ["p0"], "picture": [{"bytes": b"\x89PNG", "path": None}]},
            schema=pa.schema(features.arrow_schema, metadata={"huggingface": json.dumps({"info": {"features": features.to_dict()}})}),
        )
        pq.write_table(table, self.root / "embedded.parquet")
        self.hub("org/embedded", {"train.parquet": (self.root / "embedded.parquet").read_bytes()})
        rows = hf_rows({"repo": "org/embedded", "keep_extra_metadata": True})
        self.assertEqual(rows[0]["metadata"]["picture"], {"bytes": "<4 bytes omitted>", "path": None})
        json.dumps(rows[0])
        # A mapped column and a binary id keep their own values: only kept metadata is rewritten.
        mapped = hf_rows({"repo": "org/embedded", "columns": {"prompt": "prompt", "completion": "picture.bytes"}})
        self.assertEqual(mapped[0]["completion"], b"\x89PNG")
        self.assertEqual(sources._json_safe(memoryview(b"12345678").cast("I")), "<8 bytes omitted>")

    # --- a card can't take the import outside the repository -------------------------------

    def test_an_absolute_http_url_is_refused(self) -> None:
        for url in ("http://internal-host.example/latest/rows?x=.csv", "https://internal-host.example/rows.csv"):
            self.hub("org/http", {"README.md": self.card([{"config_name": "default", "data_files": url}]), "train.csv": "prompt\nok\n"})
            self.assert_refused("org/http")

    def test_another_fsspec_protocol_is_refused(self) -> None:
        for url in ("memory://internal/secret.csv", "zip://rows.csv::memory://internal/secret.csv", "s3://bucket/rows.csv"):
            self.hub("org/fsspec", {"README.md": self.card([{"config_name": "default", "data_files": [{"split": "train", "path": url}]}])})
            self.assert_refused("org/fsspec")

    def test_an_absolute_local_path_is_refused(self) -> None:
        for path in (str(self.secret), f"file://{self.secret}", str(self.secret.parent / "*.csv")):
            self.hub("org/local", {"README.md": self.card([{"config_name": "default", "data_files": path}]), "train.csv": "prompt\nok\n"})
            self.assert_refused("org/local")

    def test_a_path_escaping_the_repository_is_refused(self) -> None:
        self.hub("org/other", {"private.csv": "prompt,completion\nother repo,leaked\n"})
        for config in (
            {"data_files": f"../other@{SHA}/private.csv"},
            {"data_files": "data/../../other/private.csv"},
            {"data_dir": ".."},
            {"data_dir": str(self.secret.parent)},
            {"data_dir": "data", "data_files": f"../../other@{SHA}/private.csv"},
        ):
            self.hub("org/escape", {"README.md": self.card([{"config_name": "default", **config}]), "data/train.csv": "prompt\nok\n"})
            self.assert_refused("org/escape")
            self.assertFalse([path for _, path in self.touched if ".." in path or "other" in path], config)

    def test_a_config_outside_the_repository_is_refused_when_it_is_the_one_read(self) -> None:
        self.hub(
            "org/second",
            {
                "README.md": self.card(
                    [{"config_name": "good", "data_files": "train.csv"}, {"config_name": "bad", "data_files": str(self.secret)}]
                ),
                "train.csv": "prompt\nok\n",
            },
        )
        self.assert_refused("org/second", config="bad")
        self.assertEqual([row["prompt"] for row in hf_rows({"repo": "org/second", "config": "good"})], ["ok"])
        self.assertEqual(self.touched_outside(), [])

    def test_a_file_name_with_a_colon_is_refused(self) -> None:
        # `datasets` takes 'word:rest' for a URL and looks it up on the worker's disk, not in the repo.
        workdir = self.outside / "cwd"
        workdir.mkdir()
        (workdir / "train:2024.csv").write_text("prompt,completion\nworker file,leaked\n")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir)
        self.hub(
            "org/colon",
            {"README.md": self.card([{"config_name": "default", "data_files": "train:2024.csv"}]), "train:2024.csv": "prompt\nok\n"},
        )
        self.assert_refused("org/colon")
        # Outside an import nothing is checked, which shows where `datasets` itself would have looked.
        self.assertEqual(datasets.data_files.resolve_pattern("train:2024.csv", base_path=f"hf://datasets/org/colon@{SHA}"), [str(workdir / "train:2024.csv")])

    def test_a_pattern_resolved_on_another_thread_during_an_import_is_refused(self) -> None:
        self.hub("org/plain", {"train.jsonl": '{"prompt": "p0", "completion": "c0"}\n'})
        origin_metadata = datasets.data_files._get_origin_metadata
        outcomes: list[Any] = []

        def resolve_elsewhere(pattern: str, base_path: str) -> None:
            try:
                outcomes.append(datasets.data_files.resolve_pattern(pattern, base_path=base_path))
            except Exception as exc:  # noqa: BLE001 - the outcome is what the test reads
                outcomes.append(exc)

        def while_building(*args: Any, **kwargs: Any) -> Any:
            # A thread started mid-import has no context of its own, like a `datasets` pool worker.
            for target in (str(self.secret), "memory://internal/secret.csv", "http://internal-host.example/rows.csv"):
                thread = threading.Thread(target=resolve_elsewhere, args=(target, ""))
                thread.start()
                thread.join()
            return origin_metadata(*args, **kwargs)

        with mock.patch.object(datasets.data_files, "_get_origin_metadata", while_building):
            self.assert_refused("org/plain")
        self.assertGreaterEqual(len(outcomes), 3)
        for outcome in outcomes:
            self.assertIsInstance(outcome, SourceUnavailableError)
        # Once no dataset is being built, the same repo loads and other callers are untouched.
        self.assertEqual([row["prompt"] for row in hf_rows({"repo": "org/plain"})], ["p0"])
        self.assertEqual(datasets.data_files.resolve_pattern(str(self.secret), base_path=""), [str(self.secret)])

    def test_a_cached_copy_is_not_used_and_does_not_hide_the_reason(self) -> None:
        cache = self.outside / "datasets-cache"
        for repo in ("org/absent", "org/cached"):
            cached = cache / repo.replace("/", "___") / "default" / "0.0.0" / "abc"
            cached.mkdir(parents=True)
            (cached / "dataset_info.json").write_text('{"config_name": "default"}')
        with self.assertRaisesRegex(SourceUnavailableError, "couldn't be read from the Hugging Face Hub") as raised:
            hf_rows({"repo": "org/absent"})
        self.assertNotIn("'cache' loader", str(raised.exception))
        self.hub("org/cached", {"README.md": self.card([{"config_name": "default", "data_files": str(self.secret)}])})
        with self.assertRaisesRegex(SourceUnavailableError, "its dataset card points at data outside the repository"):
            hf_rows({"repo": "org/cached"})
        self.assertFalse([path for _, path in self.touched if "secret" in path])

    def test_a_script_repo_is_refused_by_datasets_and_its_parquet_export_is_not_used(self) -> None:
        # datasets 5.x never loads a script repo through its auto-converted Parquet export.
        self.hub("org/legacy", {"legacy.py": "raise SystemExit\n", "train.csv": "prompt\nok\n"})
        with mock.patch.object(datasets.utils._dataset_viewer, "get_exported_parquet_files") as export:
            with self.assertRaisesRegex(SourceUnavailableError, "Dataset scripts are no longer supported"):
                hf_rows({"repo": "org/legacy"})
        export.assert_not_called()

    def test_a_loader_name_is_not_a_repo(self) -> None:
        # 'text' and 'csv' name loaders that would read the worker's working directory.
        workdir = self.outside / "cwd"
        workdir.mkdir()
        (workdir / "notes.txt").write_text("worker file\n")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir)
        self.assert_refused("text")

    def test_files_that_need_another_loader_are_refused(self) -> None:
        self.hub("org/images", {"cat.png": b"\x89PNG\r\n\x1a\n", "metadata.csv": f"file_name,text\n{self.secret},x\n"})
        self.assert_refused("org/images", "need the 'imagefolder' loader")

    def test_other_uses_of_datasets_are_untouched(self) -> None:
        self.hub("org/plain", {"train.jsonl": '{"prompt": "p0"}\n'})
        hf_rows({"repo": "org/plain"})
        self.assertEqual(datasets.data_files.resolve_pattern(str(self.secret), base_path=""), [str(self.secret)])


class HubScopeContractTests(unittest.TestCase):
    """The checks on what ``datasets`` hands back, with ``datasets`` itself replaced."""

    def load(self, fake: Any, repo: str = "org/data") -> list[Any]:
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(os.environ, ONLINE):
            return hf_rows({"repo": repo})

    def test_local_reader_prefers_chat_over_unmapped_text_pairs(self) -> None:
        messages = [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]
        rows = [{"messages": messages, "input": "Other", "output": text} for text in ("", "Different")]
        fake = fake_hf_datasets(lambda *a, **k: iter(rows))
        output = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"datasets": fake}),
            mock.patch.dict(os.environ, ONLINE),
            mock.patch("sys.stdin", io.StringIO('{"repo":"org/data"}')),
            mock.patch("sys.stdout", output),
        ):
            local_hf.main()
        self.assertEqual(
            list(map(json.loads, output.getvalue().splitlines())),
            [{"id": f"org/data:train:{index}", "messages": messages} for index in range(2)],
        )

    def test_local_reader_uses_text_after_normalizing_empty_and_prompt_only_chat(self) -> None:
        user = [{"role": "user", "content": "Question"}]
        pair = {"input": "Question", "output": "Answer"}
        rows = [
            {**pair, "messages": [None]},
            {**pair, "messages": {"messages": []}},
            {**pair, "messages": ""},
            {**pair, "messages": [{"role": "user", "content": "   "}]},
            {**pair, "messages": user},
            {**pair, "messages": user, "expected_output": "Gold"},
            {**pair, "messages": user, "output": "  "},
            {**pair, "messages": user, "input": "Unrelated"},
            {**pair, "messages": user, "prompt": "Different"},
            {**pair, "messages": user, "prompt": "Question"},
        ]
        fake = fake_hf_datasets(lambda *a, **k: iter(rows))
        output = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"datasets": fake}),
            mock.patch.dict(os.environ, ONLINE),
            mock.patch("sys.stdin", io.StringIO('{"repo":"org/data"}')),
            mock.patch("sys.stdout", output),
        ):
            local_hf.main()
        records = list(map(json.loads, output.getvalue().splitlines()))
        self.assertEqual(len(records), len(rows))
        for index, record in enumerate(records):
            self.assertEqual(record.pop("id"), f"org/data:train:{index}")
        text = {"prompt": "Question", "completion": "Answer"}
        self.assertEqual(records[:4], [text] * 4)
        self.assertEqual(records[4], {"messages": user, "expected_output": "Answer"})
        self.assertEqual(records[5], {"messages": user, "expected_output": "Gold"})
        self.assertEqual(records[6:8], [{"messages": user}, {"messages": user}])
        self.assertEqual(records[8], {"messages": user, "prompt": "Different"})
        self.assertEqual(records[9], {"messages": user, "prompt": "Question", "expected_output": "Answer"})

    def test_local_reader_matches_prompt_shapes_and_ignores_blank_inferred_answers(self) -> None:
        user = [{"role": "user", "content": "Question"}]
        other = [{"role": "user", "content": "Different"}]
        parts = [{"role": "user", "content": [{"text": "Ques"}, {"text": "tion"}]}]
        image = {"type": "image_url", "image_url": {"url": "https://example.invalid/question.png"}}
        chat = [{"role": "user", "content": [image]}, *user]
        audio = {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}, "text": ""}
        audio_prompt = [{"role": "user", "content": [audio, {"type": "text", "text": "Question"}]}]
        spaced = [{"role": "user", "content": [{"text": "red "}, {"text": "blue"}]}]
        inkling = [{"role": "user", "content": [{"type": "input_text", "text": "Question"}]}]
        system = [{"role": "system", "content": "Reply in French"}, *user]
        system_parts = [{"role": "system", "content": [
            {"type": "text", "text": "Reply in "}, {"type": "text", "text": "French"},
        ]}, *user]
        pair = {"input": "Question", "output": "Answer"}
        cases = [
            ({"messages": user, "prompt": user}, {"expected_output": "Answer"}),
            ({"messages": user, "prompt": other}, {}),
            ({"prompt": user}, {"completion": "Answer"}),
            ({"prompt": parts}, {"completion": "Answer"}),
            ({"prompt": inkling}, {"completion": "Answer"}),
            ({"prompt": system_parts, "messages": system}, {"expected_output": "Answer"}),
            ({"prompt": chat, "messages": chat}, {"expected_output": "Answer"}),
            ({"prompt": chat}, {}),
            ({"prompt": [{**user[0], "tool_calls": []}]}, {"completion": "Answer"}),
            ({"prompt": [{**user[0], "tool_calls": [{"id": "call"}]}]}, {}),
            ({"prompt": audio_prompt}, {}),
            ({"prompt": spaced, "input": "red blue"}, {}),
            ({"prompt": parts, "input": "Ques\ntion"}, {}),
            ({"prompt": "Question", "expected_output": "Gold", "output": "  "}, {}),
            ({"prompt": user, "expected_output": "Gold", "output": ""}, {}),
        ]
        rows = [{**pair, **fields} for fields, _ in cases]
        fake = fake_hf_datasets(lambda *a, **k: iter(rows))
        output = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"datasets": fake}),
            mock.patch.dict(os.environ, ONLINE),
            mock.patch("sys.stdin", io.StringIO('{"repo":"org/data"}')),
            mock.patch("sys.stdout", output),
        ):
            local_hf.main()
        records = list(map(json.loads, output.getvalue().splitlines()))
        for index, (record, (fields, inferred)) in enumerate(zip(records, cases, strict=True)):
            expected = {key: value for key, value in fields.items() if key not in ("input", "output")}
            self.assertEqual(record, {"id": f"org/data:train:{index}", **expected, **inferred})

    def test_local_reader_normalizes_plain_text_and_tags_fatal_errors(self) -> None:
        rows = [
            {"input": "Question", "output": "Answer"},
            {"messages": []},
            {"prompt": "Hi", "expected_output": float("nan")},
        ]
        fake = fake_hf_datasets(lambda *a, **k: iter(rows))
        output = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"datasets": fake}),
            mock.patch.dict(os.environ, ONLINE),
            mock.patch("sys.stdin", io.StringIO('{"repo":"org/data"}')),
            mock.patch("sys.stdout", output),
            self.assertRaises(SystemExit),
        ):
            local_hf.main()
        first, skip, fatal = output.getvalue().splitlines()
        self.assertEqual(json.loads(first), {"id": "org/data:train:0", "prompt": "Question", "completion": "Answer"})
        self.assertEqual(json.loads(skip), "row 1: grad_trajectories:no_messages")
        self.assertEqual(fatal, 'ERROR "row 2: cannot encode record as JSON."')

    def test_local_reader_preserves_structured_fields_and_skips_empty_rows(self) -> None:
        row = {
            "input": {"messages": [{"role": "user", "content": "Hi"}]},
            "output": {"turns": [{"role": "assistant", "content": "Hello"}]},
            "expected_output": "Hello",
            "group_id": "g",
        }
        fake = fake_hf_datasets(lambda *a, **k: iter([row, {key: None for key in row}, row]))
        source = {"repo": "org/data", "columns": {key: key for key in row}}
        output = io.StringIO()
        with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(os.environ, ONLINE), \
                mock.patch("sys.stdin", io.StringIO(json.dumps(source))), mock.patch("sys.stdout", output):
            local_hf.main()
        first, reason, last = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(first, {**row, "id": "org/data:train:0"})
        self.assertEqual(reason, "row 1: grad_trajectories:no_messages")
        self.assertEqual(last, {**row, "id": "org/data:train:2"})

    def test_local_generated_ids_are_bounded_and_config_specific(self) -> None:
        fake = fake_hf_datasets(lambda *a, **k: iter([{"prompt": "p"}, {"prompt": "p", "id": "explicit"}]))

        def ids(config: str) -> list[str]:
            source = {"repo": "org/" + "a" * 60, "config": config}
            with mock.patch.dict(sys.modules, {"datasets": fake}), mock.patch.dict(os.environ, ONLINE):
                return [row["id"] for _, row, _ in sources.hf_rows(source, scope_ids_by_config=True)]

        generated, explicit = ids("a" * 100)
        self.assertLessEqual(len(generated), 160)
        self.assertEqual(explicit, "explicit")
        self.assertEqual(generated, ids("a" * 100)[0])
        self.assertNotEqual(generated, ids("b" * 100)[0])

    def test_a_builder_inside_the_repo_streams(self) -> None:
        fake = fake_hf_datasets(lambda *a, **k: iter([{"prompt": "p", "completion": "c"}]))
        self.assertEqual(self.load(fake)[0]["prompt"], "p")
        self.assertEqual(fake.builders[-1].split, "train")

    def test_resolved_files_outside_the_repo_are_refused_before_streaming(self) -> None:
        inside = f"hf://datasets/org/data@{SHA}/train.csv"
        for files in (
            {"train": ["http://internal-host.example/rows.csv"]},
            {"train": [inside, "/etc/passwd"]},
            {"train": [inside], "test": [f"hf://datasets/org/other@{SHA}/train.csv"]},
            {"train": [f"hf://datasets/org/data-private@{SHA}/train.csv"]},
            {"train": [f"hf://datasets/org/data@{SHA}/../../other/train.csv"]},
            {"train": [f"zip://a.csv::{inside}"]},
            {"train": ["hf://datasets/org/data@main/train.csv"]},
            {"train": [f"hf://buckets/org/data@{SHA}/train.csv"]},
            {"train": inside},
            {"train": []},
            {},
            None,
        ):
            fake = fake_hf_datasets(lambda *a, **k: iter([{"prompt": "p"}]), data_files=files)
            with self.assertRaisesRegex(SourceUnavailableError, "repository"):
                self.load(fake)
            self.assertIsNone(fake.builders[-1].split, files)

    def test_a_builder_based_elsewhere_or_of_another_kind_is_refused(self) -> None:
        for overrides in ({"base_path": "/srv/worker"}, {"base_path": None}, {"name": "webdataset"}, {"name": "cache"}):
            fake = fake_hf_datasets(lambda *a, **k: iter([{"prompt": "p"}]), **overrides)
            with self.assertRaises(SourceUnavailableError):
                self.load(fake)
            self.assertIsNone(fake.builders[-1].split, overrides)

    def test_patterns_are_checked_before_they_are_looked_up(self) -> None:
        base = f"hf://datasets/org/data@{SHA}"
        looked_up: list[str] = []
        outcomes: dict[tuple[Any, Any], bool] = {}
        cases = [
            ("train-*.parquet", base, True),
            ("**/*.jsonl", f"{base}/data", True),
            ("data/a b.csv", base, True),
            ("http://internal-host.example/rows.csv", base, False),
            ("/etc/passwd", base, False),
            ("~/.cache/huggingface/token", base, False),
            ("\\\\host\\share\\rows.csv", base, False),
            ("C:/rows.csv", base, False),
            ("../other/rows.csv", base, False),
            ("data/rows.csv::memory://x", base, False),
            ("//internal-host.example/rows.csv", base, False),
            ("", base, False),
            (None, base, False),
            ("rows.csv", "", False),
            ("rows.csv", None, False),
            ("rows.csv", "/srv/worker", False),
            ("rows.csv", f"hf://datasets/org/other@{SHA}", False),
            ("rows.csv", f"{base}/../other", False),
            ("http://[", base, False),
        ]

        def resolve_pattern(pattern: Any, base_path: Any = None, **kwargs: Any) -> list[str]:
            looked_up.append(pattern)
            return [f"{base_path}/{pattern}"]

        def load_dataset(repo: str, config: Any, **kwargs: Any) -> Any:
            for pattern, base_path, _ in cases:
                try:
                    fake.data_files.resolve_pattern(pattern, base_path=base_path)
                    outcomes[(pattern, base_path)] = True
                except SourceUnavailableError:
                    outcomes[(pattern, base_path)] = False
            return iter([{"prompt": "p"}])

        fake = fake_hf_datasets(load_dataset, resolve_pattern=resolve_pattern)
        # A refusal fails the import even when the caller inside `datasets` swallows it.
        with self.assertRaisesRegex(SourceUnavailableError, "outside the repository"):
            self.load(fake)
        self.assertEqual(outcomes, {(pattern, base_path): allowed for pattern, base_path, allowed in cases})
        self.assertEqual(looked_up, [pattern for pattern, _, allowed in cases if allowed])
        # Outside an import the wrapper passes everything through, and it is installed once.
        wrapper = fake.data_files.resolve_pattern
        self.assertEqual(wrapper("/etc/passwd", base_path=""), ["//etc/passwd"])
        fake.load_dataset = lambda *a, **k: iter([{"prompt": "p"}])
        self.load(fake)
        self.assertIs(fake.data_files.resolve_pattern, wrapper)

    def test_an_unknown_datasets_layout_fails_closed(self) -> None:
        fake = fake_hf_datasets(lambda *a, **k: iter([{"prompt": "p"}]))
        del fake.data_files.resolve_pattern
        with self.assertRaisesRegex(SourceUnavailableError, "datasets"):
            self.load(fake)
        self.assertEqual(fake.builders, [])

    def test_media_decoding_falls_back_to_the_public_switch(self) -> None:
        class Typed(list):
            features = {"picture": object()}
            decoded: Any = None

            def decode(self, enable: bool) -> "Typed":
                self.decoded = enable
                return self

        stream = Typed([{"prompt": "p"}])
        fake = fake_hf_datasets(lambda *a, **k: stream)
        with mock.patch.dict(sys.modules, {"datasets.features.features": None}):
            self.load(fake)
        self.assertIs(stream.decoded, False)


if __name__ == "__main__":
    unittest.main()
