"""GPU kernel prewarm: the marker, the background process and the warm-up itself (on CPU)."""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fixtures.tiny_models import torch_available

from grad_trainer import prewarm
from helpers import TorchCase


class PrewarmTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / "triton"
        self.env = {"TRITON_CACHE_DIR": str(self.cache)}

    def test_cache_dir_and_entries(self) -> None:
        self.assertEqual(prewarm.triton_cache_dir(self.env), self.cache)
        self.assertEqual(prewarm.triton_cache_dir({"TRITON_HOME": "/h"}), Path("/h/.triton/cache"))
        with mock.patch.object(Path, "home", side_effect=RuntimeError("no home")):
            self.assertIsNone(prewarm.triton_cache_dir({}))
        self.assertIsNone(prewarm.cache_entries(None))
        self.assertEqual(prewarm.cache_entries(self.cache), 0)
        self.cache.mkdir()
        (self.cache / "abc").mkdir()
        self.assertEqual(prewarm.cache_entries(self.cache), 1)
        with mock.patch.object(Path, "iterdir", side_effect=PermissionError("denied")):
            self.assertIsNone(prewarm.cache_entries(self.cache))

    def test_marker_names_what_the_kernels_depend_on(self) -> None:
        versions = {"torch": "2.15.0", "triton": "3.9.0", "fla-core": "0.6.0", "transformers": "5.23.0"}
        name = prewarm.marker_name("NVIDIA H100", versions)
        self.assertRegex(name, r"^grad-prewarm-[0-9a-f]{16}\.done$")
        self.assertEqual(name, prewarm.marker_name("NVIDIA H100", dict(versions)))
        self.assertNotEqual(name, prewarm.marker_name("NVIDIA B200", versions))
        self.assertNotEqual(name, prewarm.marker_name("NVIDIA H100", {**versions, "triton": "3.9.1"}))

    def test_passes_put_each_head_layout_first(self) -> None:
        runs = prewarm.passes()
        self.assertEqual(list(dict.fromkeys(run[0] for run in runs[: 2 * len(prewarm.SHAPES)])), list(prewarm.SHAPES))
        self.assertEqual({run[0] for run in runs}, set(prewarm.SHAPES))
        self.assertEqual(max(rows * tokens for _, rows, tokens, _ in runs), 16384)
        self.assertEqual({use_cache for _, _, _, use_cache in runs[: 2 * len(prewarm.SHAPES)]}, {True, False})
        self.assertEqual(len(runs), len(set(runs)))

    def test_needed_only_with_fla_and_without_a_marker(self) -> None:
        with mock.patch.object(prewarm, "_version", return_value=None):
            self.assertFalse(prewarm.needed("NVIDIA H100", self.env))
        with mock.patch.object(prewarm, "_version", return_value="1.0"):
            self.assertTrue(prewarm.needed("NVIDIA H100", self.env))
            self.cache.mkdir()
            (self.cache / prewarm.marker_name("NVIDIA H100")).write_text("x")
            self.assertFalse(prewarm.needed("NVIDIA H100", self.env))
            self.assertTrue(prewarm.needed("NVIDIA B200", self.env))
            with mock.patch.object(Path, "home", side_effect=RuntimeError("no home")):
                self.assertFalse(prewarm.needed("NVIDIA H100", {}))

    def test_start_and_stop_the_background_process(self) -> None:
        popen = subprocess.Popen
        sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
        with (
            mock.patch.object(prewarm, "needed", return_value=True),
            mock.patch.object(prewarm.subprocess, "Popen", side_effect=lambda cmd, **kw: popen(sleeper, **kw)) as spawn,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            running = prewarm.Prewarm.start("NVIDIA H100", self.env, device="cuda:1")
            assert running is not None
            self.assertEqual(spawn.call_args.args[0][1:], ["-m", "grad_trainer.prewarm", "NVIDIA H100", "cuda:1"])
            self.assertEqual(spawn.call_args.kwargs["env"], self.env)
            started = time.monotonic()
            self.assertTrue(running.stop())
            self.assertFalse(running.stop())  # already gone: a no-op
        self.assertLess(time.monotonic() - started, 5)
        self.assertIsNotNone(running.process.returncode)
        self.assertIn("prewarming GPU kernels in the background", out.getvalue())
        self.assertEqual(out.getvalue().count("stopped the GPU kernel prewarm"), 1)
        with mock.patch.object(prewarm, "needed", return_value=False):
            self.assertIsNone(prewarm.Prewarm.start("NVIDIA H100", self.env))

    def test_stop_kills_a_process_that_ignores_terminate(self) -> None:
        process = mock.Mock()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("x", 5), 0]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(prewarm.Prewarm(process).stop())
        process.kill.assert_called_once()

    def test_stop_gives_up_on_a_process_that_survives_kill(self) -> None:
        process = mock.Mock()
        process.poll.return_value = None
        process.wait.side_effect = subprocess.TimeoutExpired("x", 5)  # stuck in the GPU driver
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(prewarm.Prewarm(process).stop())
        self.assertEqual(process.wait.call_count, 2)
        self.assertIn("did not exit after SIGKILL", out.getvalue())

    @unittest.skipUnless(torch_available(), "torch is not installed")
    def test_main_writes_the_marker_only_after_a_full_warm_up(self) -> None:
        import torch

        argv = ["prewarm", "NVIDIA H100"]
        with (
            mock.patch.dict("os.environ", self.env),
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(prewarm.logs, "install"),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            with mock.patch.object(torch.cuda, "is_available", return_value=False):
                self.assertEqual(prewarm.main(), 0)  # no CUDA: nothing to warm
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.version, "cuda", "13.0"),
            ):
                with mock.patch.object(prewarm, "warm", side_effect=RuntimeError("ptxas failed")):
                    self.assertEqual(prewarm.main(), 1)
                self.assertFalse(self.cache.exists())
                with mock.patch.object(prewarm, "warm") as warm:
                    self.assertEqual(prewarm.main(), 0)
                warm.assert_called_once_with(torch.device("cuda"))
                with (
                    mock.patch.object(sys, "argv", [*argv, "cuda:1"]),
                    mock.patch.object(torch.cuda, "set_device") as set_device,
                    mock.patch.object(prewarm, "warm") as warm,
                ):
                    self.assertEqual(prewarm.main(), 0)
                set_device.assert_called_once_with(torch.device("cuda:1"))
                warm.assert_called_once_with(torch.device("cuda:1"))
            with mock.patch.object(prewarm, "triton_cache_dir", return_value=None):
                self.assertEqual(prewarm.main(), 0)
        self.assertTrue((self.cache / prewarm.marker_name("NVIDIA H100")).exists())
        self.assertIn("GPU kernel prewarm failed", out.getvalue())
        self.assertIn("prewarmed GPU kernels in", out.getvalue())


class WarmTests(TorchCase):
    def test_warm_runs_the_gated_deltanet_layer_forward_and_backward(self) -> None:
        import torch

        # On CPU transformers runs its PyTorch reference path; on CUDA the same calls compile fla's kernels.
        prewarm.warm(
            torch.device("cpu"),
            [((2, 4, 16, 16), 1, 20, True), ((2, 4, 16, 16), 2, 33, False), ((2, 2, 16, 16), 3, 9, False)],
            hidden=32,
        )


if __name__ == "__main__":
    unittest.main()
