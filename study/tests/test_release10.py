"""Small release checks. No model downloads, GPU access or actual interviews."""

import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
import zipfile

from scripts import build_submission as build
from scripts import check_notebook, release_config, verify_harness


class ReleaseTests(unittest.TestCase):
    def test_notebook_roundtrip(self):
        if build.KIT.is_file():
            kit = build.KIT.read_bytes()
        else:
            package = build.embedded(json.loads(build.NOTEBOOK.read_bytes()))
            with zipfile.ZipFile(io.BytesIO(package)) as archive:
                kit = archive.read("starter.zip")
        payload = build.package(kit)
        self.assertEqual(payload, build.package(kit))
        doc = build.notebook(payload)
        self.assertEqual("".join(doc["cells"][-1]["source"]),
                         "from harness import run\nrun(InterviewSystem())")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "submission.ipynb"
            path.write_text(json.dumps(doc), encoding="utf8")
            self.assertEqual(check_notebook.check(path), doc)
            doc["cells"][-1]["source"].append("\nprint(1)")
            path.write_text(json.dumps(doc), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "cells differ"):
                check_notebook.check(path)

    def test_no_alternate_kit(self):
        with self.assertRaisesRegex(ValueError, "unmodified"):
            build.package(b"tampered")

    def test_fallback_is_explicit_and_cpu_only(self):
        with self.assertRaises(ValueError):
            release_config.runtime_env(".", None, "t4", ".", True)
        options = release_config.runtime_env(".", None, "cpu", ".", True)
        self.assertEqual(options["INTERVIEW_SERVER"], "")
        self.assertEqual(options["INTERVIEW_SYSTEM_PHASE"], "10")
        self.assertEqual(options["INTERVIEW_GRADER"], "phase10")
        self.assertNotIn("INTERVIEW_PROFILE_FILE", options)
        self.assertNotIn("INTERVIEW_ENCODER_PROFILE_FILE", options)

    def test_prepared_mode_rejects_missing_models(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Missing model"):
                release_config.verify_models(folder)

    def test_gpu_metrics_are_only_sampled_values(self):
        done = threading.Event()
        samples = []

        def sample(*args, **kwargs):
            done.set()
            return "Tesla T4, 15360, 2200\n"

        with patch.object(verify_harness.subprocess, "check_output", side_effect=sample):
            verify_harness.monitor_gpu(done, samples)
        self.assertEqual(samples, [("Tesla T4", 15360, 2200)])

    def test_outer_timeout_preserves_failure_and_stops_tree(self):
        child, proc, root = Mock(), Mock(), Mock()
        proc.poll.return_value = None
        root.children.return_value = [child]
        settings = release_config.runtime_env(".", None, "cpu", ".", True)
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(verify_harness.subprocess, "Popen", return_value=proc), \
                patch.object(verify_harness.psutil, "Process", return_value=root), \
                patch.object(verify_harness.psutil, "wait_procs"), \
                patch.object(verify_harness.time, "perf_counter", side_effect=[0, 3601]):
            dest = Path(folder) / "run"
            with self.assertRaises(TimeoutError):
                verify_harness.execute(".", ["run"], dest, settings)
            proc.kill.assert_called_once()
            child.kill.assert_called_once()
            self.assertEqual(verify_harness.read(dest.with_suffix(".failure.json"))["error"],
                             "watchdog")
