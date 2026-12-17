"""Fail-closed production routing and real Hadoop launcher contracts."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np

import hadoop_similarity as hadoop
import reproduce


class HadoopBackendTests(unittest.TestCase):
    def test_missing_hadoop_never_falls_back_to_python_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_config = Path(directory) / "not-configured.json"
            with patch.object(hadoop, "RUNTIME_CONFIG", missing_config), \
                    patch.object(hadoop, "find_hadoop_streaming", return_value=(None, None)), \
                    patch.object(hadoop, "local_mapreduce_similarity") as simulation:
                with self.assertRaisesRegex(FileNotFoundError, "No Python simulation fallback"):
                    hadoop.compute_similarity(np.eye(2))
                simulation.assert_not_called()

    def test_cross_pipeline_emits_only_requested_pairs_and_matches_cosine(self):
        queries = np.array([[2., 0., 1.], [0., 0., 0.]])
        references = np.array([[3., 4., 0.], [2., 0., 2.], [0., 0., 0.]])
        rows = np.vstack((queries, references))
        triples, n_rows, norms = hadoop._matrix_to_triples(rows)
        normalized = hadoop._run_local_stage(hadoop.norm_map, hadoop.norm_reduce, triples)
        pairs = io.StringIO()
        hadoop.cooccur_reduce(io.StringIO(hadoop._shuffle_and_sort(normalized)), pairs, len(queries))
        for line in pairs.getvalue().splitlines():
            first, second = map(int, line.split("\t")[0].split(","))
            self.assertLess(first, len(queries))
            self.assertGreaterEqual(second, len(queries))
        summed = hadoop._run_local_stage(hadoop.sum_map, hadoop.sum_reduce, pairs.getvalue())
        actual = hadoop._parse_similarity_output(summed, n_rows, norms, len(queries))
        expected = reproduce.cosine_similarity(rows)[:len(queries), len(queries):]
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_worker_stage_does_not_require_numpy_or_site_packages(self):
        result = subprocess.run(
            [sys.executable, "-S", str(Path(hadoop.__file__).resolve()), "--stage", "norm-reduce"],
            input="0\t0\t3.0\n0\t1\t4.0\n", text=True, capture_output=True, check=True,
        )
        self.assertEqual(result.stdout.splitlines(), ["0\t0\t0.6", "1\t0\t0.8"])

    def _run_fake_jobs(self, directory, *, fail_stage=None, omit_output=False):
        directory = Path(directory)
        source, output = directory / "input.tsv", directory / "output.tsv"
        source.write_text("0\t0\t1.0\n1\t0\t1.0\n", encoding="utf-8")
        evidence = directory / "evidence"
        calls = []

        def fake_run(command, **kwargs):
            if command[1] == "version":
                return SimpleNamespace(returncode=0, stdout="Hadoop test-version\n", stderr="")
            calls.append(command)
            if len(calls) == fail_stage:
                return SimpleNamespace(returncode=1, stdout="", stderr="mapper failed")
            if not omit_output:
                destination = Path(url2pathname(urlparse(command[command.index("-output") + 1]).path))
                destination.mkdir()
                (destination / "_SUCCESS").touch()
                (destination / "part-00000").write_text("0\t1\t1.0\n", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="Hadoop job complete\n")

        with patch.object(hadoop.subprocess, "run", side_effect=fake_run):
            hadoop._run_hadoop_jobs(source, output, "hadoop", "streaming.jar", evidence, query_count=1)
        return calls, output, evidence

    def test_real_launcher_requests_standalone_hadoop_and_keeps_job_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            calls, output, evidence = self._run_fake_jobs(directory)
            self.assertEqual(len(calls), 3)
            self.assertTrue(output.is_file())
            for command in calls:
                self.assertIn("mapreduce.framework.name=local", command)
                self.assertIn("fs.defaultFS=file:///", command)
                self.assertTrue(command[command.index("-input") + 1].startswith("file:///"))
                self.assertTrue(command[command.index("-files") + 1].startswith("file:///"))
                mapper = command[command.index("-mapper") + 1]
                self.assertIn("hadoop_similarity.py --stage", mapper)
            self.assertIn("--query-count 1", calls[1][calls[1].index("-reducer") + 1])
            manifest = json.loads((evidence / "execution.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["success"])
            self.assertEqual(manifest["backend"], "apache-hadoop-streaming")
            self.assertEqual(len(manifest["jobs"]), 3)
            self.assertEqual(len(manifest["input_sha256"]), 64)

    def test_nonzero_hadoop_exit_preserves_failure_log_and_stops_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "Hadoop stage 2 failed"):
                self._run_fake_jobs(directory, fail_stage=2)
            evidence = Path(directory) / "evidence"
            self.assertIn("mapper failed", (evidence / "stage-2.log").read_text())
            manifest = json.loads((evidence / "execution.json").read_text())
            self.assertFalse(manifest["success"])
            self.assertEqual(len(manifest["jobs"]), 2)
            self.assertFalse((Path(directory) / "output.tsv").exists())

    def test_zero_exit_without_committed_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "without complete output"):
                self._run_fake_jobs(directory, omit_output=True)

    def test_malformed_or_wrong_cross_pairs_are_rejected(self):
        for output in ("0\t3\t1.0\n", "0\t1\tnan\n", "1\t2\t0.5\n"):
            with self.assertRaises(ValueError):
                hadoop._parse_similarity_output(output, 3, np.ones(3), query_count=1)


if __name__ == "__main__":
    unittest.main()
