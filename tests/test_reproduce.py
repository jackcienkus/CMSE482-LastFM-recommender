"""Regression checks for deterministic ranking, parsing, and bounded bootstrap work."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import figures
import reproduce


class AnalysisTests(unittest.TestCase):
    def test_csv_columns_follow_headers(self):
        stream = io.StringIO('extra,listen_count,song_id,user_id\nx,3,"song,1",user\n')
        rows, columns = reproduce.triplet_reader(stream)
        row = next(rows)
        self.assertEqual(tuple(row[i] for i in columns), ("user", "song,1", "3"))
        with self.assertRaisesRegex(ValueError, "listen_count, user_id"):
            reproduce.triplet_reader(io.StringIO("song_id\nsong\n"))

    def test_small_neighborhoods_exclude_self_without_nan(self):
        np.testing.assert_array_equal(reproduce.neighbor_weights(np.ones((1, 1))), [[0]])
        np.testing.assert_array_equal(
            reproduce.neighbor_weights(np.array([[1., .5], [.5, 1.]])),
            [[0, 1], [1, 0]],
        )
        np.testing.assert_array_equal(reproduce.neighbor_weights(np.eye(3)), np.zeros((3, 3)))

    def test_neighbor_ties_keep_ascending_column_order(self):
        similarity = np.ones((40, 40))
        original = similarity.copy()
        weights = reproduce.neighbor_weights(similarity)
        np.testing.assert_array_equal(similarity, original)
        np.testing.assert_array_equal(np.flatnonzero(weights[0]), np.arange(1, 31))
        np.testing.assert_array_equal(np.flatnonzero(weights[39]), np.arange(30))
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        np.testing.assert_array_equal(np.diag(weights), np.zeros(40))

    def test_evaluate_handles_short_candidate_lists(self):
        train = np.array([[1, 0, 0, 0]])
        test = np.array([[False, False, True, False]])
        metrics, recalls = reproduce.evaluate(
            np.array([[100., 1., 3., 2.]]), train, test, np.array([4, 3, 2, 1])
        )
        self.assertEqual(metrics["shown"], 3)
        self.assertEqual(metrics["hits"], 1)
        self.assertEqual(metrics["ndcg"], 1)
        np.testing.assert_array_equal(recalls, [1])

    def test_evaluation_breaks_score_ties_by_popularity_then_song_id(self):
        train = np.array([[1, 0, 0, 0, 0]])
        test = np.array([[False, True, False, True, False]])
        with patch.object(reproduce, "TOP_N", 2):
            metrics, _ = reproduce.evaluate(
                np.ones((1, 5)), train, test, np.array([100, 3, 3, 4, 1])
            )
        self.assertEqual(metrics["hits"], 2)
        self.assertEqual(metrics["recall"], 1)
        self.assertEqual(metrics["ndcg"], 1)

    def test_evaluation_rejects_no_held_out_songs(self):
        with self.assertRaisesRegex(ValueError, "held-out"):
            reproduce.evaluate(np.ones((1, 3)), np.zeros((1, 3)),
                               np.zeros((1, 3), dtype=bool), np.ones(3))

    def test_batched_bootstrap_preserves_reference_random_sequence(self):
        rng = np.random.default_rng(42)
        names = ("Popularity", "User neighbors", "Item neighbors", "Items + Last.fm tags")
        recalls = {name: rng.random(7) for name in names}
        with patch.object(reproduce, "RESAMPLES", 129):
            actual = reproduce.paired_differences(recalls)
        for label, values in actual.items():
            first, second = label.split(" vs ")
            delta = recalls[first] - recalls[second]
            rng = np.random.default_rng(482)
            means = [delta[rng.integers(0, 7, size=7)].mean() for _ in range(129)]
            low, high = np.quantile(means, [.025, .975])
            np.testing.assert_array_equal(values, [delta.mean(), low, high])

    def test_failed_reference_check_does_not_write_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "outputs"
            with patch("sys.argv", ["reproduce.py", "--check", "--out-dir", str(destination)]), \
                    patch.object(reproduce, "analyze", return_value={}), \
                    patch.object(reproduce, "compare", side_effect=ValueError("mismatch")):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    reproduce.main()
            self.assertFalse(destination.exists())

    def test_write_figures_creates_jpeg_charts(self):
        reference = json.loads((reproduce.HERE / "reference_results.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            figures.write_figures(reference, out)
            for name in ("figure_1_tags.jpg", "figure_2_paired_recall.jpg"):
                path = out / name
                self.assertTrue(path.is_file())
                self.assertEqual(path.read_bytes()[:3], b"\xff\xd8\xff")
                self.assertGreater(path.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
